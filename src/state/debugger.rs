//! Luau breakpoints belong to prototypes, stepping to a thread, and callbacks to the VM.

use std::collections::BTreeSet;
use std::ffi::CStr;
use std::os::raw::c_int;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;

use rustc_hash::FxHashMap;

use crate::debug::DebugEvent;
use crate::error::{Error, Result};
use crate::function::Function;
use crate::thread::{Thread, ThreadEventGuard};
use crate::types::{MaybeSend, XRc};
use crate::util::{StackGuard, check_stack, linenumber_to_usize};

use super::util::callback_error_hook;
use super::{ExtraData, Lua, RawLua};

#[cfg(feature = "send")]
type DebugCallback = XRc<dyn Fn(&Lua, DebugEvent) -> Result<()> + Send>;
#[cfg(not(feature = "send"))]
type DebugCallback = XRc<dyn Fn(&Lua, DebugEvent) -> Result<()>>;

#[derive(Default)]
pub(super) struct Debugger {
    callback: Option<DebugCallback>,
    error_thread: Option<NonNull<ffi::lua_State>>,
    sources: FxHashMap<Box<str>, SourceBreakpoints>,
}

impl Debugger {
    // One owner in the registry, one for the entire synchronous observation.
    // The extra reference also protects pending panics in RawLua::try_stack_value.
    fn observer(&self) -> Option<DebugCallback> {
        let callback = self.callback.clone()?;
        (XRc::strong_count(&callback) == 2).then_some(callback)
    }
}

#[derive(Clone, Default)]
struct SourceBreakpoints {
    // A module can return nested closures and discard its top-level function. Pin the
    // root during debugging so Luau can still patch all its nested prototypes.
    roots: Vec<Function>,
    requested: BTreeSet<usize>,
}

unsafe extern "C-unwind" fn on_break(state: *mut ffi::lua_State, _: *mut ffi::lua_Debug) {
    dispatch(state, DebugEvent::Breakpoint);
}

unsafe extern "C-unwind" fn on_step(state: *mut ffi::lua_State, _: *mut ffi::lua_Debug) {
    dispatch(state, DebugEvent::Step);
}

// Use host traceback boundaries only. Luau's protected-error hook retains a
// CallInfo pointer across callbacks, which garbage collection can invalidate.
// Never raise into a VM already handling a failure.
pub(crate) unsafe fn observe_host_error(state: *mut ffi::lua_State) {
    if (*ffi::lua_callbacks(state)).debugbreak.is_none()
        || ffi::lua_stackdepth(state) == 0
        || ffi::lua_checkstack(state, 1) == 0
    {
        return;
    }
    let extra = ExtraData::get(state);
    if extra.is_null() {
        return;
    }
    let Some(callback) = (*extra).debugger.as_deref().and_then(Debugger::observer) else {
        return;
    };

    // A failed resume leaves a non-runnable stack. Keep ordinary VM operations
    // on the caller and route inspection only to the stopped thread. Prevent
    // reset/resume from invalidating that thread while the observer is active.
    let lua = (*extra).raw_lua();
    if !lua.thread_event_state().is_null() {
        return;
    }
    let _guard = ThreadEventGuard::new(lua, state);
    if let Some(debugger) = (*extra).debugger.as_mut() {
        debugger.error_thread = NonNull::new(state);
    }
    let failure = catch_unwind(AssertUnwindSafe(|| {
        let _ = callback(lua.lua(), DebugEvent::Error);
    }));
    if let Some(debugger) = (*extra).debugger.as_mut() {
        debugger.error_thread = None;
    }
    // A user-defined panic payload may itself panic when dropped.
    if let Err(payload) = failure {
        catch_unwind(AssertUnwindSafe(|| drop(payload))).unwrap_or_else(std::mem::forget);
    }
}

unsafe fn dispatch(state: *mut ffi::lua_State, event: DebugEvent) {
    callback_error_hook(state, move |extra, _| {
        // Release the borrow before inspection. The callback can look up values,
        // modify breakpoints and reenter mlua on this same coroutine.
        let callback = (*extra).debugger.as_deref().and_then(Debugger::observer);
        if let Some(callback) = callback {
            callback((*extra).lua(), event)?;
        }
        Ok(())
    })
}

fn check_idle(lua: &RawLua) -> Result<()> {
    // Luau only permits changing the debug callback slots while the VM is idle.
    if lua.in_debug_callback() || unsafe { ffi::lua_stackdepth(lua.state()) } != 0 {
        return Err(Error::runtime("cannot change debug callbacks during execution"));
    }
    Ok(())
}

fn breakpoint_line(line: usize) -> Result<c_int> {
    c_int::try_from(line)
        .ok()
        .filter(|&line| line > 0)
        .ok_or_else(|| Error::runtime("breakpoint line must be a positive 32-bit integer"))
}

impl Lua {
    /// Installs a VM-wide callback while idle. Inspect stops with [`Lua::inspect_stack`].
    /// Nested events are suppressed. See [`DebugEvent::Error`] for error observation.
    /// Use debug level 2 for names and optimization level 1 to prevent inlining.
    /// Native attributes and header directives may override the optimization level.
    pub fn set_debug_callback<F>(&self, callback: F) -> Result<()>
    where
        F: Fn(&Lua, DebugEvent) -> Result<()> + MaybeSend + 'static,
    {
        let lua = self.lock();
        check_idle(&lua)?;
        unsafe {
            let debugger = (*lua.extra.get()).debugger.get_or_insert_with(Box::default);
            let _old = debugger.callback.replace(XRc::new(callback));
            (*ffi::lua_callbacks(lua.main_state())).debugbreak = Some(on_break);
            (*ffi::lua_callbacks(lua.main_state())).debugstep = Some(on_step);
        }
        Ok(())
    }

    /// Inspects a native callback synchronously with the debugger's reentry and
    /// panic-payload protections. Returns `None` without calling `observe` when
    /// no debug callback is installed or another observation is active.
    /// The scope ends when `observe` returns or unwinds. Its panics propagate.
    pub fn with_debug_observer<R>(&self, observe: impl FnOnce() -> R) -> Option<R> {
        let lua = self.lock();
        let _observer = unsafe { (*lua.extra.get()).debugger.as_deref() }?.observer()?;
        Some(observe())
    }

    /// Detaches while idle, clearing source breakpoints and releasing tracked chunks.
    /// Turn off stepping separately on any suspended threads you intend to resume.
    /// Direct [`Function::set_breakpoint`] patches are managed by the caller.
    pub fn remove_debug_callback(&self) -> Result<()> {
        let lua = self.lock();
        check_idle(&lua)?;
        let sources = unsafe {
            let Some(debugger) = (*lua.extra.get()).debugger.as_ref() else {
                return Ok(());
            };
            debugger
                .sources
                .values()
                .filter(|s| !s.requested.is_empty())
                .cloned()
                .collect::<Vec<_>>()
        };
        // Even clearing a patch needs a protected call, which can fail under a VM
        // memory limit. Leave the registry and callback installed until it succeeds.
        for source in sources {
            for root in &source.roots {
                for &line in &source.requested {
                    root.set_breakpoint(line, false)?;
                }
            }
        }
        unsafe {
            let _old = (*lua.extra.get()).debugger.take();
            (*ffi::lua_callbacks(lua.main_state())).debugbreak = None;
            (*ffi::lua_callbacks(lua.main_state())).debugstep = None;
            ffi::lua_singlestep(lua.state(), 0);
        }
        Ok(())
    }

    /// Sets or clears a one-based breakpoint by exact chunk name, including any `@` or `=`.
    /// Returns the executable line in the latest matching load, or `None` while pending.
    /// Requests apply to every named chunk loaded since installing the callback or
    /// making the first request, including future loads. Clear by the requested line.
    pub fn set_breakpoint(&self, source: &str, line: usize, enabled: bool) -> Result<Option<usize>> {
        breakpoint_line(line)?;
        if source.as_bytes().contains(&0) {
            return Err(Error::runtime("chunk name contains a null byte"));
        }

        let lua = self.lock();
        let entry = unsafe {
            let debugger = &mut (*lua.extra.get()).debugger;
            if enabled {
                let sources = &mut debugger.get_or_insert_with(Box::default).sources;
                let entry = sources.entry(source.into()).or_default();
                entry.requested.insert(line);
                entry
            } else {
                let Some(entry) = debugger.as_mut().and_then(|d| d.sources.get_mut(source)) else {
                    return Ok(None);
                };
                if !entry.requested.contains(&line) {
                    return Ok(None);
                }
                entry
            }
        };

        // Two requests may map to one executable line. Restore the remaining
        // requests after a clear, without borrowing the registry across a VM call.
        let restore = if enabled {
            Vec::new()
        } else {
            entry.requested.iter().copied().filter(|&n| n != line).collect()
        };
        let roots = entry.roots.clone();
        let mut resolved = None;
        for root in roots {
            resolved = root.set_breakpoint(line, enabled)?;
            for &other in &restore {
                root.set_breakpoint(other, true)?;
            }
        }

        if !enabled {
            let debugger = unsafe { &mut (*lua.extra.get()).debugger };
            if let Some(entry) = debugger.as_mut().and_then(|d| d.sources.get_mut(source)) {
                entry.requested.remove(&line);
            }
            if debugger
                .as_ref()
                .is_some_and(|d| d.callback.is_none() && d.sources.values().all(|s| s.requested.is_empty()))
            {
                let _old = debugger.take();
            }
        }
        Ok(resolved)
    }

    /// Enables or disables instruction steps on the current thread. Luau selects the
    /// stepping interpreter at entry, so arm before calling the function or resuming
    /// a thread. A breakpoint instruction emits only [`DebugEvent::Breakpoint`].
    pub fn set_single_step(&self, enabled: bool) {
        let lua = self.lock();
        unsafe { ffi::lua_singlestep(lua.debug_state(), enabled.into()) }
    }
}

impl Thread {
    /// Selects instruction stepping on this coroutine for the next resume.
    pub fn set_single_step(&self, enabled: bool) {
        let _lua = self.0.lua.lock();
        unsafe { ffi::lua_singlestep(self.state(), enabled.into()) }
    }
}

impl Function {
    /// Patches this Luau function and all nested prototypes. Returns the executable
    /// line at or after `line`, or `None` if there is none. C functions are rejected.
    /// Use [`Lua::set_breakpoint`] instead to cover future loads of a named chunk.
    pub fn set_breakpoint(&self, line: usize, enabled: bool) -> Result<Option<usize>> {
        let line = breakpoint_line(line)?;
        let lua = self.0.lua.lock();
        let state = lua.state();
        unsafe {
            let _sg = StackGuard::new(state);
            check_stack(state, 4)?;
            lua.push_ref(&self.0);
            if ffi::lua_iscfunction(state, -1) != 0 {
                return Err(Error::runtime("breakpoints require a Luau function"));
            }
            // The VM may allocate a copy of the original instructions on first use.
            let actual = protect_lua!(state, 1, 0, |state| {
                ffi::lua_breakpoint(state, -1, line, enabled.into())
            })?;
            Ok(linenumber_to_usize(actual))
        }
    }
}

impl RawLua {
    pub(super) fn in_debug_callback(&self) -> bool {
        unsafe { (*self.extra.get()).debugger.as_ref() }
            .and_then(|d| d.callback.as_ref())
            .is_some_and(|callback| XRc::strong_count(callback) > 1)
    }

    pub(crate) fn debug_state(&self) -> *mut ffi::lua_State {
        unsafe { (*self.extra.get()).debugger.as_ref() }
            .and_then(|d| d.error_thread)
            .map_or_else(|| self.state(), NonNull::as_ptr)
    }

    pub(super) unsafe fn track_debug_chunk(&self, name: &CStr, function: &Function) -> Result<()> {
        let Ok(name) = name.to_str() else {
            return Ok(());
        };
        let requested = (*self.extra.get())
            .debugger
            .as_ref()
            .and_then(|debugger| debugger.sources.get(name))
            .map(|source| source.requested.clone())
            .unwrap_or_default();
        for line in requested {
            function.set_breakpoint(line, true)?;
        }
        // A failed load must not retain an unreachable closure or its environment.
        if let Some(debugger) = (*self.extra.get()).debugger.as_mut() {
            let source = debugger.sources.entry(name.into()).or_default();
            source.roots.push(function.clone());
        }
        Ok(())
    }
}
