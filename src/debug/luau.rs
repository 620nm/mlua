//! Luau frame inspection. Stack sampling borrows names. Variable reads return owned values.

use std::mem;
use std::os::raw::{c_char, c_int};

use crate::error::{Error, Result};
use crate::state::Lua;
use crate::util::{StackGuard, check_stack, linenumber_to_usize, ptr_to_lossy_str, ptr_to_str};
use crate::value::Value;

use super::Debug;

/// The reason for a [`Lua::set_debug_callback`] stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebugEvent {
    /// The first executable instruction on a patched line.
    Breakpoint,
    /// An instruction reached while single stepping.
    Step,
    /// A failed host call or coroutine resume. Errors handled entirely by guest
    /// `pcall` or `xpcall` do not reach the host. Skip native frames to find the
    /// fault site. Observer errors and panics are discarded to preserve the
    /// original failure.
    Error,
}

/// A local or captured variable read from a Luau frame.
#[derive(Debug)]
pub struct DebugVariable {
    /// The compiler's name, empty for an unnamed upvalue.
    pub name: Box<str>,
    /// The current value. Tables and userdata retain their normal reference semantics.
    pub value: Value,
}

/// Borrowed metadata for one level of [`Lua::walk_stack`].
#[derive(Debug)]
pub struct StackFrame<'a> {
    /// Function name, when available.
    pub name: Option<&'a str>,
    /// Exact chunk name, including the `@` or `=` prefix.
    pub source: Option<&'a str>,
    /// First line of the function, if known.
    pub line_defined: Option<usize>,
    /// Current line in this frame, if known.
    pub current_line: Option<usize>,
    /// Whether this is a C or Rust callback.
    pub is_native: bool,
}

impl Lua {
    /// Visits frames from innermost to caller. Sampling a running thread in
    /// [`Lua::set_interrupt`] pushes no values and allocates no memory.
    /// Each name is borrowed only for the visit. Invalid UTF-8 yields `None`.
    pub fn walk_stack(&self, mut visit: impl FnMut(&StackFrame<'_>)) {
        let lua = self.lock();
        let state = lua.debug_state();
        unsafe {
            let mut ar: ffi::lua_Debug = mem::zeroed();
            for level in 0..ffi::lua_stackdepth(state) {
                if ffi::lua_getinfo(state, level, cstr!("sln"), &mut ar) == 0 {
                    break;
                }
                let _pin = Debug::new(&lua, level, &mut ar).pin_stopped_function();
                visit(&StackFrame {
                    name: ptr_to_str(ar.name),
                    source: ptr_to_str(ar.source),
                    line_defined: linenumber_to_usize(ar.linedefined),
                    current_line: linenumber_to_usize(ar.currentline),
                    is_native: ptr_to_str(ar.what) == Some("C"),
                });
            }
        }
    }
}

/// Read variables during a debug stop, where Luau reserves and restores stack space.
/// For high-frequency interrupts prefer [`Lua::walk_stack`]. Pushing values onto
/// a running frame may grow its register window until the function returns.
/// Reads of caught Rust panics fail without consuming their payloads.
impl Debug<'_> {
    // Another thread could close a failed coroutine during a nested Lua call.
    // Pin its function so borrowed frame names remain valid for the visitor.
    pub(crate) fn pin_stopped_function(&self) -> Option<crate::Function> {
        (self.state != self.lua.state()).then(|| self.function())
    }

    unsafe fn pop_variable(&self) -> Result<Value> {
        let active = self.lua.state();
        if self.state == active {
            return self.lua.try_pop_value();
        }
        let _sg = StackGuard::new(active);
        check_stack(active, 2)?;
        ffi::lua_xmove(self.state, active, 1);
        self.lua.try_pop_value()
    }

    /// Returns the current value of a one-based parameter, followed by varargs.
    /// An absent argument index is distinct from a parameter containing [`Value::Nil`].
    pub fn argument(&self, index: usize) -> Result<Option<Value>> {
        let Some(index) = self.variable_index(index)? else {
            return Ok(None);
        };
        unsafe {
            let _sg = StackGuard::new(self.state);
            if ffi::lua_getargument(self.state, self.level, index) == 0 {
                return Ok(None);
            }
            self.pop_variable().map(Some)
        }
    }

    /// Reads a one-based local, including named parameters. Returns `None` at the
    /// end of the live range. Local names require compiler debug level 2.
    pub fn local(&self, index: usize) -> Result<Option<DebugVariable>> {
        let Some(index) = self.variable_index(index)? else {
            return Ok(None);
        };
        unsafe {
            let _sg = StackGuard::new(self.state);
            self.named_variable(ffi::lua_getlocal(self.state, self.level, index))
        }
    }

    /// Reads a one-based captured variable. Native callback upvalues are private.
    pub fn upvalue(&self, index: usize) -> Result<Option<DebugVariable>> {
        let Some(index) = self.variable_index(index)? else {
            return Ok(None);
        };
        unsafe {
            let _sg = StackGuard::new(self.state);
            if ffi::lua_incustomexecution(self.state, self.level) != 0
                || ffi::lua_getinfo(self.state, self.level, cstr!("f"), self.ar) == 0
                || ffi::lua_iscfunction(self.state, -1) != 0
            {
                return Ok(None);
            }
            self.named_variable(ffi::lua_getupvalue(self.state, -1, index))
        }
    }

    fn variable_index(&self, index: usize) -> Result<Option<c_int>> {
        if self.state != self.lua.debug_state() {
            return Err(Error::runtime("debug frame belongs to another coroutine"));
        }
        // Space for the frame function, value and any userdata metatable check.
        unsafe { check_stack(self.state, 3)? };
        Ok(c_int::try_from(index).ok().filter(|&n| n > 0))
    }

    unsafe fn named_variable(&self, name: *const c_char) -> Result<Option<DebugVariable>> {
        let Some(name) = ptr_to_lossy_str(name) else {
            return Ok(None);
        };
        Ok(Some(DebugVariable {
            name: name.into_owned().into_boxed_str(),
            value: self.pop_variable()?,
        }))
    }
}
