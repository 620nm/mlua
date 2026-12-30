#![cfg(feature = "luau")]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mlua::chunk::Compiler;
use mlua::debug::{Debug, DebugEvent};
use mlua::{Error, Function, Lua, Result, Table, Value, VmState};

fn debug_vm() -> Lua {
    let lua = Lua::new();
    #[cfg(feature = "luau-jit")]
    lua.enable_jit(false);
    lua.set_compiler(Compiler::new().set_optimization_level(1).set_debug_level(2));
    lua
}

fn local(frame: &Debug, name: &str) -> Result<Value> {
    let mut index = 1;
    while let Some(variable) = frame.local(index)? {
        if variable.name.as_ref() == name {
            return Ok(variable.value);
        }
        index += 1;
    }
    Err(Error::runtime(format!("missing local {name}")))
}

#[test]
fn nested_break_preserves_registers_and_exposes_both_frames() -> Result<()> {
    let lua = debug_vm();
    let hits = Arc::new(AtomicUsize::new(0));
    let count = hits.clone();
    lua.set_debug_callback(move |lua, event| {
        assert_eq!(event, DebugEvent::Breakpoint);
        count.fetch_add(1, Ordering::Relaxed);
        lua.inspect_stack(0, |frame| -> Result<()> {
            assert_eq!(frame.names().name.as_deref(), Some("total"));
            assert_eq!(frame.current_line(), Some(4));
            assert_eq!(frame.argument(1)?, Some(Value::Integer(6)));
            assert_eq!(frame.argument(2)?, Some(Value::Nil));
            assert_eq!(frame.argument(3)?, Some(Value::Integer(7)));
            assert_eq!(frame.argument(4)?, None);
            assert_eq!(local(frame, "doubled")?, Value::Integer(12));
            let captured = frame.upvalue(1)?.unwrap();
            assert_eq!(captured.name.as_ref(), "offset");
            assert_eq!(captured.value, Value::Integer(3));
            assert!(frame.upvalue(2)?.is_none());
            assert!(frame.local(0)?.is_none());
            assert!(frame.argument(usize::MAX)?.is_none());
            Ok(())
        })
        .unwrap()?;
        let offset = lua.inspect_stack(1, |frame| local(frame, "offset")).unwrap()?;
        assert_eq!(offset, Value::Integer(3));
        let mut lines = Vec::new();
        lua.walk_stack(|frame| {
            if !frame.is_native {
                assert_eq!(frame.source, Some("@nested"));
                lines.push(frame.current_line);
            }
        });
        assert_eq!(lines, [Some(4), Some(6)]);
        Ok(())
    })?;
    assert_eq!(lua.set_breakpoint("@nested", 4, true)?, None);
    let script = "local offset = ...
local function total(amount, ...)
    local doubled = amount * 2
    return doubled + offset
end
return total(6, nil, 7)";
    let result = lua.load(script).set_name("@nested").call::<i32>(3)?;
    assert_eq!(result, 15);
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    Ok(())
}

#[test]
fn clearing_a_shifted_line_keeps_an_overlapping_loop_breakpoint() -> Result<()> {
    let lua = debug_vm();
    let hits = Arc::new(AtomicUsize::new(0));
    let count = hits.clone();
    lua.set_debug_callback(move |lua, _| {
        let iteration = count.fetch_add(1, Ordering::Relaxed) + 1;
        let index = lua.inspect_stack(0, |frame| local(frame, "i")).unwrap()?;
        assert_eq!(index.as_integer().unwrap() as usize, iteration);
        if iteration == 3 {
            assert_eq!(lua.set_breakpoint("@loop", 4, false)?, Some(4));
        }
        Ok(())
    })?;
    let script = "local sum = 0
for i = 1, 3 do
    -- no instruction here
    sum += i
end
return sum";
    let f = lua.load(script).set_name("@loop").into_function()?;
    assert_eq!(lua.set_breakpoint("@loop", 3, true)?, Some(4));
    assert_eq!(lua.set_breakpoint("@loop", 4, true)?, Some(4));
    assert_eq!(lua.set_breakpoint("@loop", 3, false)?, Some(4));
    assert_eq!(f.call::<i32>(())?, 6);
    assert_eq!(f.call::<i32>(())?, 6);
    assert_eq!(hits.load(Ordering::Relaxed), 3);
    assert!(f.set_breakpoint(0, true).is_err());
    assert_eq!(f.set_breakpoint(1000, true)?, None);
    Ok(())
}

#[test]
fn steps_and_variables_follow_the_resumed_coroutine() -> Result<()> {
    let lua = debug_vm();
    let function = lua
        .load("local x = ...\ncoroutine.yield(x)\nx += 1\nreturn x")
        .set_name("@task")
        .into_function()?;
    assert_eq!(function.set_breakpoint(3, true)?, Some(3));
    let task = lua.create_thread(function.clone())?;
    let stopped = task.clone();
    let steps = Arc::new(AtomicUsize::new(0));
    let breaks = Arc::new(AtomicUsize::new(0));
    let instructions = steps.clone();
    let stops = breaks.clone();
    lua.set_debug_callback(move |lua, event| {
        assert_eq!(lua.current_thread(), stopped);
        match event {
            DebugEvent::Error => panic!("unexpected task error"),
            DebugEvent::Step => {
                instructions.fetch_add(1, Ordering::Relaxed);
            }
            DebugEvent::Breakpoint => {
                let x = lua.inspect_stack(0, |frame| local(frame, "x")).unwrap()?;
                assert_eq!(x, Value::Integer(8));
                stops.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(())
    })?;
    task.set_single_step(true);
    assert_eq!(task.resume::<i32>(8)?, 8);
    let first = steps.load(Ordering::Relaxed);
    assert!(first > 0);
    assert_eq!(lua.load("return 9").call::<i32>(())?, 9);
    assert_eq!(task.resume::<i32>(())?, 9);
    assert!(steps.load(Ordering::Relaxed) > first);
    assert_eq!(breaks.load(Ordering::Relaxed), 1);
    assert_eq!(function.set_breakpoint(3, false)?, Some(3));
    Ok(())
}

fn required_module_name() -> String {
    let module = Path::new(".")
        .join("tests")
        .join("luau")
        .join("require")
        .join("without_config")
        .join("module");
    format!("@{}", module.display())
}

#[test]
fn pending_breakpoint_stops_inside_required_module() -> Result<()> {
    let lua = debug_vm();
    let name = required_module_name();
    assert_eq!(lua.set_breakpoint(&name, 2, true)?, None);
    let hits = Arc::new(AtomicUsize::new(0));
    let count = hits.clone();
    lua.set_debug_callback(move |lua, _| {
        lua.inspect_stack(0, |frame| -> Result<()> {
            assert_eq!(frame.source().source.as_deref(), Some(name.as_str()));
            assert_eq!(frame.current_line(), Some(2));
            let result = local(frame, "result")?;
            assert_eq!(result.as_table().unwrap().raw_len(), 1);
            Ok(())
        })
        .unwrap()?;
        count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    })?;
    let result = lua
        .load("return require('./tests/luau/require/without_config/module')")
        .set_name("@debug_driver.rs")
        .call::<Table>(())?;
    assert_eq!(result.raw_len(), 2);
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    Ok(())
}

#[test]
fn hook_reentry_errors_and_panics_restore_the_vm() -> Result<()> {
    let lua = debug_vm();
    lua.set_debug_callback(|lua, _| {
        assert!(lua.remove_debug_callback().is_err());
        assert_eq!(lua.load("return 8").call::<i32>(())?, 8);
        Err(Error::runtime("debug hook error"))
    })?;
    let f = lua.load("return 42").set_name("@recover").into_function()?;
    lua.set_single_step(true);
    assert!(matches!(f.call::<i32>(()), Err(Error::RuntimeError(msg)) if msg == "debug hook error"));
    lua.set_single_step(false);
    lua.set_breakpoint("@recover", 1, true)?;
    lua.set_debug_callback(|_, _| panic!("debug hook panic"))?;
    let panic = catch_unwind(AssertUnwindSafe(|| f.call::<i32>(()))).unwrap_err();
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"debug hook panic"));
    lua.remove_debug_callback()?;
    lua.set_debug_callback(|_, _| panic!("stale breakpoint"))?;
    assert_eq!(f.call::<i32>(())?, 42);
    Ok(())
}

#[test]
fn failed_breakpoint_removal_can_be_retried() -> Result<()> {
    for detach in [false, true] {
        let lua = debug_vm();
        let stale = |_: &Lua, _: DebugEvent| Err(Error::runtime("stale breakpoint"));
        lua.set_debug_callback(stale)?;
        let f = lua.load("return 42").set_name("@retry").into_function()?;
        assert_eq!(lua.set_breakpoint("@retry", 1, true)?, Some(1));
        lua.gc_stop();
        lua.set_memory_limit(1)?;
        // Fill the existing page of C closures so the next protected call must allocate.
        let failure = (0..4096).find_map(|_| f.set_breakpoint(1, true).err());
        assert!(matches!(failure, Some(Error::MemoryError(_))));
        let clear = || {
            if detach {
                lua.remove_debug_callback()
            } else {
                lua.set_breakpoint("@retry", 1, false).map(drop)
            }
        };
        assert!(matches!(clear(), Err(Error::MemoryError(_))));
        lua.set_memory_limit(0)?;
        clear()?;
        if detach {
            lua.set_debug_callback(stale)?;
        }
        assert_eq!(f.call::<i32>(())?, 42);
    }
    Ok(())
}

#[test]
fn error_observers_see_live_frames_and_preserve_guest_failures() -> Result<()> {
    let lua = debug_vm();
    let fail = "local offset = ...
local function fail(argument)
    local saved = { value = argument + offset }
    error('guest fault')
end";
    let uncaught = lua
        .load(format!("{fail}\nreturn fail(4)"))
        .set_name("@fault")
        .into_function()?;
    let caught = lua
        .load(format!("{fail}\nreturn pcall(fail, 4)"))
        .set_name("@fault")
        .into_function()?;
    let failed_task = lua.create_thread(uncaught.clone())?;
    let caught_task = lua.create_thread(caught.clone())?;
    let expected = [lua.current_thread(), failed_task.clone()];
    let entries = Arc::new(AtomicUsize::new(0));
    let entered = entries.clone();
    let hits = Arc::new(AtomicUsize::new(0));
    let count = hits.clone();
    lua.set_debug_callback(move |lua, event| {
        let index = entered.fetch_add(1, Ordering::Relaxed);
        assert_eq!(event, DebugEvent::Error);
        assert_eq!(lua.current_thread(), expected[index]);
        assert!(lua.remove_debug_callback().is_err());
        let mut level = 0;
        let mut found = None;
        lua.walk_stack(|frame| {
            if frame.name == Some("fail") && frame.source == Some("@fault") {
                assert_eq!(frame.current_line, Some(4));
                found = Some(level);
            }
            level += 1;
        });
        let level = found.unwrap();
        assert!(lua.traceback(None, level)?.to_str()?.contains("fault:4:"));
        lua.inspect_stack(level, |frame| -> Result<()> {
            assert_eq!(frame.argument(1)?, Some(Value::Integer(4)));
            assert_eq!(frame.upvalue(1)?.unwrap().value, Value::Integer(3));
            let saved = local(frame, "saved")?;
            assert_eq!(saved.as_table().unwrap().raw_get::<i32>("value")?, 7);
            Ok(())
        })
        .unwrap()?;
        // Assertions inside an error observer cannot replace the guest failure.
        // Only count fully checked frames, and verify the count outside the VM.
        count.fetch_add(1, Ordering::Relaxed);
        if index == 1 {
            panic!("debug observer panic");
        }
        Err(Error::runtime("debug observer error"))
    })?;

    let main_error = uncaught.call::<()>(3).unwrap_err();
    assert!(main_error.to_string().contains("guest fault"));
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    let task_error = failed_task.resume::<()>(3).unwrap_err();
    assert!(task_error.to_string().contains("guest fault"));
    assert_eq!(hits.load(Ordering::Relaxed), 2);
    let (ok, message) = caught.call::<(bool, String)>(3)?;
    assert!(!ok && message.contains("guest fault"));
    let (ok, message) = caught_task.resume::<(bool, String)>(3)?;
    assert!(!ok && message.contains("guest fault"));

    let readonly = lua.create_table()?;
    readonly.set_readonly(true);
    assert!(readonly.raw_insert(1, 42).is_err());
    assert_eq!(entries.load(Ordering::Relaxed), 2);
    assert_eq!(hits.load(Ordering::Relaxed), 2);
    lua.remove_debug_callback()?;
    assert_eq!(lua.load("return 42").call::<i32>(())?, 42);
    Ok(())
}

#[test]
fn errors_in_required_modules_keep_the_faulting_frame() -> Result<()> {
    let lua = debug_vm();
    let dependency = lua
        .load("return require('./tests/luau/require/without_config/dependency')")
        .set_name("@debug_driver.rs")
        .call::<Table>(())?;
    // The module appends its own result to the cached dependency on line 2.
    dependency.set_readonly(true);
    let name = required_module_name();
    let checked = Arc::new(AtomicUsize::new(0));
    let count = checked.clone();
    lua.set_debug_callback(move |lua, event| {
        assert_eq!(event, DebugEvent::Error);
        for level in 0.. {
            let Some(found) = lua.inspect_stack(level, |frame| -> Result<bool> {
                if frame.source().source.as_deref() != Some(name.as_str()) {
                    return Ok(false);
                }
                assert_eq!(frame.current_line(), Some(2));
                assert_eq!(local(frame, "result")?, Value::Table(dependency.clone()));
                Ok(true)
            }) else {
                break;
            };
            if found? {
                count.fetch_add(1, Ordering::Relaxed);
                break;
            }
        }
        Ok(())
    })?;
    let failure = lua
        .load("return require('./tests/luau/require/without_config/module')")
        .set_name("@debug_driver.rs")
        .call::<Table>(())
        .unwrap_err();
    assert!(failure.to_string().contains("readonly"));
    assert_eq!(checked.load(Ordering::Relaxed), 1);
    Ok(())
}

#[test]
fn error_inspection_does_not_consume_a_caught_rust_panic() -> Result<()> {
    let lua = debug_vm();
    let explode = lua.create_function(|_, ()| -> Result<()> { panic!("original panic") })?;
    let f = lua
        .load("local _, saved = pcall(...)\nerror(saved)")
        .set_name("@panic")
        .into_function()?;
    let checked = Arc::new(AtomicUsize::new(0));
    let count = checked.clone();
    lua.set_debug_callback(move |lua, event| {
        assert_eq!(event, DebugEvent::Error);
        for level in 0.. {
            let Some(found) = lua.inspect_stack(level, |frame| {
                frame.source().source.as_deref() == Some("@panic")
                    && matches!(local(frame, "saved"), Err(Error::RuntimeError(message))
                        if message.contains("pending Rust panic"))
            }) else {
                break;
            };
            if found {
                count.fetch_add(1, Ordering::Relaxed);
                break;
            }
        }
        Ok(())
    })?;
    let payload = catch_unwind(AssertUnwindSafe(|| f.call::<()>(explode))).unwrap_err();
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"original panic"));
    assert_eq!(checked.load(Ordering::Relaxed), 1);
    Ok(())
}

#[test]
fn native_debug_observer_preserves_caught_panics_across_yield() -> Result<()> {
    let lua = debug_vm();
    assert!(
        lua.with_debug_observer(|| panic!("unattached observer"))
            .is_none()
    );
    lua.set_debug_callback(|_, _| Ok(()))?;
    let explode = lua.create_function(|_, ()| -> Result<()> { panic!("original panic") })?;
    let refuse = lua.create_function(|lua, ()| {
        lua.with_debug_observer(|| {
            assert!(lua.with_debug_observer(|| panic!("nested observer")).is_none());
            lua.inspect_stack(1, |frame| -> Result<bool> {
                let details = local(frame, "details")?;
                let reason = details.as_table().unwrap().raw_get::<Value>("reason");
                for read in [reason, local(frame, "saved")] {
                    assert!(matches!(read, Err(Error::RuntimeError(message))
                        if message.contains("pending Rust panic")));
                }
                Ok(true)
            })
            .unwrap()
        })
        .expect("attached observer")
    })?;
    let f = lua
        .load(
            "local fail, refuse = ...
local details = {}
local _, saved = pcall(fail)
details.reason = saved
coroutine.yield(refuse())
error(saved)",
        )
        .into_function()?;
    let task = lua.create_thread(f)?;
    assert!(task.resume::<bool>((explode, refuse))?);
    // The native observer has exited before the task yields.
    assert!(
        lua.with_debug_observer(|| lua.remove_debug_callback())
            .unwrap()
            .is_err()
    );
    let payload = catch_unwind(AssertUnwindSafe(|| task.resume::<()>(()))).unwrap_err();
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"original panic"));
    lua.remove_debug_callback()
}

#[test]
fn native_callback_upvalues_are_private() -> Result<()> {
    let lua = debug_vm();
    let native = lua.create_function(|lua, ()| {
        lua.inspect_stack(0, |frame| -> Result<()> {
            assert!(frame.upvalue(1)?.is_none());
            assert!(frame.argument(1)?.is_none());
            assert!(frame.local(1)?.is_none());
            Ok(())
        })
        .unwrap()
    })?;
    assert!(native.set_breakpoint(1, true).is_err());
    native.call::<()>(())
}

#[test]
fn first_interrupt_sees_the_original_argument_register() -> Result<()> {
    let lua = debug_vm();
    let function = lua.load("return function(x) return x end").call::<Function>(())?;
    let hits = Arc::new(AtomicUsize::new(0));
    let count = hits.clone();
    lua.set_interrupt(move |lua| {
        count.fetch_add(1, Ordering::Relaxed);
        lua.inspect_stack(0, |frame| -> Result<()> {
            assert_eq!(frame.argument(1)?, Some(Value::Integer(73)));
            assert_eq!(local(frame, "x")?, Value::Integer(73));
            Ok(())
        })
        .unwrap()?;
        Ok(VmState::Continue)
    });
    assert_eq!(function.call::<i32>(73)?, 73);
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    Ok(())
}

#[test]
fn stack_sampling_preserves_normal_interrupt_counts() -> Result<()> {
    let lua = Lua::new();
    #[cfg(feature = "luau-jit")]
    lua.enable_jit(false);
    let function = lua
        .load(
            "local function accumulate(n)
    local sum = 0
    for i = 1, n do sum += i end
    return sum
end
return accumulate",
        )
        .set_name("@fuel")
        .set_compiler(Compiler::new().set_optimization_level(2))
        .call::<Function>(())?;
    for sample in [false, true] {
        let fuel = Arc::new(AtomicUsize::new(0));
        let count = fuel.clone();
        lua.set_interrupt(move |lua| {
            count.fetch_add(1, Ordering::Relaxed);
            if sample {
                let mut found = false;
                lua.walk_stack(|frame| {
                    if frame.name == Some("accumulate") {
                        assert_eq!(frame.source, Some("@fuel"));
                        assert_eq!(frame.line_defined, Some(1));
                        found = true;
                    }
                });
                assert!(found);
            }
            Ok(VmState::Continue)
        });
        assert_eq!(function.call::<i32>(4)?, 10);
        assert_eq!(fuel.load(Ordering::Relaxed), 5); // four loop edges and return
    }
    Ok(())
}
