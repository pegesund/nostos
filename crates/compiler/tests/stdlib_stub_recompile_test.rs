// Regression test for the stale-stub repair pass: a compiled (non-empty)
// function must never hold a CallDirect/TailCallDirect to a function that
// ended up as an empty-bytecode stub (abandoned to monomorphization).
//
// Real-world shape (stdlib/json.nos): a mutually recursive cycle of generic
// parser functions where one member is abandoned (UFCS method on a type
// variable in its body). Concrete callers compiled earlier kept direct calls
// to the stub; the poly-propagation recompile pass skips stdlib sources, so
// the stale call survived into the stdlib bytecode cache and calling through
// it panicked at runtime with "failed to compile (empty bytecode)".
// compile_all now ends with a damage-scoped repair pass that recompiles only
// actual violators, with a never-worse guard.
//
// This test asserts the invariant on a module compiled under a stdlib source
// name (the skip keyed off "stdlib/" in the path), with the premise checked
// explicitly: the abandoned member really is an empty stub.
//
// Run with: cargo test --release -p nostos-compiler --test stdlib_stub_recompile_test

use std::sync::Arc;
use nostos_compiler::Compiler;
use nostos_syntax::parse;

#[test]
fn stdlib_caller_of_abandoned_generic_is_recompiled() {
    // helper: generic (untyped param) and uses method syntax on a value whose
    // type stays a variable inside this body, so code generation abandons it
    // to monomorphization (empty stub). caller: concrete, calls helper.
    // Mirror of the stdlib/json.nos parser shape that hit the bug: a mutually
    // recursive cycle of generic functions where one member (pn) is abandoned
    // to monomorphization (UFCS method on a type variable), while other cycle
    // members compile concrete and hold direct calls to the abandoned one.
    // Only the recompile pass can rewrite those call sites to the
    // monomorphized variant.
    let src = r#"
pn(chars) = {
    (ys, rest) = gather(chars, [])
    if ys.isEmpty() then throw("empty") else 0
    (1, rest)
}

pub entry(s: String) -> Int = {
    (v, _) = pv(String.chars(s))
    v
}

pa(chars) = {
    (v, rest) = pv(chars)
    match rest {
        [']' | more] -> (v + 1, more)
        _ -> (v, rest)
    }
}

pv(chars) = match chars {
    ['[' | rest] -> pa(rest)
    _ -> pn(chars)
}

gather(chars, acc) = match chars {
    ['x' | rest] -> gather(rest, acc ++ ['x'])
    _ -> (acc, chars)
}
"#;
    let source = Arc::new(src.to_string());
    let (module_opt, errors) = parse(&source);
    assert!(errors.is_empty(), "parse errors: {:?}", errors);
    let module = module_opt.expect("module");

    let mut compiler = Compiler::new("");
    compiler
        .add_module(
            &module,
            vec!["fakestd".to_string()],
            source.clone(),
            // The stdlib-skip keyed off the source name. Use a stdlib path so
            // the regression is exercised.
            "stdlib/fakestd.nos".to_string(),
        )
        .expect("add_module");
    if let Err((e, f, _)) = compiler.compile_all() {
        panic!("compile_all failed: {:?} in {}", e, f);
    }

    // Find the concrete caller's compiled code and check every direct call
    // target has non-empty bytecode.
    let all = compiler.get_all_functions();
    let callers: Vec<_> = all
        .iter()
        .filter(|(name, f)| name.starts_with("fakestd.") && !f.code.code.is_empty())
        .collect();
    assert!(!callers.is_empty(), "no compiled fakestd functions found");

    // Premise check: helper's generic base must actually be an abandoned stub,
    // otherwise this test exercises nothing.
    let pn_base = all
        .iter()
        .find(|(name, _)| name.starts_with("fakestd.pn/"))
        .expect("pn base present");
    assert!(
        pn_base.1.code.code.is_empty(),
        "expected fakestd.pn to be abandoned to monomorphization (empty stub); test premise broken"
    );

    let fn_list = compiler.get_function_list_names();
    for (caller_name, caller_fn) in callers {
        for instr in &caller_fn.code.code {
            use nostos_vm::Instruction;
            let idx = match instr {
                Instruction::CallDirect(_, idx, _) => Some(*idx),
                Instruction::TailCallDirect(idx, _) => Some(*idx),
                _ => None,
            };
            if let Some(idx) = idx {
                let callee_name = &fn_list[idx as usize];
                if let Some(callee) = all.get(callee_name) {
                    assert!(
                        !callee.code.code.is_empty(),
                        "caller {} holds a direct call to empty stub {}",
                        caller_name,
                        callee_name
                    );
                }
            }
        }
    }
}
