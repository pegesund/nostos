// Regression test: the non-exhaustive-match Panic instruction must record the
// match expression's source LINE, not its byte offset. compile_match used to
// receive span.start (a byte offset) as its `line` argument, so runtime stack
// traces pointed at nonsense lines (e.g. "main.nos:44" in a 13-line file).
//
// Run with: cargo test --release -p nostos-compiler --test match_panic_line_test

use std::sync::Arc;
use nostos_compiler::Compiler;
use nostos_syntax::parse;

#[test]
fn non_exhaustive_match_panic_records_source_line_not_byte_offset() {
    // The match sits on source line 3 of the module (1-based), far enough into
    // the file that its byte offset (> 40) cannot be confused with its line.
    let src = r#"# filler comment line one
# filler comment line two
pick(n: Int) -> String = match n {
    1 -> "one"
    2 -> "two"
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
            vec!["m".to_string()],
            source.clone(),
            "m.nos".to_string(),
        )
        .expect("add_module");
    if let Err((e, f, _)) = compiler.compile_all() {
        panic!("compile_all failed: {:?} in {}", e, f);
    }

    let all = compiler.get_all_functions();
    let (name, func) = all
        .iter()
        .find(|(name, f)| name.starts_with("m.pick/") && !f.code.code.is_empty())
        .expect("compiled m.pick present");

    let mut saw_panic = false;
    for (i, instr) in func.code.code.iter().enumerate() {
        if matches!(instr, nostos_vm::Instruction::Panic(_)) {
            saw_panic = true;
            let line = func.code.lines.get(i).copied().unwrap_or(0);
            assert_eq!(
                line, 3,
                "{}: Panic instruction should carry the match's source line 3, got {}",
                name, line
            );
        }
    }
    assert!(saw_panic, "expected a Panic instruction for the non-exhaustive match");
}
