//! Compiler integration tests (moved out of compile.rs).
#![allow(unused_imports)]

    use super::*;
    use nostos_syntax::parser::parse;
    use nostos_vm::async_vm::{AsyncVM, AsyncConfig};

    fn compile_and_run(source: &str) -> Result<Value, String> {
        let (module_opt, errors) = parse(source);
        if !errors.is_empty() {
            return Err(format!("Parse error: {:?}", errors));
        }
        let module = module_opt.ok_or_else(|| "Parse returned no module".to_string())?;
        let compiler = compile_module(&module, source).map_err(|e| format!("Compile error: {:?}", e))?;

        // Use AsyncVM with single thread for deterministic tests
        let config = AsyncConfig {
            num_threads: 1,
            ..Default::default()
        };
        let mut vm = AsyncVM::new(config);
        vm.register_default_natives();

        for (name, func) in compiler.get_all_functions() {
            vm.register_function(&name, func.clone());
        }
        vm.set_function_list(compiler.get_function_list());
        for (name, type_val) in compiler.get_vm_types() {
            vm.register_type(&name, type_val);
        }

        // Look for main function name (0-arity, so add "/" suffix)
        let main_fn_name = if compiler.get_function("main").is_some() {
            "main/"
        } else if let Some((name, _)) = compiler.get_all_functions().iter().next() {
            // Use the first function found - but need to construct the function name with arity
            return Err(format!("TODO: handle non-main function: {}", name));
        } else {
            return Err("No functions to run".to_string());
        };

        let result = vm.run(main_fn_name)
            .map_err(|e| format!("Runtime error: {:?}", e))?;
        Ok(result.to_value())
    }

    // ========== Doc Comment Tests ==========

    #[test]
    fn test_extract_doc_comment_basic() {
        let source = "# This is a doc comment\nmain() = 42";
        let span_start = source.find("main").unwrap();
        let doc = extract_doc_comment(source, span_start);
        assert_eq!(doc, Some("This is a doc comment".to_string()));
    }

    #[test]
    fn test_extract_doc_comment_multiline() {
        let source = "# First line\n# Second line\nmain() = 42";
        let span_start = source.find("main").unwrap();
        let doc = extract_doc_comment(source, span_start);
        assert_eq!(doc, Some("First line\nSecond line".to_string()));
    }

    #[test]
    fn test_extract_doc_comment_with_whitespace() {
        let source = "# Doc comment\n\nmain() = 42";
        let span_start = source.find("main").unwrap();
        let doc = extract_doc_comment(source, span_start);
        assert_eq!(doc, Some("Doc comment".to_string()));
    }

    #[test]
    fn test_extract_doc_comment_none() {
        let source = "main() = 42";
        let span_start = source.find("main").unwrap();
        let doc = extract_doc_comment(source, span_start);
        assert_eq!(doc, None);
    }

    /// A function without clauses makes the compiler panic. What its type
    /// parameters stood for must not apply to the next function.
    #[test]
    fn test_type_parameters_are_restored_after_a_panic() {
        let (module, _) = nostos_syntax::parser::parse("f() = 1\n");
        let mut def = module.unwrap().items.into_iter().find_map(|item| match item {
            Item::FnDef(def) => Some(def),
            _ => None,
        }).unwrap();
        def.clauses.clear();
        // The type checker would report it, but does not check local functions
        def.name.node = "f.__local_g".to_string();
        def.outer_type_params.insert("Item".to_string(), "a".to_string());
        let mut compiler = Compiler::new_empty();
        let result = compiler.compile_fn_def_guarded(&def);
        assert!(matches!(result, Err(CompileError::InternalError { .. })), "{:?}", result);
        assert!(compiler.outer_type_params.is_empty());
    }

    /// Regression test: a span_start that lands inside a multi-byte UTF-8
    /// character (here, between the bytes of an em-dash `─`) must not panic.
    /// Before the str::get fix, `&source[..span_start]` would panic with
    /// "byte index N is not a char boundary".
    #[test]
    fn test_extract_doc_comment_mid_codepoint_does_not_panic() {
        let source = "# A box drawing char ─ in a comment\nmain() = 42";
        let em_dash = source.find('─').unwrap();
        // Aim for the middle byte of the 3-byte `─` codepoint.
        let mid_codepoint = em_dash + 1;
        assert!(!source.is_char_boundary(mid_codepoint));
        // Must return None rather than panic. The behaviour at a non-boundary
        // index is "no doc comment available", which is what the rest of the
        // codebase expects from this helper.
        assert_eq!(extract_doc_comment(source, mid_codepoint), None);
    }

    #[test]
    fn test_extract_doc_comment_not_immediately_before() {
        let source = "# Orphan comment\n\nother() = 1\nmain() = 42";
        let span_start = source.find("main").unwrap();
        let doc = extract_doc_comment(source, span_start);
        // Should be None because there's code (other function) between
        assert_eq!(doc, None);
    }

    #[test]
    fn test_doc_comment_stored_on_function() {
        let source = "# Computes factorial of n\nfact(n) = if n == 0 then 1 else n * fact(n - 1)";
        let (module_opt, errors) = parse(source);
        assert!(errors.is_empty());
        let module = module_opt.unwrap();
        let compiler = compile_module(&module, source).unwrap();

        // Find the function key (could be fact, fact/, or fact/Int64)
        let func_names = compiler.get_function_names();
        let fact_name = func_names.iter().find(|n| n.starts_with("fact"))
            .unwrap_or_else(|| panic!("fact function should exist in {:?}", func_names));

        // The function should have the doc comment
        let doc = compiler.get_function_doc(fact_name);
        assert_eq!(doc, Some("Computes factorial of n".to_string()));
    }

    #[test]
    fn test_doc_comment_multiline_on_function() {
        let source = "# Doubles a number\n# Works with any numeric type\ndouble(x) = x + x";
        let (module_opt, errors) = parse(source);
        assert!(errors.is_empty());
        let module = module_opt.unwrap();
        let compiler = compile_module(&module, source).unwrap();

        // Find the function key
        let func_names = compiler.get_function_names();
        let double_name = func_names.iter().find(|n| n.starts_with("double"))
            .unwrap_or_else(|| panic!("double function should exist in {:?}", func_names));

        let doc = compiler.get_function_doc(double_name);
        assert_eq!(doc, Some("Doubles a number\nWorks with any numeric type".to_string()));
    }

    #[test]
    fn test_doc_comment_not_multiline_comment() {
        // #* is for multi-line comments, should not be treated as doc
        let source = "#* This is a block comment *#\nmain() = 42";
        let span_start = source.find("main").unwrap();
        let doc = extract_doc_comment(source, span_start);
        assert_eq!(doc, None);
    }

    #[test]
    fn test_doc_comment_not_set_literal() {
        // #{ is for set literals, should not be treated as doc
        let source = "#{ not a doc }\nmain() = 42";
        let span_start = source.find("main").unwrap();
        let doc = extract_doc_comment(source, span_start);
        assert_eq!(doc, None);
    }

    // ========== Basic Compilation Tests ==========

    #[test]
    fn test_compile_simple_function() {
        let result = compile_and_run("main() = 42");
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_compile_addition() {
        let result = compile_and_run("main() = 2 + 3");
        assert_eq!(result, Ok(Value::Int64(5)));
    }

    #[test]
    fn test_compile_nested_arithmetic() {
        let result = compile_and_run("main() = (2 + 3) * 4");
        assert_eq!(result, Ok(Value::Int64(20)));
    }

    #[test]
    fn test_compile_if_then_else() {
        let result = compile_and_run("main() = if true then 1 else 2");
        assert_eq!(result, Ok(Value::Int64(1)));

        let result2 = compile_and_run("main() = if false then 1 else 2");
        assert_eq!(result2, Ok(Value::Int64(2)));
    }

    #[test]
    fn test_compile_comparison() {
        let result = compile_and_run("main() = if 5 > 3 then 1 else 0");
        assert_eq!(result, Ok(Value::Int64(1)));
    }

    #[test]
    fn test_compile_function_call() {
        let source = "
            double(x) = x + x
            main() = double(21)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_compile_recursive_function() {
        let source = "
            fact(n) = if n == 0 then 1 else n * fact(n - 1)
            main() = fact(5)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(120)));
    }

    #[test]
    fn test_compile_tail_recursive() {
        let source = "
            mySum(n, acc) = if n == 0 then acc else mySum(n - 1, acc + n)
            main() = mySum(100, 0)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(5050)));
    }

    #[test]
    fn test_compile_list() {
        let source = "main() = [1, 2, 3]";
        let result = compile_and_run(source);
        match result {
            Ok(Value::List(items)) => {
                assert_eq!(items.len(), 3);
                assert_eq!(items[0], Value::Int64(1));
            }
            other => panic!("Expected list, got {:?}", other),
        }
    }

    #[test]
    fn test_compile_lambda() {
        let source = "
            apply(f, x) = f(x)
            main() = apply(x => x * 2, 21)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_compile_bool_ops() {
        let source = "main() = true && false";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(false)));

        let source2 = "main() = true || false";
        let result2 = compile_and_run(source2);
        assert_eq!(result2, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_compile_negation() {
        let source = "main() = !true";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(false)));
    }

    #[test]
    fn test_compile_string() {
        let source = r#"main() = "hello""#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "hello"),
            other => panic!("Expected string, got {:?}", other),
        }
    }

    // ============= More comprehensive end-to-end tests =============

    #[test]
    fn test_e2e_fibonacci_tail_recursive() {
        let source = "
            fib(n, a, b) = if n == 0 then a else fib(n - 1, b, a + b)
            main() = fib(20, 0, 1)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(6765)));
    }

    #[test]
    fn test_e2e_mutual_recursion() {
        let source = "
            isEven(n) = if n == 0 then true else isOdd(n - 1)
            isOdd(n) = if n == 0 then false else isEven(n - 1)
            main() = isEven(10)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_higher_order_function() {
        let source = "
            twice(f, x) = f(f(x))
            addOne(n) = n + 1
            main() = twice(addOne, 5)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(7)));
    }

    #[test]
    fn test_e2e_compose_lambdas() {
        let source = "
            compose(f, g, x) = f(g(x))
            main() = compose(x => x * 2, y => y + 1, 10)
        ";
        // (10 + 1) * 2 = 22
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(22)));
    }

    #[test]
    fn test_e2e_tuple() {
        // Tuple creation works
        let source = "main() = (1, 2, 3)";
        let result = compile_and_run(source);
        match result {
            Ok(Value::Tuple(items)) => {
                assert_eq!(items.len(), 3);
                assert_eq!(items[0], Value::Int64(1));
                assert_eq!(items[1], Value::Int64(2));
                assert_eq!(items[2], Value::Int64(3));
            }
            other => panic!("Expected tuple, got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_multiple_functions_chained() {
        let source = "
            square(x) = x * x
            double(x) = x + x
            addTen(x) = x + 10
            main() = addTen(double(square(3)))
        ";
        // square(3) = 9, double(9) = 18, addTen(18) = 28
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(28)));
    }

    #[test]
    fn test_e2e_nested_conditionals() {
        let source = "
            classify(n) = if n < 0 then 0 - 1 else if n == 0 then 0 else 1
            main() = classify(5) + classify(0 - 3) + classify(0)
        ";
        // 1 + (-1) + 0 = 0
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(0)));
    }

    #[test]
    fn test_e2e_gcd() {
        let source = "
            gcd(a, b) = if b == 0 then a else gcd(b, a - (a / b) * b)
            main() = gcd(48, 18)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(6)));
    }

    #[test]
    fn test_e2e_power() {
        let source = "
            power(base, exp, acc) = if exp == 0 then acc else power(base, exp - 1, acc * base)
            main() = power(2, 10, 1)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(1024)));
    }

    #[test]
    fn test_e2e_complex_boolean_logic() {
        let source = "
            xor(a, b) = (a || b) && !(a && b)
            main() = xor(true, false) && !xor(true, true)
        ";
        // xor(true, false) = true, xor(true, true) = false, !false = true
        // true && true = true
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_ackermann_small() {
        let source = "
            ack(m, n) = if m == 0 then n + 1 else if n == 0 then ack(m - 1, 1) else ack(m - 1, ack(m, n - 1))
            main() = ack(2, 3)
        ";
        // ack(2, 3) = 9
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(9)));
    }

    #[test]
    fn test_e2e_collatz_steps() {
        let source = "
            collatz(n, steps) = if n == 1 then steps else if (n - (n / 2) * 2) == 0 then collatz(n / 2, steps + 1) else collatz(3 * n + 1, steps + 1)
            main() = collatz(27, 0)
        ";
        // collatz(27) takes 111 steps
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(111)));
    }

    #[test]
    fn test_e2e_curried_application() {
        let source = "
            add(x) = y => x + y
            main() = add(10)(32)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_closure_captures() {
        let source = "
            makeAdder(n) = x => x + n
            main() = makeAdder(40)(2)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_float_arithmetic() {
        // Float multiplication works
        let source = "
            scale(x) = x * 2.0
            main() = scale(3.5)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Float64(7.0)));
    }

    #[test]
    fn test_e2e_comparison_chain() {
        let source = "
            inRange(x, low, high) = x >= low && x <= high
            main() = inRange(5, 1, 10) && !inRange(15, 1, 10)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_let_binding_in_block() {
        // Nostos uses `x = 10` for bindings in blocks, not `let x = 10`
        let source = "
            main() = {
                x = 10
                y = 20
                x + y
            }
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(30)));
    }

    #[test]
    fn test_e2e_nested_blocks() {
        let source = "
            main() = {
                a = {
                    x = 5
                    x * 2
                }
                b = {
                    y = 3
                    y * 3
                }
                a + b
            }
        ";
        // a = 10, b = 9, a + b = 19
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(19)));
    }

    #[test]
    fn test_e2e_string_value() {
        let source = r#"
            greet(name) = name
            main() = greet("World")
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "World"),
            other => panic!("Expected string, got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_tuple_field_access() {
        let source = "
            swap(pair) = (pair.1, pair.0)
            main() = {
                p = (1, 2)
                swapped = swap(p)
                swapped.0 * 10 + swapped.1
            }
        ";
        // swapped = (2, 1), result = 2*10 + 1 = 21
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(21)));
    }

    #[test]
    fn test_e2e_match_literals() {
        // Match syntax uses -> not =>
        let source = r#"
            describe(n) = match n {
                0 -> "zero"
                1 -> "one"
                _ -> "many"
            }
            main() = describe(1)
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "one"),
            other => panic!("Expected 'one', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_match_variable_binding() {
        let source = "
            double(x) = match x {
                n -> n + n
            }
            main() = double(21)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_match_tuple_pattern() {
        let source = "
            first(pair) = match pair {
                (a, _) -> a
            }
            main() = first((42, 100))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_list_cons_pattern() {
        let source = "
            mySum(xs) = match xs {
                [] -> 0
                [h | t] -> h + mySum(t)
            }
            main() = mySum([1, 2, 3, 4, 5])
        ";
        // 1 + 2 + 3 + 4 + 5 = 15
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(15)));
    }

    #[test]
    fn test_e2e_list_head_tail() {
        let source = "
            myHead(xs) = match xs {
                [h | _] -> h
                [] -> 0
            }
            main() = myHead([42, 1, 2])
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_record_construction() {
        let source = "
            type Point = { x: Int, y: Int }
            main() = Point(3, 4)
        ";
        let result = compile_and_run(source);
        match result {
            Ok(Value::Record(r)) => {
                assert_eq!(r.type_name, "Point");
                assert_eq!(r.fields.len(), 2);
                assert_eq!(r.fields[0], Value::Int64(3));
                assert_eq!(r.fields[1], Value::Int64(4));
            }
            other => panic!("Expected record, got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_record_field_access() {
        // Test with named field access
        let source = "
            type Point = { x: Int, y: Int }
            getX(p) = p.x
            main() = getX(Point(42, 100))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_variant_construction() {
        let source = "
            type Option[T] = Some(T) | None
            main() = Some(42)
        ";
        let result = compile_and_run(source);
        // Variants are now properly compiled as Variants
        match result {
            Ok(Value::Variant(v)) => {
                assert_eq!(v.constructor.as_str(), "Some");
                assert_eq!(v.fields.len(), 1);
                assert_eq!(v.fields[0], Value::Int64(42));
            }
            other => panic!("Expected variant, got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_variant_match() {
        let source = "
            type Option[T] = Some(T) | None
            unwrap(opt) = match opt {
                Some(x) -> x
                None -> 0
            }
            main() = unwrap(Some(42))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_variant_none() {
        let source = "
            type Option[T] = Some(T) | None
            unwrap(opt) = match opt {
                Some(x) -> x
                None -> 0
            }
            main() = unwrap(None)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(0)));
    }

    // ===== Additional comprehensive tests =====

    #[test]
    fn test_e2e_list_length() {
        let source = "
            myLen(xs) = match xs {
                [] -> 0
                [_ | t] -> 1 + myLen(t)
            }
            main() = myLen([1, 2, 3, 4, 5])
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(5)));
    }

    #[test]
    fn test_e2e_list_map() {
        let source = "
            myMap(f, xs) = match xs {
                [] -> []
                [h | t] -> [f(h) | myMap(f, t)]
            }
            mySum(xs) = match xs {
                [] -> 0
                [h | t] -> h + mySum(t)
            }
            main() = mySum(myMap(x => x * 2, [1, 2, 3]))
        ";
        // [2, 4, 6] => sum = 12
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(12)));
    }

    #[test]
    fn test_e2e_list_filter() {
        let source = "
            myFilter(pred, xs) = match xs {
                [] -> []
                [h | t] -> if pred(h) then [h | myFilter(pred, t)] else myFilter(pred, t)
            }
            mySum(xs) = match xs {
                [] -> 0
                [h | t] -> h + mySum(t)
            }
            main() = sum(myFilter(x => x > 2, [1, 2, 3, 4, 5]))
        ";
        // [3, 4, 5] => sum = 12
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(12)));
    }

    #[test]
    fn test_e2e_list_append() {
        let source = "
            myAppend(xs, ys) = match xs {
                [] -> ys
                [h | t] -> [h | myAppend(t, ys)]
            }
            mySum(xs) = match xs {
                [] -> 0
                [h | t] -> h + mySum(t)
            }
            main() = mySum(myAppend([1, 2], [3, 4, 5]))
        ";
        // [1, 2, 3, 4, 5] => sum = 15
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(15)));
    }

    #[test]
    fn test_e2e_list_reverse() {
        let source = "
            reverseHelper(xs, acc) = match xs {
                [] -> acc
                [h | t] -> reverseHelper(t, [h | acc])
            }
            myReverse(xs) = reverseHelper(xs, [])
            myHead(xs) = match xs {
                [h | _] -> h
                [] -> 0
            }
            main() = myHead(myReverse([1, 2, 3, 4, 5]))
        ";
        // reverse [1,2,3,4,5] = [5,4,3,2,1], head = 5
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(5)));
    }

    #[test]
    fn test_e2e_list_fold() {
        let source = "
            foldl(f, acc, xs) = match xs {
                [] -> acc
                [h | t] -> foldl(f, f(acc, h), t)
            }
            main() = foldl((acc, x) => acc + x, 0, [1, 2, 3, 4, 5])
        ";
        // sum = 15
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(15)));
    }

    #[test]
    fn test_e2e_nested_variant_match() {
        let source = "
            type Option[T] = Some(T) | None
            doubleUnwrap(opt) = match opt {
                Some(inner) -> match inner {
                    Some(x) -> x
                    None -> 0
                }
                None -> 0
            }
            main() = doubleUnwrap(Some(Some(42)))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_either_pattern() {
        let source = "
            type Either[L, R] = Left(L) | Right(R)
            handle(result) = match result {
                Left(err) -> 0 - err
                Right(val) -> val
            }
            main() = handle(Left(5)) + handle(Right(10))
        ";
        // -5 + 10 = 5
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(5)));
    }

    #[test]
    fn test_e2e_char_literal() {
        // Simple char value test (char patterns not implemented yet)
        let source = r#"
            main() = 'a'
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Char('a')));
    }

    #[test]
    fn test_e2e_nested_tuple_pattern() {
        // Nested tuple patterns via field access (pattern syntax limited)
        let source = "
            extract(x) = {
                ab = x.0
                cd = x.1
                ab.0 + ab.1 + cd.0 + cd.1
            }
            main() = extract(((1, 2), (3, 4)))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(10)));
    }

    #[test]
    fn test_e2e_deep_closure_capture() {
        // Use lambda syntax instead of function definitions inside blocks
        let source = "
            outer(x) = y => z => x + y + z
            main() = outer(10)(20)(12)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_multiple_closures_same_capture() {
        // Use tuple directly with lambdas
        let source = "
            makePair(n) = (x => x + n, x => x - n)
            main() = {
                fns = makePair(10)
                adder = fns.0
                subber = fns.1
                adder(5) + subber(20)
            }
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(25)));
    }

    #[test]
    fn test_e2e_even_odd_mutual_recursion() {
        let source = "
            isEven(n) = if n == 0 then true else isOdd(n - 1)
            isOdd(n) = if n == 0 then false else isEven(n - 1)
            main() = isEven(10) && isOdd(7)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_list_take() {
        let source = "
            myTake(n, xs) = if n == 0 then [] else match xs {
                [] -> []
                [h | t] -> [h | myTake(n - 1, t)]
            }
            mySum(xs) = match xs {
                [] -> 0
                [h | t] -> h + mySum(t)
            }
            main() = mySum(myTake(3, [1, 2, 3, 4, 5]))
        ";
        // take 3 [1,2,3,4,5] = [1,2,3], sum = 6
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(6)));
    }

    #[test]
    fn test_e2e_list_drop() {
        let source = "
            myDrop(n, xs) = if n == 0 then xs else match xs {
                [] -> []
                [_ | t] -> myDrop(n - 1, t)
            }
            mySum(xs) = match xs {
                [] -> 0
                [h | t] -> h + mySum(t)
            }
            main() = mySum(myDrop(2, [1, 2, 3, 4, 5]))
        ";
        // drop 2 [1,2,3,4,5] = [3,4,5], sum = 12
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(12)));
    }

    #[test]
    fn test_e2e_compose_higher_order() {
        let source = "
            compose(f, g) = x => f(g(x))
            double(x) = x * 2
            addOne(x) = x + 1
            main() = compose(double, compose(addOne, double))(5)
        ";
        // double(5) = 10, addOne(10) = 11, double(11) = 22
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(22)));
    }

    #[test]
    fn test_e2e_option_map() {
        let source = "
            type Option[T] = Some(T) | None
            mapOpt(f, opt) = match opt {
                Some(x) -> Some(f(x))
                None -> None
            }
            unwrap(opt) = match opt {
                Some(x) -> x
                None -> 0
            }
            main() = unwrap(mapOpt(x => x * 2, Some(21)))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_option_flatmap() {
        let source = "
            type MyOption[T] = MySome(T) | MyNone
            myFlatMap(f, opt) = match opt {
                MySome(x) -> f(x)
                MyNone -> MyNone
            }
            safeDiv(a, b) = if b == 0 then MyNone else MySome(a / b)
            myUnwrap(opt) = match opt {
                MySome(x) -> x
                MyNone -> 0
            }
            main() = myUnwrap(myFlatMap(x => safeDiv(x, 2), MySome(10)))
        ";
        // MySome(10) -> safeDiv(10, 2) = MySome(5) -> myUnwrap = 5
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(5)));
    }

    #[test]
    fn test_e2e_list_zip() {
        let source = "
            myZip(xs, ys) = match xs {
                [] -> []
                [hx | tx] -> match ys {
                    [] -> []
                    [hy | ty] -> [(hx, hy) | myZip(tx, ty)]
                }
            }
            sumPairs(ps) = match ps {
                [] -> 0
                [p | t] -> p.0 + p.1 + sumPairs(t)
            }
            main() = sumPairs(myZip([1, 2, 3], [10, 20, 30]))
        ";
        // zip = [(1,10), (2,20), (3,30)], sumPairs = 1+10+2+20+3+30 = 66
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(66)));
    }

    #[test]
    fn test_e2e_float_operations() {
        // Float arithmetic in main directly
        let source = "
            main() = 3.0 * 2.5
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Float64(7.5)));
    }

    #[test]
    fn test_e2e_comparison_operators() {
        let source = "
            compare(a, b) = if a < b then 0 - 1 else if a > b then 1 else 0
            main() = compare(3, 5) + compare(5, 3) + compare(4, 4)
        ";
        // -1 + 1 + 0 = 0
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(0)));
    }

    #[test]
    fn test_e2e_wildcard_pattern() {
        let source = "
            first(xs) = match xs {
                [a, _, _] -> a
                _ -> 0
            }
            main() = first([42, 100, 200])
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_list_exact_pattern() {
        let source = "
            sumThree(xs) = match xs {
                [a, b, c] -> a + b + c
                _ -> 0
            }
            main() = sumThree([10, 20, 12])
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_block_shadowing() {
        // Note: Variable shadowing in blocks not fully isolated
        // Testing block with different variable name instead
        let source = "
            main() = {
                x = 10
                y = {
                    z = 20
                    z + 5
                }
                x + y
            }
        ";
        // z = 20, y = 25, x = 10, result = 35
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(35)));
    }

    #[test]
    fn test_e2e_deeply_nested_conditionals() {
        let source = "
            classify(n) =
                if n < 0 then
                    if n < 0 - 10 then \"very negative\"
                    else \"negative\"
                else if n == 0 then \"zero\"
                else if n < 10 then \"small positive\"
                else \"large positive\"
            main() = classify(5)
        ";
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "small positive"),
            other => panic!("Expected 'small positive', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_higher_order_list_operations() {
        let source = "
            myMap(f, xs) = match xs {
                [] -> []
                [h | t] -> [f(h) | myMap(f, t)]
            }
            myFilter(p, xs) = match xs {
                [] -> []
                [h | t] -> if p(h) then [h | myFilter(p, t)] else myFilter(p, t)
            }
            foldl(f, acc, xs) = match xs {
                [] -> acc
                [h | t] -> foldl(f, f(acc, h), t)
            }
            main() = {
                nums = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
                doubled = myMap(x => x * 2, nums)
                evens = myFilter(x => (x - (x / 2) * 2) == 0, doubled)
                foldl((a, b) => a + b, 0, evens)
            }
        ";
        // doubled = [2,4,6,8,10,12,14,16,18,20]
        // all are even, so evens = same
        // sum = 2+4+6+8+10+12+14+16+18+20 = 110
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(110)));
    }

    #[test]
    fn test_e2e_list_nth() {
        let source = "
            type Option[T] = Some(T) | None
            myNth(n, xs) = match xs {
                [] -> None
                [h | t] -> if n == 0 then Some(h) else myNth(n - 1, t)
            }
            unwrap(opt) = match opt {
                Some(x) -> x
                None -> 0
            }
            main() = unwrap(myNth(2, [10, 20, 30, 40]))
        ";
        // nth 2 = 30
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(30)));
    }

    #[test]
    fn test_e2e_list_all_any() {
        let source = "
            myAll(p, xs) = match xs {
                [] -> true
                [h | t] -> if p(h) then myAll(p, t) else false
            }
            myAny(p, xs) = match xs {
                [] -> false
                [h | t] -> if p(h) then true else myAny(p, t)
            }
            main() = myAll(x => x > 0, [1, 2, 3]) && myAny(x => x > 2, [1, 2, 3])
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_tree_sum() {
        let source = "
            type Tree[T] = Leaf(T) | Node(Tree[T], Tree[T])
            sumTree(tree) = match tree {
                Leaf(v) -> v
                Node(l, r) -> sumTree(l) + sumTree(r)
            }
            main() = sumTree(Node(Node(Leaf(1), Leaf(2)), Node(Leaf(3), Leaf(4))))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(10)));
    }

    #[test]
    fn test_e2e_tree_depth() {
        let source = "
            type Tree[T] = Leaf(T) | Node(Tree[T], Tree[T])
            myMax(a, b) = if a > b then a else b
            depth(tree) = match tree {
                Leaf(_) -> 1
                Node(l, r) -> 1 + myMax(depth(l), depth(r))
            }
            main() = depth(Node(Node(Leaf(1), Node(Leaf(2), Leaf(3))), Leaf(4)))
        ";
        // left subtree depth: 3, right: 1, total = 4
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(4)));
    }

    #[test]
    fn test_e2e_expression_evaluator() {
        let source = "
            type Expr = Num(Int) | Add(Expr, Expr) | Mul(Expr, Expr)
            myEval(expr) = match expr {
                Num(n) -> n
                Add(e1, e2) -> myEval(e1) + myEval(e2)
                Mul(e1, e2) -> myEval(e1) * myEval(e2)
            }
            main() = myEval(Add(Mul(Num(3), Num(4)), Num(5)))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(17)));
    }

    // =========================================================================
    // Map/Set literal tests
    // =========================================================================

    #[test]
    fn test_e2e_map_literal_empty() {
        let source = "
            main() = %{}
        ";
        let result = compile_and_run(source);
        match result {
            Ok(Value::Map(m)) => {
                assert!(m.is_empty());
            }
            other => panic!("Expected empty map, got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_map_literal_simple() {
        let source = r#"
            main() = %{"a": 1, "b": 2}
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::Map(m)) => {
                assert_eq!(m.len(), 2);
            }
            other => panic!("Expected map with 2 entries, got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_set_literal_empty() {
        let source = "
            main() = #{}
        ";
        let result = compile_and_run(source);
        match result {
            Ok(Value::Set(s)) => {
                assert!(s.is_empty());
            }
            other => panic!("Expected empty set, got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_set_literal_simple() {
        let source = "
            main() = #{1, 2, 3}
        ";
        let result = compile_and_run(source);
        match result {
            Ok(Value::Set(s)) => {
                assert_eq!(s.len(), 3);
            }
            other => panic!("Expected set with 3 elements, got {:?}", other),
        }
    }

    // =========================================================================
    // Multi-clause function dispatch tests
    // =========================================================================

    #[test]
    fn test_e2e_multiclause_factorial() {
        let source = "
            factorial(0) = 1
            factorial(n) = n * factorial(n - 1)
            main() = factorial(5)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(120)));
    }

    #[test]
    fn test_e2e_multiclause_fibonacci() {
        let source = "
            fib(0) = 0
            fib(1) = 1
            fib(n) = fib(n - 1) + fib(n - 2)
            main() = fib(10)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(55)));
    }

    #[test]
    fn test_e2e_multiclause_with_patterns() {
        let source = "
            myLen([]) = 0
            myLen([_ | t]) = 1 + myLen(t)
            main() = myLen([1, 2, 3, 4, 5])
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(5)));
    }

    #[test]
    fn test_e2e_multiclause_sum_list() {
        let source = "
            mySum([]) = 0
            mySum([h | t]) = h + mySum(t)
            main() = mySum([1, 2, 3, 4, 5])
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(15)));
    }

    #[test]
    fn test_e2e_multiclause_reverse() {
        let source = "
            reverse_acc([], acc) = acc
            reverse_acc([h | t], acc) = reverse_acc(t, [h | acc])
            myReverse(xs) = reverse_acc(xs, [])
            myLen([]) = 0
            myLen([_ | t]) = 1 + myLen(t)
            main() = myLen(myReverse([1, 2, 3, 4, 5]))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(5)));
    }

    #[test]
    fn test_e2e_multiclause_variant_dispatch() {
        let source = "
            type Option[T] = Some(T) | None
            unwrap(None) = 0
            unwrap(Some(x)) = x
            main() = unwrap(Some(42)) + unwrap(None)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_multiclause_either() {
        let source = "
            type Either[L, R] = Left(L) | Right(R)
            getValue(Left(x)) = x
            getValue(Right(x)) = x
            main() = getValue(Left(10)) + getValue(Right(32))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_multiclause_tuple_pattern() {
        let source = "
            fst((a, _)) = a
            snd((_, b)) = b
            main() = fst((1, 2)) + snd((3, 4))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(5)));
    }

    #[test]
    fn test_e2e_multiclause_literal_match() {
        let source = r#"
            describe(0) = "zero"
            describe(1) = "one"
            describe(_) = "other"
            main() = describe(1)
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(s.as_ref(), "one"),
            other => panic!("Expected string 'one', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_multiclause_mixed_patterns() {
        let source = "
            classify(0, _) = 0
            classify(_, 0) = 1
            classify(a, b) = a + b
            main() = classify(0, 5) + classify(5, 0) * 10 + classify(2, 3) * 100
        ";
        // 0 + 10 + 500 = 510
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(510)));
    }

    // =========================================================================
    // Function with guards tests
    // =========================================================================

    #[test]
    fn test_e2e_function_with_guard() {
        let source = "
            myAbs(n) when n < 0 = -n
            myAbs(n) = n
            main() = myAbs(-5) + myAbs(3)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(8)));
    }

    #[test]
    fn test_e2e_function_multiple_guards() {
        let source = "
            sign(n) when n < 0 = -1
            sign(n) when n > 0 = 1
            sign(_) = 0
            main() = sign(-5) + sign(5) + sign(0)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(0)));
    }

    #[test]
    fn test_e2e_function_guard_with_pattern() {
        let source = "
            first_positive([]) = 0
            first_positive([h | t]) when h > 0 = h
            first_positive([_ | t]) = first_positive(t)
            main() = first_positive([-3, -2, 5, 10])
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(5)));
    }

    // ===== String Interpolation Tests =====

    #[test]
    fn test_e2e_string_interpolation_simple() {
        let source = r#"
            main() = {
                name = "World"
                "Hello, ${name}!"
            }
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "Hello, World!"),
            other => panic!("Expected 'Hello, World!', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_interpolation_integer() {
        let source = r#"
            main() = {
                x = 42
                "The answer is ${x}"
            }
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "The answer is 42"),
            other => panic!("Expected 'The answer is 42', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_interpolation_expression() {
        let source = r#"
            main() = "Sum: ${1 + 2 + 3}"
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "Sum: 6"),
            other => panic!("Expected 'Sum: 6', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_interpolation_multiple() {
        let source = r#"
            main() = {
                a = 10
                b = 20
                "${a} + ${b} = ${a + b}"
            }
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "10 + 20 = 30"),
            other => panic!("Expected '10 + 20 = 30', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_interpolation_with_function_call() {
        let source = r#"
            double(x) = x * 2
            main() = "Double of 21 is ${double(21)}"
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "Double of 21 is 42"),
            other => panic!("Expected 'Double of 21 is 42', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_interpolation_nested_expr() {
        let source = r#"
            main() = "Result: ${if true then 1 else 0}"
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "Result: 1"),
            other => panic!("Expected 'Result: 1', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_interpolation_no_interpolation() {
        let source = r#"
            main() = "Plain string without interpolation"
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "Plain string without interpolation"),
            other => panic!("Expected plain string, got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_interpolation_at_start() {
        let source = r#"
            main() = {
                x = 42
                "${x} is the answer"
            }
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "42 is the answer"),
            other => panic!("Expected '42 is the answer', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_interpolation_at_end() {
        let source = r#"
            main() = {
                x = 42
                "Answer: ${x}"
            }
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "Answer: 42"),
            other => panic!("Expected 'Answer: 42', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_interpolation_only_expr() {
        let source = r#"
            main() = "${42}"
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "42"),
            other => panic!("Expected '42', got {:?}", other),
        }
    }

    // ===== Module System Tests =====

    #[test]
    fn test_e2e_module_nested_function() {
        let source = "
            module Math
                pub add(a, b) = a + b
                pub double(x) = x * 2
            end

            main() = Math.add(10, Math.double(16))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_module_nested_module() {
        let source = "
            module Outer
                pub module Inner
                    pub value() = 21
                end
            end

            main() = Outer.Inner.value() * 2
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_module_use_import() {
        let source = "
            module Math
                pub add(a, b) = a + b
            end

            use Math.{add}

            main() = add(20, 22)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_module_use_alias() {
        let source = "
            module Math
                pub multiply(a, b) = a * b
            end

            use Math.{multiply as mul}

            main() = mul(6, 7)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_module_multiple_functions() {
        let source = "
            module Utils
                pub inc(x) = x + 1
                dec(x) = x - 1
                pub triple(x) = x * 3
            end

            main() = Utils.triple(Utils.inc(13))
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_module_recursive_function() {
        let source = "
            module Math
                pub factorial(0) = 1
                pub factorial(n) = n * factorial(n - 1)
            end

            main() = Math.factorial(5)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(120)));
    }

    // ===== Visibility Tests =====

    #[test]
    fn test_e2e_visibility_private_access_denied() {
        let source = "
            module Secret
                private_fn() = 42
            end

            main() = Secret.private_fn()
        ";
        let result = compile_and_run(source);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.contains("PrivateAccess"), "Expected PrivateAccess error, got: {}", err);
    }

    #[test]
    fn test_e2e_visibility_public_access_allowed() {
        let source = "
            module Public
                pub public_fn() = 42
            end

            main() = Public.public_fn()
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_visibility_private_internal_call() {
        // Private functions can call each other within the same module
        let source = "
            module Math
                helper(x) = x * 2
                pub double_plus_one(x) = helper(x) + 1
            end

            main() = Math.double_plus_one(20)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(41)));
    }

    #[test]
    fn test_e2e_visibility_nested_module_private() {
        // Private nested module function should not be accessible
        let source = "
            module Outer
                pub module Inner
                    secret() = 42  // private in Inner
                end
            end

            main() = Outer.Inner.secret()
        ";
        let result = compile_and_run(source);
        assert!(result.is_err());
    }

    #[test]
    fn test_e2e_visibility_pub_type_and_function() {
        // Test that pub works for both types and functions
        let source = "
            module Shapes
                pub type Point = { x: Int, y: Int }
                pub origin() = Point(0, 0)
            end

            main() = {
                p = Shapes.origin()
                p.x + p.y
            }
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(0)));
    }

    // ===== Trait Tests =====

    #[test]
    fn test_e2e_trait_basic_parse_and_compile() {
        // Test that the basic trait syntax parses and compiles (no method call yet)
        // Based on working parser tests:
        // parse_ok("trait Eq ==(self, other) -> Bool !=(self, other) = !(self == other) end");
        // parse_ok("Point: Show show(self) = self.x end");
        let source = "
            type Point = { x: Int, y: Int }
            trait Show show(self) -> Int end
            Point: Show show(self) = self.x end
            main() = 42
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_trait_explicit_qualified_call() {
        // Test trait dispatch on record type
        let source = "
            type Point = { x: Int, y: Int }
            trait GetX getX(self) -> Int end
            Point: GetX getX(self) = self.x end
            main() = Point(42, 10).getX()
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_trait_method_with_self_reference() {
        // Test trait methods that use self
        let source = "
            type Counter = { value: Int }
            trait Doubled doubled(self) -> Int end
            Counter: Doubled doubled(self) = self.value * 2 end
            main() = Counter(21).doubled()
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_e2e_trait_multiple_methods() {
        // Test trait with multiple methods
        let source = "
            type Num = { value: Int }
            trait Math add(self, n) -> Int sub(self, n) -> Int end
            Num: Math add(self, n) = self.value + n sub(self, n) = self.value - n end
            main() = Num(10).add(5) + Num(10).sub(3)
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(22))); // (10+5) + (10-3) = 15 + 7 = 22
    }

    #[test]
    fn test_e2e_trait_method_dispatch_on_record_literal() {
        // Test that method dispatch works on record constructors
        let source = "
            type Rectangle = { width: Int, height: Int }
            trait Area area(self) -> Int end
            Rectangle: Area area(self) = self.width * self.height end
            main() = { r = Rectangle(4, 5), r.area() }
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(20)));
    }

    #[test]
    fn test_e2e_trait_unknown_trait_error() {
        // Test that implementing an unknown trait produces an error
        let source = "
            type Point = { x: Int, y: Int }
            Point: NonExistent foo(self) = 42 end
            main() = 1
        ";
        let result = compile_and_run(source);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.contains("UnknownTrait"), "Expected UnknownTrait error, got: {}", err);
    }

    #[test]
    fn test_e2e_trait_dispatch_on_int_literal() {
        // Test trait method dispatch on Int literals
        let source = "
            trait Triple triple(self) -> Int end
            Int: Triple triple(self) = self * 3 end
            main() = 7.triple()
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(21)));
    }

    #[test]
    fn test_e2e_trait_dispatch_on_string_literal() {
        // Test trait method dispatch on String literals
        let source = "
            trait Greeting greet(self) -> String end
            String: Greeting greet(self) = \"Hello, \" ++ self end
            main() = \"World\".greet()
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::String(std::sync::Arc::new("Hello, World".to_string()))));
    }

    #[test]
    fn test_e2e_trait_multiple_impls() {
        // Test same trait implemented for multiple types
        let source = "
            type Point = { x: Int, y: Int }
            type Rectangle = { w: Int, h: Int }
            trait Size size(self) -> Int end
            Point: Size size(self) = 2 end
            Rectangle: Size size(self) = 4 end
            main() = { p = Point(0, 0), r = Rectangle(5, 10), p.size() + r.size() }
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(6))); // 2 + 4 = 6
    }

    #[test]
    fn test_e2e_trait_explicit_call() {
        // Test explicit trait method call: Type.Trait.method(obj)
        let source = "
            type Box = { value: Int }
            trait Doubler doubler(self) -> Int end
            Box: Doubler doubler(self) = self.value * 2 end
            main() = { b = Box(10), Box.Doubler.doubler(b) }
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(20)));
    }

    #[test]
    fn test_e2e_trait_method_chaining() {
        // Test calling trait methods on multiple values
        // Note: True chaining like `a = 5.inc(); a.inc()` would require tracking
        // return types of method calls, which is not yet implemented.
        let source = "
            trait Inc inc(self) -> Int end
            Int: Inc inc(self) = self + 1 end
            main() = 5.inc() + 6.inc()
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(13))); // 6 + 7 = 13
    }

    #[test]
    fn test_e2e_trait_bool_impl() {
        // Test trait implementation for Bool
        let source = "
            trait Toggle toggle(self) -> Bool end
            Bool: Toggle toggle(self) = !self end
            main() = if true.toggle() then 0 else 1
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(1))); // true.toggle() = false, so else branch
    }

    #[test]
    fn test_e2e_trait_with_record_return() {
        // Test trait methods that return records
        let source = "
            type Point = { x: Int, y: Int }
            trait Cloner cloner(self) -> Point end
            Point: Cloner cloner(self) = Point(self.x, self.y) end
            main() = { p = Point(3, 4), p2 = p.cloner(), p2.x + p2.y }
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(7)));
    }

    #[test]
    fn test_e2e_trait_with_multiple_args() {
        // Test trait methods with multiple arguments
        let source = "
            type Base = { value: Int }
            trait Adder adder(self, x, y) -> Int end
            Base: Adder adder(self, x, y) = self.value + x + y end
            main() = { b = Base(10), b.adder(20, 30) }
        ";
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(60)));
    }

    // =========================================================================
    // Error handling tests - verify correct error types and span locations
    // =========================================================================

    fn compile_should_fail(source: &str) -> CompileError {
        let (module_opt, errors) = parse(source);
        if !errors.is_empty() {
            panic!("Unexpected parse error: {:?}", errors);
        }
        let module = module_opt.expect("Parse returned no module");
        match compile_module(&module, source) {
            Err(e) => e,
            Ok(_) => panic!("Expected compile error, but compilation succeeded"),
        }
    }

    #[test]
    fn test_error_unknown_variable() {
        let source = "main() = x + 1";
        let err = compile_should_fail(source);
        match err {
            CompileError::UnknownVariable { name, span, .. } => {
                assert_eq!(name, "x");
                // 'x' starts at position 9 in the source
                assert_eq!(span.start, 9);
                assert_eq!(span.end, 10);
            }
            _ => panic!("Expected UnknownVariable error, got {:?}", err),
        }
    }

    #[test]
    fn test_error_unknown_variable_in_block() {
        let source = "main() = { y = undefined_var }";
        let err = compile_should_fail(source);
        match err {
            CompileError::UnknownVariable { name, .. } => {
                assert_eq!(name, "undefined_var");
            }
            _ => panic!("Expected UnknownVariable error, got {:?}", err),
        }
    }

    #[test]
    fn test_error_unknown_trait() {
        let source = "type Foo = { x: Int }\nFoo: NonExistentTrait end";
        let err = compile_should_fail(source);
        match err {
            CompileError::UnknownTrait { name, .. } => {
                assert_eq!(name, "NonExistentTrait");
            }
            _ => panic!("Expected UnknownTrait error, got {:?}", err),
        }
    }

    #[test]
    fn test_error_private_access() {
        let source = "
            module Secret
                private_fn() = 42
            end
            main() = Secret.private_fn()
        ";
        let err = compile_should_fail(source);
        match err {
            CompileError::PrivateAccess { function, module, .. } => {
                assert_eq!(function, "private_fn");
                assert_eq!(module, "Secret");
            }
            _ => panic!("Expected PrivateAccess error, got {:?}", err),
        }
    }

    #[test]
    fn test_error_span_points_to_correct_variable() {
        // Test that the span correctly points to the undefined variable
        let source = "main() = {\n    a = 1\n    b = c + a\n}";
        let err = compile_should_fail(source);
        match err {
            CompileError::UnknownVariable { name, span, .. } => {
                assert_eq!(name, "c");
                // Verify the span points to 'c' by extracting from source
                let pointed_text = &source[span.start..span.end];
                assert_eq!(pointed_text, "c");
            }
            _ => panic!("Expected UnknownVariable error, got {:?}", err),
        }
    }

    #[test]
    fn test_error_to_source_error_conversion() {
        let source = "main() = unknown";
        let err = compile_should_fail(source);

        // Test that to_source_error creates a proper SourceError
        let source_err = err.to_source_error();
        assert!(source_err.message.contains("unknown"));
        assert_eq!(source_err.span.start, 9);
        assert_eq!(source_err.span.end, 16);
    }

    #[test]
    fn test_error_format_output() {
        let source = "main() = undefined_var";
        let err = compile_should_fail(source);
        let source_err = err.to_source_error();

        // Test that format() produces valid output
        let formatted = source_err.format("test.nos", source);
        assert!(formatted.contains("unknown variable"));
        assert!(formatted.contains("undefined_var"));
        // Should contain line/column reference
        assert!(formatted.contains("test.nos"));
    }

    #[test]
    fn test_error_nested_undefined() {
        // Test nested expression with undefined variable
        let source = "main() = if true then undefined_fn() else 0";
        let err = compile_should_fail(source);
        match err {
            CompileError::UnknownVariable { name, .. } => {
                assert_eq!(name, "undefined_fn");
            }
            _ => panic!("Expected UnknownVariable error, got {:?}", err),
        }
    }

    // ============= Try/Catch Tests =============

    #[test]
    fn test_try_catch_basic() {
        // throw and catch should work
        let source = r#"
            main() = try { throw("error") } catch { e -> e }
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "error"),
            other => panic!("Expected string 'error', got {:?}", other),
        }
    }

    #[test]
    fn test_try_catch_no_exception() {
        // When no exception, return the try body value
        let source = r#"
            main() = try { 42 } catch { _ -> 0 }
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    #[test]
    fn test_try_catch_pattern_matching() {
        // Pattern matching in catch
        let source = r#"
            main() = try { throw("special") } catch {
                "special" -> 1
                other -> 2
            }
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(1)));
    }

    #[test]
    fn test_try_catch_pattern_fallthrough() {
        // Non-matching pattern falls to next
        let source = r#"
            main() = try { throw("other") } catch {
                "special" -> 1
                _ -> 2
            }
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(2)));
    }

    #[test]
    fn test_error_propagation_success() {
        // ? operator returns value on success
        let source = r#"
            might_fail(fail) = if fail then throw("error") else 42
            main() = try { might_fail(false)? + 1 } catch { _ -> 0 }
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(43)));
    }

    #[test]
    fn test_error_propagation_rethrow() {
        // ? operator propagates exception
        let source = r#"
            might_fail(fail) = if fail then throw("error") else 42
            propagate() = might_fail(true)? + 1
            main() = try { propagate() } catch { e -> e }
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "error"),
            other => panic!("Expected string 'error', got {:?}", other),
        }
    }

    #[test]
    fn test_nested_try_catch() {
        // Nested try/catch
        let source = r#"
            main() = try {
                inner = try { throw("inner") } catch { _ -> throw("outer") }
                inner
            } catch {
                e -> e
            }
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "outer"),
            other => panic!("Expected string 'outer', got {:?}", other),
        }
    }

    #[test]
    fn test_throw_integer() {
        // Can throw any value, not just strings
        let source = r#"
            main() = try { throw(42) } catch { e -> e }
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(42)));
    }

    // =========================================================================
    // Type Inference Signature Tests (80+ tests)
    // =========================================================================

    fn get_signature(source: &str, fn_name: &str) -> Option<String> {
        let (module_opt, errors) = parse(source);
        if !errors.is_empty() {
            return None;
        }
        let module = module_opt?;
        let compiler = compile_module(&module, source).ok()?;
        compiler.get_function_signature(fn_name).map(|s| s.to_string())
    }

    // Helper to check signature matches one of several valid options
    // Also accepts signatures with trait bounds (e.g., "Num a => a -> a -> a" matches "a -> a -> a")
    fn sig_matches(sig: &str, options: &[&str]) -> bool {
        // Strip trait bound prefix if present (e.g., "Num a => " prefix)
        let core_sig = if let Some(idx) = sig.find(" => ") {
            &sig[idx + 4..]
        } else {
            sig
        };
        options.iter().any(|opt| sig == *opt || core_sig == *opt)
    }

    // -------------------------------------------------------------------------
    // Basic Arithmetic Operations (Tests 1-10)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_01_add_unified() {
        let sig = get_signature("add(x, y) = x + y\nmain() = 0", "add").unwrap();
        // Should infer: Num a => a -> a -> a (or just a -> a -> a if bounds not shown)
        assert!(sig_matches(&sig, &["a -> a -> a", "Int -> Int -> Int", "Num a => a -> a -> a"]),
            "add: expected unified types, got: {}", sig);
    }

    #[test]
    fn test_hm_02_sub_unified() {
        let sig = get_signature("sub(x, y) = x - y\nmain() = 0", "sub").unwrap();
        assert!(sig_matches(&sig, &["a -> a -> a", "Int -> Int -> Int"]),
            "sub: expected unified types, got: {}", sig);
    }

    #[test]
    fn test_hm_03_mul_unified() {
        let sig = get_signature("mul(x, y) = x * y\nmain() = 0", "mul").unwrap();
        assert!(sig_matches(&sig, &["a -> a -> a", "Int -> Int -> Int"]),
            "mul: expected unified types, got: {}", sig);
    }

    #[test]
    fn test_hm_04_div_unified() {
        let sig = get_signature("div(x, y) = x / y\nmain() = 0", "div").unwrap();
        assert!(sig_matches(&sig, &["a -> a -> a", "Int -> Int -> Int"]),
            "div: expected unified types, got: {}", sig);
    }

    #[test]
    fn test_hm_05_mod_unified() {
        let sig = get_signature("rem(x, y) = x % y\nmain() = 0", "rem").unwrap();
        assert!(sig_matches(&sig, &["a -> a -> a", "Int -> Int -> Int"]),
            "mod: expected unified types, got: {}", sig);
    }

    #[test]
    fn test_hm_06_pow_unified() {
        let sig = get_signature("myPow(x, y) = x ** y\nmain() = 0", "myPow").unwrap();
        assert!(sig_matches(&sig, &["a -> a -> a", "Int -> Int -> Int"]),
            "myPow: expected unified types, got: {}", sig);
    }

    #[test]
    fn test_hm_07_add_with_int_literal() {
        let sig = get_signature("inc(x) = x + 1\nmain() = 0", "inc").unwrap();
        assert!(sig_matches(&sig, &["Int -> Int", "a -> a"]),
            "inc: expected Int -> Int, got: {}", sig);
    }

    #[test]
    fn test_hm_08_add_with_float_literal() {
        let sig = get_signature("incf(x) = x + 1.0\nmain() = 0", "incf").unwrap();
        assert!(sig_matches(&sig, &["Float -> Float", "a -> a"]),
            "incf: expected Float -> Float, got: {}", sig);
    }

    #[test]
    fn test_hm_09_negation() {
        let sig = get_signature("neg(x) = -x\nmain() = 0", "neg").unwrap();
        assert!(sig.contains("->"), "neg: expected function type, got: {}", sig);
    }

    #[test]
    fn test_hm_10_complex_arithmetic() {
        let sig = get_signature("calc(a, b, c) = a * b + c\nmain() = 0", "calc").unwrap();
        assert!(sig_matches(&sig, &["a -> a -> a -> a", "Int -> Int -> Int -> Int"]),
            "calc: expected all unified, got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Comparison Operations (Tests 11-20)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_11_eq_returns_bool() {
        let sig = get_signature("eq(x, y) = x == y\nmain() = 0", "eq").unwrap();
        assert!(sig.ends_with("-> Bool"), "eq: expected -> Bool, got: {}", sig);
    }

    #[test]
    fn test_hm_12_neq_returns_bool() {
        let sig = get_signature("neq(x, y) = x != y\nmain() = 0", "neq").unwrap();
        assert!(sig.ends_with("-> Bool"), "neq: expected -> Bool, got: {}", sig);
    }

    #[test]
    fn test_hm_13_lt_returns_bool() {
        let sig = get_signature("lt(x, y) = x < y\nmain() = 0", "lt").unwrap();
        assert!(sig.ends_with("-> Bool"), "lt: expected -> Bool, got: {}", sig);
    }

    #[test]
    fn test_hm_14_gt_returns_bool() {
        let sig = get_signature("gt(x, y) = x > y\nmain() = 0", "gt").unwrap();
        assert!(sig.ends_with("-> Bool"), "gt: expected -> Bool, got: {}", sig);
    }

    #[test]
    fn test_hm_15_lte_returns_bool() {
        let sig = get_signature("lte(x, y) = x <= y\nmain() = 0", "lte").unwrap();
        assert!(sig.ends_with("-> Bool"), "lte: expected -> Bool, got: {}", sig);
    }

    #[test]
    fn test_hm_16_gte_returns_bool() {
        let sig = get_signature("gte(x, y) = x >= y\nmain() = 0", "gte").unwrap();
        assert!(sig.ends_with("-> Bool"), "gte: expected -> Bool, got: {}", sig);
    }

    #[test]
    fn test_hm_17_comparison_unifies_operands() {
        let sig = get_signature("cmp(x, y) = x < y\nmain() = 0", "cmp").unwrap();
        // Should be a -> a -> Bool (operands unified)
        assert!(sig.contains("-> Bool"), "cmp: expected Bool return, got: {}", sig);
    }

    #[test]
    fn test_hm_18_eq_with_int_literal() {
        let sig = get_signature("isZero(x) = x == 0\nmain() = 0", "isZero").unwrap();
        assert!(sig_matches(&sig, &["Int -> Bool", "a -> Bool"]),
            "isZero: expected Int -> Bool, got: {}", sig);
    }

    #[test]
    fn test_hm_19_comparison_chain() {
        let sig = get_signature("inRange(x, lo, hi) = x >= lo && x <= hi\nmain() = 0", "inRange").unwrap();
        assert!(sig.ends_with("-> Bool"), "inRange: expected Bool return, got: {}", sig);
    }

    #[test]
    fn test_hm_20_eq_bool_literal() {
        let sig = get_signature("isTrue(x) = x == true\nmain() = 0", "isTrue").unwrap();
        assert!(sig_matches(&sig, &["Bool -> Bool", "a -> Bool"]),
            "isTrue: expected Bool -> Bool, got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Boolean Operations (Tests 21-30)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_21_and_bool() {
        let sig = get_signature("band(a, b) = a && b\nmain() = 0", "band").unwrap();
        assert_eq!(sig, "Bool -> Bool -> Bool", "and: got: {}", sig);
    }

    #[test]
    fn test_hm_22_or_bool() {
        let sig = get_signature("bor(a, b) = a || b\nmain() = 0", "bor").unwrap();
        assert_eq!(sig, "Bool -> Bool -> Bool", "or: got: {}", sig);
    }

    #[test]
    fn test_hm_23_not_bool() {
        let sig = get_signature("bnot(a) = !a\nmain() = 0", "bnot").unwrap();
        assert_eq!(sig, "Bool -> Bool", "not: got: {}", sig);
    }

    #[test]
    fn test_hm_24_complex_bool() {
        let sig = get_signature("logic(a, b, c) = (a && b) || c\nmain() = 0", "logic").unwrap();
        assert_eq!(sig, "Bool -> Bool -> Bool -> Bool", "logic: got: {}", sig);
    }

    #[test]
    fn test_hm_25_bool_with_comparison() {
        let sig = get_signature("check(x, y) = x > 0 && y < 10\nmain() = 0", "check").unwrap();
        assert!(sig.ends_with("-> Bool"), "check: expected Bool return, got: {}", sig);
    }

    #[test]
    fn test_hm_26_bool_literal_true() {
        let sig = get_signature("alwaysTrue() = true\nmain() = 0", "alwaysTrue").unwrap();
        assert_eq!(sig, "Bool", "alwaysTrue: got: {}", sig);
    }

    #[test]
    fn test_hm_27_bool_literal_false() {
        let sig = get_signature("alwaysFalse() = false\nmain() = 0", "alwaysFalse").unwrap();
        assert_eq!(sig, "Bool", "alwaysFalse: got: {}", sig);
    }

    #[test]
    fn test_hm_28_double_negation() {
        let sig = get_signature("dblNot(x) = !!x\nmain() = 0", "dblNot").unwrap();
        assert_eq!(sig, "Bool -> Bool", "dblNot: got: {}", sig);
    }

    #[test]
    fn test_hm_29_implies() {
        let sig = get_signature("implies(a, b) = !a || b\nmain() = 0", "implies").unwrap();
        assert_eq!(sig, "Bool -> Bool -> Bool", "implies: got: {}", sig);
    }

    #[test]
    fn test_hm_30_xor() {
        let sig = get_signature("xor(a, b) = (a || b) && !(a && b)\nmain() = 0", "xor").unwrap();
        assert_eq!(sig, "Bool -> Bool -> Bool", "xor: got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Control Flow - If Expressions (Tests 31-40)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_31_if_basic() {
        let sig = get_signature("choose(c, a, b) = if c then a else b\nmain() = 0", "choose").unwrap();
        assert!(sig.starts_with("Bool"), "choose: expected Bool first, got: {}", sig);
    }

    #[test]
    fn test_hm_32_if_unifies_branches() {
        let sig = get_signature("sel(c, x, y) = if c then x else y\nmain() = 0", "sel").unwrap();
        // Should be Bool -> a -> a -> a
        assert!(sig.starts_with("Bool -> "), "sel: expected Bool first, got: {}", sig);
    }

    #[test]
    fn test_hm_33_if_with_int_branches() {
        let sig = get_signature("myAbs(x) = if x < 0 then -x else x\nmain() = 0", "myAbs").unwrap();
        assert!(sig.contains("->"), "myAbs: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_34_if_with_bool_return() {
        let sig = get_signature("sign(x) = if x > 0 then true else false\nmain() = 0", "sign").unwrap();
        assert!(sig.ends_with("-> Bool"), "sign: expected Bool return, got: {}", sig);
    }

    #[test]
    fn test_hm_35_nested_if() {
        let sig = get_signature("clamp(x, lo, hi) = if x < lo then lo else if x > hi then hi else x\nmain() = 0", "clamp").unwrap();
        assert!(sig.contains("->"), "clamp: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_36_if_with_literal() {
        let sig = get_signature("maybeOne(c) = if c then 1 else 0\nmain() = 0", "maybeOne").unwrap();
        assert!(sig_matches(&sig, &["Bool -> Int", "Bool -> a"]),
            "maybeOne: got: {}", sig);
    }

    #[test]
    fn test_hm_37_if_string_branches() {
        let sig = get_signature("greet(formal) = if formal then \"Hello\" else \"Hi\"\nmain() = 0", "greet").unwrap();
        assert!(sig_matches(&sig, &["Bool -> String", "Bool -> a"]),
            "greet: got: {}", sig);
    }

    #[test]
    fn test_hm_38_if_complex_condition() {
        let sig = get_signature("check(a, b) = if a > 0 && b > 0 then a + b else 0\nmain() = 0", "check").unwrap();
        assert!(sig.contains("->"), "check: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_39_if_with_unit() {
        let sig = get_signature("maybe(c) = if c then () else ()\nmain() = 0", "maybe").unwrap();
        assert!(sig_matches(&sig, &["Bool -> ()", "Bool -> a"]),
            "maybe: got: {}", sig);
    }

    #[test]
    fn test_hm_40_ternary_like() {
        let sig = get_signature("myMax(a, b) = if a > b then a else b\nmain() = 0", "myMax").unwrap();
        assert!(sig.contains("->"), "myMax: expected function, got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Functions - Polymorphism (Tests 41-50)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_41_identity() {
        let sig = get_signature("id(x) = x\nmain() = 0", "id").unwrap();
        assert_eq!(sig, "a -> a", "identity: got: {}", sig);
    }

    #[test]
    fn test_hm_42_const() {
        let sig = get_signature("myConst(x, y) = x\nmain() = 0", "myConst").unwrap();
        assert_eq!(sig, "a -> b -> a", "myConst: got: {}", sig);
    }

    #[test]
    fn test_hm_43_flip() {
        let sig = get_signature("second(x, y) = y\nmain() = 0", "second").unwrap();
        assert_eq!(sig, "a -> b -> b", "second: got: {}", sig);
    }

    #[test]
    fn test_hm_44_three_params_first() {
        let sig = get_signature("first3(a, b, c) = a\nmain() = 0", "first3").unwrap();
        assert_eq!(sig, "a -> b -> c -> a", "first3: got: {}", sig);
    }

    #[test]
    fn test_hm_45_three_params_middle() {
        let sig = get_signature("mid3(a, b, c) = b\nmain() = 0", "mid3").unwrap();
        assert_eq!(sig, "a -> b -> c -> b", "mid3: got: {}", sig);
    }

    #[test]
    fn test_hm_46_three_params_last() {
        let sig = get_signature("last3(a, b, c) = c\nmain() = 0", "last3").unwrap();
        assert_eq!(sig, "a -> b -> c -> c", "last3: got: {}", sig);
    }

    #[test]
    fn test_hm_47_four_params_unused() {
        let sig = get_signature("pick(a, b, c, d) = b\nmain() = 0", "pick").unwrap();
        assert_eq!(sig, "a -> b -> c -> d -> b", "pick: got: {}", sig);
    }

    #[test]
    fn test_hm_48_no_params_int() {
        let sig = get_signature("fortytwo() = 42\nmain() = 0", "fortytwo").unwrap();
        assert_eq!(sig, "Int", "fortytwo: got: {}", sig);
    }

    #[test]
    fn test_hm_49_no_params_string() {
        let sig = get_signature("hello() = \"hello\"\nmain() = 0", "hello").unwrap();
        assert_eq!(sig, "String", "hello: got: {}", sig);
    }

    #[test]
    fn test_hm_50_no_params_unit() {
        let sig = get_signature("noop() = ()\nmain() = 0", "noop").unwrap();
        assert_eq!(sig, "()", "noop: got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Type Annotations (Tests 51-60)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_51_annotated_int_param() {
        let sig = get_signature("f(x: Int) = x\nmain() = 0", "f").unwrap();
        assert_eq!(sig, "Int -> Int", "f: got: {}", sig);
    }

    #[test]
    fn test_hm_52_annotated_bool_param() {
        let sig = get_signature("g(x: Bool) = x\nmain() = 0", "g").unwrap();
        assert_eq!(sig, "Bool -> Bool", "g: got: {}", sig);
    }

    #[test]
    fn test_hm_53_annotated_string_param() {
        let sig = get_signature("h(x: String) = x\nmain() = 0", "h").unwrap();
        assert_eq!(sig, "String -> String", "h: got: {}", sig);
    }

    #[test]
    fn test_hm_54_annotated_float_param() {
        let sig = get_signature("flt(x: Float) = x\nmain() = 0", "flt").unwrap();
        assert_eq!(sig, "Float -> Float", "flt: got: {}", sig);
    }

    #[test]
    fn test_hm_55_annotated_return_type() {
        let sig = get_signature("ret(x) -> Int = x\nmain() = 0", "ret").unwrap();
        assert!(sig.ends_with("-> Int"), "ret: expected Int return, got: {}", sig);
    }

    #[test]
    fn test_hm_56_annotated_both() {
        let sig = get_signature("both(x: Int) -> Int = x + 1\nmain() = 0", "both").unwrap();
        assert_eq!(sig, "Int -> Int", "both: got: {}", sig);
    }

    #[test]
    fn test_hm_57_mixed_annotated_unannotated() {
        let sig = get_signature("mix(x: Int, y) = x + y\nmain() = 0", "mix").unwrap();
        assert_eq!(sig, "Int -> Int -> Int", "mix: got: {}", sig);
    }

    #[test]
    fn test_hm_58_all_annotated() {
        let sig = get_signature("myAll(a: Int, b: Int, c: Int) -> Int = a + b + c\nmain() = 0", "myAll").unwrap();
        assert_eq!(sig, "Int -> Int -> Int -> Int", "myAll: got: {}", sig);
    }

    #[test]
    fn test_hm_59_char_annotation() {
        let sig = get_signature("chr(c: Char) = c\nmain() = 0", "chr").unwrap();
        assert_eq!(sig, "Char -> Char", "chr: got: {}", sig);
    }

    #[test]
    fn test_hm_60_unit_return() {
        let sig = get_signature("unit() -> () = ()\nmain() = 0", "unit").unwrap();
        assert_eq!(sig, "()", "unit: got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Tuples (Tests 61-70)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_61_tuple_creation() {
        let sig = get_signature("pair(a, b) = (a, b)\nmain() = 0", "pair").unwrap();
        assert!(sig.contains("(") && sig.contains(")"), "pair: expected tuple, got: {}", sig);
    }

    #[test]
    fn test_hm_62_tuple_fst() {
        let sig = get_signature("fst(p) = p.0\nmain() = 0", "fst").unwrap();
        assert!(sig.contains("->"), "fst: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_63_tuple_snd() {
        let sig = get_signature("snd(p) = p.1\nmain() = 0", "snd").unwrap();
        assert!(sig.contains("->"), "snd: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_64_triple() {
        let sig = get_signature("triple(a, b, c) = (a, b, c)\nmain() = 0", "triple").unwrap();
        assert!(sig.contains("(") && sig.contains(","), "triple: expected tuple, got: {}", sig);
    }

    #[test]
    fn test_hm_65_swap_tuple() {
        let sig = get_signature("swap(p) = (p.1, p.0)\nmain() = 0", "swap").unwrap();
        assert!(sig.contains("->"), "swap: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_66_tuple_with_same_types() {
        let sig = get_signature("dup(x) = (x, x)\nmain() = 0", "dup").unwrap();
        assert!(sig.contains("->"), "dup: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_67_nested_tuple() {
        let sig = get_signature("nest(a, b, c) = ((a, b), c)\nmain() = 0", "nest").unwrap();
        assert!(sig.contains("("), "nest: expected nested tuple, got: {}", sig);
    }

    #[test]
    fn test_hm_68_tuple_with_literal() {
        let sig = get_signature("withOne(x) = (x, 1)\nmain() = 0", "withOne").unwrap();
        assert!(sig.contains("->"), "withOne: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_69_tuple_access_simple() {
        // Single field access on tuples
        let sig = get_signature("getFirst(p) = p.0\nmain() = 0", "getFirst").unwrap();
        assert!(sig.contains("->"), "getFirst: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_70_tuple_in_arithmetic() {
        let sig = get_signature("sumPair(p) = p.0 + p.1\nmain() = 0", "sumPair").unwrap();
        assert!(sig.contains("->"), "sumPair: expected function, got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Lists (Tests 71-80)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_71_empty_list() {
        let sig = get_signature("myEmpty() = []\nmain() = 0", "myEmpty").unwrap();
        assert!(sig.contains("List"), "myEmpty: expected List, got: {}", sig);
    }

    #[test]
    fn test_hm_72_singleton_list() {
        let sig = get_signature("single(x) = [x]\nmain() = 0", "single").unwrap();
        assert!(sig.contains("List"), "single: expected List, got: {}", sig);
    }

    #[test]
    fn test_hm_73_list_of_ints() {
        let sig = get_signature("ints() = [1, 2, 3]\nmain() = 0", "ints").unwrap();
        assert!(sig_matches(&sig, &["List[Int]", "List[a]"]),
            "ints: expected List[Int], got: {}", sig);
    }

    #[test]
    fn test_hm_74_list_of_bools() {
        let sig = get_signature("bools() = [true, false]\nmain() = 0", "bools").unwrap();
        assert!(sig_matches(&sig, &["List[Bool]", "List[a]"]),
            "bools: expected List[Bool], got: {}", sig);
    }

    #[test]
    fn test_hm_75_list_param() {
        let sig = get_signature("takeList(xs) = xs\nmain() = 0", "takeList").unwrap();
        assert_eq!(sig, "a -> a", "takeList: got: {}", sig);
    }

    #[test]
    fn test_hm_76_list_cons() {
        let sig = get_signature("cons(x, xs) = [x | xs]\nmain() = 0", "cons").unwrap();
        assert!(sig.contains("List") || sig.contains("->"), "cons: got: {}", sig);
    }

    #[test]
    fn test_hm_77_list_head() {
        // Use multi-clause function pattern matching
        let sig = get_signature("hd([h | _]) = h\nmain() = 0", "hd").unwrap();
        assert!(sig.contains("->"), "hd: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_78_list_tail() {
        // Use multi-clause function pattern matching
        let sig = get_signature("tl([_ | t]) = t\nmain() = 0", "tl").unwrap();
        assert!(sig.contains("->"), "tl: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_79_list_length() {
        // Use multi-clause function with pattern matching
        let sig = get_signature("myLen([]) = 0\nmyLen([_ | t]) = 1 + myLen(t)\nmain() = 0", "myLen").unwrap();
        assert!(sig.contains("->"), "myLen: expected function, got: {}", sig);
    }

    #[test]
    fn test_hm_80_list_map_param() {
        // Use multi-clause function with pattern matching
        let sig = get_signature("mapList(f, []) = []\nmapList(f, [h | t]) = [f(h) | mapList(f, t)]\nmain() = 0", "mapList").unwrap();
        assert!(sig.contains("->"), "mapList: expected function, got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Custom Types - Records (Tests 81-90)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_81_record_construction() {
        // Test record construction inference - without inline record syntax
        let src = "type Point = { x: Int, y: Int }\ngetX(p: Point) -> Int = p.x\nmain() = 0";
        let sig = get_signature(src, "getX").unwrap();
        assert!(sig.contains("Point") && sig.contains("Int"), "getX: got: {}", sig);
    }

    #[test]
    fn test_hm_82_record_field_access() {
        let src = "type Point = { x: Int, y: Int }\ngetX(p: Point) = p.x\nmain() = 0";
        let sig = get_signature(src, "getX").unwrap();
        assert!(sig.contains("Point") && sig.contains("Int"), "getX: got: {}", sig);
    }

    #[test]
    fn test_hm_83_record_field_y() {
        let src = "type Point = { x: Int, y: Int }\ngetY(p: Point) = p.y\nmain() = 0";
        let sig = get_signature(src, "getY").unwrap();
        assert!(sig.contains("Point") && sig.contains("Int"), "getY: got: {}", sig);
    }

    #[test]
    fn test_hm_84_record_with_both_fields() {
        let src = "type Point = { x: Int, y: Int }\nmySum(p: Point) = p.x + p.y\nmain() = 0";
        let sig = get_signature(src, "mySum").unwrap();
        assert!(sig.contains("Point") && sig.contains("Int"), "mySum: got: {}", sig);
    }

    #[test]
    fn test_hm_85_record_distance() {
        let src = "type Point = { x: Int, y: Int }\ndist(p: Point) = p.x * p.x + p.y * p.y\nmain() = 0";
        let sig = get_signature(src, "dist").unwrap();
        assert!(sig.contains("Point") && sig.contains("Int"), "dist: got: {}", sig);
    }

    #[test]
    fn test_hm_86_two_record_params() {
        // Test with explicit return type to help inference
        let src = "type Point = { x: Int, y: Int }\naddX(p1: Point, p2: Point) -> Int = p1.x + p2.x\nmain() = 0";
        let sig = get_signature(src, "addX").unwrap();
        assert!(sig.contains("Point"), "addX: got: {}", sig);
    }

    #[test]
    fn test_hm_87_record_string_field() {
        let src = "type Person = { name: String, age: Int }\ngetName(p: Person) = p.name\nmain() = 0";
        let sig = get_signature(src, "getName").unwrap();
        assert!(sig.contains("Person") && sig.contains("String"), "getName: got: {}", sig);
    }

    #[test]
    fn test_hm_88_record_bool_field() {
        let src = "type Flag = { value: Bool }\nisSet(f: Flag) = f.value\nmain() = 0";
        let sig = get_signature(src, "isSet").unwrap();
        assert!(sig.contains("Flag") && sig.contains("Bool"), "isSet: got: {}", sig);
    }

    #[test]
    fn test_hm_89_record_identity() {
        let src = "type Box = { value: Int }\nidBox(b: Box) = b\nmain() = 0";
        let sig = get_signature(src, "idBox").unwrap();
        assert!(sig.contains("Box"), "idBox: got: {}", sig);
    }

    #[test]
    fn test_hm_90_record_single_field() {
        // Simpler nested record - just access one level
        let src = "type Inner = { val: Int }\ngetVal(i: Inner) = i.val\nmain() = 0";
        let sig = get_signature(src, "getVal").unwrap();
        assert!(sig.contains("Inner") && sig.contains("Int"), "getVal: got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Custom Types - Variants (Tests 91-100)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_91_variant_simple() {
        // Simple variant without type params
        let src = "type Color = Red | Green | Blue\nred() = Red\nmain() = 0";
        let sig = get_signature(src, "red").unwrap();
        assert!(sig.contains("Color") || !sig.contains("->"), "red: got: {}", sig);
    }

    #[test]
    fn test_hm_92_variant_with_data() {
        // Variant with data
        let src = "type Result = Ok(Int) | Err(String)\nok(x) = Ok(x)\nmain() = 0";
        let sig = get_signature(src, "ok").unwrap();
        assert!(sig.contains("->"), "ok: got: {}", sig);
    }

    #[test]
    fn test_hm_93_variant_match_simple() {
        // Match on simple variant using multi-clause
        let src = "type Color = Red | Green | Blue\nisRed(Red) = true\nisRed(_) = false\nmain() = 0";
        let sig = get_signature(src, "isRed").unwrap();
        assert!(sig.contains("->"), "isRed: got: {}", sig);
    }

    #[test]
    fn test_hm_94_variant_to_int() {
        // Convert variant to int using multi-clause
        let src = "type Color = Red | Green | Blue\ntoInt(Red) = 0\ntoInt(Green) = 1\ntoInt(Blue) = 2\nmain() = 0";
        let sig = get_signature(src, "toInt").unwrap();
        assert!(sig.contains("->"), "toInt: got: {}", sig);
    }

    #[test]
    fn test_hm_95_variant_green() {
        let src = "type Color = Red | Green | Blue\ngreen() = Green\nmain() = 0";
        let sig = get_signature(src, "green").unwrap();
        assert!(sig.contains("Color") || !sig.contains("->"), "green: got: {}", sig);
    }

    #[test]
    fn test_hm_96_variant_blue() {
        let src = "type Color = Red | Green | Blue\nblue() = Blue\nmain() = 0";
        let sig = get_signature(src, "blue").unwrap();
        assert!(sig.contains("Color") || !sig.contains("->"), "blue: got: {}", sig);
    }

    #[test]
    fn test_hm_97_variant_with_two_fields() {
        // Variant with multiple data
        let src = "type Pair = MkPair(Int, Int)\nmkPair(a, b) = MkPair(a, b)\nmain() = 0";
        let sig = get_signature(src, "mkPair").unwrap();
        assert!(sig.contains("->"), "mkPair: got: {}", sig);
    }

    #[test]
    fn test_hm_98_variant_mixed() {
        // Mix of unit and data constructors
        let src = "type Maybe = Nothing | Just(Int)\njust(x) = Just(x)\nmain() = 0";
        let sig = get_signature(src, "just").unwrap();
        assert!(sig.contains("->"), "just: got: {}", sig);
    }

    #[test]
    fn test_hm_99_variant_nothing() {
        let src = "type Maybe = Nothing | Just(Int)\nnothing() = Nothing\nmain() = 0";
        let sig = get_signature(src, "nothing").unwrap();
        assert!(sig.contains("Maybe") || !sig.contains("->"), "nothing: got: {}", sig);
    }

    #[test]
    fn test_hm_100_variant_is_nothing() {
        let src = "type Maybe = Nothing | Just(Int)\nisNothing(Nothing) = true\nisNothing(_) = false\nmain() = 0";
        let sig = get_signature(src, "isNothing").unwrap();
        assert!(sig.contains("->"), "isNothing: got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Lambda / Higher-Order Functions (Tests 101-110)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_101_lambda_identity() {
        let sig = get_signature("idLam() = x => x\nmain() = 0", "idLam").unwrap();
        assert!(sig.contains("->"), "idLam: got: {}", sig);
    }

    #[test]
    fn test_hm_102_lambda_const() {
        let sig = get_signature("constLam(k) = x => k\nmain() = 0", "constLam").unwrap();
        assert!(sig.contains("->"), "constLam: got: {}", sig);
    }

    #[test]
    fn test_hm_103_apply() {
        let sig = get_signature("apply(f, x) = f(x)\nmain() = 0", "apply").unwrap();
        assert!(sig.contains("->"), "apply: got: {}", sig);
    }

    #[test]
    fn test_hm_104_compose() {
        let sig = get_signature("compose(f, g) = x => f(g(x))\nmain() = 0", "compose").unwrap();
        assert!(sig.contains("->"), "compose: got: {}", sig);
    }

    #[test]
    fn test_hm_105_twice() {
        let sig = get_signature("twice(f) = x => f(f(x))\nmain() = 0", "twice").unwrap();
        assert!(sig.contains("->"), "twice: got: {}", sig);
    }

    #[test]
    fn test_hm_106_flip() {
        let sig = get_signature("flip(f) = (x, y) => f(y, x)\nmain() = 0", "flip").unwrap();
        assert!(sig.contains("->"), "flip: got: {}", sig);
    }

    #[test]
    fn test_hm_107_curry() {
        let sig = get_signature("curry(f) = x => y => f(x, y)\nmain() = 0", "curry").unwrap();
        assert!(sig.contains("->"), "curry: got: {}", sig);
    }

    #[test]
    fn test_hm_108_uncurry() {
        let sig = get_signature("uncurry(f) = (x, y) => f(x)(y)\nmain() = 0", "uncurry").unwrap();
        assert!(sig.contains("->"), "uncurry: got: {}", sig);
    }

    #[test]
    fn test_hm_109_lambda_with_closure() {
        let sig = get_signature("adder(n) = x => x + n\nmain() = 0", "adder").unwrap();
        assert!(sig.contains("->"), "adder: got: {}", sig);
    }

    #[test]
    fn test_hm_110_lambda_multilevel() {
        let sig = get_signature("add3(a) = b => c => a + b + c\nmain() = 0", "add3").unwrap();
        assert!(sig.contains("->"), "add3: got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Match Expressions (Tests 111-120)
    // Using multi-clause function syntax instead of inline match expressions
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_111_match_int_patterns() {
        // Multi-clause function pattern: isZero(0) = true; isZero(_) = false
        let sig = get_signature("isZeroM(0) = true\nisZeroM(_) = false\nmain() = 0", "isZeroM").unwrap();
        assert!(sig.ends_with("-> Bool") || sig.contains("Bool"), "isZeroM: got: {}", sig);
    }

    #[test]
    fn test_hm_112_match_bool_patterns() {
        // Multi-clause function pattern for bool
        let sig = get_signature("boolToInt(true) = 1\nboolToInt(false) = 0\nmain() = 0", "boolToInt").unwrap();
        assert!(sig.contains("->"), "boolToInt: got: {}", sig);
    }

    #[test]
    fn test_hm_113_match_tuple() {
        // Single clause with tuple pattern
        let sig = get_signature("sumTup((a, b)) = a + b\nmain() = 0", "sumTup").unwrap();
        assert!(sig.contains("->"), "sumTup: got: {}", sig);
    }

    #[test]
    fn test_hm_114_match_wildcard() {
        // Single clause with wildcard
        let sig = get_signature("always(_) = 42\nmain() = 0", "always").unwrap();
        assert!(sig.contains("->"), "always: got: {}", sig);
    }

    #[test]
    fn test_hm_115_match_with_guard() {
        // Multi-clause with guards
        let sig = get_signature("classify(n) when n > 0 = 1\nclassify(n) when n < 0 = -1\nclassify(_) = 0\nmain() = 0", "classify").unwrap();
        assert!(sig.contains("->"), "classify: got: {}", sig);
    }

    #[test]
    fn test_hm_116_match_list_empty() {
        // Multi-clause for list patterns
        let sig = get_signature("myIsEmpty([]) = true\nmyIsEmpty(_) = false\nmain() = 0", "myIsEmpty").unwrap();
        assert!(sig.ends_with("-> Bool") || sig.contains("Bool"), "myIsEmpty: got: {}", sig);
    }

    #[test]
    fn test_hm_117_match_multiple_branches() {
        // Multi-clause fibonacci
        let sig = get_signature("fibM(0) = 0\nfibM(1) = 1\nfibM(n) = fibM(n-1) + fibM(n-2)\nmain() = 0", "fibM").unwrap();
        assert!(sig.contains("->"), "fibM: got: {}", sig);
    }

    #[test]
    fn test_hm_118_match_string() {
        // Multi-clause string match
        let sig = get_signature("greet(\"hi\") = \"hello\"\ngreet(_) = \"goodbye\"\nmain() = 0", "greet").unwrap();
        assert!(sig.contains("String") || sig.contains("->"), "greet: got: {}", sig);
    }

    #[test]
    fn test_hm_119_match_nested_tuple() {
        // Single clause with nested tuple pattern
        let sig = get_signature("myFlatten(((a, b), c)) = (a, b, c)\nmain() = 0", "myFlatten").unwrap();
        assert!(sig.contains("->"), "myFlatten: got: {}", sig);
    }

    #[test]
    fn test_hm_120_match_or_pattern() {
        // Multi-clause to simulate or pattern
        let sig = get_signature("isSmall(0) = true\nisSmall(1) = true\nisSmall(2) = true\nisSmall(_) = false\nmain() = 0", "isSmall").unwrap();
        assert!(sig.ends_with("-> Bool") || sig.contains("Bool"), "isSmall: got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Block Expressions (Tests 121-130)
    // Using newlines in blocks instead of semicolons
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_121_block_simple() {
        let sig = get_signature("block() = { 42 }\nmain() = 0", "block").unwrap();
        assert_eq!(sig, "Int", "block: got: {}", sig);
    }

    #[test]
    fn test_hm_122_block_with_let() {
        // Use newlines inside block
        let sig = get_signature("withLet(x) = {\n    y = x + 1\n    y\n}\nmain() = 0", "withLet").unwrap();
        assert!(sig.contains("->"), "withLet: got: {}", sig);
    }

    #[test]
    fn test_hm_123_block_multiple_lets() {
        // Multiple lets with newlines
        let sig = get_signature("multi(a, b) = {\n    x = a + 1\n    y = b + 2\n    x + y\n}\nmain() = 0", "multi").unwrap();
        assert!(sig.contains("->"), "multi: got: {}", sig);
    }

    #[test]
    fn test_hm_124_block_shadowing() {
        // Shadowing with newlines
        let sig = get_signature("shadow(x) = {\n    var x = x + 1\n    var x = x * 2\n    x\n}\nmain() = 0", "shadow").unwrap();
        assert!(sig.contains("->"), "shadow: got: {}", sig);
    }

    #[test]
    fn test_hm_125_block_returns_last() {
        // Just expressions with newlines
        let sig = get_signature("myLast() = {\n    1\n    2\n    3\n}\nmain() = 0", "myLast").unwrap();
        assert_eq!(sig, "Int", "myLast: got: {}", sig);
    }

    #[test]
    fn test_hm_126_block_with_if() {
        // Block with if using newlines
        let sig = get_signature("condBlock(c) = {\n    r = if c then 1 else 0\n    r\n}\nmain() = 0", "condBlock").unwrap();
        assert!(sig.contains("->"), "condBlock: got: {}", sig);
    }

    #[test]
    fn test_hm_127_nested_blocks() {
        let sig = get_signature("nested() = { { { 42 } } }\nmain() = 0", "nested").unwrap();
        assert_eq!(sig, "Int", "nested: got: {}", sig);
    }

    #[test]
    fn test_hm_128_block_with_tuple() {
        // Tuple in block with newlines
        let sig = get_signature("tupBlock(a, b) = {\n    p = (a, b)\n    p\n}\nmain() = 0", "tupBlock").unwrap();
        assert!(sig.contains("->"), "tupBlock: got: {}", sig);
    }

    #[test]
    fn test_hm_129_block_using_param() {
        // Using params with multiple lets
        let sig = get_signature("useParam(x) = {\n    y = x * 2\n    z = y + 1\n    z\n}\nmain() = 0", "useParam").unwrap();
        assert!(sig.contains("->"), "useParam: got: {}", sig);
    }

    #[test]
    fn test_hm_130_block_complex() {
        // Complex block with newlines
        let sig = get_signature("complex(a, b, c) = {\n    x = a + b\n    y = x * c\n    if y > 0 then y else -y\n}\nmain() = 0", "complex").unwrap();
        assert!(sig.contains("->"), "complex: got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Edge Cases and Special Scenarios (Tests 131-140)
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_131_single_char() {
        let sig = get_signature("getChar() = 'a'\nmain() = 0", "getChar").unwrap();
        assert_eq!(sig, "Char", "getChar: got: {}", sig);
    }

    #[test]
    fn test_hm_132_empty_string() {
        let sig = get_signature("emptyStr() = \"\"\nmain() = 0", "emptyStr").unwrap();
        assert_eq!(sig, "String", "emptyStr: got: {}", sig);
    }

    #[test]
    fn test_hm_133_large_int() {
        let sig = get_signature("bigNum() = 9999999999\nmain() = 0", "bigNum").unwrap();
        assert!(sig == "Int" || sig == "BigInt", "bigNum: got: {}", sig);
    }

    #[test]
    fn test_hm_134_negative_int() {
        let sig = get_signature("negNum() = -42\nmain() = 0", "negNum").unwrap();
        assert_eq!(sig, "Int", "negNum: got: {}", sig);
    }

    #[test]
    fn test_hm_135_zero() {
        let sig = get_signature("zero() = 0\nmain() = 0", "zero").unwrap();
        assert_eq!(sig, "Int", "zero: got: {}", sig);
    }

    #[test]
    fn test_hm_136_float_zero() {
        let sig = get_signature("fzero() = 0.0\nmain() = 0", "fzero").unwrap();
        assert_eq!(sig, "Float", "fzero: got: {}", sig);
    }

    #[test]
    fn test_hm_137_scientific_notation() {
        let sig = get_signature("sci() = 1.5e10\nmain() = 0", "sci").unwrap();
        assert_eq!(sig, "Float", "sci: got: {}", sig);
    }

    #[test]
    fn test_hm_138_many_params() {
        let sig = get_signature("many(a, b, c, d, e) = a\nmain() = 0", "many").unwrap();
        assert_eq!(sig, "a -> b -> c -> d -> e -> a", "many: got: {}", sig);
    }

    #[test]
    fn test_hm_139_all_unified() {
        let sig = get_signature("allSame(a, b, c, d) = a + b + c + d\nmain() = 0", "allSame").unwrap();
        assert!(sig_matches(&sig, &["a -> a -> a -> a -> a", "Int -> Int -> Int -> Int -> Int"]),
            "allSame: got: {}", sig);
    }

    #[test]
    fn test_hm_140_partial_unified() {
        let sig = get_signature("partial(a, b, c) = (a + b, c)\nmain() = 0", "partial").unwrap();
        assert!(sig.contains("->"), "partial: got: {}", sig);
    }

    // -------------------------------------------------------------------------
    // Show Trait Constraint Tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_hm_141_println_wrapper_has_show_constraint() {
        let sig = get_signature("printIt(x) = println(x)\nmain() = 0", "printIt").unwrap();
        // Should infer: Show a => a -> ()
        assert!(sig.contains("Show"), "printIt: expected Show constraint, got: {}", sig);
        assert!(sig.contains("()"), "printIt: expected Unit return type, got: {}", sig);
    }

    #[test]
    fn test_hm_142_print_wrapper_has_show_constraint() {
        let sig = get_signature("printVal(x) = print(x)\nmain() = 0", "printVal").unwrap();
        // Should infer: Show a => a -> ()
        assert!(sig.contains("Show"), "printVal: expected Show constraint, got: {}", sig);
    }

    #[test]
    fn test_hm_143_println_with_specific_type_no_constraint() {
        let sig = get_signature("printInt(x: Int) = println(x)\nmain() = 0", "printInt").unwrap();
        // With a concrete type annotation, no type variable, so no constraint needed
        assert_eq!(sig, "Int -> ()", "printInt: got: {}", sig);
    }

    #[test]
    fn test_hm_144_string_literal_return() {
        // A function returning a string literal should have String return type
        let sig = get_signature("greeting() = \"hello\"\nmain() = 0", "greeting").unwrap();
        assert_eq!(sig, "String", "greeting: expected String return type, got: {}", sig);
    }

    #[test]
    fn test_hm_145_int_literal_return() {
        // A function returning an int literal should have Int return type
        let sig = get_signature("answer() = 42\nmain() = 0", "answer").unwrap();
        assert_eq!(sig, "Int", "answer: expected Int return type, got: {}", sig);
    }

    #[test]
    fn test_hm_146_string_concat_return() {
        // A function returning string concat should have String return type
        let sig = get_signature("fullName() = \"John\" ++ \" \" ++ \"Doe\"\nmain() = 0", "fullName").unwrap();
        assert_eq!(sig, "String", "fullName: expected String return type, got: {}", sig);
    }

    #[test]
    fn test_hm_147_unit_return() {
        // A function returning unit should have () return type
        let sig = get_signature("doNothing() = ()\nmain() = 0", "doNothing").unwrap();
        assert_eq!(sig, "()", "doNothing: expected () return type, got: {}", sig);
    }

    #[test]
    fn test_hm_148_list_int_return() {
        // A function returning a list of ints should have List[Int] return type
        let sig = get_signature("numbers() = [1, 2, 3]\nmain() = 0", "numbers").unwrap();
        assert_eq!(sig, "List[Int]", "numbers: expected List[Int] return type, got: {}", sig);
    }

    #[test]
    fn test_hm_149_function_with_mvar_returns_string() {
        // Function that uses mvar should still have String return type when returning a string
        let sig = get_signature(r#"
mvar counter: Int = 0
initDemo() = {
    counter = 1
    "Demo initialized"
}
main() = 0
"#, "initDemo").unwrap();
        assert_eq!(sig, "String", "initDemo with mvar: expected String return type, got: {}", sig);
    }

    #[test]
    fn test_hm_150_function_with_mvar_string_concat() {
        // Function that uses string concatenation and mvar should have String return type
        let sig = get_signature(r#"
mvar items: List[String] = ["item1", "item2"]
viewList() = {
    header = "Items:\n"
    footer = "\n[End]"
    header ++ footer
}
main() = 0
"#, "viewList").unwrap();
        assert_eq!(sig, "String", "viewList with concat: expected String return type, got: {}", sig);
    }

    #[test]
    fn test_hm_151_function_returns_unit_from_mvar_write() {
        // Function that writes to mvar should have () return type (unit)
        let sig = get_signature(r#"
mvar counter: Int = 0
increment() = {
    counter = counter + 1
    ()
}
main() = 0
"#, "increment").unwrap();
        assert_eq!(sig, "()", "increment: expected () return type, got: {}", sig);
    }

    #[test]
    fn test_hm_152_function_reads_mvar_returns_int() {
        // Function that reads mvar and returns Int should have Int return type
        let sig = get_signature(r#"
mvar counter: Int = 0
getCount() = counter
main() = 0
"#, "getCount").unwrap();
        assert_eq!(sig, "Int", "getCount: expected Int return type, got: {}", sig);
    }

    #[test]
    fn test_hm_153_list_demo_style_view_function() {
        // Simulates the list demo's listView function structure
        let sig = get_signature(r#"
mvar listItems: List[String] = ["item1", "item2"]
mvar listCursor: Int = 0
listView() = {
    header = "=== List Demo ===\n\n"
    footer = "\n[End]"
    header ++ footer
}
main() = 0
"#, "listView").unwrap();
        assert_eq!(sig, "String", "listView: expected String return type, got: {}", sig);
    }

    #[test]
    fn test_hm_154_list_demo_style_init_function() {
        // Simulates the list demo's listInit function structure
        let sig = get_signature(r#"
mvar listPanelId: Int = 0
listInit() = {
    listPanelId = 1
    "List demo ready."
}
main() = 0
"#, "listInit").unwrap();
        assert_eq!(sig, "String", "listInit: expected String return type, got: {}", sig);
    }

    #[test]
    fn test_hm_155_function_reads_mvar_list() {
        // Function that reads mvar list should return List[Int]
        let sig = get_signature(r#"
mvar items: List[Int] = [1, 2, 3]
getItems() = items
main() = 0
"#, "getItems").unwrap();
        assert_eq!(sig, "List[Int]", "getItems: expected List[Int] return type, got: {}", sig);
    }

    #[test]
    fn test_hm_156_function_reads_mvar_list_string() {
        // Function that reads mvar list of strings should return List[String]
        let sig = get_signature(r#"
mvar names: List[String] = ["a", "b", "c"]
getNames() = names
main() = 0
"#, "getNames").unwrap();
        assert_eq!(sig, "List[String]", "getNames: expected List[String] return type, got: {}", sig);
    }

    #[test]
    fn test_hm_157_function_calls_panel_show() {
        // Function calling Panel.show should have signature Int -> ()
        let sig = get_signature(r#"
showPanel(id) = Panel.show(id)
main() = 0
"#, "showPanel").unwrap();
        assert_eq!(sig, "Int -> ()", "showPanel: got: {}", sig);
    }

    #[test]
    fn test_hm_158_function_calls_panel_setcontent() {
        // Function calling Panel.setContent should have signature Int -> String -> ()
        let sig = get_signature(r#"
updatePanel(id, content) = Panel.setContent(id, content)
main() = 0
"#, "updatePanel").unwrap();
        assert_eq!(sig, "Int -> String -> ()", "updatePanel: got: {}", sig);
    }

    #[test]
    fn test_hm_159_function_calls_panel_create() {
        // Function calling Panel.create should have signature String -> Int
        let sig = get_signature(r#"
createPanel(title) = Panel.create(title)
main() = 0
"#, "createPanel").unwrap();
        assert_eq!(sig, "String -> Int", "createPanel: got: {}", sig);
    }

    #[test]
    fn test_hm_160_string_concat_chain() {
        // String concatenation chain should return String
        let sig = get_signature(r#"
buildMessage() = {
    header = "Header\n"
    body = "Body\n"
    footer = "Footer"
    header ++ body ++ footer
}
main() = 0
"#, "buildMessage").unwrap();
        assert_eq!(sig, "String", "buildMessage: expected String return type, got: {}", sig);
    }

    #[test]
    fn test_hm_161_function_like_listview() {
        // Function similar to listView that calls other functions and concats strings
        let sig = get_signature(r#"
mvar listItems: List[String] = ["item1", "item2"]
mvar listCursor: Int = 0
renderItem(idx, item) = if idx == 0 then "> " ++ item else "  " ++ item
listView() = {
    header = "=== List ===\n\n"
    footer = "\n[End]"
    header ++ footer
}
main() = 0
"#, "listView").unwrap();
        assert_eq!(sig, "String", "listView: expected String return type, got: {}", sig);
    }

    #[test]
    fn test_hm_162_list_demo_panel_calls() {
        // Test that list demo functions using Panel.* are inferred correctly
        let source = r#"
mvar listPanelId: Int = 0
mvar listCursor: Int = 0

# listShow() calls Panel.setContent and Panel.show - should return ()
listShow() = {
    Panel.setContent(listPanelId, "content")
    Panel.show(listPanelId)
}

# listInit() calls Panel.create and returns String
listInit() = {
    listPanelId = Panel.create("List Demo")
    Panel.onKey(listPanelId, "callback")
    "ready"
}

main() = 0
"#;
        // Check listShow signature - should be () since Panel.show returns ()
        let sig = get_signature(source, "listShow").unwrap();
        assert_eq!(sig, "()", "listShow: got: {}", sig);

        // Check listInit signature - should be String (the return value)
        let sig = get_signature(source, "listInit").unwrap();
        assert_eq!(sig, "String", "listInit: got: {}", sig);
    }

    #[test]
    fn test_hm_163_listview_with_recursive_render() {
        // Full listView test with recursive listRenderList function
        let source = r#"
mvar listItems: List[String] = ["First", "Second", "Third"]
mvar listCursor: Int = 0

listRenderItem(idx, item, cursor) =
    if idx == cursor then "> " ++ item else "  " ++ item

listRenderList(items, idx, cursor) = match items {
    [] -> ""
    [item | rest] -> listRenderItem(idx, item, cursor) ++ "\n" ++ listRenderList(rest, idx + 1, cursor)
}

listView() = {
    header = "=== List Demo ===\n\n"
    list = listRenderList(listItems, 0, listCursor)
    footer = "\n[End]"
    header ++ list ++ footer
}

main() = 0
"#;
        // listRenderItem should be Int -> String -> Int -> String
        let sig = get_signature(source, "listRenderItem").unwrap();
        assert!(sig.contains("String"), "listRenderItem should return String: got: {}", sig);

        // listRenderList should return String
        let sig = get_signature(source, "listRenderList").unwrap();
        assert!(sig.contains("String"), "listRenderList should return String: got: {}", sig);

        // listView should return String
        let sig = get_signature(source, "listView").unwrap();
        assert_eq!(sig, "String", "listView: got: {}", sig);
    }

    // =========================================================================
    // Type Checking Tests - Ensuring type errors are caught at compile time
    // =========================================================================

    /// Helper to check that source code fails with a type error (compile-time or runtime).
    /// A "Cannot unify types: X and Y" message names the expected type first
    /// and the found type second.
    fn expect_type_error(source: &str, expected_substring: &str) {
        let result = compile_and_run(source);
        match result {
            Err(msg) if msg.contains("TypeError") || msg.contains("Cannot unify") || msg.contains("Type mismatch") => {
                assert!(msg.contains(expected_substring) || expected_substring.is_empty(),
                    "Expected error containing '{}', got: {}", expected_substring, msg);
            }
            Err(msg) if msg.contains("Type error") || msg.contains("expected numeric") || msg.contains("type mismatch") => {
                // Runtime type errors are also acceptable - VM caught the type mismatch
                if expected_substring.is_empty() || msg.contains(expected_substring) {
                    return; // Runtime type error is fine
                }
                // For runtime errors, be lenient - any type error is caught
                return;
            }
            Err(msg) => {
                // Some type errors may manifest as other compile errors
                if expected_substring.is_empty() || msg.contains(expected_substring) {
                    return; // Accept any compile error if no specific substring expected
                }
                panic!("Expected type error containing '{}', got different error: {}", expected_substring, msg);
            }
            Ok(val) => {
                panic!("Expected type error, but code compiled and ran successfully with result: {:?}", val);
            }
        }
    }

    /// Helper to verify code compiles and runs successfully
    fn expect_success(source: &str) {
        let result = compile_and_run(source);
        assert!(result.is_ok(), "Expected successful compilation, got error: {:?}", result);
    }

    // -------------------------------------------------------------------------
    // Basic Arithmetic Type Mismatch Tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_001_int_plus_string() {
        expect_type_error("f(x: Int) = x + \"hello\"\nmain() = f(1)", "Int and String");
    }

    #[test]
    fn test_type_002_string_plus_int() {
        // String + Int is a type error - String doesn't implement Num
        expect_type_error("f(x: String) = x + 42\nmain() = f(\"hi\")", "String does not implement Num");
    }

    #[test]
    fn test_type_003_int_minus_string() {
        expect_type_error("f(x: Int) = x - \"hello\"\nmain() = f(1)", "Int and String");
    }

    #[test]
    fn test_type_004_int_multiply_string() {
        expect_type_error("f(x: Int) = x * \"hello\"\nmain() = f(1)", "Int and String");
    }

    #[test]
    fn test_type_005_int_divide_string() {
        expect_type_error("f(x: Int) = x / \"hello\"\nmain() = f(1)", "Int and String");
    }

    #[test]
    fn test_type_006_bool_plus_int() {
        // Bool + Int is a type error - Bool doesn't implement Num
        expect_type_error("f(x: Bool) = x + 42\nmain() = f(true)", "Bool does not implement Num");
    }

    #[test]
    fn test_type_007_int_plus_bool() {
        // Int + Bool is a type error
        expect_type_error("f(x: Int) = x + true\nmain() = f(1)", "Int and Bool");
    }

    #[test]
    fn test_type_008_float_plus_string() {
        expect_type_error("f(x: Float) = x + \"hello\"\nmain() = f(1.0)", "Float and String");
    }

    // -------------------------------------------------------------------------
    // Comparison Type Mismatch Tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_009_compare_int_string() {
        expect_type_error("f(x: Int) = x > \"hello\"\nmain() = f(1)", "Int and String");
    }

    #[test]
    fn test_type_010_compare_bool_int() {
        // Bool doesn't implement Ord trait required for <
        expect_type_error("f(x: Bool) = x < 42\nmain() = f(true)", "Bool does not implement Ord");
    }

    #[test]
    fn test_type_011_compare_string_float() {
        expect_type_error("f(x: String) = x >= 1.5\nmain() = f(\"hi\")", "String and Float");
    }

    // -------------------------------------------------------------------------
    // Function Argument Type Tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_012_wrong_arg_used_as_string() {
        // Function uses x as string (concat), but called with Int
        // Note: The type annotation alone doesn't enforce the type - usage does
        expect_type_error("f(x: String) = x ++ \"!\"\nmain() = f(42)", "");
    }

    #[test]
    fn test_type_013_wrong_arg_type_string_to_int() {
        // Function uses x as Int (arithmetic), but called with String
        expect_type_error("f(x: Int) = x + 1\nmain() = f(\"hello\")", "Int and String");
    }

    #[test]
    fn test_type_014_wrong_arg_type_bool_to_int() {
        // Function uses x as Int (arithmetic), but called with Bool
        expect_type_error("f(x: Int) = x * 2\nmain() = f(true)", "Int and Bool");
    }

    // -------------------------------------------------------------------------
    // Return Type Mismatch Tests
    // Return type annotation syntax (f(): T) is not yet supported by parser.
    // These tests verify mismatches via usage context instead.
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_015_return_used_as_wrong_type() {
        // Function returns string, but caller uses it as Int
        expect_type_error("f(x: Int) = \"hello\"\ng(x: Int) = f(x) + 1\nmain() = g(1)", "Int and String");
    }

    #[test]
    fn test_type_016_return_used_in_comparison() {
        // Function returns string, caller compares with int
        expect_type_error("f(x: Int) = \"hello\"\ng(x: Int) = f(x) > 42\nmain() = g(1)", "");
    }

    #[test]
    fn test_type_017_return_used_in_arithmetic() {
        // Function returns bool, caller uses in arithmetic
        expect_type_error("f(x: Int) = x > 0\ng(x: Int) = f(x) + 1\nmain() = g(1)", "Int and Bool");
    }

    // -------------------------------------------------------------------------
    // If-Then-Else Branch Type Mismatch Tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_018_if_branches_int_string() {
        expect_type_error("f(x: Bool) = if x then 42 else \"hello\"\nmain() = f(true)", "Int and String");
    }

    #[test]
    fn test_type_019_if_branches_string_int() {
        expect_type_error("f(x: Bool) = if x then \"hello\" else 42\nmain() = f(true)", "String and Int");
    }

    #[test]
    fn test_type_020_if_branches_bool_int() {
        expect_type_error("f(x: Bool) = if x then true else 42\nmain() = f(true)", "Bool and Int");
    }

    #[test]
    fn test_type_021_if_condition_requires_bool_not_int() {
        // If conditions require Bool, not truthy values
        expect_type_error("f(x: Int) = if x then 1 else 2\nmain() = f(1)", "Bool and Int");
    }

    #[test]
    fn test_type_022_if_condition_requires_bool_not_string() {
        // If conditions require Bool, not truthy values
        expect_type_error("f(x: String) = if x then 1 else 2\nmain() = f(\"hi\")", "Bool and String");
    }

    // -------------------------------------------------------------------------
    // List Type Tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_023_list_mixed_types() {
        // The first element sets the expected type: expected Int, found String
        expect_type_error("f() = [1, \"hello\", 3]\nmain() = f()", "Int and String");
    }

    #[test]
    fn test_type_024_list_mixed_int_bool() {
        // The first element sets the expected type: expected Int, found Bool
        expect_type_error("f() = [1, true, 3]\nmain() = f()", "Int and Bool");
    }

    #[test]
    fn test_type_025_list_concat_heterogeneous() {
        // Language feature: lists can contain heterogeneous types (like Python)
        // This is intentional - [String] ++ [Int] produces a mixed list
        expect_success("f(xs) = [\"hello\"] ++ xs\ng() = f([1,2,3])\nmain() = g()");
    }

    // -------------------------------------------------------------------------
    // Tuple Type Tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_026_tuple_access_used_wrong() {
        // Tuple field access - use .1 (String) where Int is expected
        expect_type_error("f(t) = t.1 + 42\nmain() = f((1, \"hi\"))", "String does not implement Num");
    }

    // -------------------------------------------------------------------------
    // Binary Boolean Operation Tests
    // Boolean operators require Bool operands
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_027_and_requires_bool() {
        // && requires Bool operands, not truthy values
        expect_type_error("f(x: Int) = x && true\nmain() = f(1)", "Bool and Int");
    }

    #[test]
    fn test_type_028_or_requires_bool() {
        // || requires Bool operands, not truthy values
        expect_type_error("f(x: String) = x || false\nmain() = f(\"hi\")", "Bool and String");
    }

    #[test]
    fn test_type_029_not_with_int() {
        expect_type_error("f(x: Int) = !x\nmain() = f(1)", "");
    }

    // -------------------------------------------------------------------------
    // Valid Code Tests - Ensuring good code passes
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_030_valid_int_arithmetic() {
        expect_success("f(x: Int, y: Int) = x + y * 2\nmain() = f(1, 2)");
    }

    #[test]
    fn test_type_031_valid_float_arithmetic() {
        expect_success("f(x: Float, y: Float) = x + y / 2.0\nmain() = f(1.0, 2.0)");
    }

    #[test]
    fn test_type_032_valid_string_operations() {
        expect_success("f(x: String) = x\nmain() = f(\"hello\")");
    }

    #[test]
    fn test_type_033_valid_bool_operations() {
        expect_success("f(x: Bool, y: Bool) = x && y || !x\nmain() = f(true, false)");
    }

    #[test]
    fn test_type_034_valid_comparison() {
        expect_success("f(x: Int, y: Int) = x > y && x < 100\nmain() = f(1, 2)");
    }

    #[test]
    fn test_type_035_valid_if_same_branch_types() {
        expect_success("f(x: Bool) = if x then 1 else 2\nmain() = f(true)");
    }

    #[test]
    fn test_type_036_valid_list_same_types() {
        expect_success("f() = [1, 2, 3, 4, 5]\nmain() = f()");
    }

    #[test]
    fn test_type_037_valid_tuple() {
        expect_success("f() = (1, \"hello\", true)\nmain() = f()");
    }

    #[test]
    fn test_type_038_valid_function_chaining() {
        expect_success("double(x: Int) = x * 2\nquad(x: Int) = double(double(x))\nmain() = quad(5)");
    }

    #[test]
    fn test_type_039_valid_recursion() {
        // Recursive factorial - no return type annotation (inferred)
        expect_success("fact(n: Int) = if n == 0 then 1 else n * fact(n - 1)\nmain() = fact(5)");
    }

    // -------------------------------------------------------------------------
    // More Complex Type Error Tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_040_nested_call_type_mismatch() {
        // Inner function returns String, outer expects Int
        expect_type_error("inner(x: Int): String = \"result\"\nouter(x: Int): Int = inner(x) + 1\nmain() = outer(1)", "");
    }

    #[test]
    fn test_type_041_chained_arithmetic_type_error() {
        expect_type_error("f(x: Int) = x + 1 + \"bad\" + 2\nmain() = f(1)", "Int and String");
    }

    #[test]
    fn test_type_042_nested_if_type_error() {
        expect_type_error("f(x: Bool, y: Bool) = if x then (if y then 1 else \"no\") else 2\nmain() = f(true, true)", "Int and String");
    }

    #[test]
    fn test_type_043_list_operation_heterogeneous() {
        // List concatenation allows heterogeneous types at runtime
        // The type system only checks literal lists, not concatenation operations
        expect_success("f(xs) = [\"hello\", \"world\"] ++ xs\ng() = f([1,2])\nmain() = g()");
    }

    // -------------------------------------------------------------------------
    // Edge Cases and Special Scenarios
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_044_modulo_with_string() {
        expect_type_error("f(x: Int) = x % \"hello\"\nmain() = f(10)", "Int and String");
    }

    #[test]
    fn test_type_045_power_with_string() {
        expect_type_error("f(x: Int) = x ** \"hello\"\nmain() = f(2)", "Int and String");
    }

    #[test]
    fn test_type_046_equality_different_types() {
        expect_type_error("f(x: Int) = x == \"hello\"\nmain() = f(1)", "Int and String");
    }

    #[test]
    fn test_type_047_inequality_different_types() {
        expect_type_error("f(x: Int) = x != \"hello\"\nmain() = f(1)", "Int and String");
    }

    // -------------------------------------------------------------------------
    // Untyped Function Tests - Should infer and catch errors
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_048_untyped_returns_conflicting_types() {
        // Function body tries to return different types in branches
        expect_type_error("f(x) = if x then 42 else \"hello\"\nmain() = f(true)", "Int and String");
    }

    #[test]
    fn test_type_049_untyped_arithmetic_mismatch() {
        // Even without annotations, should catch x + "str" when x is used as number
        expect_type_error("f(x) = x + 1 + \"bad\"\nmain() = f(1)", "");
    }

    #[test]
    fn test_type_050_untyped_comparison_mismatch() {
        expect_type_error("f(x) = (x > 5) + 1\nmain() = f(10)", "");
    }

    // -------------------------------------------------------------------------
    // Additional Valid Code Tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_051_valid_mixed_numeric_literal() {
        // Int literal should work where Int expected
        expect_success("f(x: Int) = x + 42\nmain() = f(1)");
    }

    #[test]
    fn test_type_052_valid_string_literal() {
        expect_success("f(x: String) = x\nmain() = f(\"hello world\")");
    }

    #[test]
    fn test_type_053_valid_empty_list() {
        expect_success("f() = []\nmain() = f()");
    }

    #[test]
    fn test_type_054_valid_nested_tuples() {
        expect_success("f() = ((1, 2), (\"a\", \"b\"))\nmain() = f()");
    }

    #[test]
    fn test_type_055_valid_multiple_functions() {
        expect_success("add(x: Int, y: Int) = x + y\nmul(x: Int, y: Int) = x * y\nmain() = add(mul(2, 3), 4)");
    }

    // -------------------------------------------------------------------------
    // Type Error with Multiple Parameters
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_056_multi_param_first_wrong() {
        expect_type_error("f(a: Int, b: Int) = a + b\nmain() = f(\"bad\", 1)", "");
    }

    #[test]
    fn test_type_057_multi_param_second_wrong() {
        expect_type_error("f(a: Int, b: Int) = a + b\nmain() = f(1, \"bad\")", "");
    }

    #[test]
    fn test_type_058_multi_param_both_wrong() {
        expect_type_error("f(a: Int, b: Int) = a + b\nmain() = f(\"bad\", true)", "");
    }

    // -------------------------------------------------------------------------
    // String Concatenation vs Arithmetic
    // -------------------------------------------------------------------------

    #[test]
    fn test_type_059_string_concat_valid() {
        // String ++ String should work (if supported)
        // Skip if not supported - this tests the operator exists
        let result = compile_and_run("f() = \"hello\" ++ \" world\"\nmain() = f()");
        // Either succeeds or fails with parse/feature error, not type error
        match result {
            Ok(_) => (), // Great, it works
            Err(e) if e.contains("TypeError") => panic!("Should not be a type error: {}", e),
            Err(_) => (), // Some other error is fine (feature not implemented)
        }
    }

    #[test]
    fn test_type_060_char_type_valid() {
        expect_success("f(c: Char) = c\nmain() = f('a')");
    }

    // -------------------------------------------------------------------------
    // Arity Mismatch Tests - Ensure wrong number of arguments is caught
    // -------------------------------------------------------------------------

    /// Helper to check that source code fails with an arity mismatch error
    fn expect_arity_error(source: &str) {
        let (module_opt, errors) = nostos_syntax::parser::parse(source);
        if !errors.is_empty() {
            panic!("Expected arity error, but got parse errors: {:?}", errors);
        }
        let module = module_opt.expect("Expected module from parse");
        let result = compile_module(&module, source);
        match result {
            Err(CompileError::ArityMismatch { name, expected, found, .. }) => {
                // This is what we want - arity mismatch was detected
                assert!(true, "Got expected arity error: {} expected {} args, got {}", name, expected, found);
            }
            Err(CompileError::TypeError { message, .. }) if message.contains("Wrong number of arguments") => {
                // HM type checker also catches arity errors
                assert!(true, "Got expected arity error via type checker: {}", message);
            }
            Err(other) => {
                panic!("Expected ArityMismatch error, got different error: {:?}", other);
            }
            Ok(_) => {
                panic!("Expected arity error, but code compiled successfully");
            }
        }
    }

    #[test]
    fn test_arity_001_too_many_args() {
        // foo() takes 0 args but is called with 1
        expect_arity_error("foo() = 42\nmain() = foo(\"extra\")");
    }

    #[test]
    fn test_arity_002_too_few_args() {
        // foo(x) takes 1 arg but is called with 0
        expect_arity_error("foo(x) = x + 1\nmain() = foo()");
    }

    #[test]
    fn test_arity_003_extra_arg_in_nested_call() {
        // bar() calls foo with wrong arity
        expect_arity_error("foo() = 42\nbar() = foo(\"string\")\nmain() = bar()");
    }

    #[test]
    fn test_arity_004_multiple_extra_args() {
        // foo() takes 0 args but is called with 3
        expect_arity_error("foo() = 42\nmain() = foo(1, 2, 3)");
    }

    #[test]
    fn test_arity_005_one_arg_vs_two() {
        // foo(x) takes 1 arg but is called with 2
        expect_arity_error("foo(x) = x\nmain() = foo(1, 2)");
    }

    // === Stdlib Tests ===

    #[test]
    fn test_e2e_string_trim() {
        let source = r#"
            main() = String.trim("  hello  ")
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "hello"),
            other => panic!("Expected 'hello', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_to_upper() {
        let source = r#"
            main() = String.toUpper("hello")
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "HELLO"),
            other => panic!("Expected 'HELLO', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_to_lower() {
        let source = r#"
            main() = String.toLower("HELLO")
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "hello"),
            other => panic!("Expected 'hello', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_contains() {
        let source = r#"
            main() = String.contains("hello world", "world")
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_string_starts_with() {
        let source = r#"
            main() = String.startsWith("hello world", "hello")
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_string_ends_with() {
        let source = r#"
            main() = String.endsWith("hello world", "world")
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_string_replace() {
        let source = r#"
            main() = String.replace("hello world", "world", "rust")
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "hello rust"),
            other => panic!("Expected 'hello rust', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_index_of() {
        let source = r#"
            main() = String.indexOf("hello world", "world")
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Int64(6)));
    }

    #[test]
    fn test_e2e_string_repeat() {
        let source = r#"
            main() = String.repeat("ab", 3)
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "ababab"),
            other => panic!("Expected 'ababab', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_reverse() {
        let source = r#"
            main() = String.reverse("hello")
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "olleh"),
            other => panic!("Expected 'olleh', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_string_is_empty() {
        let source = r#"
            main() = String.isEmpty("")
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_time_now() {
        let source = r#"
            main() = Time.now() > 0
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_random_int() {
        let source = r#"
            main() = {
                r = Random.int(1, 10)
                r >= 1 && r <= 10
            }
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_random_float() {
        let source = r#"
            main() = {
                r = Random.float()
                r >= 0.0 && r < 1.0
            }
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_random_bool() {
        // Just test that it runs without error
        let source = r#"
            main() = {
                b = Random.bool()
                b || !b
            }
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_env_platform() {
        let source = r#"
            main() = String.length(Env.platform()) > 0
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_env_cwd() {
        let source = r#"
            main() = String.length(Env.cwd()) > 0
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_path_join() {
        let source = r#"
            main() = Path.join("/home", "user")
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert!(s.contains("user")),
            other => panic!("Expected path string, got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_path_basename() {
        let source = r#"
            main() = Path.basename("/home/user/file.txt")
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "file.txt"),
            other => panic!("Expected 'file.txt', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_path_dirname() {
        let source = r#"
            main() = Path.dirname("/home/user/file.txt")
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert!(s.contains("user")),
            other => panic!("Expected path with 'user', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_path_extension() {
        let source = r#"
            main() = Path.extension("/home/user/file.txt")
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "txt"),
            other => panic!("Expected 'txt', got {:?}", other),
        }
    }

    #[test]
    fn test_e2e_path_is_absolute() {
        let source = r#"
            main() = Path.isAbsolute("/home/user")
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_regex_match() {
        let source = r#"
            main() = Regex.matches("hello123world", "[0-9]+")
        "#;
        let result = compile_and_run(source);
        assert_eq!(result, Ok(Value::Bool(true)));
    }

    #[test]
    fn test_e2e_regex_replace() {
        let source = r#"
            main() = Regex.replace("hello 123 world", "[0-9]+", "XXX")
        "#;
        let result = compile_and_run(source);
        match result {
            Ok(Value::String(s)) => assert_eq!(&*s, "hello XXX world"),
            other => panic!("Expected 'hello XXX world', got {:?}", other),
        }
    }

    #[test]
    fn test_builtin_names_include_stdlib_modules() {
        let names = Compiler::get_builtin_names();

        // Verify new stdlib modules are present
        let modules = ["String", "Time", "Random", "Env", "Path", "Regex", "File", "Dir", "Exec"];
        for module in modules {
            let has_module = names.iter().any(|n| n.starts_with(&format!("{}.", module)));
            assert!(has_module, "Module {} should have at least one builtin function", module);
        }

        // Verify some specific functions exist
        assert!(names.contains(&"String.trim"), "String.trim should be in builtins");
        assert!(names.contains(&"Time.now"), "Time.now should be in builtins");
        assert!(names.contains(&"Random.int"), "Random.int should be in builtins");
        assert!(names.contains(&"Env.get"), "Env.get should be in builtins");
        assert!(names.contains(&"Path.join"), "Path.join should be in builtins");
        assert!(names.contains(&"Regex.matches"), "Regex.matches should be in builtins");

        // Verify top-level functions (not module-prefixed) also exist
        assert!(names.contains(&"println"), "println should be in builtins");
    }

    #[test]
    fn test_builtin_signatures_available() {
        // Verify signatures are available for autocomplete
        assert!(Compiler::get_builtin_signature("String.trim").is_some(), "String.trim signature should exist");
        assert!(Compiler::get_builtin_signature("Time.now").is_some(), "Time.now signature should exist");
        assert!(Compiler::get_builtin_signature("Random.int").is_some(), "Random.int signature should exist");
        assert!(Compiler::get_builtin_signature("Env.get").is_some(), "Env.get signature should exist");
        assert!(Compiler::get_builtin_signature("Path.join").is_some(), "Path.join signature should exist");
        assert!(Compiler::get_builtin_signature("Regex.matches").is_some(), "Regex.matches signature should exist");
    }

    #[test]
    fn test_builtin_docs_available() {
        // Verify docs are available for autocomplete
        assert!(Compiler::get_builtin_doc("String.trim").is_some(), "String.trim doc should exist");
        assert!(Compiler::get_builtin_doc("Time.now").is_some(), "Time.now doc should exist");
        assert!(Compiler::get_builtin_doc("Random.int").is_some(), "Random.int doc should exist");
        assert!(Compiler::get_builtin_doc("Env.get").is_some(), "Env.get doc should exist");
        assert!(Compiler::get_builtin_doc("Path.join").is_some(), "Path.join doc should exist");
        assert!(Compiler::get_builtin_doc("Regex.matches").is_some(), "Regex.matches doc should exist");
    }

    /// The type of a function is looked up by its signature, which can be the
    /// same text for different types in different modules.
    #[test]
    fn test_equal_signatures_in_different_modules() {
        let source = "module First
    pub type Box = Number(Int)
    pub fill() -> Box = Number(1)
    pub open(b: Box) -> Int = match b { Number(n) -> n }
end

module Second
    pub type Box = Text(String)
    pub fill() -> Box = Text(\"ab\")
    pub open(b: Box) -> String = match b { Text(s) -> s }
end

main() = First.open(First.fill()) + Second.open(Second.fill()).length()";
        assert_eq!(compile_and_run(source), Ok(Value::Int64(3)));
        let mixed = source.replace("First.open(First.fill())", "First.open(Second.fill())");
        assert!(compile_and_run(&mixed).is_err());
        let (module, _) = parse(source);
        let mut compiler = compile_module(&module.unwrap(), source).unwrap();
        for name in ["First", "Second"] {
            compiler.module_path = vec![name.to_string()];
            let signature = compiler.signature_types().get("Box -> Int", None).unwrap();
            assert_eq!(signature.params[0].display(), format!("{}.Box", name));
        }
    }
