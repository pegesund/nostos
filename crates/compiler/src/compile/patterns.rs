//! Pattern matching and match expression compilation.
//!
//! Contains functions for compiling match expressions, pattern tests,
//! exhaustiveness checking, try/catch compilation, and pattern binding
//! type extraction.

use super::*;

impl Compiler {
    /// Compile a match expression.
    pub(super) fn compile_match(&mut self, scrutinee: &Expr, arms: &[MatchArm], is_tail: bool, line: usize) -> Result<Reg, CompileError> {
        // Get scrutinee type for exhaustiveness checking and type propagation
        // Prefer structural Type from HM inference, fall back to string
        let scrut_type_structural = self.inferred_expr_types.get(&scrutinee.span()).cloned();
        let scrut_type = self.expr_type_name(scrutinee);

        if let Some(ref ty) = scrut_type {
            self.check_match_exhaustiveness(ty, scrut_type_structural.as_ref(), arms, scrutinee.span())?;
        }

        let scrut_reg = self.compile_expr_tail(scrutinee, false)?;
        let dst = self.alloc_reg();
        let mut end_jumps = Vec::new();
        let mut last_arm_fail_jump: Option<usize> = None;
        // Jumps that need to go to the next arm (pattern fail or guard fail)
        let mut jumps_to_next_arm: Vec<usize> = Vec::new();

        for (i, arm) in arms.iter().enumerate() {
            let is_last = i == arms.len() - 1;

            // Patch any jumps from previous arm that should go to this arm
            let arm_start = self.chunk.code.len();
            for jump in jumps_to_next_arm.drain(..) {
                self.chunk.patch_jump(jump, arm_start);
            }

            // Save locals and local_types before processing arm (pattern bindings should be scoped to this arm)
            let saved_locals = self.locals.clone();
            let saved_local_types = self.local_types.clone();

            // Convert StringCons to List pattern if scrutinee is a list type
            // (StringCons is ambiguous: ["x" | rest] could match String or [String])
            let pattern_to_use;
            let is_list_scrutinee = scrut_type_structural.as_ref().map_or(false, |ty| matches!(ty, nostos_types::Type::List(_)));
            if is_list_scrutinee {
                if let Pattern::StringCons(nostos_syntax::ast::StringPattern::Cons(ref strings, ref tail_pat), span) = arm.pattern {
                    // Convert string literals to Pattern::String elements in a List cons
                    let head_patterns: Vec<Pattern> = strings.iter().map(|s| {
                        Pattern::String(s.clone(), span)
                    }).collect();
                    pattern_to_use = Pattern::List(
                        nostos_syntax::ast::ListPattern::Cons(head_patterns, Some(Box::new((**tail_pat).clone()))),
                        span,
                    );
                } else {
                    pattern_to_use = arm.pattern.clone();
                }
            } else {
                pattern_to_use = arm.pattern.clone();
            }

            // Try to match the pattern
            let (match_success, bindings) = self.compile_pattern_test(&pattern_to_use, scrut_reg)?;

            // If pattern fails, jump to next arm (or panic if last)
            let pattern_fail_jump = self.chunk.emit(Instruction::JumpIfFalse(match_success, 0), 0);

            // Bind pattern variables with type info from pattern
            for (name, reg, is_float) in bindings {
                self.locals.insert(name, LocalInfo { reg, is_float, mutable: false, is_cell: false, scope_depth: self.block_depth });
            }

            // Set types for pattern variables based on scrutinee type
            // Try structural type matching first (more reliable), fall back to string-based
            let mut binding_types = Vec::new();
            let used_structural = if let Some(scrut_ty) = self.inferred_expr_types.get(&scrutinee.span()) {
                let scrut_ty = scrut_ty.clone(); // Clone to avoid borrow issues
                self.extract_pattern_binding_types_structural(&arm.pattern, &scrut_ty, &mut binding_types)
            } else {
                false
            };
            if !used_structural {
                if let Some(ref ty) = scrut_type {
                    binding_types = self.extract_pattern_binding_types(&arm.pattern, ty);
                } else {
                    // Fallback: even without a known scrutinee type, try to extract
                    // binding types from variant patterns by looking up constructor
                    // field types directly. This is critical for stdlib functions where
                    // HM inference is skipped and parameters have no type annotations.
                    self.extract_variant_binding_types_from_constructor(&arm.pattern, &mut binding_types);
                }
            }
            for (var_name, var_type) in binding_types {
                self.local_types.insert(var_name, self.type_name_to_type(&var_type));
            }

            // Compile guard if present
            let guard_fail_jump = if let Some(guard) = &arm.guard {
                let guard_reg = self.compile_expr_tail(guard, false)?;
                Some(self.chunk.emit(Instruction::JumpIfFalse(guard_reg, 0), 0))
            } else {
                None
            };

            // Compile arm body - pass is_tail for tail calls, but always move result
            let body_reg = self.compile_expr_tail(&arm.body, is_tail)?;
            self.chunk.emit(Instruction::Move(dst, body_reg), 0);

            // After body, jump to end of match
            end_jumps.push(self.chunk.emit(Instruction::Jump(0), 0));

            // Handle jumps to next arm
            if is_last {
                // Last arm: pattern fail or guard fail should panic
                last_arm_fail_jump = Some(pattern_fail_jump);
                if let Some(guard_jump) = guard_fail_jump {
                    // For last arm with guard, need to also jump to panic on guard fail
                    // Patch pattern fail to same location as guard fail
                    jumps_to_next_arm.push(guard_jump);
                }
            } else {
                // Not last arm: pattern fail or guard fail should try next arm
                jumps_to_next_arm.push(pattern_fail_jump);
                if let Some(guard_jump) = guard_fail_jump {
                    jumps_to_next_arm.push(guard_jump);
                }
            }

            // Restore locals and local_types after arm (pattern bindings shouldn't leak to next arm)
            self.locals = saved_locals;
            self.local_types = saved_local_types;
        }

        // Patch remaining jumps (from last arm failures) to panic location
        let panic_location = self.chunk.code.len();
        for jump in jumps_to_next_arm.drain(..) {
            self.chunk.patch_jump(jump, panic_location);
        }

        // If last arm failed, emit panic for non-exhaustive match
        if let Some(fail_jump) = last_arm_fail_jump {
            self.chunk.patch_jump(fail_jump, self.chunk.code.len());
            let msg_idx = self.chunk.add_constant(Value::String(Arc::new("Non-exhaustive match: no pattern matched".to_string())));
            let msg_reg = self.alloc_reg();
            self.chunk.emit(Instruction::LoadConst(msg_reg, msg_idx), line);
            self.chunk.emit(Instruction::Panic(msg_reg), line);
        }

        // Patch all end jumps
        let end_target = self.chunk.code.len();
        for jump in end_jumps {
            self.chunk.patch_jump(jump, end_target);
        }

        Ok(dst)
    }

    /// Extract binding types from variant patterns by looking up constructor field types
    /// directly, without requiring the scrutinee type to be known.
    /// This handles the case where a match is inside an if/else chain in a function
    /// without type annotations (e.g., stdlib functions where HM inference is skipped).
    fn extract_variant_binding_types_from_constructor(&self, pattern: &Pattern, result: &mut Vec<(String, String)>) {
        use nostos_syntax::ast::VariantPatternFields;
        match pattern {
            Pattern::Variant(ctor_ident, fields, _) => {
                let ctor_name = &ctor_ident.node;
                if let VariantPatternFields::Positional(patterns) = fields {
                    // Look up the constructor in all known types to find field types
                    for (_ty_name, info) in &self.types {
                        if let crate::TypeInfoKind::Variant { constructors } = &info.kind {
                            if let Some((_, field_types)) = constructors.iter().find(|(name, _)| name == ctor_name) {
                                for (i, pat) in patterns.iter().enumerate() {
                                    if let Some(raw_field_ty) = field_types.get_type(i) {
                                        // Recurse into sub-patterns with the field type
                                        self.extract_pattern_binding_types_inner(pat, &raw_field_ty, result);
                                    }
                                }
                                return;
                            }
                        }
                    }
                }
            }
            // For non-variant patterns, we can't determine types without the scrutinee type
            _ => {}
        }
    }

    /// Extract type bindings for pattern variables given the scrutinee type.
    /// For example, pattern `(a, _)` with type `(Int, Int)` returns `[("a", "Int")]`
    pub(super) fn extract_pattern_binding_types(&self, pattern: &Pattern, scrut_type: &str) -> Vec<(String, String)> {
        let mut result = Vec::new();
        self.extract_pattern_binding_types_inner(pattern, scrut_type, &mut result);
        result
    }

    pub(super) fn extract_pattern_binding_types_inner(&self, pattern: &Pattern, ty: &str, result: &mut Vec<(String, String)>) {
        match pattern {
            Pattern::Var(ident) => {
                // Bind variable to the type
                if !ty.is_empty() && ty != "Tuple" {
                    let ty = self.outer_type_params.get(ty).map_or(ty, |letter| letter);
                    result.push((ident.node.clone(), ty.to_string()));
                }
            }
            Pattern::Tuple(pats, _) => {
                // Parse tuple type: "(Int, Int)" -> ["Int", "Int"]
                if ty.starts_with('(') && ty.ends_with(')') {
                    let inner = &ty[1..ty.len() - 1];
                    let elem_types = Self::split_type_args(inner);
                    for (i, pat) in pats.iter().enumerate() {
                        if i < elem_types.len() {
                            self.extract_pattern_binding_types_inner(pat, &elem_types[i], result);
                        }
                    }
                }
            }
            Pattern::Wildcard(_) => {
                // Wildcards don't bind anything
            }
            // Literal patterns don't bind anything
            Pattern::Int(_, _) | Pattern::Int8(_, _) | Pattern::Int16(_, _) | Pattern::Int32(_, _) |
            Pattern::UInt8(_, _) | Pattern::UInt16(_, _) | Pattern::UInt32(_, _) | Pattern::UInt64(_, _) |
            Pattern::BigInt(_, _) | Pattern::Float(_, _) | Pattern::Float32(_, _) | Pattern::Decimal(_, _) |
            Pattern::String(_, _) | Pattern::Char(_, _) | Pattern::Bool(_, _) | Pattern::Unit(_) => {
                // Literals don't bind anything
            }
            Pattern::Variant(ctor_ident, fields, _) => {
                // For variants, look up the constructor to get field types, then substitute
                // type parameters with concrete type args from the scrutinee type.
                // E.g., for type Outcome[a] = Success(a) | Failure(String):
                //   matching Outcome[Int] against Failure(m) -> m has type String (not Int)
                //   matching Outcome[Int] against Success(v) -> v has type Int (from param a)
                if let VariantPatternFields::Positional(patterns) = fields {
                    if !patterns.is_empty() {
                        // Extract type arguments from the scrutinee type string
                        let type_args: Vec<String> = if let Some(bracket_pos) = ty.find('[') {
                            if ty.ends_with(']') {
                                let inner = &ty[bracket_pos + 1..ty.len() - 1];
                                Self::split_type_args(inner)
                            } else {
                                vec![]
                            }
                        } else {
                            vec![]
                        };

                        // Look up the constructor to get its raw field types
                        let ctor_name = &ctor_ident.node;
                        let mut type_names_sorted: Vec<_> = self.types.keys().collect();
                        type_names_sorted.sort();
                        for ty_name in type_names_sorted {
                            if let Some(info) = self.types.get(ty_name) {
                                if let TypeInfoKind::Variant { constructors } = &info.kind {
                                    if let Some((_, field_types)) = constructors.iter().find(|(name, _)| name == ctor_name) {
                                        // Build a type param -> type arg substitution map
                                        // Get type params from type_defs if available, fallback to TypeInfo
                                        let base_type_name = if ty.contains('[') {
                                            &ty[..ty.find('[').unwrap()]
                                        } else {
                                            ty
                                        };
                                        let type_param_names: Vec<String> = self.type_defs.get(base_type_name)
                                            .or_else(|| self.type_defs.get(ty_name))
                                            .map(|td| td.type_params.iter().map(|tp| tp.name.node.clone()).collect())
                                            .unwrap_or_else(|| {
                                                // Fallback: use type_param_names from TypeInfo (populated from cache)
                                                info.type_param_names.clone()
                                            });

                                        for (i, pat) in patterns.iter().enumerate() {
                                            if let Some(raw_field_ty) = field_types.get_type(i) {
                                                // Substitute type parameters in the field type
                                                let resolved_field_ty = if !type_args.is_empty() && !type_param_names.is_empty() {
                                                    let mut resolved = raw_field_ty.clone();
                                                    for (param_name, arg_val) in type_param_names.iter().zip(type_args.iter()) {
                                                        // Use word-boundary-aware substitution to avoid corrupting
                                                        // type names that contain the param letter (e.g., "Map" contains "a")
                                                        resolved = Self::substitute_single_type_param(&resolved, param_name, arg_val);
                                                    }
                                                    resolved
                                                } else {
                                                    raw_field_ty.clone()
                                                };
                                                self.extract_pattern_binding_types_inner(pat, &resolved_field_ty, result);
                                            }
                                        }
                                        return;
                                    }
                                }
                            }
                        }

                        // Fallback: if constructor not found in self.types, use type args directly
                        // (this handles cases where type info isn't available)
                        if type_args.len() == 1 && patterns.len() == 1 {
                            self.extract_pattern_binding_types_inner(&patterns[0], &type_args[0], result);
                            return;
                        }
                    }
                }
            }
            Pattern::Record(fields, _) => {
                // For record patterns, we'd need field type info
                for field in fields {
                    match field {
                        RecordPatternField::Named(_, pat) => {
                            self.extract_pattern_binding_types_inner(pat, "", result);
                        }
                        RecordPatternField::Punned(ident) => {
                            // Punned binding - we don't know the field type
                            result.push((ident.node.clone(), String::new()));
                        }
                        RecordPatternField::Rest(_) => {}
                    }
                }
            }
            Pattern::List(list_pat, _) => {
                // For list patterns, extract element type from List[T]
                let elem_type = if ty.starts_with("List[") && ty.ends_with(']') {
                    ty[5..ty.len() - 1].to_string()
                } else {
                    String::new()
                };
                match list_pat {
                    ListPattern::Empty => {}
                    ListPattern::Cons(head_pats, tail) => {
                        for pat in head_pats {
                            self.extract_pattern_binding_types_inner(pat, &elem_type, result);
                        }
                        if let Some(tail_pat) = tail {
                            // Tail has the same type as the whole list
                            self.extract_pattern_binding_types_inner(tail_pat, ty, result);
                        }
                    }
                }
            }
            Pattern::Map(_, _) | Pattern::Or(_, _) | Pattern::Pin(_, _) |
            Pattern::Set(_, _) | Pattern::StringCons(_, _) | Pattern::Range(_, _, _, _) => {
                // Not handling these for now
            }
            Pattern::TypeAnnotated(inner, _, _) => {
                self.extract_pattern_binding_types_inner(inner, ty, result);
            }
        }
    }

    /// Extract type bindings using structural Type matching (more reliable than string parsing).
    /// Returns true if structural matching succeeded, false if we should fall back to string-based.
    pub(super) fn extract_pattern_binding_types_structural(&self, pattern: &Pattern, ty: &nostos_types::Type, result: &mut Vec<(String, String)>) -> bool {
        use nostos_types::Type;

        // Only proceed if the type is fully resolved (no type variables or params)
        if !self.is_type_structurally_resolved(ty) {
            return false;
        }

        match pattern {
            Pattern::Var(ident) => {
                let ty_str = ty.display();
                // Skip empty or generic "Tuple" type names
                if !ty_str.is_empty() && !matches!(ty, Type::Tuple(_) if ty_str == "Tuple") {
                    result.push((ident.node.clone(), ty_str));
                }
                true
            }
            Pattern::Tuple(pats, _) => {
                if let Type::Tuple(elem_types) = ty {
                    for (i, pat) in pats.iter().enumerate() {
                        if i < elem_types.len() {
                            // Recursively extract, but fall back to string if structural fails
                            if !self.extract_pattern_binding_types_structural(pat, &elem_types[i], result) {
                                self.extract_pattern_binding_types_inner(pat, &elem_types[i].display(), result);
                            }
                        }
                    }
                    true
                } else {
                    false
                }
            }
            Pattern::Wildcard(_) => true,
            // Literal patterns don't bind anything
            Pattern::Int(_, _) | Pattern::Int8(_, _) | Pattern::Int16(_, _) | Pattern::Int32(_, _) |
            Pattern::UInt8(_, _) | Pattern::UInt16(_, _) | Pattern::UInt32(_, _) | Pattern::UInt64(_, _) |
            Pattern::BigInt(_, _) | Pattern::Float(_, _) | Pattern::Float32(_, _) | Pattern::Decimal(_, _) |
            Pattern::String(_, _) | Pattern::Char(_, _) | Pattern::Bool(_, _) | Pattern::Unit(_) => true,
            Pattern::List(list_pat, _) => {
                if let Type::List(elem_ty) = ty {
                    match list_pat {
                        ListPattern::Empty => {}
                        ListPattern::Cons(head_pats, tail) => {
                            for pat in head_pats {
                                if !self.extract_pattern_binding_types_structural(pat, elem_ty, result) {
                                    self.extract_pattern_binding_types_inner(pat, &elem_ty.display(), result);
                                }
                            }
                            if let Some(tail_pat) = tail {
                                // Tail has the same type as the whole list
                                if !self.extract_pattern_binding_types_structural(tail_pat, ty, result) {
                                    self.extract_pattern_binding_types_inner(tail_pat, &ty.display(), result);
                                }
                            }
                        }
                    }
                    true
                } else {
                    false
                }
            }
            Pattern::Variant(ctor_ident, fields, _) => {
                // For Named types with type arguments, look up the constructor to get
                // actual field types rather than assuming type args map to field types.
                // E.g., Outcome[Int] = Success(a) | Failure(String) - for Failure(m),
                // m should be String (not Int from the type arg).
                if let Type::Named { name, args } = ty {
                    if let VariantPatternFields::Positional(patterns) = fields {
                        let ctor_name = &ctor_ident.node;
                        // Try to look up constructor field types and substitute type params
                        let base_name = name.as_str();
                        let mut found = false;
                        let mut type_names_sorted: Vec<_> = self.types.keys().collect();
                        type_names_sorted.sort();
                        for ty_name in &type_names_sorted {
                            if let Some(info) = self.types.get(*ty_name) {
                                if let TypeInfoKind::Variant { constructors } = &info.kind {
                                    if let Some((_, field_types)) = constructors.iter().find(|(n, _)| n == ctor_name) {
                                        // Get type parameter names from type_defs, falling back to TypeInfo
                                        let type_param_names: Vec<String> = self.type_defs.get(base_name)
                                            .or_else(|| self.type_defs.get(*ty_name))
                                            .map(|td| td.type_params.iter().map(|tp| tp.name.node.clone()).collect())
                                            .unwrap_or_else(|| {
                                                // Fallback: use type_param_names from TypeInfo (populated from cache)
                                                info.type_param_names.clone()
                                            });

                                        for (i, pat) in patterns.iter().enumerate() {
                                            if let Some(raw_field_ty) = field_types.get_type(i) {
                                                // Check if the raw field type is a type parameter
                                                let param_idx = type_param_names.iter().position(|p| p == raw_field_ty);
                                                if let Some(idx) = param_idx {
                                                    // Field type is a type parameter - use the corresponding type arg
                                                    if idx < args.len() {
                                                        if !self.extract_pattern_binding_types_structural(pat, &args[idx], result) {
                                                            self.extract_pattern_binding_types_inner(pat, &args[idx].display(), result);
                                                        }
                                                    }
                                                } else {
                                                    // Field type is concrete (e.g., String) - use as-is
                                                    self.extract_pattern_binding_types_inner(pat, raw_field_ty, result);
                                                }
                                            }
                                        }
                                        found = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if found {
                            return true;
                        }

                        // Fallback: if constructor not found, use type args directly
                        // (original behavior for simple cases)
                        if args.len() == 1 && patterns.len() == 1 {
                            if !self.extract_pattern_binding_types_structural(&patterns[0], &args[0], result) {
                                self.extract_pattern_binding_types_inner(&patterns[0], &args[0].display(), result);
                            }
                            return true;
                        }
                    }
                }
                // Fall back to string-based for complex variant patterns
                false
            }
            // For other patterns, fall back to string-based
            _ => false,
        }
    }

    /// Check if match arms exhaustively cover all cases of a type.
    /// Returns Ok(()) if exhaustive, Err with missing patterns otherwise.
    /// Uses structural Type when available for more reliable checking.
    pub(super) fn check_match_exhaustiveness(&self, scrut_type: &str, scrut_type_structural: Option<&nostos_types::Type>, arms: &[MatchArm], span: Span) -> Result<(), CompileError> {
        // Check for wildcard or variable pattern (catches all).
        // A guarded arm never counts: the guard can fail at runtime.
        for arm in arms {
            if arm.guard.is_none() && self.pattern_is_catch_all(&arm.pattern) {
                return Ok(());
            }
        }

        // Check for Bool type
        if scrut_type == "Bool" {
            let has_true = arms.iter().any(|arm|
                arm.guard.is_none() && self.pattern_covers_bool(&arm.pattern, true));
            let has_false = arms.iter().any(|arm|
                arm.guard.is_none() && self.pattern_covers_bool(&arm.pattern, false));

            if !has_true || !has_false {
                let mut missing = Vec::new();
                if !has_true { missing.push("true".to_string()); }
                if !has_false { missing.push("false".to_string()); }
                return Err(CompileError::TypeError {
                    message: format!("non-exhaustive patterns: {} not covered", missing.join(", ")),
                    span,
                });
            }
            return Ok(());
        }

        // Helper to extract variant names from a pattern (including inside Or patterns)
        fn extract_variant_names<'a>(pattern: &'a Pattern, names: &mut Vec<&'a str>) {
            match pattern {
                Pattern::Variant(ident, _, _) => names.push(ident.node.as_str()),
                Pattern::Or(patterns, _) => {
                    for p in patterns {
                        extract_variant_names(p, names);
                    }
                }
                _ => {}
            }
        }

        // Check for variant types
        if let Some(type_info) = self.types.get(scrut_type) {
            if let TypeInfoKind::Variant { constructors } = &type_info.kind {
                let all_ctors: std::collections::HashSet<&str> = constructors
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect();

                let mut covered_names = Vec::new();
                for arm in arms {
                    extract_variant_names(&arm.pattern, &mut covered_names);
                }
                // Resolve import aliases: if a pattern uses `R` which is an alias
                // for `defs.Red`, resolve it to `Red` so exhaustiveness check works.
                let resolved_names: Vec<String> = covered_names.into_iter().map(|name| {
                    if let Some(qualified) = self.imports.get(name) {
                        // Extract the last component: "defs.Red" -> "Red"
                        qualified.rsplit('.').next().unwrap_or(qualified).to_string()
                    } else {
                        name.to_string()
                    }
                }).collect();
                let covered_ctors: std::collections::HashSet<&str> = resolved_names.iter().map(|s| s.as_str()).collect();

                let missing: Vec<String> = all_ctors
                    .difference(&covered_ctors)
                    .map(|s| s.to_string())
                    .collect();

                if !missing.is_empty() {
                    return Err(CompileError::TypeError {
                        message: format!("non-exhaustive patterns: `{}` not covered", missing.join("`, `")),
                        span,
                    });
                }
            }
        }

        // Check for Option type (special case - very common)
        // Use structural type first, fall back to string matching
        let is_option = scrut_type_structural.map(|ty| self.as_option_type(ty).is_some()).unwrap_or(false)
            || scrut_type.starts_with("Option[") || scrut_type == "Option";
        if is_option {
            let has_some = arms.iter().any(|arm|
                arm.guard.is_none() && self.pattern_covers_variant(&arm.pattern, "Some"));
            let has_none = arms.iter().any(|arm|
                arm.guard.is_none() && self.pattern_covers_variant(&arm.pattern, "None"));

            if !has_some || !has_none {
                let mut missing = Vec::new();
                if !has_some { missing.push("Some(_)".to_string()); }
                if !has_none { missing.push("None".to_string()); }
                return Err(CompileError::TypeError {
                    message: format!("non-exhaustive patterns: `{}` not covered", missing.join("`, `")),
                    span,
                });
            }
        }

        // Check for Result type (special case - very common)
        // Use structural type first, fall back to string matching
        let is_result = scrut_type_structural.map(|ty| self.as_result_type(ty).is_some()).unwrap_or(false)
            || scrut_type.starts_with("Result[") || scrut_type == "Result";
        if is_result {
            let has_ok = arms.iter().any(|arm|
                arm.guard.is_none() && self.pattern_covers_variant(&arm.pattern, "Ok"));
            let has_err = arms.iter().any(|arm|
                arm.guard.is_none() && self.pattern_covers_variant(&arm.pattern, "Err"));

            if !has_ok || !has_err {
                let mut missing = Vec::new();
                if !has_ok { missing.push("Ok(_)".to_string()); }
                if !has_err { missing.push("Err(_)".to_string()); }
                return Err(CompileError::TypeError {
                    message: format!("non-exhaustive patterns: `{}` not covered", missing.join("`, `")),
                    span,
                });
            }
        }

        // For other types (Int, String, List, etc.), we can't check exhaustiveness
        // without a wildcard pattern - but we don't error here because these types
        // have infinite values
        Ok(())
    }

    /// Check if a pattern catches all values (wildcard or variable binding).
    /// A variable that names an existing immutable local is a PIN (equality
    /// test), which can fail, so it is NOT a catch-all; a mutable local is
    /// rebound by the match and still catches everything.
    pub(super) fn pattern_is_catch_all(&self, pattern: &Pattern) -> bool {
        match pattern {
            Pattern::Wildcard(_) => true,
            Pattern::Var(ident) => match self.locals.get(&ident.node) {
                Some(info) => info.mutable,
                None => !self.outer_immutable_locals.contains(&ident.node),
            },
            Pattern::Or(patterns, _) => patterns.iter().any(|p| self.pattern_is_catch_all(p)),
            Pattern::TypeAnnotated(inner, _, _) => self.pattern_is_catch_all(inner),
            _ => false,
        }
    }

    /// Does this pattern cover the given variant constructor? Pin-aware: a
    /// variable naming an existing immutable local is an equality test, not a
    /// catch-all.
    fn pattern_covers_variant(&self, pattern: &Pattern, variant_name: &str) -> bool {
        match pattern {
            Pattern::Variant(ident, _, _) => ident.node == variant_name,
            Pattern::Or(patterns, _) => patterns.iter().any(|p| self.pattern_covers_variant(p, variant_name)),
            Pattern::Wildcard(_) => true,
            Pattern::Var(ident) => match self.locals.get(&ident.node) {
                Some(info) => info.mutable,
                None => !self.outer_immutable_locals.contains(&ident.node),
            },
            _ => false,
        }
    }

    /// Does this pattern cover the given Bool value? Pin-aware like
    /// pattern_covers_variant.
    fn pattern_covers_bool(&self, pattern: &Pattern, target: bool) -> bool {
        match pattern {
            Pattern::Bool(b, _) => *b == target,
            Pattern::Or(patterns, _) => patterns.iter().any(|p| self.pattern_covers_bool(p, target)),
            Pattern::Wildcard(_) => true,
            Pattern::Var(ident) => match self.locals.get(&ident.node) {
                Some(info) => info.mutable,
                None => !self.outer_immutable_locals.contains(&ident.node),
            },
            _ => false,
        }
    }

    /// Compile a try/catch/finally expression.
    pub(super) fn compile_try(
        &mut self,
        try_expr: &Expr,
        catch_arms: &[MatchArm],
        finally_expr: Option<&Expr>,
        is_tail: bool,
    ) -> Result<Reg, CompileError> {
        let dst = self.alloc_reg();

        // For finally blocks, we need a flag to track if we should rethrow after finally
        // This only adds overhead when finally exists
        let rethrow_flag = if finally_expr.is_some() {
            let flag = self.alloc_reg();
            // Initialize to false - no rethrow pending
            let false_idx = self.chunk.add_constant(Value::Bool(false));
            self.chunk.emit(Instruction::LoadConst(flag, false_idx), 0);
            Some(flag)
        } else {
            None
        };

        // 1. Push exception handler - offset will be patched later
        let handler_idx = self.chunk.emit(Instruction::PushHandler(0), 0);

        // Track this try syntactically: break/continue/return compiled inside
        // the body must pop the live handler and run the finally block.
        self.try_scopes.push(crate::compile::TryScopeInfo {
            handler_active: true,
            finally: finally_expr.cloned(),
        });

        // 2. Compile the try body
        let try_result = match self.compile_expr_tail(try_expr, false) {
            Ok(r) => r,
            Err(e) => {
                self.try_scopes.pop();
                return Err(e);
            }
        };
        self.chunk.emit(Instruction::Move(dst, try_result), 0);

        // 3. Pop the handler (success path)
        self.chunk.emit(Instruction::PopHandler, 0);
        // Catch arms and finally run with the handler already popped.
        if let Some(scope) = self.try_scopes.last_mut() {
            scope.handler_active = false;
        }

        // 4. Jump past the catch block (success path)
        let skip_catch_jump = self.chunk.emit(Instruction::Jump(0), 0);

        // 5. CATCH BLOCK START - patch the handler to jump here
        let catch_start = self.chunk.code.len();
        self.chunk.patch_jump(handler_idx, catch_start);

        // 6. Get the exception value
        let exc_reg = self.alloc_reg();
        self.chunk.emit(Instruction::GetException(exc_reg), 0);

        // 7. Pattern match on the exception (similar to compile_match)
        // We need to track jumps to re-throw if no pattern matches
        let mut end_jumps = Vec::new();
        let mut rethrow_jumps = Vec::new();

        for (i, arm) in catch_arms.iter().enumerate() {
            let is_last = i == catch_arms.len() - 1;

            // Save locals and local_types before processing arm (pattern bindings should be scoped to this arm)
            let saved_locals = self.locals.clone();
            let saved_local_types = self.local_types.clone();

            // Try to match the pattern
            let (match_success, bindings) = self.compile_pattern_test(&arm.pattern, exc_reg)?;

            // Always emit JumpIfFalse, even for last arm (to handle no-match case)
            let next_arm_jump = self.chunk.emit(Instruction::JumpIfFalse(match_success, 0), 0);

            // Bind pattern variables with type info from the pattern.
            // A constructor pattern (Boom(n) -> ...) gives its bindings their
            // real field types. A bare variable catching the WHOLE exception
            // stays untyped: the thrown value can be anything (runtime panics
            // are Strings, user throws carry user types), so method calls on
            // it go through runtime dispatch, which picks String natives and
            // trait impls by the actual value.
            // Note: comparison guards (e.g., `when n > 100`) are handled in
            // compile_binop with generic instructions when types are unknown,
            // so Int exception comparison keeps working.
            let mut ctor_binding_types: Vec<(String, String)> = Vec::new();
            self.extract_variant_binding_types_from_constructor(&arm.pattern, &mut ctor_binding_types);
            for (name, reg, is_float) in bindings {
                self.locals.insert(name.clone(), LocalInfo { reg, is_float, mutable: false, is_cell: false, scope_depth: self.block_depth });
                if let Some((_, ty)) = ctor_binding_types.iter().find(|(n, _)| *n == name) {
                    self.local_types.insert(name, self.type_name_to_type(ty));
                }
            }

            // Compile guard if present
            let mut guard_fail_jump: Option<usize> = None;
            if let Some(guard) = &arm.guard {
                let guard_reg = self.compile_expr_tail(guard, false)?;
                // If guard fails, jump to next arm (for non-last) or rethrow (for last arm)
                let guard_jump = self.chunk.emit(Instruction::JumpIfFalse(guard_reg, 0), 0);
                if is_last {
                    rethrow_jumps.push(guard_jump);
                } else {
                    // Will be patched to point to next arm's start (same as next_arm_jump target)
                    guard_fail_jump = Some(guard_jump);
                }
            }

            // Compile catch arm body
            let body_reg = self.compile_expr_tail(&arm.body, is_tail && finally_expr.is_none())?;
            self.chunk.emit(Instruction::Move(dst, body_reg), 0);

            // Jump to end (skip other arms and rethrow)
            end_jumps.push(self.chunk.emit(Instruction::Jump(0), 0));

            // Patch jump to next arm (or rethrow block for last arm)
            if is_last {
                rethrow_jumps.push(next_arm_jump);
            } else {
                let next_target = self.chunk.code.len();
                self.chunk.patch_jump(next_arm_jump, next_target);
                // Also patch guard fail to the same location (next arm's pattern test)
                if let Some(guard_jump) = guard_fail_jump {
                    self.chunk.patch_jump(guard_jump, next_target);
                }
            }

            // Restore locals and local_types after arm (pattern bindings shouldn't leak to next arm or subsequent code)
            self.locals = saved_locals;
            self.local_types = saved_local_types;
        }

        // 7.5 Re-throw block: if no pattern matched, handle rethrow
        let rethrow_start = self.chunk.code.len();
        for jump in rethrow_jumps {
            self.chunk.patch_jump(jump, rethrow_start);
        }

        if let Some(flag) = rethrow_flag {
            // With finally: set flag to true and jump to finally, then rethrow after
            let true_idx = self.chunk.add_constant(Value::Bool(true));
            self.chunk.emit(Instruction::LoadConst(flag, true_idx), 0);
            // Fall through to after_catch where finally is compiled
        } else {
            // No finally: rethrow immediately
            self.chunk.emit(Instruction::Throw(exc_reg), 0);
        }

        // 8. Patch all end jumps from catch arms
        let after_catch = self.chunk.code.len();
        for jump in end_jumps {
            self.chunk.patch_jump(jump, after_catch);
        }

        // 9. Patch the skip_catch_jump to land here
        self.chunk.patch_jump(skip_catch_jump, after_catch);

        // 10. Compile finally block if present
        if let Some(finally) = finally_expr {
            // Finally is executed for both success and exception paths
            // Its result is discarded; the try/catch result is preserved in dst
            self.compile_expr_tail(finally, false)?;

            // After finally, check if we need to rethrow
            if let Some(flag) = rethrow_flag {
                let done_jump = self.chunk.emit(Instruction::JumpIfFalse(flag, 0), 0);
                // Rethrow the preserved exception
                self.chunk.emit(Instruction::Throw(exc_reg), 0);
                // Patch done_jump to here (normal exit)
                let done_target = self.chunk.code.len();
                self.chunk.patch_jump(done_jump, done_target);
            }
        }

        self.try_scopes.pop();

        Ok(dst)
    }

    /// Compile error propagation: expr?
    /// If expr throws, re-throw the exception. Otherwise return its value.
    pub(super) fn compile_try_propagate(&mut self, inner_expr: &Expr) -> Result<Reg, CompileError> {
        let dst = self.alloc_reg();

        // 1. Push exception handler
        let handler_idx = self.chunk.emit(Instruction::PushHandler(0), 0);

        // 2. Compile the inner expression
        let result = self.compile_expr_tail(inner_expr, false)?;
        self.chunk.emit(Instruction::Move(dst, result), 0);

        // 3. Pop handler on success
        self.chunk.emit(Instruction::PopHandler, 0);

        // 4. Jump past the re-throw
        let skip_rethrow_jump = self.chunk.emit(Instruction::Jump(0), 0);

        // 5. RE-THROW BLOCK - patch handler to jump here
        let rethrow_start = self.chunk.code.len();
        self.chunk.patch_jump(handler_idx, rethrow_start);

        // 6. Get exception and re-throw it
        let exc_reg = self.alloc_reg();
        self.chunk.emit(Instruction::GetException(exc_reg), 0);
        self.chunk.emit(Instruction::Throw(exc_reg), 0);

        // 7. Patch skip_rethrow_jump to land here
        let after_rethrow = self.chunk.code.len();
        self.chunk.patch_jump(skip_rethrow_jump, after_rethrow);

        Ok(dst)
    }

    /// Compile a pattern test and return (success_reg, bindings).
    /// Bindings are (name, reg, is_float) tuples.
    #[allow(unreachable_patterns)]
    pub(super) fn compile_pattern_test(&mut self, pattern: &Pattern, scrut_reg: Reg) -> Result<(Reg, Vec<(String, Reg, bool)>), CompileError> {
        let success_reg = self.alloc_reg();
        let mut bindings: Vec<(String, Reg, bool)> = Vec::new();

        match pattern {
            Pattern::Wildcard(_) => {
                self.chunk.emit(Instruction::LoadTrue(success_reg), 0);
            }
            Pattern::Var(ident) => {
                // Check if variable already exists as immutable binding
                if let Some(existing_info) = self.locals.get(&ident.node).copied() {
                    if !existing_info.mutable {
                        // Immutable variable: use as constraint (test equality)
                        self.chunk.emit(Instruction::Eq(success_reg, scrut_reg, existing_info.reg), 0);
                    } else {
                        // Mutable variable: rebind it
                        self.chunk.emit(Instruction::LoadTrue(success_reg), 0);
                        self.chunk.emit(Instruction::Move(existing_info.reg, scrut_reg), 0);
                    }
                } else if self.outer_immutable_locals.contains(&ident.node)
                    && !self.capture_cells.contains(&ident.node)
                    && self.capture_indices.contains_key(&ident.node)
                {
                    // An outer frame's immutable binding, captured by this
                    // lambda: the same PIN (equality test) it would be in the
                    // defining frame, not a silent rebinding.
                    let capture_idx = self.capture_indices[&ident.node];
                    let cap_reg = self.alloc_reg();
                    self.chunk.emit(Instruction::GetCapture(cap_reg, capture_idx), 0);
                    self.chunk.emit(Instruction::Eq(success_reg, scrut_reg, cap_reg), 0);
                } else {
                    // New variable: create binding
                    self.chunk.emit(Instruction::LoadTrue(success_reg), 0);
                    let var_reg = self.alloc_reg();
                    self.chunk.emit(Instruction::Move(var_reg, scrut_reg), 0);
                    // Type unknown for plain var pattern, will be updated by variant context
                    bindings.push((ident.node.clone(), var_reg, false));
                }
            }
            Pattern::Unit(_) => {
                self.chunk.emit(Instruction::TestUnit(success_reg, scrut_reg), 0);
            }
            Pattern::Int(n, _) => {
                let const_idx = self.chunk.add_constant(Value::Int64(*n));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::Int8(n, _) => {
                let const_idx = self.chunk.add_constant(Value::Int8(*n));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::Int16(n, _) => {
                let const_idx = self.chunk.add_constant(Value::Int16(*n));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::Int32(n, _) => {
                let const_idx = self.chunk.add_constant(Value::Int32(*n));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::UInt8(n, _) => {
                let const_idx = self.chunk.add_constant(Value::UInt8(*n));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::UInt16(n, _) => {
                let const_idx = self.chunk.add_constant(Value::UInt16(*n));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::UInt32(n, _) => {
                let const_idx = self.chunk.add_constant(Value::UInt32(*n));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::UInt64(n, _) => {
                let const_idx = self.chunk.add_constant(Value::UInt64(*n));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::Float(f, _) => {
                let const_idx = self.chunk.add_constant(Value::Float64(*f));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::Float32(f, _) => {
                let const_idx = self.chunk.add_constant(Value::Float32(*f));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::BigInt(s, _) => {
                use num_bigint::BigInt;
                let big = s.parse::<BigInt>().unwrap_or_default();
                let const_idx = self.chunk.add_constant(Value::BigInt(Arc::new(big)));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::Decimal(s, _) => {
                use rust_decimal::Decimal;
                let dec = s.parse::<Decimal>().unwrap_or_default();
                let const_idx = self.chunk.add_constant(Value::Decimal(dec));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::Char(c, _) => {
                let const_idx = self.chunk.add_constant(Value::Char(*c));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::Bool(b, _) => {
                let const_idx = self.chunk.add_constant(Value::Bool(*b));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::String(s, _) => {
                let const_idx = self.chunk.add_constant(Value::String(Arc::new(s.clone())));
                self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
            }
            Pattern::Variant(ctor, fields, _) => {
                // Resolve constructor name through imports (handles aliases like JInt -> stdlib.json.Integer)
                let resolved_ctor = self.resolve_name(&ctor.node);
                // A capitalized unit pattern that names a compile-time constant
                // (and no constructor) matches by equality, like a literal.
                if matches!(fields, VariantPatternFields::Unit)
                    && !self.known_constructors.contains(&resolved_ctor)
                    && !self.known_constructors.contains(&ctor.node)
                {
                    let const_info = self.constants.get(&resolved_ctor)
                        .or_else(|| self.constants.get(&ctor.node))
                        .cloned();
                    if let Some(const_info) = const_info {
                        if let Some(value) = Self::const_value_to_vm_value(&const_info.value) {
                            let const_idx = self.chunk.add_constant(value);
                            self.chunk.emit(Instruction::TestConst(success_reg, scrut_reg, const_idx), 0);
                            return Ok((success_reg, bindings));
                        }
                    }
                }
                // Store constructor name in constants for exact string matching
                // Use local constructor name (without module path) to match how variants are created
                // Variants are created with local tags, so patterns must also use local tags
                let local_ctor = resolved_ctor.rsplit('.').next().unwrap_or(&resolved_ctor).to_string();
                let ctor_idx = self.chunk.add_constant(Value::String(Arc::new(local_ctor.clone())));
                self.chunk.emit(Instruction::TestTag(success_reg, scrut_reg, ctor_idx), 0);

                // Look up field types for this constructor - try both qualified and local names
                let qualified_ctor = self.qualify_name(&resolved_ctor);
                let field_types = {
                    let qt = self.get_constructor_field_types(&qualified_ctor);
                    if !qt.is_empty() { qt } else { self.get_constructor_field_types(&local_ctor) }
                };

                // Extract and bind fields - only if tag matches (guard with conditional jump)
                match fields {
                    VariantPatternFields::Unit => {}
                    VariantPatternFields::Positional(patterns) => {
                        // Jump past field extraction if tag doesn't match
                        let skip_jump = self.chunk.emit(Instruction::JumpIfFalse(success_reg, 0), 0);

                        for (i, pat) in patterns.iter().enumerate() {
                            let field_reg = self.alloc_reg();
                            self.chunk.emit(Instruction::GetVariantField(field_reg, scrut_reg, i as u8), 0);
                            let (sub_success, mut sub_bindings) = self.compile_pattern_test(pat, field_reg)?;
                            // AND the sub-pattern's success with our overall success
                            self.chunk.emit(Instruction::And(success_reg, success_reg, sub_success), 0);

                            // Update type info based on constructor's field type
                            let is_float = field_types.get(i)
                                .map(|t| matches!(t.as_str(), "Float" | "Float32" | "Float64"))
                                .unwrap_or(false);
                            for binding in &mut sub_bindings {
                                binding.2 = is_float;
                            }
                            // Add bindings to self.locals so subsequent sub-patterns can pin against them
                            for (name, reg, is_float) in &sub_bindings {
                                self.locals.insert(name.clone(), LocalInfo { reg: *reg, is_float: *is_float, mutable: false, is_cell: false, scope_depth: self.block_depth });
                            }
                            bindings.append(&mut sub_bindings);
                        }

                        // Patch the skip jump to land here
                        let after_extract = self.chunk.code.len();
                        self.chunk.patch_jump(skip_jump, after_extract);
                    }
                    VariantPatternFields::Named(nfields) => {
                        // Jump past field extraction if tag doesn't match
                        let skip_jump = self.chunk.emit(Instruction::JumpIfFalse(success_reg, 0), 0);

                        // Get field names from type definition to map names to indices
                        let ctor_field_names = {
                            let qn = self.get_constructor_field_names(&qualified_ctor);
                            if !qn.is_empty() { qn } else { self.get_constructor_field_names(&local_ctor) }
                        };
                        // Build name -> index map
                        let name_to_idx: std::collections::HashMap<&str, usize> = ctor_field_names
                            .iter()
                            .enumerate()
                            .map(|(i, name)| (name.as_str(), i))
                            .collect();

                        for field in nfields {
                            match field {
                                RecordPatternField::Punned(ident) => {
                                    // Point(x) means bind field "x" to variable "x"
                                    let field_reg = self.alloc_reg();
                                    if let Some(&idx) = name_to_idx.get(ident.node.as_str()) {
                                        self.chunk.emit(Instruction::GetVariantField(field_reg, scrut_reg, idx as u8), 0);
                                    } else {
                                        // Fallback: field name not found, use index 0 (will likely fail at runtime)
                                        self.chunk.emit(Instruction::GetVariantField(field_reg, scrut_reg, 0), 0);
                                    }
                                    // Determine if field is float type
                                    let is_float = name_to_idx.get(ident.node.as_str())
                                        .and_then(|&idx| field_types.get(idx))
                                        .map(|t| matches!(t.as_str(), "Float" | "Float32" | "Float64"))
                                        .unwrap_or(false);
                                    bindings.push((ident.node.clone(), field_reg, is_float));
                                }
                                RecordPatternField::Named(ident, pat) => {
                                    // Point(x: a) means bind field "x" to the result of matching pattern
                                    let field_reg = self.alloc_reg();
                                    if let Some(&idx) = name_to_idx.get(ident.node.as_str()) {
                                        self.chunk.emit(Instruction::GetVariantField(field_reg, scrut_reg, idx as u8), 0);
                                    } else {
                                        // Fallback: field name not found
                                        self.chunk.emit(Instruction::GetVariantField(field_reg, scrut_reg, 0), 0);
                                    }
                                    let (sub_success, mut sub_bindings) = self.compile_pattern_test(pat, field_reg)?;
                                    // AND the sub-pattern's success with our overall success
                                    self.chunk.emit(Instruction::And(success_reg, success_reg, sub_success), 0);

                                    // Update type info for float fields
                                    let is_float = name_to_idx.get(ident.node.as_str())
                                        .and_then(|&idx| field_types.get(idx))
                                        .map(|t| matches!(t.as_str(), "Float" | "Float32" | "Float64"))
                                        .unwrap_or(false);
                                    for binding in &mut sub_bindings {
                                        binding.2 = is_float;
                                    }
                                    bindings.append(&mut sub_bindings);
                                }
                                RecordPatternField::Rest(_) => {
                                    // Ignore rest pattern for now - it just matches remaining fields
                                }
                            }
                        }

                        // Patch the skip jump to land here
                        let after_extract = self.chunk.code.len();
                        self.chunk.patch_jump(skip_jump, after_extract);
                    }
                }
            }
            Pattern::List(list_pattern, _) => {
                match list_pattern {
                    ListPattern::Empty => {
                        self.chunk.emit(Instruction::TestNil(success_reg, scrut_reg), 0);
                    }
                    ListPattern::Cons(head_patterns, tail) => {
                        let n = head_patterns.len();

                        if tail.is_some() {
                            // Pattern like [a, b | t] - check list has at least n elements
                            // Check length >= n
                            let len_reg = self.alloc_reg();
                            self.chunk.emit(Instruction::Length(len_reg, scrut_reg), 0);
                            let n_reg = self.alloc_reg();
                            let n_idx = self.chunk.add_constant(Value::Int64(n as i64));
                            self.chunk.emit(Instruction::LoadConst(n_reg, n_idx), 0);
                            self.chunk.emit(Instruction::GeInt(success_reg, len_reg, n_reg), 0);
                        } else {
                            // Pattern like [a, b, c] - check list has exactly n elements
                            let len_reg = self.alloc_reg();
                            self.chunk.emit(Instruction::Length(len_reg, scrut_reg), 0);
                            let n_reg = self.alloc_reg();
                            let n_idx = self.chunk.add_constant(Value::Int64(n as i64));
                            self.chunk.emit(Instruction::LoadConst(n_reg, n_idx), 0);
                            self.chunk.emit(Instruction::Eq(success_reg, len_reg, n_reg), 0);
                        }

                        // Guard the Decons block: skip if success_reg is false (list too short)
                        // This prevents "Cannot decons empty list" errors when pattern doesn't match
                        let skip_decons_jump = self.chunk.emit(Instruction::JumpIfFalse(success_reg, 0), 0);

                        // Decons each head element
                        let mut current_list = scrut_reg;
                        for (i, head_pat) in head_patterns.iter().enumerate() {
                            let head_reg = self.alloc_reg();
                            let tail_reg = self.alloc_reg();
                            self.chunk.emit(Instruction::Decons(head_reg, tail_reg, current_list), 0);

                            let (head_success, mut head_bindings) = self.compile_pattern_test(head_pat, head_reg)?;
                            // AND the head pattern's success with our overall success
                            self.chunk.emit(Instruction::And(success_reg, success_reg, head_success), 0);
                            // Add bindings to self.locals so subsequent patterns can pin against them
                            for (name, reg, is_float) in &head_bindings {
                                self.locals.insert(name.clone(), LocalInfo { reg: *reg, is_float: *is_float, mutable: false, is_cell: false, scope_depth: self.block_depth });
                            }
                            bindings.append(&mut head_bindings);

                            // If this is the last head pattern and there's a tail pattern
                            if i == n - 1 {
                                if let Some(tail_pat) = tail {
                                    let (tail_success, mut tail_bindings) = self.compile_pattern_test(tail_pat, tail_reg)?;
                                    // AND the tail pattern's success with our overall success
                                    self.chunk.emit(Instruction::And(success_reg, success_reg, tail_success), 0);
                                    // Add tail bindings to self.locals too
                                    for (name, reg, is_float) in &tail_bindings {
                                        self.locals.insert(name.clone(), LocalInfo { reg: *reg, is_float: *is_float, mutable: false, is_cell: false, scope_depth: self.block_depth });
                                    }
                                    bindings.append(&mut tail_bindings);
                                }
                            } else {
                                current_list = tail_reg;
                            }
                        }

                        // Patch jump to skip past the Decons block
                        self.chunk.patch_jump(skip_decons_jump, self.chunk.code.len());
                    }
                }
            }
            Pattern::StringCons(string_pattern, _) => {
                match string_pattern {
                    StringPattern::Empty => {
                        // Empty string pattern: test if string is ""
                        self.chunk.emit(Instruction::TestEmptyString(success_reg, scrut_reg), 0);
                    }
                    StringPattern::Cons(prefix_strings, tail_pat) => {
                        // String cons pattern like ["hello", "world" | rest]
                        // Concatenate prefix strings to form the expected prefix
                        let prefix: String = prefix_strings.concat();

                        // Use optimized TestStringPrefix instruction
                        // This does prefix match + tail extraction in one operation
                        let tail_reg = self.alloc_reg();
                        let prefix_idx = self.chunk.add_constant(Value::String(Arc::new(prefix)));
                        self.chunk.emit(Instruction::TestStringPrefix(success_reg, tail_reg, scrut_reg, prefix_idx), 0);

                        // Guard: skip tail pattern if prefix didn't match
                        let skip_tail_jump = self.chunk.emit(Instruction::JumpIfFalse(success_reg, 0), 0);

                        // Compile tail pattern binding
                        let (tail_success, mut tail_bindings) = self.compile_pattern_test(tail_pat, tail_reg)?;
                        self.chunk.emit(Instruction::And(success_reg, success_reg, tail_success), 0);
                        bindings.append(&mut tail_bindings);

                        // Patch skip jump
                        self.chunk.patch_jump(skip_tail_jump, self.chunk.code.len());
                    }
                }
            }
            Pattern::Tuple(patterns, _) => {
                self.chunk.emit(Instruction::LoadTrue(success_reg), 0);

                // Check that the tuple has the exact expected arity before destructuring.
                // This is required for match arms with different tuple arities.
                let arity_ok_reg = self.alloc_reg();
                self.chunk.emit(Instruction::CheckTupleArity(arity_ok_reg, scrut_reg, patterns.len() as u8), 0);
                self.chunk.emit(Instruction::And(success_reg, success_reg, arity_ok_reg), 0);

                // Guard: skip destructure and sub-pattern tests if arity doesn't match
                let skip_destructure_jump = self.chunk.emit(Instruction::JumpIfFalse(arity_ok_reg, 0), 0);

                // Use batch destructure for common cases (pairs and triples)
                let elem_regs: Vec<Reg> = (0..patterns.len()).map(|_| self.alloc_reg()).collect();

                if patterns.len() == 2 {
                    // Optimized pair destructure - single heap lookup
                    self.chunk.emit(Instruction::DestructurePair(elem_regs[0], elem_regs[1], scrut_reg), 0);
                } else if patterns.len() == 3 {
                    // Optimized triple destructure - single heap lookup
                    self.chunk.emit(Instruction::DestructureTriple(elem_regs[0], elem_regs[1], elem_regs[2], scrut_reg), 0);
                } else {
                    // Fallback for other sizes
                    for (i, &elem_reg) in elem_regs.iter().enumerate() {
                        self.chunk.emit(Instruction::GetTupleField(elem_reg, scrut_reg, i as u8), 0);
                    }
                }

                // Now compile sub-patterns.
                // After each sub-pattern, add its bindings to self.locals so that subsequent
                // sub-patterns in the same tuple can see them for variable pinning.
                // e.g., `(x, x)` should test equality: second `x` sees first `x` as bound.
                // (self.locals is restored by compile_match after the whole arm is done.)
                for (i, pat) in patterns.iter().enumerate() {
                    let (sub_success, mut sub_bindings) = self.compile_pattern_test(pat, elem_regs[i])?;
                    // AND the sub-pattern's success with our overall success
                    self.chunk.emit(Instruction::And(success_reg, success_reg, sub_success), 0);
                    // Add bindings to self.locals so subsequent sub-patterns can use them as pins
                    for (name, reg, is_float) in &sub_bindings {
                        self.locals.insert(name.clone(), LocalInfo { reg: *reg, is_float: *is_float, mutable: false, is_cell: false, scope_depth: self.block_depth });
                    }
                    bindings.append(&mut sub_bindings);
                }

                // Patch the arity-check skip jump to here
                self.chunk.patch_jump(skip_destructure_jump, self.chunk.code.len());
            }
            Pattern::Map(entries, _) => {
                // 1. Check if it is a map
                self.chunk.emit(Instruction::IsMap(success_reg, scrut_reg), 0);
                
                // Jump to end if not a map
                let type_fail_jump = self.chunk.emit(Instruction::JumpIfFalse(success_reg, 0), 0);
                
                for (key_expr, val_pat) in entries {
                    // Compile key expression to a register
                    let key_reg = self.compile_expr_tail(key_expr, false)?;
                    
                    // Check if key exists
                    let exists_reg = self.alloc_reg();
                    self.chunk.emit(Instruction::MapContainsKey(exists_reg, scrut_reg, key_reg), 0);
                    
                    // Update success_reg
                    self.chunk.emit(Instruction::And(success_reg, success_reg, exists_reg), 0);
                    
                    // Guard: if key doesn't exist, skip value check (to avoid panic in MapGet)
                    let skip_val_jump = self.chunk.emit(Instruction::JumpIfFalse(exists_reg, 0), 0);
                    
                    // Get value
                    let val_reg = self.alloc_reg();
                    self.chunk.emit(Instruction::MapGet(val_reg, scrut_reg, key_reg), 0);
                    
                    // Match value against pattern
                    let (sub_success, mut sub_bindings) = self.compile_pattern_test(val_pat, val_reg)?;
                    self.chunk.emit(Instruction::And(success_reg, success_reg, sub_success), 0);
                    bindings.append(&mut sub_bindings);
                    
                    // Patch skip val jump
                    let after_val = self.chunk.code.len();
                    self.chunk.patch_jump(skip_val_jump, after_val);
                }
                
                // Patch type check jump
                let after_checks = self.chunk.code.len();
                self.chunk.patch_jump(type_fail_jump, after_checks);
            }
            Pattern::Set(elements, span) => {
                // 1. Check if it is a set
                self.chunk.emit(Instruction::IsSet(success_reg, scrut_reg), 0);
                
                // Jump to end if not a set
                let type_fail_jump = self.chunk.emit(Instruction::JumpIfFalse(success_reg, 0), 0);
                
                for elem_pat in elements {
                    // We need to compile the pattern to a value to check existence
                    // Only support literals and pinned variables for now
                    let val_reg = match elem_pat {
                        Pattern::Int(n, _) => {
                            let r = self.alloc_reg();
                            let idx = self.chunk.add_constant(Value::Int64(*n));
                            self.chunk.emit(Instruction::LoadConst(r, idx), 0);
                            r
                        }
                        Pattern::String(s, _) => {
                            let r = self.alloc_reg();
                            let idx = self.chunk.add_constant(Value::String(Arc::new(s.clone())));
                            self.chunk.emit(Instruction::LoadConst(r, idx), 0);
                            r
                        }
                        Pattern::Bool(b, _) => {
                            let r = self.alloc_reg();
                            if *b { self.chunk.emit(Instruction::LoadTrue(r), 0); }
                            else { self.chunk.emit(Instruction::LoadFalse(r), 0); }
                            r
                        }
                        Pattern::Char(c, _) => {
                            let r = self.alloc_reg();
                            let idx = self.chunk.add_constant(Value::Char(*c));
                            self.chunk.emit(Instruction::LoadConst(r, idx), 0);
                            r
                        }
                        Pattern::Pin(expr, _) => {
                            self.compile_expr_tail(expr, false)?
                        }
                        _ => {
                            return Err(CompileError::InvalidPattern {
                                span: *span,
                                context: "Set patterns only support literals and pinned variables".to_string(),
                            });
                        }
                    };
                    
                    // Check if value exists in set
                    let exists_reg = self.alloc_reg();
                    self.chunk.emit(Instruction::SetContains(exists_reg, scrut_reg, val_reg), 0);
                    
                    // Update success_reg
                    self.chunk.emit(Instruction::And(success_reg, success_reg, exists_reg), 0);
                }
                
                // Patch type check jump
                let after_checks = self.chunk.code.len();
                self.chunk.patch_jump(type_fail_jump, after_checks);
            }
            Pattern::Pin(expr, span) => {
                // Pin pattern: evaluate the expression and compare with scrutinee
                // ^expected matches if scrutinee == expected
                let pin_val_reg = self.compile_expr_tail(expr, false)?;

                // Compare scrutinee with pinned value
                self.chunk.emit(
                    Instruction::Eq(success_reg, scrut_reg, pin_val_reg),
                    self.span_line(*span)
                );

                // Pin doesn't create bindings - just constrains the match
            }
            Pattern::Or(patterns, span) => {
                // Or pattern: match if ANY alternative matches. Every
                // alternative must bind the same variable names, and the
                // bindings of the FIRST matching alternative win: each
                // alternative is compiled in a fresh scope (so `x` in the
                // second alternative is a new binding, not a pin against the
                // first alternative's register) and its values are copied
                // into one canonical register per name only when it is the
                // first alternative to succeed.
                self.chunk.emit(Instruction::LoadFalse(success_reg), 0);

                let mut canonical: Vec<(String, Reg, bool)> = Vec::new();
                for (alt_idx, sub_pattern) in patterns.iter().enumerate() {
                    // Fresh scope per alternative: bindings of earlier
                    // alternatives must not turn later ones into pin tests.
                    let saved_locals = self.locals.clone();
                    let (sub_success, sub_bindings) = self.compile_pattern_test(sub_pattern, scrut_reg)?;
                    self.locals = saved_locals;

                    // All alternatives must bind the same names.
                    if alt_idx == 0 {
                        for (name, _, is_float) in &sub_bindings {
                            canonical.push((name.clone(), self.alloc_reg(), *is_float));
                        }
                    } else {
                        let mut expected: Vec<&str> = canonical.iter().map(|(n, _, _)| n.as_str()).collect();
                        let mut got: Vec<&str> = sub_bindings.iter().map(|(n, _, _)| n.as_str()).collect();
                        expected.sort();
                        got.sort();
                        if expected != got {
                            return Err(CompileError::TypeError {
                                message: format!(
                                    "or-pattern alternatives bind different variables: `{}` vs `{}`",
                                    expected.join(", "), got.join(", ")
                                ),
                                span: *span,
                            });
                        }
                    }

                    // Adopt this alternative's bindings when it matched and
                    // no earlier alternative did (first match wins).
                    let adopt = self.alloc_reg();
                    self.chunk.emit(Instruction::Not(adopt, success_reg), 0);
                    self.chunk.emit(Instruction::And(adopt, adopt, sub_success), 0);
                    let skip_adopt = self.chunk.emit(Instruction::JumpIfFalse(adopt, 0), 0);
                    for (name, canon_reg, _) in &canonical {
                        if let Some((_, src_reg, _)) = sub_bindings.iter().find(|(n, _, _)| n == name) {
                            self.chunk.emit(Instruction::Move(*canon_reg, *src_reg), 0);
                        }
                    }
                    let after_adopt = self.chunk.code.len();
                    self.chunk.patch_jump(skip_adopt, after_adopt);

                    self.chunk.emit(Instruction::Or(success_reg, success_reg, sub_success), 0);
                }
                bindings.extend(canonical);
            }
            Pattern::Range(start, end, inclusive, span) => {
                // Range pattern: start..end (exclusive) or start..=end (inclusive)
                // Match if scrut >= start AND scrut < end (or <= for inclusive)
                let line = self.span_line(*span);

                // Load start constant
                let start_reg = self.alloc_reg();
                let start_idx = self.chunk.add_constant(Value::Int64(*start));
                self.chunk.emit(Instruction::LoadConst(start_reg, start_idx), line);

                // Load end constant
                let end_reg = self.alloc_reg();
                let end_idx = self.chunk.add_constant(Value::Int64(*end));
                self.chunk.emit(Instruction::LoadConst(end_reg, end_idx), line);

                // Check scrut >= start
                let ge_start = self.alloc_reg();
                self.chunk.emit(Instruction::GeInt(ge_start, scrut_reg, start_reg), line);

                // Check scrut < end (exclusive) or scrut <= end (inclusive)
                let le_end = self.alloc_reg();
                if *inclusive {
                    self.chunk.emit(Instruction::LeInt(le_end, scrut_reg, end_reg), line);
                } else {
                    self.chunk.emit(Instruction::LtInt(le_end, scrut_reg, end_reg), line);
                }

                // Both conditions must be true
                self.chunk.emit(Instruction::And(success_reg, ge_start, le_end), line);
            }
            Pattern::Record(fields, _) => {
                // Record pattern: { field1: pat1, field2 } matches any record with those fields.
                // We don't need to check the type name - the type checker already verified it.
                // Just start as true (no tag check needed for records).
                self.chunk.emit(Instruction::LoadTrue(success_reg), 0);

                for field in fields {
                    match field {
                        RecordPatternField::Punned(ident) => {
                            // { x } means bind field "x" to variable "x"
                            let field_reg = self.alloc_reg();
                            let field_const = self.chunk.add_constant(Value::String(Arc::new(ident.node.clone())));
                            self.chunk.emit(Instruction::GetField(field_reg, scrut_reg, field_const), 0);
                            bindings.push((ident.node.clone(), field_reg, false));
                        }
                        RecordPatternField::Named(ident, pat) => {
                            // { x: pat } means get field "x", then match against pat
                            let field_reg = self.alloc_reg();
                            let field_const = self.chunk.add_constant(Value::String(Arc::new(ident.node.clone())));
                            self.chunk.emit(Instruction::GetField(field_reg, scrut_reg, field_const), 0);
                            let (sub_success, mut sub_bindings) = self.compile_pattern_test(pat, field_reg)?;
                            self.chunk.emit(Instruction::And(success_reg, success_reg, sub_success), 0);
                            // Add bindings to locals so subsequent fields can pin against them
                            for (name, reg, is_float) in &sub_bindings {
                                self.locals.insert(name.clone(), LocalInfo { reg: *reg, is_float: *is_float, mutable: false, is_cell: false, scope_depth: self.block_depth });
                            }
                            bindings.append(&mut sub_bindings);
                        }
                        RecordPatternField::Rest(_) => {
                            // { field1, .. } - rest pattern means "ignore remaining fields"
                        }
                    }
                }
            }
            Pattern::TypeAnnotated(inner, _, _) => {
                // Type annotation is enforced at compile time by HM inference.
                // At runtime, just delegate to the inner pattern.
                let (inner_success, inner_bindings) = self.compile_pattern_test(inner, scrut_reg)?;
                self.chunk.emit(Instruction::Move(success_reg, inner_success), 0);
                bindings.extend(inner_bindings);
            }
            _ => {
                return Err(CompileError::NotImplemented {
                    feature: format!("pattern: {:?}", pattern),
                    span: pattern.span(),
                });
            }
        }

        Ok((success_reg, bindings))
    }
}
