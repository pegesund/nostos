//! Trait definition and implementation compilation.
//!
//! Contains functions for compiling trait definitions, trait implementations,
//! and helper utilities for trait-related type checking.

use super::*;


/// Substitute `Self` (as an expression receiver/constructor name) with the
/// implementing type name throughout a trait default-method body. Type
/// annotations are handled separately by subst_self_in_type_expr; this walks
/// EXPRESSIONS, so `Self.mk(v)` and `Self(x)` in a default body resolve to
/// the impl's type.
fn subst_self_in_expr(e: &Expr, repl: &str) -> Expr {
    use nostos_syntax::ast::{AssignTarget, Binding, CallArg, DoStmt, MatchArm, RecordField, Stmt, StringLit, StringPart};
    let id = |i: &nostos_syntax::ast::Ident| -> nostos_syntax::ast::Ident {
        if i.node == "Self" { Spanned::new(repl.to_string(), i.span) } else { i.clone() }
    };
    let bx = |e: &Expr| Box::new(subst_self_in_expr(e, repl));
    let vec_e = |es: &[Expr]| es.iter().map(|x| subst_self_in_expr(x, repl)).collect::<Vec<_>>();
    let args_f = |args: &[CallArg]| args.iter().map(|a| match a {
        CallArg::Positional(x) => CallArg::Positional(subst_self_in_expr(x, repl)),
        CallArg::Named(n, x) => CallArg::Named(n.clone(), subst_self_in_expr(x, repl)),
    }).collect::<Vec<_>>();
    let arms_f = |arms: &[MatchArm]| arms.iter().map(|a| MatchArm {
        pattern: a.pattern.clone(),
        guard: a.guard.as_ref().map(|g| subst_self_in_expr(g, repl)),
        body: subst_self_in_expr(&a.body, repl),
        span: a.span,
    }).collect::<Vec<_>>();
    match e {
        Expr::Var(i) => Expr::Var(id(i)),
        Expr::BinOp(l, op, r, sp) => Expr::BinOp(bx(l), *op, bx(r), *sp),
        Expr::UnaryOp(op, x, sp) => Expr::UnaryOp(*op, bx(x), *sp),
        Expr::Call(f, tas, args, sp) => Expr::Call(bx(f), tas.clone(), args_f(args), *sp),
        Expr::MethodCall(o, m, args, sp) => Expr::MethodCall(bx(o), m.clone(), args_f(args), *sp),
        Expr::FieldAccess(o, f, sp) => Expr::FieldAccess(bx(o), f.clone(), *sp),
        Expr::Index(o, i, sp) => Expr::Index(bx(o), bx(i), *sp),
        Expr::Lambda(ps, b, sp) => Expr::Lambda(ps.clone(), bx(b), *sp),
        Expr::If(c, t, f, sp) => Expr::If(bx(c), bx(t), bx(f), *sp),
        Expr::Match(x, arms, sp) => Expr::Match(bx(x), arms_f(arms), *sp),
        Expr::Tuple(es, sp) => Expr::Tuple(vec_e(es), *sp),
        Expr::List(es, rest, sp) => Expr::List(vec_e(es), rest.as_ref().map(|r| bx(r)), *sp),
        Expr::Map(kvs, sp) => Expr::Map(kvs.iter().map(|(k, v)| (subst_self_in_expr(k, repl), subst_self_in_expr(v, repl))).collect(), *sp),
        Expr::Set(es, sp) => Expr::Set(vec_e(es), *sp),
        Expr::Record(n, fs, sp) => Expr::Record(id(n), fs.iter().map(|f| match f {
            RecordField::Positional(x) => RecordField::Positional(subst_self_in_expr(x, repl)),
            RecordField::Named(fn_, x) => RecordField::Named(fn_.clone(), subst_self_in_expr(x, repl)),
        }).collect(), *sp),
        Expr::RecordUpdate(n, base, fs, sp) => Expr::RecordUpdate(id(n), bx(base), fs.iter().map(|f| match f {
            RecordField::Positional(x) => RecordField::Positional(subst_self_in_expr(x, repl)),
            RecordField::Named(fn_, x) => RecordField::Named(fn_.clone(), subst_self_in_expr(x, repl)),
        }).collect(), *sp),
        Expr::Block(stmts, sp) => Expr::Block(stmts.iter().map(|st| match st {
            Stmt::Expr(x) => Stmt::Expr(subst_self_in_expr(x, repl)),
            Stmt::Let(b) => Stmt::Let(Binding {
                visibility: b.visibility,
                mutable: b.mutable,
                pattern: b.pattern.clone(),
                ty: b.ty.clone(),
                value: subst_self_in_expr(&b.value, repl),
                span: b.span,
            }),
            Stmt::Assign(t, x, asp) => Stmt::Assign(match t {
                AssignTarget::Var(i) => AssignTarget::Var(i.clone()),
                AssignTarget::Field(o, f) => AssignTarget::Field(Box::new(subst_self_in_expr(o, repl)), f.clone()),
                AssignTarget::Index(o, i) => AssignTarget::Index(Box::new(subst_self_in_expr(o, repl)), Box::new(subst_self_in_expr(i, repl))),
            }, subst_self_in_expr(x, repl), *asp),
            Stmt::LocalFnDef(d) => Stmt::LocalFnDef(d.clone()),
        }).collect(), *sp),
        Expr::Try(b, arms, fin, sp) => Expr::Try(bx(b), arms_f(arms), fin.as_ref().map(|f| bx(f)), *sp),
        Expr::Do(stmts, sp) => Expr::Do(stmts.iter().map(|st| match st {
            DoStmt::Bind(pat, x) => DoStmt::Bind(pat.clone(), subst_self_in_expr(x, repl)),
            DoStmt::Expr(x) => DoStmt::Expr(subst_self_in_expr(x, repl)),
        }).collect(), *sp),
        Expr::While(c, b, sp) => Expr::While(bx(c), bx(b), *sp),
        Expr::For(v, from, to, b, sp) => Expr::For(v.clone(), bx(from), bx(to), bx(b), *sp),
        Expr::Break(x, sp) => Expr::Break(x.as_ref().map(|b| bx(b)), *sp),
        Expr::Return(x, sp) => Expr::Return(x.as_ref().map(|b| bx(b)), *sp),
        Expr::Receive(arms, after, sp) => Expr::Receive(arms_f(arms), after.as_ref().map(|(t, b)| (bx(t), bx(b))), *sp),
        Expr::Spawn(k, f, caps, sp) => Expr::Spawn(*k, bx(f), vec_e(caps), *sp),
        Expr::Send(to, msg, sp) => Expr::Send(bx(to), bx(msg), *sp),
        Expr::Try_(x, sp) => Expr::Try_(bx(x), *sp),
        Expr::TypeAscription(x, t, sp) => Expr::TypeAscription(bx(x), t.clone(), *sp),
        Expr::String(StringLit::Interpolated(parts), sp) => Expr::String(StringLit::Interpolated(parts.iter().map(|p| match p {
            StringPart::Lit(t) => StringPart::Lit(t.clone()),
            StringPart::Expr(x) => StringPart::Expr(subst_self_in_expr(x, repl)),
        }).collect()), *sp),
        other => other.clone(),
    }
}

impl Compiler {
    /// Compile a trait definition.
    pub(super) fn compile_trait_def(&mut self, def: &TraitDef) -> Result<(), CompileError> {
        for m in &def.methods {
            Self::check_duplicate_type_params(
                m.type_params.iter().map(|tp| (tp.node.clone(), tp.span)),
                &format!("trait method `{}.{}`", def.name.node, m.name.node),
            )?;
        }
        // Skip if already registered (idempotent - avoids double registration
        // when pre_register_module_metadata runs before compile_items).
        // Supertrait validation still runs below: forward declaration (Pass 1)
        // registers trait NAMES without checking supertraits, and skipping the
        // check here let cross-module supertrait cycles compile silently.
        let check_name = self.qualify_name(&def.name.node);
        let already_registered = self.trait_defs.contains_key(&check_name);
        if already_registered {
            // Even though trait_defs was populated by forward declarations (Pass 1),
            // we still need to store the full AST for default method compilation.
            // Pass 1 doesn't have access to store trait_defs_ast.
            if def.methods.iter().any(|m| m.default_impl.is_some()) {
                if !self.trait_defs_ast.contains_key(&check_name) {
                    self.trait_defs_ast.insert(check_name.clone(), def.clone());
                }
            }
        }

        // Check that trait method names don't shadow built-in functions
        // Exception: Some traits are designed to integrate with builtins (Show.show, Hash.hash, etc.)
        let trait_name = &def.name.node;
        let is_builtin_trait_integration = |trait_name: &str, method_name: &str| -> bool {
            matches!((trait_name, method_name),
                ("Show", "show") |
                ("Hash", "hash") |
                ("Eq", "eq") |
                ("Copy", "copy") |
                ("Ord", "compare") |
                // Logger trait methods don't conflict because they have different signatures
                ("Logger", "log") |
                ("Logger", "flush")
            )
            // toString is a common trait method name (alias for show) - allow it in any trait
            || method_name == "toString"
        };

        for method in &def.methods {
            if is_builtin_trait_integration(trait_name, &method.name.node) {
                continue; // These are intentional integrations
            }
            if let Some((builtin_name, builtin_doc)) = check_builtin_shadowing(&method.name.node) {
                return Err(CompileError::DefinitionError {
                    message: format!(
                        "Trait method '{}' shadows built-in function '{}'. \
                        This would cause conflicts when the method is called.\n\
                        Built-in '{}': {}\n\
                        Consider renaming the trait method to avoid this conflict.",
                        method.name.node, builtin_name, builtin_name, builtin_doc
                    ),
                    span: method.name.span,
                });
            }
        }

        // Qualify trait name with module prefix
        let name = self.qualify_name(&def.name.node);

        let super_traits: Vec<String> = def.super_traits
            .iter()
            .map(|t| t.node.clone())
            .collect();

        // Validate supertraits exist and check for cycles
        for (i, supertrait_ident) in def.super_traits.iter().enumerate() {
            let supertrait_name = &super_traits[i];
            // Try to resolve the supertrait name (qualified, imported, or builtin)
            let qualified_supertrait = self.qualify_name(supertrait_name);
            let imported_supertrait = self.imports.get(supertrait_name).cloned();
            let supertrait_exists = self.trait_defs.contains_key(&qualified_supertrait)
                || self.trait_defs.contains_key(supertrait_name)
                || imported_supertrait.as_ref().map(|n| self.trait_defs.contains_key(n)).unwrap_or(false)
                || self.is_builtin_derivable_trait(supertrait_name);

            if !supertrait_exists {
                return Err(CompileError::UnknownTrait {
                    name: supertrait_name.clone(),
                    span: supertrait_ident.span,
                });
            }

            // Check for cycles: follow the supertrait chain and see if we reach back to this trait
            let resolved_supertrait = if self.trait_defs.contains_key(&qualified_supertrait) {
                qualified_supertrait.clone()
            } else if let Some(ref imported) = imported_supertrait {
                if self.trait_defs.contains_key(imported) {
                    imported.clone()
                } else {
                    supertrait_name.clone()
                }
            } else {
                supertrait_name.clone()
            };

            if let Some(cycle) = self.detect_trait_cycle(&name, &resolved_supertrait, &mut vec![name.clone(), resolved_supertrait.clone()]) {
                return Err(CompileError::TraitCycle {
                    cycle,
                    span: supertrait_ident.span,
                });
            }
        }

        if already_registered {
            return Ok(());
        }

        let methods = self.build_trait_method_infos(&def.methods);

        // Store the full AST if it has any default methods (needed for compile_trait_impl)
        if def.methods.iter().any(|m| m.default_impl.is_some()) {
            self.trait_defs_ast.insert(name.clone(), def.clone());
        }

        self.trait_defs.insert(name.clone(), TraitInfo {
            name,
            visibility: def.visibility,
            super_traits,
            methods,
        });

        Ok(())
    }

    /// Check if a trait is a built-in derivable trait.
    pub(super) fn is_builtin_derivable_trait(&self, name: &str) -> bool {
        matches!(name, "Hash" | "Show" | "Copy" | "Eq" | "Num" | "Ord")
    }

    /// Unified UFCS signature registration for trait methods.
    ///
    /// Registers a trait method's type signature under ALL key variants needed
    /// for method resolution. This ensures both local and cross-module lookups
    /// can find the method, regardless of whether the caller uses a qualified
    /// or unqualified type name.
    ///
    /// Key variants registered:
    /// - `{BareType}.{method}/{arity}` (e.g., "Either.mapLeft/_,_")
    /// - `{Module.BareType}.{method}/{arity}` (e.g., "types.Either.mapLeft/_,_")
    /// - fn_asts entry under bare UFCS key for named argument resolution
    pub(super) fn register_ufcs_method(
        &mut self,
        unqualified_type_name: &str,
        qualified_type_name: &str,
        method_name: &str,
        fn_type: nostos_types::FunctionType,
        method_def: Option<&FnDef>,
    ) {
        // Strip type args from type names (e.g., "Either[Int, String]" -> "Either")
        let bare_unqualified = if let Some(bracket_pos) = unqualified_type_name.find('[') {
            &unqualified_type_name[..bracket_pos]
        } else {
            unqualified_type_name
        };
        let bare_qualified = if let Some(bracket_pos) = qualified_type_name.find('[') {
            &qualified_type_name[..bracket_pos]
        } else {
            qualified_type_name
        };

        // Build arity suffix: "/_,_,..." for N params, "/" for 0 params
        let arity = fn_type.params.len();
        let ufcs_arity_suffix = if arity == 0 {
            "/".to_string()
        } else {
            format!("/{}", vec!["_"; arity].join(","))
        };

        // When two different impls of one trait share a UFCS key (a blanket
        // when-impl and a specialized instantiation, in either declaration
        // order), the bare-name signature must cover BOTH impls: use the
        // blanket (all-var self) form and drop its when-bounds. The bounds
        // belong to the one impl only — unconditional var_bounds here made
        // Bx(Red).desc() fail the blanket's `S: Desc` even though the
        // specialized `Bx[Color]` impl serves that receiver. Per-impl bound
        // enforcement happens through env.impls' constraints (implements())
        // and the compile-time bound checks, not through this signature.
        let resolve_ufcs_entry = |existing: Option<&nostos_types::FunctionType>,
                                  new: &nostos_types::FunctionType|
         -> nostos_types::FunctionType {
            let Some(existing) = existing else { return new.clone() };
            if existing == new {
                return new.clone();
            }
            let is_blanket = |ft: &nostos_types::FunctionType| {
                matches!(
                    ft.params.first(),
                    Some(nostos_types::Type::Named { args, .. })
                        if !args.is_empty()
                            && args.iter().all(|a| matches!(a, nostos_types::Type::Var(_)))
                )
            };
            if is_blanket(new) {
                let mut g = new.clone();
                g.var_bounds.clear();
                g
            } else if is_blanket(existing) {
                let mut g = existing.clone();
                g.var_bounds.clear();
                g
            } else {
                existing.clone()
            }
        };

        // Register under bare (unqualified) type name
        let bare_ufcs_key = format!("{}.{}", bare_unqualified, method_name);
        let bare_ufcs_fn_name = format!("{}{}", bare_ufcs_key, ufcs_arity_suffix);
        let bare_entry = resolve_ufcs_entry(
            self.trait_method_ufcs_signatures.get(&bare_ufcs_fn_name),
            &fn_type,
        );
        self.trait_method_ufcs_signatures.insert(
            bare_ufcs_fn_name.clone(),
            bare_entry,
        );

        // Register fn_asts entry under UFCS key for named argument resolution.
        // Without this, trait method calls with named args that skip defaults
        // (e.g., s.setup(port: 3000)) fail because param names lookup uses
        // the UFCS key "Server.setup" but fn_asts has "Server.Configurable.setup".
        if let Some(def) = method_def {
            if !self.fn_asts.contains_key(&bare_ufcs_fn_name) {
                self.fn_asts.insert(bare_ufcs_fn_name, def.clone());
            }
        }

        // Register under qualified type name for cross-module lookups.
        // e.g., "shapes.Circle.area/_" so that imported type names can find the method.
        if bare_qualified != bare_unqualified {
            let qualified_ufcs_key = format!("{}.{}", bare_qualified, method_name);
            let qualified_ufcs_fn_name = format!("{}{}", qualified_ufcs_key, ufcs_arity_suffix);
            let qualified_entry = resolve_ufcs_entry(
                self.trait_method_ufcs_signatures.get(&qualified_ufcs_fn_name),
                &fn_type,
            );
            self.trait_method_ufcs_signatures.insert(
                qualified_ufcs_fn_name.clone(),
                qualified_entry,
            );

            // Also register fn_asts under qualified key for cross-module named arg resolution.
            // Without this, `app.configure(level: 3)` from another module fails because
            // get_function_param_names can't find param names under the qualified key.
            if let Some(def) = method_def {
                if !self.fn_asts.contains_key(&qualified_ufcs_fn_name) {
                    self.fn_asts.insert(qualified_ufcs_fn_name, def.clone());
                }
            }
        }
    }

    /// Check if a type is a numeric type that implements Num trait.
    pub(super) fn is_numeric_type(type_name: &str) -> bool {
        matches!(type_name,
            "Int" | "Int8" | "Int16" | "Int32" | "Int64" |
            "UInt8" | "UInt16" | "UInt32" | "UInt64" |
            "Float" | "Float32" | "Float64" |
            "BigInt" | "Decimal"
        )
    }

    /// Check if a type is an orderable type that implements Ord trait.
    pub(super) fn is_orderable_type(type_name: &str) -> bool {
        // All numeric types, Char (code point comparison), and String (lexicographic comparison)
        Self::is_numeric_type(type_name) || matches!(type_name, "Char" | "String")
    }

    /// Check if a type implements Concat (`++`): strings, lists and arrays.
    pub(super) fn is_concatable_type(type_name: &str) -> bool {
        type_name == "String"
            || type_name.starts_with("List[")
            || type_name.starts_with("Array[")
            || (type_name.starts_with('[') && type_name.ends_with(']'))
    }

    /// Parse a simple type string back to TypeExpr.
    /// Used to inject return type annotations from trait definitions into implementations.
    pub(super) fn parse_return_type_expr(&self, ty_str: &str) -> Option<TypeExpr> {
        let ty_str = ty_str.trim();
        if ty_str == "()" {
            return Some(TypeExpr::Unit);
        }
        // Handle generic types like "List[Int]", "Option[String]", "Map[String, List[(Int, Int)]]"
        if let Some(bracket_pos) = ty_str.find('[') {
            if ty_str.ends_with(']') {
                let base = &ty_str[..bracket_pos];
                let params_str = &ty_str[bracket_pos + 1..ty_str.len() - 1];
                // Depth-aware split on commas (respects nested parens, brackets, braces)
                let param_strs = Self::split_type_string_at_commas(params_str);
                let params: Vec<TypeExpr> = param_strs.iter()
                    .filter_map(|p| self.parse_return_type_expr(p.trim()))
                    .collect();
                return Some(TypeExpr::Generic(
                    Spanned::new(base.to_string(), Span::default()),
                    params,
                ));
            }
        }
        // Handle tuple types like "(Int, String)", "(Int, (String, Bool))"
        if ty_str.starts_with('(') && ty_str.ends_with(')') {
            let inner = &ty_str[1..ty_str.len() - 1];
            // Check for depth-0 comma to distinguish tuple from grouped expression
            let has_comma = {
                let mut depth = 0;
                let mut found = false;
                for c in inner.chars() {
                    match c {
                        '(' | '[' | '{' => depth += 1,
                        ')' | ']' | '}' => depth -= 1,
                        ',' if depth == 0 => { found = true; break; }
                        _ => {}
                    }
                }
                found
            };
            if has_comma {
                let elem_strs = Self::split_type_string_at_commas(inner);
                let elems: Vec<TypeExpr> = elem_strs.iter()
                    .filter_map(|p| self.parse_return_type_expr(p.trim()))
                    .collect();
                return Some(TypeExpr::Tuple(elems));
            }
            // No comma - parenthesized single type, unwrap
            return self.parse_return_type_expr(inner);
        }
        // Simple named type
        Some(TypeExpr::Name(Spanned::new(ty_str.to_string(), Span::default())))
    }

    /// Split a type string at top-level commas, respecting nested parens, brackets, and braces.
    pub(super) fn split_type_string_at_commas(s: &str) -> Vec<String> {
        let mut result = Vec::new();
        let mut current = String::new();
        let mut depth = 0;
        for c in s.chars() {
            match c {
                '(' | '[' | '{' => {
                    depth += 1;
                    current.push(c);
                }
                ')' | ']' | '}' => {
                    depth -= 1;
                    current.push(c);
                }
                ',' if depth == 0 => {
                    let trimmed = current.trim().to_string();
                    if !trimmed.is_empty() {
                        result.push(trimmed);
                    }
                    current.clear();
                }
                _ => current.push(c),
            }
        }
        let trimmed = current.trim().to_string();
        if !trimmed.is_empty() {
            result.push(trimmed);
        }
        result
    }

    /// Compile a trait implementation.
    /// Pre-register a trait impl's methods without compiling bodies.
    /// This must be called for ALL trait impls before any bodies are compiled,
    /// so that trait methods defined later in the file are visible from earlier impls.
    pub(super) fn pre_register_trait_impl(&mut self, impl_def: &TraitImpl) -> Result<(), CompileError> {
        self.compile_trait_impl_inner(impl_def, true)
    }

    pub(super) fn compile_trait_impl(&mut self, impl_def: &TraitImpl) -> Result<(), CompileError> {
        self.compile_trait_impl_inner(impl_def, false)
    }

    /// The impl with letters for its longer type parameter names, and which
    /// letter each name got: only single letters are type variables in the
    /// signatures built from it. An impl with none is returned as it is.
    fn with_type_param_letters(&self, impl_def: &TraitImpl) -> (TraitImpl, HashMap<String, String>) {
        let mut lettered = impl_def.clone();
        let mut letters = HashMap::new();
        let (type_name, args): (_, &[TypeExpr]) = match &impl_def.ty {
            TypeExpr::Name(name) => (&name.node, &[]),
            TypeExpr::Generic(name, args) => (&name.node, args),
            _ => return (lettered, letters),
        };
        // A type of that name takes precedence, as in `Pack[Item]: Desc`.
        let mut names: Vec<String> = self.visible_type(type_name)
            .map(|t| t.type_param_names.iter().filter(|n| self.visible_type(n).is_none()).cloned().collect())
            .unwrap_or_default();
        names.extend(impl_def.when_clause.iter().map(|(name, _)| name.node.clone()));
        if names.iter().all(|n| n.len() == 1) {
            return (lettered, letters);
        }

        // The letters that the signatures already use are taken.
        let mut types: Vec<TypeExpr> = args.to_vec();
        for clause in impl_def.methods.iter().flat_map(|m| &m.clauses) {
            types.extend(clause.params.iter().filter_map(|p| p.ty.clone()).chain(clause.return_type.clone()));
        }
        for method in self.resolve_trait_info(&impl_def.trait_name.node).iter().flat_map(|t| &t.methods) {
            let params = method.param_types.iter().map(|(_, ty)| ty);
            types.extend(params.chain([&method.return_type]).map(|ty| Self::parse_type_string_to_type_expr(ty)));
        }
        names.extend(('a'..='z').chain('A'..='Z').map(|c| c.to_string()).filter(|c| {
            let letter = HashMap::from([(c.clone(), nostos_types::Type::Unit)]);
            types.iter().any(|ty| self.type_expr_contains_type_param(ty, &letter))
        }));
        self.add_type_param_letters(&mut letters, &names);

        lettered.ty = self.substitute_type_params(&impl_def.ty, &letters);
        for (name, _) in &mut lettered.when_clause {
            if let Some(letter) = letters.get(&name.node) {
                name.node = letter.clone();
            }
        }
        for method in &mut lettered.methods {
            for clause in &mut method.clauses {
                let param_types = clause.params.iter_mut().filter_map(|p| p.ty.as_mut());
                for ty in param_types.chain(&mut clause.return_type) {
                    *ty = self.substitute_type_params(ty, &letters);
                }
            }
            method.outer_type_params = letters.clone();
        }
        (lettered, letters)
    }

    /// The type variables that stand for a type definition's parameters.
    fn type_var_names(&self, td: &TypeDef, letters: &HashMap<String, String>) -> Vec<String> {
        let mut letters = letters.clone();
        self.add_type_param_letters(&mut letters, &td.type_param_names());
        td.type_params.iter()
            .map(|p| letters.get(&p.name.node).unwrap_or(&p.name.node).to_lowercase())
            .collect()
    }

    /// Reduced-arity wrappers for runtime trait dispatch. Dynamic dispatch
    /// (CallByName "fmt" resolved as "fmt/A" from runtime arg types) matches
    /// impls by exact arity, so a method with default parameters is invisible
    /// to a dynamic call that omits them. For each arity that leaves out only
    /// defaulted parameters, compile a wrapper that calls `callee` normally;
    /// ordinary call compilation inside it fills the impl's own defaults.
    /// register_trait_dispatch_aliases finds the wrappers by the "__dflt"
    /// marker in their name.
    fn compile_reduced_arity_wrappers(&mut self, def: &FnDef, callee: &str) -> Result<(), CompileError> {
        if def.clauses.len() != 1 {
            return Ok(());
        }
        let params = def.clauses[0].params.clone();
        let full = params.len();
        let required = params.iter().take_while(|p| p.default.is_none()).count();
        let simple = params.iter()
            .all(|p| matches!(p.pattern, nostos_syntax::ast::Pattern::Var(_)));
        if !simple || required >= full {
            return Ok(());
        }
        for arity in required..full {
            if params[arity..].iter().any(|p| p.default.is_none()) {
                continue;
            }
            let span = def.span;
            let args: Vec<nostos_syntax::ast::CallArg> = params[..arity].iter().map(|p| {
                let ident = match &p.pattern {
                    nostos_syntax::ast::Pattern::Var(id) => id.clone(),
                    _ => unreachable!(),
                };
                nostos_syntax::ast::CallArg::Positional(Expr::Var(ident))
            }).collect();
            let callee_ident = nostos_syntax::Spanned::new(callee.to_string(), def.name.span);
            let body = Expr::Call(Box::new(Expr::Var(callee_ident)), vec![], args, span);
            let shim_params: Vec<nostos_syntax::ast::FnParam> = params[..arity].iter().map(|p| {
                let mut p = p.clone();
                p.default = None;
                p
            }).collect();
            let shim_def = FnDef {
                visibility: Visibility::Public,
                doc: None,
                decorators: vec![],
                name: nostos_syntax::Spanned::new(
                    format!("{}__dflt{}", callee, arity),
                    def.name.span),
                type_params: vec![],
                outer_type_params: def.outer_type_params.clone(),
                clauses: vec![nostos_syntax::ast::FnClause {
                    params: shim_params,
                    guard: None,
                    return_type: def.clauses[0].return_type.clone(),
                    body,
                    span,
                }],
                is_template: false,
                span,
            };
            self.fn_name_already_qualified = true;
            let shim_result = self.compile_fn_def(&shim_def);
            self.fn_name_already_qualified = false;
            shim_result?;
        }
        Ok(())
    }

    pub(super) fn compile_trait_impl_inner(&mut self, impl_def: &TraitImpl, register_only: bool) -> Result<(), CompileError> {
        let source_impl = impl_def;
        let (lettered_impl, letters) = self.with_type_param_letters(source_impl);
        let impl_def = &lettered_impl;
        // Get the type name from the type expression
        // Use unqualified name for method names (compile_fn_def will add module prefix)
        // Use qualified name for type_traits registration and param_types
        // BUT: builtin types should NOT be qualified (Int, String, etc. are global)
        let unqualified_type_name = self.type_expr_to_string(&impl_def.ty);
        let qualified_type_name = if self.is_builtin_type_name(&unqualified_type_name) {
            unqualified_type_name.clone()
        } else {
            // First try to resolve through imports (e.g., "Box" -> "Containers.Box")
            // This handles the case where a type is imported from a module and a trait
            // is implemented on it outside the module.
            // For specialized types like "Container[Int]", extract the base name "Container"
            // for import lookup, then reattach the type args to the qualified name.
            let (base_name, type_args_suffix) = if let Some(bracket_pos) = unqualified_type_name.find('[') {
                (&unqualified_type_name[..bracket_pos], Some(&unqualified_type_name[bracket_pos..]))
            } else {
                (unqualified_type_name.as_str(), None)
            };
            if let Some(imported) = self.imports.get(base_name) {
                if let Some(suffix) = type_args_suffix {
                    format!("{}{}", imported, suffix)
                } else {
                    imported.clone()
                }
            } else if let Some(imported) = self.imports.get(&unqualified_type_name) {
                imported.clone()
            } else if base_name.contains('.')
                && (self.type_defs.contains_key(base_name) || self.types.contains_key(base_name))
            {
                // The impl names the type by its full module path
                // (`task.Task: Ord`): that IS the canonical name. Prefixing
                // the impl's own module would register the methods under a
                // key dispatch never looks up, silently ignoring the impl.
                unqualified_type_name.clone()
            } else {
                self.qualify_name(&unqualified_type_name)
            }
        };
        // Check if this is a bare (unparameterized) impl on a generic type.
        // E.g., `Box: Showable` where Box has type params [A] - the impl doesn't
        // specify type args, so self should use "_" (wildcard) to avoid TypeArityMismatch.
        // But `Container[Int]: HasValue` specifies the type arg, so self should be
        // "Container[Int]" which has correct arity.
        // Type args that are VARIABLES (`Pack[T]: Area when T: Area`) do not
        // make the impl concrete: they name the type's params, optionally
        // binding them in the when clause. Only concrete args (Container[Int])
        // specialize the impl.
        let specified_args_are_vars = if let nostos_syntax::TypeExpr::Generic(_, args) = &impl_def.ty {
            !args.is_empty() && args.iter().all(|a| {
                if let nostos_syntax::TypeExpr::Name(id) = a {
                    let n = &id.node;
                    impl_def.when_clause.iter().any(|(wn, _)| wn.node == *n)
                        || (n.len() == 1 && n.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                        || n.chars().all(|c| c.is_ascii_lowercase() || c == '_')
                } else {
                    false
                }
            })
        } else {
            false
        };
        let impl_specifies_type_args = unqualified_type_name.contains('[') && !specified_args_are_vars;
        // With var-only args the impl is the generic impl of the bare type:
        // drop the "[T]" suffix everywhere, as if written `Pack: Area`.
        let (unqualified_type_name, qualified_type_name) = if specified_args_are_vars {
            (
                unqualified_type_name.split('[').next().unwrap_or(&unqualified_type_name).to_string(),
                qualified_type_name.split('[').next().unwrap_or(&qualified_type_name).to_string(),
            )
        } else {
            (unqualified_type_name, qualified_type_name)
        };
        let type_def_for_impl = self.type_defs.get(&qualified_type_name)
            .or_else(|| self.type_defs.get(&unqualified_type_name));
        // Check if type is generic: either from type_defs (user-defined) or built-in generics.
        // Built-in types like List, Map, Set, Option, Result are NOT in type_defs but are
        // still generic - they need parameterized self types for trait impls.
        let builtin_generic_params: Option<&[&str]> = if !impl_specifies_type_args {
            match unqualified_type_name.as_str() {
                "List" | "Set" | "Array" => Some(&["a"]),
                "Map" => Some(&["k", "v"]),
                "Option" => Some(&["a"]),
                "Result" => Some(&["a", "b"]),
                "IO" => Some(&["a"]),
                _ => None,
            }
        } else {
            None
        };
        let impl_type_is_generic = !impl_specifies_type_args
            && (type_def_for_impl.map(|td| !td.type_params.is_empty()).unwrap_or(false)
                || builtin_generic_params.is_some());
        // For generic types without specified type args, build a parameterized type string
        // with lowercase type variables. E.g., Box[A] → "Box[a]", Pair[A,B] → "Pair[a, b]".
        // This preserves the base type name (for field access/trait dispatch) while using
        // fresh type vars (to avoid TypeArityMismatch with concrete instantiations).
        let generic_self_type = if impl_type_is_generic {
            if let Some(params) = builtin_generic_params {
                Some(format!("{}[{}]", unqualified_type_name, params.join(", ")))
            } else {
                type_def_for_impl.map(|td| {
                    let vars = self.type_var_names(td, &letters);
                    format!("{}[{}]", unqualified_type_name, vars.join(", "))
                })
            }
        } else {
            None
        };

        // Owned copy of the impl type's param names, for stamping onto the
        // method FnDefs below without holding a borrow of self.type_defs.
        let impl_type_param_names: Vec<nostos_syntax::ast::Ident> = if impl_type_is_generic {
            type_def_for_impl
                .map(|td| {
                    td.type_params.iter().zip(self.type_var_names(td, &letters))
                        .map(|(p, var)| Spanned::new(var, p.name.span))
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        // The when-clause names refer to the impl's OWN declared arg names
        // (`Pack[E]: Desc when E: Desc`), which need not equal the type
        // definition's param names that impl_type_param_names carries ("t").
        // Map each type-param POSITION to its when-clause constraints via the
        // impl head's declared args, with a case-insensitive name match as
        // fallback for impl heads that do not spell the args.
        let impl_when_constraints_by_pos: Vec<Vec<nostos_syntax::ast::Ident>> = {
            let declared_args: Vec<Option<String>> =
                if let nostos_syntax::TypeExpr::Generic(_, args) = &impl_def.ty {
                    args.iter().map(|a| match a {
                        nostos_syntax::TypeExpr::Name(id) => Some(id.node.clone()),
                        _ => None,
                    }).collect()
                } else {
                    Vec::new()
                };
            impl_type_param_names.iter().enumerate().map(|(i, p)| {
                let declared = declared_args.get(i).and_then(|o| o.as_deref());
                impl_def.when_clause.iter()
                    .find(|(n, _)| declared == Some(n.node.as_str())
                        || n.node.eq_ignore_ascii_case(&p.node))
                    .map(|(_, cs)| cs.clone())
                    .unwrap_or_default()
            }).collect()
        };

        let unqualified_trait_name = impl_def.trait_name.node.clone();
        // Qualify trait name for lookup (trait defined in same module)
        let qualified_trait_name = self.qualify_name(&unqualified_trait_name);

        // Check that the trait exists (unless it's a built-in derivable trait)
        // Try: qualified name, unqualified name, imported name, or builtin
        let imported_trait_name = self.imports.get(&unqualified_trait_name).cloned();
        let trait_exists = self.trait_defs.contains_key(&qualified_trait_name)
            || self.trait_defs.contains_key(&unqualified_trait_name)
            || imported_trait_name.as_ref().map(|n| self.trait_defs.contains_key(n)).unwrap_or(false)
            || self.is_builtin_derivable_trait(&unqualified_trait_name);
        if !trait_exists {
            return Err(CompileError::UnknownTrait {
                name: unqualified_trait_name,
                span: impl_def.trait_name.span,
            });
        }
        // Use the name that exists in trait_defs
        let trait_name = if self.trait_defs.contains_key(&qualified_trait_name) {
            qualified_trait_name
        } else if let Some(ref imported) = imported_trait_name {
            if self.trait_defs.contains_key(imported) {
                imported.clone()
            } else {
                unqualified_trait_name
            }
        } else {
            unqualified_trait_name
        };

        // Impl blocks for the same (type, trait) within ONE module merge their
        // clauses (pattern-dispatching trait methods split across blocks are a
        // feature). A method implemented again from a DIFFERENT module is a
        // conflict: the blocks cannot merge, so one silently overwrote the
        // other with the winner decided by compilation order.
        let owner_module = self.module_path.join(".");
        for method in &impl_def.methods {
            let key = (qualified_type_name.clone(), trait_name.clone(), method.name.node.clone());
            if let Some(prev_module) = self.trait_impl_method_owner.get(&key) {
                if *prev_module != owner_module {
                    return Err(CompileError::TypeError {
                        message: format!(
                            "duplicate implementation of `{}.{}` for type `{}`: already implemented in module `{}`",
                            trait_name, method.name.node, qualified_type_name,
                            if prev_module.is_empty() { "<main>" } else { prev_module }
                        ),
                        span: impl_def.span,
                    });
                }
            } else {
                self.trait_impl_method_owner.insert(key, owner_module.clone());
            }
        }

        // Check that all supertraits are already implemented for this type
        if let Some(trait_info) = self.trait_defs.get(&trait_name) {
            let super_traits = trait_info.super_traits.clone();
            for supertrait in &super_traits {
                // Check all supertraits (including transitive ones)
                if !self.type_implements_trait_recursive(&qualified_type_name, supertrait) {
                    return Err(CompileError::MissingSupertraitImpl {
                        type_name: unqualified_type_name.clone(),
                        trait_name: trait_name.clone(),
                        supertrait: supertrait.clone(),
                        span: impl_def.trait_name.span,
                    });
                }
            }
        }

        // Record method names for deferred completeness check. Methods may be spread
        // across multiple impl blocks for the same (type, trait) pair.
        {
            let key = (unqualified_type_name.clone(), trait_name.clone());
            let method_names_this_block: HashSet<String> = impl_def.methods.iter()
                .map(|m| m.name.node.clone())
                .collect();
            let entry = self.pending_trait_completeness
                .entry(key)
                .or_insert_with(|| (HashSet::new(), impl_def.trait_name.span));
            entry.0.extend(method_names_this_block);
        }

        // Check that impl method signatures match the trait definition
        if let Some(trait_info) = self.resolve_trait_info(&trait_name).cloned() {
            for impl_method in &source_impl.methods {
                let method_name = impl_method.name.node.as_str();
                let candidates: Vec<&TraitMethodInfo> = trait_info.methods.iter()
                    .filter(|m| m.name == method_name)
                    .collect();
                if !candidates.is_empty() {
                    if let Some(clause) = impl_method.clauses.first() {
                        let impl_param_count = clause.params.len();
                        // An overloaded trait method has one declaration per
                        // arity: the impl method implements the overload with
                        // ITS arity. A name-only lookup compared against one
                        // arbitrary arity and rejected valid overload impls.
                        let Some(trait_method) = candidates.iter()
                            .find(|m| m.param_count == impl_param_count)
                            .copied()
                        else {
                            let expected = candidates.iter()
                                .map(|m| m.param_count.to_string())
                                .collect::<Vec<_>>()
                                .join(" or ");
                            return Err(CompileError::TraitMethodSignatureMismatch {
                                method: method_name.to_string(),
                                ty: unqualified_type_name.clone(),
                                trait_name: trait_name.clone(),
                                detail: format!(
                                    "expected {} parameter(s), found {}",
                                    expected, impl_param_count
                                ),
                                span: impl_method.name.span,
                            });
                        };

                        // Check parameter types match (where both are explicitly annotated)
                        for (i, impl_param) in clause.params.iter().enumerate() {
                            if let Some(ref impl_ty) = impl_param.ty {
                                if let Some((_, ref trait_ty_str)) = trait_method.param_types.get(i) {
                                    if trait_ty_str != "_" && !trait_ty_str.contains("->") {
                                        let impl_ty_str = self.type_expr_to_string(impl_ty);
                                        // Substitute Self with the implementing type name for comparison
                                        let expected_ty = trait_ty_str.replace("Self", &unqualified_type_name);
                                        if impl_ty_str != expected_ty {
                                            let param_name = trait_method.param_types.get(i)
                                                .map(|(n, _)| n.as_str())
                                                .unwrap_or("?");
                                            return Err(CompileError::TraitMethodSignatureMismatch {
                                                method: method_name.to_string(),
                                                ty: unqualified_type_name.clone(),
                                                trait_name: trait_name.clone(),
                                                detail: format!(
                                                    "parameter `{}` has type `{}`, but trait expects `{}`",
                                                    param_name, impl_ty_str, expected_ty
                                                ),
                                                span: impl_method.name.span,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Register the trait implementation FIRST so recursive trait method calls work
        // Track which traits this type implements (use qualified type name)
        // Avoid duplicates when pre_register_trait_impl and compile_trait_impl both run
        let traits_vec = self.type_traits
            .entry(qualified_type_name.clone())
            .or_insert_with(Vec::new);
        if !traits_vec.contains(&trait_name) {
            traits_vec.push(trait_name.clone());
            // Invalidate the cached HM base env so the new trait impl is reflected
            // in subsequent type inference calls. The cache is rebuilt lazily on next use.
            self.cached_hm_base_env = None;
        }
        // Also register under base type names so find_trait_method can find the trait:
        // 1. Module-qualified without type args: "types.Either2" (for cross-module lookup)
        // 2. Short base without module prefix: "Either2" (for unqualified lookup)
        let base_for_traits = if let Some(bracket_pos) = qualified_type_name.find('[') {
            &qualified_type_name[..bracket_pos]
        } else {
            qualified_type_name.as_str()
        };
        // Register under module-qualified base (without type args)
        if base_for_traits != qualified_type_name {
            let traits_vec_base = self.type_traits
                .entry(base_for_traits.to_string())
                .or_insert_with(Vec::new);
            if !traits_vec_base.contains(&trait_name) {
                traits_vec_base.push(trait_name.clone());
            }
        }
        // Register under short base (without module prefix or type args)
        let short_base = base_for_traits.rsplit('.').next().unwrap_or(base_for_traits);
        if short_base != qualified_type_name && short_base != base_for_traits {
            let traits_vec2 = self.type_traits
                .entry(short_base.to_string())
                .or_insert_with(Vec::new);
            if !traits_vec2.contains(&trait_name) {
                traits_vec2.push(trait_name.clone());
            }
        }
        // Tell the HM env which bare keys are real impls and which only
        // exist so dispatch lookups find the trait: "Box[Int]: Pretty"
        // registers "Box" too, and treating that alias as an impl made the
        // specialized impl cover EVERY instantiation (Box[String] silently
        // ran the Int impl).
        if qualified_type_name.contains('[') {
            for alias in [base_for_traits, short_base] {
                if alias != qualified_type_name {
                    self.specialized_impl_alias_keys
                        .insert((alias.to_string(), trait_name.clone()));
                }
            }
        } else {
            self.genuine_impl_keys
                .insert((qualified_type_name.clone(), trait_name.clone()));
            if short_base != qualified_type_name {
                self.genuine_impl_keys
                    .insert((short_base.to_string(), trait_name.clone()));
            }
        }

        // Pre-compute trait param types for each method (clone to avoid borrow issues).
        // Keyed by (name, param_count): an overloaded trait method has one
        // entry PER ARITY, and a name-only map let the last arity shadow the
        // others, enriching an impl method with another overload's types.
        let trait_method_params: HashMap<(String, usize), Vec<(String, String)>> = self.trait_defs.get(&trait_name)
            .map(|ti| ti.methods.iter()
                .map(|m| ((m.name.clone(), m.param_count), m.param_types.clone()))
                .collect())
            .unwrap_or_default();

        // Record the implementing type before any method BODY compiles:
        // self_type_from_current_fn resolves `Self` in a body
        // ("Int.Seeded.pair" -> Int) from trait_impls, but THIS impl is only
        // registered there at the end, after its methods have compiled — so an
        // override written as `pair() = (Self.seed(), ..)` could not resolve
        // Self. A dedicated context field avoids pre-inserting into
        // trait_impls, which runtime-dispatch (__dyn) decisions also consult.
        let saved_impl_self_type = self.current_impl_self_type.take();
        self.current_impl_self_type = Some((qualified_type_name.clone(), trait_name.clone()));

        // FORWARD DECLARATION PASS: Add all trait impl methods to function_indices AND functions
        // before compiling any of them, to enable recursive calls via resolve_function_call
        for method in &impl_def.methods {
            let method_name = method.name.node.clone();
            // Use qualified_type_name so cross-module trait impls register with the
            // correct type prefix (e.g., "types.Shape" not "display.Shape").
            // This ensures find_trait_method can find the function.
            // IMPORTANT: Strip type args from the type name for the function key.
            // find_trait_method always looks up by base name (e.g., "List" not "List[a]"),
            // so the function key must also use the base name. Type args are encoded in
            // the signature suffix (after /) for overload resolution.
            let base_qualified_type = if let Some(bracket_pos) = qualified_type_name.find('[') {
                &qualified_type_name[..bracket_pos]
            } else {
                qualified_type_name.as_str()
            };
            let local_method_name = format!("{}.{}.{}", base_qualified_type, trait_name, method_name);
            let base_name = if base_qualified_type.contains('.') {
                // Type is already fully qualified from another module - use as-is
                local_method_name.clone()
            } else {
                self.qualify_name(&local_method_name)
            };

            // Build signature from parameter types, enriched with trait definition types
            let impl_arity = method.clauses.first().map(|c| c.params.len()).unwrap_or(0);
            let trait_pts = trait_method_params.get(&(method_name.clone(), impl_arity));
            let param_types: Vec<String> = method.clauses.first()
                .map(|clause| clause.params.iter().enumerate()
                    .map(|(i, p)| {
                        // First try the impl's own type annotation
                        if let Some(t) = &p.ty {
                            return self.type_expr_to_string(t);
                        }
                        // Fall back to trait definition's type for this parameter
                        if let Some(tpts) = trait_pts {
                            if let Some((pname, trait_ty)) = tpts.get(i) {
                                if pname == "self" && matches!(p.pattern, Pattern::Var(_)) {
                                    // For "self" parameter with simple Var pattern, use the
                                    // implementing type. Skip for Variant patterns like
                                    // Circle(r) - those use pattern matching dispatch instead.
                                    // For generic types, use parameterized form (e.g., "Box[a]")
                                    // to preserve type name for field/trait dispatch while avoiding
                                    // TypeArityMismatch (bare "Box" has 0 args vs Box[Int] has 1).
                                    if let Some(ref gen_ty) = generic_self_type {
                                        return gen_ty.clone();
                                    }
                                    return unqualified_type_name.clone();
                                } else if trait_ty != "_" && !trait_ty.contains("->") {
                                    // Substitute Self with the implementing type.
                                    // For generic types, use parameterized form to avoid
                                    // TypeArityMismatch (e.g., "Pair" → "Pair[a, b]").
                                    let self_sub = if let Some(ref gen_ty) = generic_self_type {
                                        gen_ty.as_str()
                                    } else {
                                        unqualified_type_name.as_str()
                                    };
                                    return trait_ty.replace("Self", self_sub);
                                }
                            }
                        }
                        // Builtin traits (Show, Eq, Hash, Copy) have no trait
                        // definition to take parameter types from, but the
                        // `self` parameter still has the implementing type.
                        // Without it, a when-clause bounded impl's method is
                        // forward-declared with no self annotation, and its
                        // monomorphization cannot bind the type parameters
                        // (show on Wrap[Int] inferred self as Int).
                        if i == 0 {
                            if let Pattern::Var(id) = &p.pattern {
                                if id.node == "self" {
                                    if let Some(ref gen_ty) = generic_self_type {
                                        return gen_ty.clone();
                                    }
                                    return unqualified_type_name.clone();
                                }
                            }
                        }
                        "_".to_string()
                    })
                    .collect())
                .unwrap_or_default();
            let arity = param_types.len();
            let signature = param_types.join(",");
            let full_name = format!("{}/{}", base_name, signature);

            // Build a signature string for HM inference.
            // This allows cross-module trait methods to be visible to the type inference
            // engine, enabling generic functions to call trait methods on unresolved types.
            let sig_string = {
                let trait_method_info = self.trait_defs.get(&trait_name)
                    .and_then(|ti| ti.methods.iter()
                        .find(|m| m.name == method_name && m.param_count == impl_arity));
                let ret_type = trait_method_info
                    .map(|m| {
                        let self_sub = if let Some(ref gen_ty) = generic_self_type {
                            gen_ty.as_str()
                        } else {
                            unqualified_type_name.as_str()
                        };
                        m.return_type.replace("Self", self_sub)
                    })
                    .unwrap_or_else(|| "_".to_string());
                let params_str = param_types.iter()
                    .map(|t| if t == "_" { "a".to_string() } else { t.clone() })
                    .collect::<Vec<_>>()
                    .join(" -> ");
                if params_str.is_empty() {
                    format!("() -> {}", ret_type)
                } else {
                    format!("{} -> {}", params_str, ret_type)
                }
            };

            // Add placeholder to functions for resolve_function_call to find
            if !self.functions.contains_key(&full_name) {
                let placeholder = FunctionValue {
                    name: full_name.clone(),
                    arity,
                    param_names: vec![],
                    code: Arc::new(Chunk::new()),
                    module: if self.module_path.is_empty() { None } else { Some(self.module_path.join(".")) },
                    source_span: None,
                    jit_code: None,
                    call_count: std::sync::atomic::AtomicU32::new(0),
                    debug_symbols: vec![],
                    source_code: None,
                    source_file: None,
                    doc: None,
                    signature: Some(sig_string.clone()),
                    param_types: param_types.clone(),
                    return_type: None,
                    required_params: {
                        // Compute required_params for trait methods with default parameters
                        // so that resolve_function_call can find the method when called
                        // with fewer arguments (e.g., n.add() when add has a default param)
                        if let Some(clause) = method.clauses.first() {
                            let req = clause.params.iter().filter(|p| p.default.is_none()).count();
                            if req < arity { Some(req) } else { None }
                        } else {
                            None
                        }
                    },
                };
                self.functions.insert(full_name.clone(), Arc::new(placeholder));

                // Update functions_by_base index
                let fn_base = full_name.split('/').next().unwrap_or(&full_name);
                self.functions_by_base
                    .entry(fn_base.to_string())
                    .or_insert_with(HashSet::new)
                    .insert(full_name.clone());

                // Update function_prefixes index for O(1) module existence checks
                let parts: Vec<&str> = fn_base.split('.').collect();
                let mut prefix = String::new();
                for part in parts.iter().take(parts.len().saturating_sub(1)) {
                    if !prefix.is_empty() {
                        prefix.push('.');
                    }
                    prefix.push_str(part);
                    self.function_prefixes.insert(format!("{}.", prefix));
                }
            }

            // Forward-declare the method's AST under the impl key: dispatch
            // decisions (is the target a bounded generic stub? what are its
            // defaults?) read fn_asts, and without this a FORWARD reference
            // (fb's body calling fc before fc compiled) sees nothing and
            // emits a direct call to the empty placeholder.
            if !self.fn_asts.contains_key(&full_name) {
                let mut fwd_def = method.clone();
                if fwd_def.type_params.is_empty() && !impl_type_param_names.is_empty() {
                    fwd_def.type_params = impl_type_param_names.iter().enumerate().map(|(i, p)| {
                        let constraints = impl_when_constraints_by_pos.get(i).cloned().unwrap_or_default();
                        nostos_syntax::ast::TypeParam {
                            name: nostos_syntax::Spanned::new(p.node.to_lowercase(), p.span),
                            constraints,
                        }
                    }).collect();
                }
                // Carry the same parameter annotations the compile phase
                // injects (self as the implementing type, trait-declared
                // param types): a monomorphization from this forward AST
                // must infer the body with self's fields and methods known,
                // whatever order the modules compile in.
                for clause in &mut fwd_def.clauses {
                    for (i, param) in clause.params.iter_mut().enumerate() {
                        if param.ty.is_none() {
                            if let Some(ts) = param_types.get(i) {
                                if ts != "_" && !ts.contains("->") {
                                    if let Some(type_expr) = self.parse_return_type_expr(ts) {
                                        param.ty = Some(type_expr);
                                    }
                                }
                            }
                        }
                    }
                }
                self.fn_asts.insert(full_name.clone(), fwd_def);
                self.fn_ast_imports.insert(full_name.clone(), self.imports.clone());
                let fn_base_ast = full_name.split('/').next().unwrap_or(&full_name);
                self.fn_asts_by_base
                    .entry(fn_base_ast.to_string())
                    .or_insert_with(HashSet::new)
                    .insert(full_name.clone());
            }

            // Add to function_indices if not already there
            if !self.function_indices.contains_key(&full_name) {
                let idx = self.function_list.len() as u16;
                self.function_indices.insert(full_name.clone(), idx);
                self.function_list.push(full_name.clone());
            }

            // Register trait method UFCS signature for HM inference via unified registration.
            // This enables check_pending_method_calls to find trait methods on custom
            // types, which is essential for chained method calls (e.g., x.bimap(...).bimap(...)).
            // NOTE: Cannot use pending_fn_signatures because compile_all clears non-stdlib entries.
            {
                // Build function type with unique var IDs for untyped params.
                // Start counter high to avoid conflicts with a=1, b=2, etc.
                let mut trait_var_counter = 100u32;
                let hm_param_types: Vec<nostos_types::Type> = param_types.iter()
                    .enumerate()
                    .map(|(idx, pt)| {
                        if pt == "_" {
                            trait_var_counter += 1;
                            nostos_types::Type::Var(trait_var_counter)
                        } else if idx == 0 && impl_specifies_type_args {
                            // For concrete generic impls like Holder[Int]: Measurable,
                            // generalize the self type to use fresh type variables
                            // (e.g., Holder[?X] instead of Holder[Int]).
                            // Without this, multiple impls (Holder[Int], Holder[String])
                            // overwrite each other under the same key and the last wins.
                            let base_ty = self.type_name_to_type(pt);
                            if let nostos_types::Type::Named { ref name, ref args } = base_ty {
                                if !args.is_empty() {
                                    let generic_args: Vec<nostos_types::Type> = args.iter().map(|_| {
                                        trait_var_counter += 1;
                                        nostos_types::Type::Var(trait_var_counter)
                                    }).collect();
                                    nostos_types::Type::Named { name: name.clone(), args: generic_args }
                                } else {
                                    base_ty
                                }
                            } else {
                                base_ty
                            }
                        } else {
                            self.type_name_to_type(pt)
                        }
                    })
                    .collect();

                // Get return type from trait definition or method body analysis
                let hm_ret_type = if let Some(trait_info) = self.trait_defs.get(&trait_name) {
                    if let Some(trait_method) = trait_info.methods.iter()
                        .find(|m| m.name == method_name && m.param_count == arity)
                    {
                        let ret_type = &trait_method.return_type;
                        if ret_type != "()" && ret_type != "_" && !ret_type.is_empty()
                            && !ret_type.chars().next().map(|c| c.is_lowercase()).unwrap_or(false)
                            && !ret_type.contains("->")
                        {
                            let self_sub = generic_self_type.as_deref()
                                .unwrap_or(unqualified_type_name.as_str());
                            let mut resolved_ret = ret_type.replace("Self", self_sub);
                            // Handle bare generic return types (e.g., "Either" → "Either[a, b]")
                            if !resolved_ret.contains('[') && !resolved_ret.contains('(') {
                                let ret_td = self.type_defs.get(&self.qualify_name(&resolved_ret))
                                    .or_else(|| self.type_defs.get(resolved_ret.as_str()));
                                if let Some(td) = ret_td {
                                    if !td.type_params.is_empty() {
                                        let vars = self.type_var_names(td, &letters);
                                        resolved_ret = format!("{}[{}]", resolved_ret, vars.join(", "));
                                    }
                                }
                            }
                            self.type_name_to_type(&resolved_ret)
                        } else {
                            self.infer_return_type_from_method_body(method, &unqualified_type_name, &generic_self_type)
                                .unwrap_or_else(|| {
                                    trait_var_counter += 1;
                                    nostos_types::Type::Var(trait_var_counter)
                                })
                        }
                    } else {
                        trait_var_counter += 1;
                        nostos_types::Type::Var(trait_var_counter)
                    }
                } else {
                    trait_var_counter += 1;
                    nostos_types::Type::Var(trait_var_counter)
                };

                // when-clause bounds become var_bounds on the self type's
                // arg vars, so HM emits HasTrait constraints at call sites
                // (Pack[String].area() fails when the impl needs T: Area).
                let mut when_var_bounds: Vec<(u32, String)> = Vec::new();
                if !impl_def.when_clause.is_empty() {
                    if let Some(nostos_types::Type::Named { args, .. }) = hm_param_types.first() {
                        for (idx, bounds) in impl_when_constraints_by_pos.iter().enumerate() {
                            if let Some(nostos_types::Type::Var(id)) = args.get(idx) {
                                for b in bounds {
                                    when_var_bounds.push((*id, b.node.clone()));
                                }
                            }
                        }
                    }
                }

                let fn_type = nostos_types::FunctionType {
                    required_params: {
                        if let Some(clause) = method.clauses.first() {
                            let req = clause.params.iter().filter(|p| p.default.is_none()).count();
                            if req < arity { Some(req) } else { None }
                        } else {
                            None
                        }
                    },
                    type_params: vec![],
                    params: hm_param_types,
                    ret: Box::new(hm_ret_type),
                    var_bounds: when_var_bounds,
                };

                // Use unified registration to ensure all key variants are registered consistently.
                self.register_ufcs_method(
                    &unqualified_type_name,
                    &qualified_type_name,
                    &method_name,
                    fn_type,
                    Some(method),
                );

                // A trait method's effective calling convention includes the
                // IMPL's parameter defaults: relax the trait declaration's
                // required_params to the smallest requirement any impl
                // provides, so inference accepts x.label() on a still-unknown
                // receiver when the impls default the trailing parameters.
                if let Some(clause) = method.clauses.first() {
                    let req = clause.params.iter().filter(|p| p.default.is_none()).count();
                    if req < arity {
                        if let Some(trait_info) = self.trait_defs.get_mut(&trait_name) {
                            if let Some(tm) = trait_info.methods.iter_mut()
                                .find(|m| m.name == method_name && m.param_count == arity)
                            {
                                let cur = tm.required_params.unwrap_or(tm.param_count);
                                if req < cur {
                                    tm.required_params = Some(req);
                                }
                            }
                        }
                    }
                }
            }
        }

        // In register_only mode, we've done validation + forward declaration.
        // Return early so that ALL trait impl methods are registered before
        // any bodies are compiled (fixes cross-trait method visibility).
        if register_only {
            return Ok(());
        }

        // Merge same-named methods into multi-clause functions.
        // When a trait impl has multiple clauses for the same method (e.g., pattern matching
        // on variant constructors like `speak(Cat) = "meow"` and `speak(Dog) = "woof"`),
        // they are parsed as separate FnDefs. We need to merge them into a single FnDef
        // with multiple clauses so that compile_fn_def generates proper multi-clause dispatch.
        let merged_methods: Vec<FnDef> = {
            // Group by (name, arity): clause merging serves pattern-matching
            // dispatch (Circle(r) | Square(s)), which always has one arity.
            // Grouping by name alone fused an overloaded method's arities
            // into one multi-clause def, which fails the inter-clause arity
            // check ("expected 1, found 2" pointing at the definition).
            let mut method_groups: Vec<((String, usize), FnDef)> = Vec::new();
            for method in &impl_def.methods {
                let name = method.name.node.clone();
                let arity = method.clauses.first().map(|c| c.params.len()).unwrap_or(0);
                if let Some(existing) = method_groups.iter_mut()
                    .find(|((n, a), _)| *n == name && *a == arity)
                {
                    // Merge clauses into existing group
                    existing.1.clauses.extend(method.clauses.clone());
                    // Extend the span to cover all clauses
                    existing.1.span = Span::new(existing.1.span.start, method.span.end);
                } else {
                    method_groups.push(((name, arity), method.clone()));
                }
            }
            method_groups.into_iter().map(|(_, def)| def).collect()
        };

        // Compile each method as a function with a special qualified name: Type.Trait.method
        // Use unqualified type name here because compile_fn_def will add module prefix
        // IMPORTANT: Strip type args from the type name for the function key.
        // This must match the forward declaration pass which also strips type args.
        let bare_unqualified_type_name = if let Some(bracket_pos) = unqualified_type_name.find('[') {
            &unqualified_type_name[..bracket_pos]
        } else {
            unqualified_type_name.as_str()
        };
        let mut method_names = Vec::new();
        for method in &merged_methods {
            let method_name = method.name.node.clone();
            // Use unqualified type name for method - compile_fn_def adds module prefix
            let local_method_name = format!("{}.{}.{}", bare_unqualified_type_name, trait_name, method_name);
            // The fully qualified method name (for registration)
            // For cross-module trait impls, the correct key uses the type's original module
            // prefix, not the current module prefix. E.g., "types.Shape.display.Displayable.display"
            // not "display.Shape.display.Displayable.display"
            let compile_fn_def_name = self.qualify_name(&local_method_name);
            let base_qualified_type_for_body = if let Some(bracket_pos) = qualified_type_name.find('[') {
                &qualified_type_name[..bracket_pos]
            } else {
                qualified_type_name.as_str()
            };
            let qualified_method_name = if base_qualified_type_for_body.contains('.') && qualified_type_name != self.qualify_name(&unqualified_type_name) {
                // Cross-module: type is from another module, use its qualified name
                format!("{}.{}.{}", base_qualified_type_for_body, trait_name, method_name)
            } else {
                compile_fn_def_name.clone()
            };

            // Create a modified FnDef with the method name.
            // For cross-module trait impls (type from another module), use the fully qualified
            // name so compile_fn_def registers the function under the correct key that
            // find_trait_method will look up.
            let is_cross_module = qualified_type_name.contains('.') && qualified_type_name != self.qualify_name(&unqualified_type_name);
            let fn_def_name = if is_cross_module {
                // Use qualified_method_name directly; we'll temporarily clear module_path
                // so compile_fn_def's qualify_name is a no-op
                qualified_method_name.clone()
            } else {
                local_method_name.clone()
            };
            let mut modified_def = method.clone();
            modified_def.name = Spanned::new(fn_def_name.clone(), method.name.span);
            modified_def.visibility = Visibility::Public; // Trait methods are always callable

            // A generic impl's methods are generic functions: carry the type
            // params (with the when-clause bounds) onto the method FnDef, so
            // compile_fn_def defers unresolved trait methods on bound params
            // to monomorphization instead of erroring, and HM sees the bounds.
            if modified_def.type_params.is_empty() && !impl_type_param_names.is_empty() {
                modified_def.type_params = impl_type_param_names.iter().enumerate().map(|(i, p)| {
                    let constraints = impl_when_constraints_by_pos.get(i).cloned().unwrap_or_default();
                    // The injected self annotation writes the params in
                    // lowercase (Duo[a, b]); the type params must match it
                    // for call-site bound checks to map args to params.
                    nostos_syntax::ast::TypeParam {
                        name: nostos_syntax::Spanned::new(p.node.to_lowercase(), p.span),
                        constraints,
                    }
                }).collect();
            }

            // Propagate return type from trait definition to implementation.
            // If the trait defines a return type (e.g., `area(self) -> Int`) but the impl
            // doesn't have one, inject it so type checking catches mismatches.
            // Inject return type from trait definition so type checking catches mismatches.
            // Skip unit "()", type variables (lowercase start), and function types (contain "->").
            // Self is resolved to the implementing type name (e.g., Self -> Counter).
            if let Some(trait_info) = self.trait_defs.get(&trait_name) {
                let ret_inject_arity = method.clauses.first().map(|c| c.params.len()).unwrap_or(0);
                if let Some(trait_method) = trait_info.methods.iter()
                    .find(|m| m.name == method_name && m.param_count == ret_inject_arity)
                {
                    let ret_type = &trait_method.return_type;
                    let is_injectable = ret_type != "()"
                        // "_" = mentions a method-level type parameter:
                        // polymorphic per call, nothing to inject.
                        && ret_type != "_"
                        && !ret_type.chars().next().map(|c| c.is_lowercase()).unwrap_or(false)
                        && !ret_type.contains("->");
                    if is_injectable {
                        // Substitute Self with the implementing type.
                        // For generic types, use parameterized form to avoid TypeArityMismatch.
                        let self_sub = if let Some(ref gen_ty) = generic_self_type {
                            gen_ty.as_str()
                        } else {
                            unqualified_type_name.as_str()
                        };
                        let mut resolved_ret = ret_type.replace("Self", self_sub);
                        // If the resolved return type is a bare generic name (no type args),
                        // construct parameterized form with type variables to preserve the base
                        // type name while avoiding TypeArityMismatch.
                        // E.g., "Maybe" → "Maybe[a]", "Either" → "Either[a, b]"
                        if !resolved_ret.contains('[') && !resolved_ret.contains('(') {
                            let resolved_name = if let Some(imported) = self.imports.get(resolved_ret.as_str()) {
                                imported.as_str()
                            } else {
                                resolved_ret.as_str()
                            };
                            let qualified_ret_name = self.qualify_name(resolved_name);
                            let td = self.type_defs.get(&qualified_ret_name)
                                .or_else(|| self.type_defs.get(resolved_name))
                                .or_else(|| self.type_defs.get(resolved_ret.as_str()));
                            if let Some(td) = td {
                                if !td.type_params.is_empty() {
                                    let vars = self.type_var_names(td, &letters);
                                    resolved_ret = format!("{}[{}]", resolved_ret, vars.join(", "));
                                }
                            }
                        }
                        if let Some(return_type_expr) = self.parse_return_type_expr(&resolved_ret) {
                            let mut injected = false;
                            for clause in &mut modified_def.clauses {
                                if clause.return_type.is_none() {
                                    clause.return_type = Some(return_type_expr.clone());
                                    injected = true;
                                }
                            }
                            if injected {
                                // Track that this method had its return type injected
                                // Use fn_def_name since that's what compile_fn_def sees as def.name.node
                                self.trait_return_type_injected.insert(fn_def_name.clone());
                            }
                        }
                    }
                }
            }

            // Inject parameter types from trait definition into impl methods
            // that lack their own type annotations. This ensures type checking catches
            // mismatches at call sites (e.g., passing String where trait says Int).
            let impl_arity = method.clauses.first().map(|c| c.params.len()).unwrap_or(0);
            if let Some(tpts) = trait_method_params.get(&(method_name.clone(), impl_arity)) {
                for clause in &mut modified_def.clauses {
                    for (i, param) in clause.params.iter_mut().enumerate() {
                        if param.ty.is_none() {
                            if let Some((pname, trait_ty)) = tpts.get(i) {
                                if pname == "self" && matches!(param.pattern, Pattern::Var(_)) {
                                    // For "self" parameter with simple Var pattern, inject
                                    // the implementing type. This is critical for type_check_fn
                                    // to resolve field access on self and catch return type
                                    // mismatches. Skip for Variant patterns like Circle(r) -
                                    // injecting the parent type breaks pattern matching dispatch.
                                    // For generic types, inject parameterized form (e.g., "Box[a]")
                                    // to preserve type info for field/trait dispatch.
                                    let self_type_str = if let Some(ref gen_ty) = generic_self_type {
                                        gen_ty.as_str()
                                    } else {
                                        unqualified_type_name.as_str()
                                    };
                                    if let Some(type_expr) = self.parse_return_type_expr(self_type_str) {
                                        param.ty = Some(type_expr);
                                    }
                                } else if trait_ty != "_" && !trait_ty.contains("->") {
                                    // Substitute Self with the implementing type.
                                    // For generic types, use parameterized form.
                                    let self_sub = if let Some(ref gen_ty) = generic_self_type {
                                        gen_ty.as_str()
                                    } else {
                                        unqualified_type_name.as_str()
                                    };
                                    let resolved_ty = trait_ty.replace("Self", self_sub);
                                    if let Some(type_expr) = self.parse_return_type_expr(&resolved_ty) {
                                        param.ty = Some(type_expr);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Builtin traits (Show, Eq, Hash, Copy) have no trait definition
            // to take parameter types from, but the `self` parameter still has
            // the implementing type. Inject it here too, so the compiled
            // method's signature matches its forward declaration (both use the
            // implementing type, not "_") and callers resolve to the compiled
            // body instead of the empty placeholder.
            if trait_method_params.get(&(method_name.clone(), impl_arity)).is_none() {
                for clause in &mut modified_def.clauses {
                    if let Some(param) = clause.params.first_mut() {
                        if param.ty.is_none() {
                            if let Pattern::Var(id) = &param.pattern {
                                if id.node == "self" {
                                    let self_type_str = if let Some(ref gen_ty) = generic_self_type {
                                        gen_ty.as_str()
                                    } else {
                                        unqualified_type_name.as_str()
                                    };
                                    if let Some(type_expr) = self.parse_return_type_expr(self_type_str) {
                                        param.ty = Some(type_expr);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Set up param_types for Self-typed parameters before compiling
            // This allows type inference to work correctly for field access on self/other
            let saved_param_types = std::mem::take(&mut self.param_types);
            for clause in &method.clauses {
                for param in &clause.params {
                    // Check if this parameter's type is Self
                    let is_self_typed = param.ty.as_ref().map(|t| {
                        matches!(t, TypeExpr::Name(n) if n.node == "Self")
                    }).unwrap_or(false);

                    // For "self" parameter (first param in trait methods) or Self-typed params
                    if let Some(name) = self.pattern_binding_name(&param.pattern) {
                        if name == "self" || is_self_typed {
                            // For generic types, use parameterized form (e.g., "Box[a]")
                            // to preserve type name for field/trait dispatch.
                            let param_type_str = if let Some(ref gen_ty) = generic_self_type {
                                gen_ty.clone()
                            } else {
                                qualified_type_name.clone()
                            };
                            self.param_types.insert(name, self.type_name_to_type(&param_type_str));
                        }
                    }
                }
            }

            // For cross-module trait impls, the modified_def.name already contains
            // the fully qualified name (e.g., "defs.Widget.defs.Formatter.formatWidget").
            // Set a flag so compile_fn_def skips qualify_name on the function name,
            // but keeps module_path intact so the method body can resolve same-module
            // function calls correctly (e.g., calling helper functions in the impl module).
            if is_cross_module {
                self.fn_name_already_qualified = true;
            }
            self.compile_fn_def(&modified_def)?;

            // Restore param_types
            self.param_types = saved_param_types;

            // For cross-module trait impls, compile_fn_def registered the function under
            // the WRONG key (using current module prefix). Re-register under correct key.
            if compile_fn_def_name != qualified_method_name {
                let wrong_prefix = format!("{}/", compile_fn_def_name);
                let entries_to_move: Vec<(String, String)> = self.functions.keys()
                    .filter(|k| k.starts_with(&wrong_prefix))
                    .map(|k| {
                        let suffix = &k[compile_fn_def_name.len()..]; // e.g., "/Shape" or "/_"
                        (k.clone(), format!("{}{}", qualified_method_name, suffix))
                    })
                    .collect();

                for (wrong_key, correct_key) in entries_to_move {
                    if let Some(func) = self.functions.remove(&wrong_key) {
                        // Update function_indices to point to correct key
                        if let Some(idx) = self.function_indices.remove(&wrong_key) {
                            self.function_indices.insert(correct_key.clone(), idx);
                            if (idx as usize) < self.function_list.len() {
                                self.function_list[idx as usize] = correct_key.clone();
                            }
                        }
                        // Update functions_by_base index
                        let old_base = wrong_key.split('/').next().unwrap_or(&wrong_key);
                        if let Some(set) = self.functions_by_base.get_mut(old_base) {
                            set.remove(&wrong_key);
                        }
                        let new_base = correct_key.split('/').next().unwrap_or(&correct_key);
                        self.functions_by_base
                            .entry(new_base.to_string())
                            .or_insert_with(HashSet::new)
                            .insert(correct_key.clone());
                        // Also move fn_asts entry
                        if let Some(ast) = self.fn_asts.remove(&wrong_key) {
                            self.fn_asts.insert(correct_key.clone(), ast);
                        }
                        if let Some(imports) = self.fn_ast_imports.remove(&wrong_key) {
                            self.fn_ast_imports.insert(correct_key.clone(), imports);
                        }
                        self.functions.insert(correct_key, func);
                    }
                }
            }

            // Refine the registered UFCS return type with the HM-solved one.
            // An unannotated trait-method return is registered (above) as a
            // fresh Var, which left calls on a concrete receiver completely
            // unconstrained: an override returning Int used as a String
            // (x.d() ++ "!") compiled and panicked at runtime. Once the impl
            // body is compiled, HM knows the real return type; for a
            // non-generic impl, tighten the Var to the solved concrete type.
            if generic_self_type.is_none() && !impl_specifies_type_args {
                let prefix_q = format!("{}/", qualified_method_name);
                let prefix_c = format!("{}/", compile_fn_def_name);
                let solved_ret = self.inferred_fn_types.iter()
                    .find(|(k, _)| k.starts_with(&prefix_q) || k.starts_with(&prefix_c))
                    .map(|(_, (_, ft))| (*ft.ret).clone())
                    .filter(|r| !r.has_any_type_var());
                if let Some(solved) = solved_ret {
                    let bare_qualified = base_qualified_type_for_body;
                    let arity = method.clauses.first().map(|c| c.params.len()).unwrap_or(0);
                    let suffix = if arity == 0 {
                        "/".to_string()
                    } else {
                        format!("/{}", vec!["_"; arity].join(","))
                    };
                    for key in [
                        format!("{}.{}{}", bare_unqualified_type_name, method_name, suffix),
                        format!("{}.{}{}", bare_qualified, method_name, suffix),
                    ] {
                        if let Some(ft) = self.trait_method_ufcs_signatures.get_mut(&key) {
                            if matches!(ft.ret.as_ref(), nostos_types::Type::Var(_)) {
                                ft.ret = Box::new(solved.clone());
                            }
                        }
                    }
                }
            }

            // Reduced-arity wrappers for runtime trait dispatch. Dynamic
            // dispatch (CallByName "fmt" resolved as "fmt/A" from runtime arg
            // types) matches impls by exact arity, so an impl method with
            // default parameters is invisible to a dynamic call that omits
            // them. For each arity that leaves out only defaulted parameters,
            // compile a wrapper in this impl's own module context; ordinary
            // call compilation inside it fills this impl's own defaults.
            // register_trait_dispatch_aliases finds the wrappers by the
            // "__dflt" marker. Generic impls compile to stubs and are skipped.
            if modified_def.type_params.is_empty() && impl_type_param_names.is_empty() {
                self.compile_reduced_arity_wrappers(&modified_def, &qualified_method_name)?;
            }

            // Dynamic variant of a GENERIC (when-) impl method, for runtime
            // trait dispatch: the generic form compiles to a polymorphic stub
            // that only monomorphization can call, so a dynamically dispatched
            // call ("size/List" from a receive-bound list) had no target. The
            // __dyn variant compiles the same body with no declared type
            // params and force_runtime_trait_dispatch on, so trait-method
            // calls on the (now unknown) element types bind by runtime type.
            // If the body genuinely needs concrete types the variant fails to
            // compile and is skipped: dynamic dispatch then misses this impl,
            // which is the pre-existing behavior.
            if !modified_def.type_params.is_empty() && modified_def.clauses.len() == 1 {
                let mut dyn_def = modified_def.clone();
                dyn_def.name = nostos_syntax::Spanned::new(
                    format!("{}__dyn", qualified_method_name),
                    modified_def.name.span);
                for tp in &modified_def.type_params {
                    dyn_def.outer_type_params.insert(tp.name.node.clone(), tp.name.node.clone());
                }
                dyn_def.type_params = vec![];
                let saved_force = self.force_runtime_trait_dispatch;
                self.force_runtime_trait_dispatch = true;
                self.fn_name_already_qualified = true;
                let dyn_result = self.compile_fn_def(&dyn_def);
                self.fn_name_already_qualified = false;
                self.force_runtime_trait_dispatch = saved_force;
                match dyn_result {
                    Err(_e) => {
                        // Clean up any partial registration under the __dyn name.
                        let dyn_prefix = format!("{}__dyn", qualified_method_name);
                        let partial: Vec<String> = self.functions.keys()
                            .filter(|k| k.starts_with(&dyn_prefix))
                            .cloned().collect();
                        for k in partial {
                            self.functions.remove(&k);
                        }
                    }
                    Ok(()) => {
                        // Default parameters need reduced-arity wrappers for
                        // the dynamic variant too (a dynamic call omits them).
                        let dyn_name = format!("{}__dyn", qualified_method_name);
                        let _ = self.compile_reduced_arity_wrappers(&dyn_def, &dyn_name);
                    }
                }
            }

            // Register {Type}.{Method} alias so HM inference can find trait methods
            // E.g., "Builder.Config.Builder.Configurable.withPort" → "Builder.Config.withPort"
            let type_method_alias = format!("{}.{}", qualified_type_name, method_name);
            self.trait_method_type_aliases.insert(
                qualified_method_name.clone(),
                type_method_alias,
            );

            method_names.push(qualified_method_name);
        }

        // Compile default methods from the trait definition that weren't overridden
        // Keyed by (name, arity): overriding ONE arity of an overloaded
        // method must not suppress the other arities' defaults.
        let impl_method_names_set: HashSet<(String, usize)> = impl_def.methods.iter()
            .map(|m| (m.name.node.clone(),
                      m.clauses.first().map(|c| c.params.len()).unwrap_or(0)))
            .collect();
        // Builtin traits are keyed bare ("Ord") in trait_defs while their ASTs
        // are stored under the defining module ("stdlib.traits.Ord"): fall
        // back to a unique suffix match so default methods are found.
        let trait_ast_opt = self.trait_defs_ast.get(&trait_name).cloned().or_else(|| {
            let suffix = format!(".{}", trait_name);
            let mut it = self.trait_defs_ast.iter().filter(|(k, _)| k.ends_with(&suffix));
            match (it.next(), it.next()) {
                (Some((_, ast)), None) => Some(ast.clone()),
                _ => None,
            }
        });
        if let Some(trait_ast) = trait_ast_opt {
            for trait_method in &trait_ast.methods {
                if let Some(ref default_body) = trait_method.default_impl {
                    if !impl_method_names_set.contains(&(trait_method.name.node.clone(), trait_method.params.len())) {
                        // This default method was not overridden - compile it
                        let method_name = &trait_method.name.node;
                        let local_method_name = format!("{}.{}.{}", unqualified_type_name, trait_name, method_name);
                        let compile_fn_def_default_name = self.qualify_name(&local_method_name);
                        // Use correct qualified type name for cross-module trait impls
                        let qualified_method_name = if qualified_type_name.contains('.') && qualified_type_name != self.qualify_name(&unqualified_type_name) {
                            format!("{}.{}.{}", qualified_type_name, trait_name, method_name)
                        } else {
                            compile_fn_def_default_name.clone()
                        };

                        // Create a synthetic FnDef from the default implementation.
                        // For non-cross-module: use local_method_name (compile_fn_def will
                        // add the module prefix via qualify_name).
                        // For cross-module: use qualified_method_name (module_path is cleared
                        // below so qualify_name is a no-op).
                        let is_cross_module_default = qualified_type_name.contains('.')
                            && qualified_type_name != self.qualify_name(&unqualified_type_name);
                        // The default body was written in the trait's module:
                        // compile it in THAT module's context (module_path +
                        // imports), so bare names - helpers, consts, mvars -
                        // resolve in the scope the author wrote them in, with
                        // that module's access rights. The function name is
                        // then pre-qualified, since qualify_name would prefix
                        // the trait's module instead of the type's.
                        let trait_def_module: String = trait_name
                            .rsplit_once('.')
                            .map(|(m, _)| m.to_string())
                            .unwrap_or_default();
                        let compile_in_trait_module = !trait_def_module.is_empty()
                            && trait_def_module != self.module_path.join(".");
                        let fn_def_name = if is_cross_module_default || compile_in_trait_module {
                            qualified_method_name.clone()
                        } else {
                            local_method_name.clone()
                        };
                        // Substitute Self with the implementing type in params and return type.
                        // Without this, functions like `double(self) -> Self` would keep
                        // the literal "Self" type, causing type mismatches.
                        let self_type_name = if let Some(ref gen_ty) = generic_self_type {
                            gen_ty.clone()
                        } else {
                            unqualified_type_name.clone()
                        };
                        fn subst_self_in_type_expr(te: &TypeExpr, replacement: &str, span: Span) -> TypeExpr {
                            match te {
                                TypeExpr::Name(ident) if ident.node == "Self" => {
                                    TypeExpr::Name(Spanned::new(replacement.to_string(), span))
                                }
                                TypeExpr::Generic(ident, args) => {
                                    let new_ident = if ident.node == "Self" {
                                        Spanned::new(replacement.to_string(), span)
                                    } else {
                                        ident.clone()
                                    };
                                    let new_args = args.iter()
                                        .map(|a| subst_self_in_type_expr(a, replacement, span))
                                        .collect();
                                    TypeExpr::Generic(new_ident, new_args)
                                }
                                TypeExpr::Function(params, ret) => {
                                    let new_params = params.iter()
                                        .map(|p| subst_self_in_type_expr(p, replacement, span))
                                        .collect();
                                    let new_ret = Box::new(subst_self_in_type_expr(ret, replacement, span));
                                    TypeExpr::Function(new_params, new_ret)
                                }
                                TypeExpr::Tuple(elems) => {
                                    let new_elems = elems.iter()
                                        .map(|e| subst_self_in_type_expr(e, replacement, span))
                                        .collect();
                                    TypeExpr::Tuple(new_elems)
                                }
                                other => other.clone(),
                            }
                        }
                        // A type mentioning one of the method's own type
                        // params (describe[T: Show](self, extra: T)) is
                        // polymorphic per call: drop the annotation so the
                        // materialized default compiles generically and its
                        // dispatch key gets "_" there, matching any runtime
                        // argument (build_trait_method_infos does the same).
                        let mentions_method_tp = |s: &str| -> bool {
                            if trait_method.type_params.is_empty() { return false; }
                            s.split(|c: char| !c.is_alphanumeric() && c != '_')
                                .any(|seg| trait_method.type_params.iter().any(|tp| tp.node == seg))
                        };
                        let subst_params: Vec<FnParam> = trait_method.params.iter().enumerate().map(|(i, p)| {
                            let mut ty = p.ty.as_ref()
                                .filter(|t| !mentions_method_tp(&self.type_expr_to_string(t)))
                                .map(|t| subst_self_in_type_expr(t, &self_type_name, trait_method.span));
                            // The trait never annotates `self`, so the
                            // materialized default used to compile with self's
                            // type unknown: HM inferred the body against a
                            // fresh var, a constructed value like Wrap(self)
                            // stayed Wrap[?n], and its method call could not
                            // monomorphize — it emitted a direct call to a
                            // when-impl's deferred stub (empty bytecode at
                            // runtime). Annotate self with the implementing
                            // type, exactly as the forward declaration of
                            // regular impl methods does. Only for a CONCRETE
                            // impl type: a generic impl's self ("Wrap[t]")
                            // names type variables this synthetic def does not
                            // declare, so the annotation would make `t` rigid
                            // and shared across call sites (two instantiations
                            // calling the default then failed to unify); the
                            // generic impl's per-instantiation dispatch is
                            // served by the mono-capable AST stored below.
                            if ty.is_none() && i == 0 && generic_self_type.is_none()
                                && self.pattern_binding_name(&p.pattern).as_deref() == Some("self")
                            {
                                ty = self.parse_return_type_expr(&self_type_name);
                            }
                            FnParam {
                                pattern: p.pattern.clone(),
                                ty,
                                default: p.default.clone(),
                            }
                        }).collect();
                        let subst_return_type = trait_method.return_type.as_ref()
                            .filter(|t| !mentions_method_tp(&self.type_expr_to_string(t)))
                            .map(|t| subst_self_in_type_expr(t, &self_type_name, trait_method.span));
                        let clause = FnClause {
                            params: subst_params,
                            guard: None,
                            return_type: subst_return_type,
                            // The body may compile in the TRAIT's module
                            // context, where the impl type's unqualified name
                            // does not resolve: use the qualified name there.
                            body: subst_self_in_expr(default_body, if is_cross_module_default || compile_in_trait_module {
                                &qualified_type_name
                            } else {
                                &self_type_name
                            }),
                            span: trait_method.span,
                        };
                        let synthetic_def = FnDef {
                            visibility: Visibility::Public,
                            doc: None,
                            decorators: vec![],
                            name: Spanned::new(fn_def_name.clone(), trait_method.name.span),
                            type_params: vec![],
                            outer_type_params: Default::default(),
                            clauses: vec![clause],
                            is_template: false,
                            span: trait_method.span,
                        };

                        // Forward declare the function. The signature comes
                        // from the params as compiled (Self substituted, self
                        // annotated with the implementing type), so the key
                        // matches what compile_fn_def registers — a regular
                        // impl method's signature spells self's type too.
                        let param_types: Vec<String> = synthetic_def.clauses[0].params.iter()
                            .map(|p| p.ty.as_ref()
                                .map(|t| self.type_expr_to_string(t))
                                .unwrap_or_else(|| "_".to_string()))
                            .collect();
                        let arity = param_types.len();
                        let signature = param_types.join(",");
                        let full_name = format!("{}/{}", qualified_method_name, signature);

                        if !self.functions.contains_key(&full_name) {
                            let placeholder = FunctionValue {
                                name: full_name.clone(),
                                arity,
                                param_names: vec![],
                                code: Arc::new(Chunk::new()),
                                module: if self.module_path.is_empty() { None } else { Some(self.module_path.join(".")) },
                                source_span: None,
                                jit_code: None,
                                call_count: std::sync::atomic::AtomicU32::new(0),
                                debug_symbols: vec![],
                                source_code: None,
                                source_file: None,
                                doc: None,
                                signature: None,
                                param_types: param_types.clone(),
                                return_type: None,
                                required_params: None,
                            };
                            self.functions.insert(full_name.clone(), Arc::new(placeholder));
                            let fn_base = full_name.split('/').next().unwrap_or(&full_name);
                            self.functions_by_base
                                .entry(fn_base.to_string())
                                .or_insert_with(HashSet::new)
                                .insert(full_name.clone());
                        }
                        if !self.function_indices.contains_key(&full_name) {
                            let idx = self.function_list.len() as u16;
                            self.function_indices.insert(full_name.clone(), idx);
                            self.function_list.push(full_name.clone());
                        }

                        // Set up param_types for Self-typed parameters
                        let saved_param_types = std::mem::take(&mut self.param_types);
                        for param in &trait_method.params {
                            if let Some(name) = self.pattern_binding_name(&param.pattern) {
                                if name == "self" {
                                    self.param_types.insert(name, self.type_name_to_type(&qualified_type_name));
                                }
                            }
                        }

                        // Compile in the trait's defining module's context:
                        // module_path and imports both switch, so the body
                        // resolves names exactly as code written in that
                        // module does. The name is pre-qualified, so tell
                        // compile_fn_def not to qualify it again.
                        let saved_ctx = if compile_in_trait_module {
                            let saved_path = std::mem::replace(
                                &mut self.module_path,
                                trait_def_module.split('.').map(|s| s.to_string()).collect(),
                            );
                            let trait_imports = self.module_imports
                                .get(&trait_def_module)
                                .cloned()
                                .unwrap_or_default();
                            let saved_imports = std::mem::replace(&mut self.imports, trait_imports);
                            self.fn_name_already_qualified = true;
                            Some((saved_path, saved_imports))
                        } else if is_cross_module_default {
                            // Trait defined in the CURRENT module, type from
                            // another: name is pre-qualified; body already
                            // compiles in the trait's (= current) context.
                            let saved_path = std::mem::take(&mut self.module_path);
                            self.fn_name_already_qualified = true;
                            Some((saved_path, self.imports.clone()))
                        } else {
                            None
                        };

                        let saved_allowed_self = std::mem::replace(
                            &mut self.allowed_self_type,
                            Some(qualified_type_name.clone()),
                        );
                        let compile_result = self.compile_fn_def(&synthetic_def);
                        self.allowed_self_type = saved_allowed_self;

                        if let Some((saved_path, saved_imports)) = saved_ctx {
                            self.module_path = saved_path;
                            self.imports = saved_imports;
                            self.fn_name_already_qualified = false;
                        }
                        compile_result?;

                        // A GENERIC impl's materialized default compiles once
                        // against the bare base type, so its body's trait
                        // calls degrade to runtime base-name dispatch, which
                        // cannot see instantiation-specific impls (a blanket
                        // bang() on Wrap[Wrap[Int]] ran the blanket desc for
                        // the inner Wrap[Int] despite a specialized impl).
                        // Store a mono-capable AST — self annotated with the
                        // generic self type, the impl's type params (with
                        // when-bounds) stamped — under the dispatch key, so a
                        // call with a concrete receiver monomorphizes the
                        // default per instantiation like any sibling method.
                        // The compiled generic form and its HM signature stay
                        // exactly as before, as fallback for dynamic callers.
                        if !impl_type_param_names.is_empty() {
                            let mut mono_ast = synthetic_def.clone();
                            mono_ast.type_params = impl_type_param_names.iter().enumerate().map(|(i, p)| {
                                let constraints = impl_when_constraints_by_pos.get(i).cloned().unwrap_or_default();
                                nostos_syntax::ast::TypeParam {
                                    name: nostos_syntax::Spanned::new(p.node.to_lowercase(), p.span),
                                    constraints,
                                }
                            }).collect();
                            if let Some(first) = mono_ast.clauses[0].params.first_mut() {
                                if first.ty.is_none()
                                    && self.pattern_binding_name(&first.pattern).as_deref() == Some("self")
                                {
                                    first.ty = self.parse_return_type_expr(&self_type_name);
                                }
                            }
                            self.fn_asts.insert(full_name.clone(), mono_ast);
                        }

                        self.param_types = saved_param_types;

                        // Register {Type}.{Method} alias for default methods too
                        let type_method_alias = format!("{}.{}", qualified_type_name, method_name);
                        self.trait_method_type_aliases.insert(
                            qualified_method_name.clone(),
                            type_method_alias,
                        );

                        method_names.push(qualified_method_name);
                    }
                }
            }
        }

        // Two DIFFERENT traits providing a same-named method for one type
        // make every call of it ambiguous, and the language has no
        // disambiguating call syntax: reject the impl instead of silently
        // dispatching whichever trait registered first. Builtin derivable
        // traits keep their special-cased dispatch and are exempt.
        if !self.is_builtin_derivable_trait(&trait_name) {
            let short = |m: &str| m.rsplit('.').next().unwrap_or(m).to_string();
            let new_shorts: Vec<String> = method_names.iter().map(|m| short(m)).collect();
            for ((other_ty, other_trait), info) in self.trait_impls.iter() {
                if other_ty == &qualified_type_name
                    && other_trait != &trait_name
                    && !self.is_builtin_derivable_trait(other_trait)
                {
                    if let Some(dup) = new_shorts.iter().find(|m| {
                        info.method_names.iter().any(|om| &short(om) == *m)
                    }) {
                        let t1 = other_trait.rsplit('.').next().unwrap_or(other_trait);
                        let t2 = trait_name.rsplit('.').next().unwrap_or(&trait_name);
                        return Err(CompileError::TypeError {
                            message: format!(
                                "conflicting trait implementations: method `{}` for type `{}` is provided by both `{}` and `{}`, making calls ambiguous",
                                dup, qualified_type_name, t1, t2
                            ),
                            span: source_impl.span,
                        });
                    }
                }
            }
        }

        // Register the trait implementation with qualified type name.
        // Merge method_names with any existing entry (methods may be spread
        // across multiple impl blocks for the same type+trait pair).
        let key = (qualified_type_name.clone(), trait_name.clone());
        if let Some(existing) = self.trait_impls.get_mut(&key) {
            for name in method_names {
                if !existing.method_names.contains(&name) {
                    existing.method_names.push(name);
                }
            }
        } else {
            let impl_info = TraitImplInfo {
                type_name: qualified_type_name.clone(),
                trait_name: trait_name.clone(),
                method_names,
                constraints: {
                    // Normalize when-clause names to the TYPE DEFINITION's
                    // param names: consumers (env.implements) match them
                    // against the type's own params, while the impl head may
                    // name its args differently (Pack[E]: Desc when E: Desc).
                    let declared_args: Vec<Option<String>> =
                        if let nostos_syntax::TypeExpr::Generic(_, args) = &source_impl.ty {
                            args.iter().map(|a| match a {
                                nostos_syntax::TypeExpr::Name(id) => Some(id.node.clone()),
                                _ => None,
                            }).collect()
                        } else {
                            Vec::new()
                        };
                    let type_params: Vec<String> = self.visible_type(&qualified_type_name)
                        .map(|t| t.type_param_names.clone())
                        .unwrap_or_default();
                    source_impl.when_clause.iter()
                        .map(|(n, cs)| {
                            let name = declared_args.iter()
                                .position(|d| d.as_deref() == Some(n.node.as_str()))
                                .and_then(|i| type_params.get(i).cloned())
                                .unwrap_or_else(|| n.node.clone());
                            (name, cs.iter().map(|c| c.node.clone()).collect())
                        })
                        .collect()
                },
            };
            self.trait_impls.insert(key, impl_info);
        }

        self.current_impl_self_type = saved_impl_self_type;

        Ok(())
    }

    /// Build TraitMethodInfo entries for a trait definition's methods, merging
    /// a method's separate signature declaration and default body into ONE
    /// entry (defaulted if ANY entry has a body; the declared types win over
    /// the default body's untyped params). Every place that registers a trait
    /// definition must use this, or declared+defaulted methods get demanded
    /// from implementors again.
    pub(super) fn build_trait_method_infos(&self, methods: &[TraitMethod]) -> Vec<TraitMethodInfo> {
        let raw: Vec<TraitMethodInfo> = methods
            .iter()
            .map(|m| {
                // A type mentioning one of the method's own type parameters
                // (mapIt[B](self, f: (Int) -> B) -> [B]) is polymorphic per
                // call: treat it as unannotated ("_"), like the classic
                // untyped trait-signature style.
                let mentions_method_tp = |s: &str| -> bool {
                    if m.type_params.is_empty() { return false; }
                    s.split(|c: char| !c.is_alphanumeric() && c != '_')
                        .any(|seg| m.type_params.iter().any(|tp| tp.node == seg))
                };
                let param_types: Vec<(String, String)> = m.params.iter()
                    .map(|p| {
                        let pname = self.pattern_binding_name(&p.pattern)
                            .unwrap_or_else(|| "_".to_string());
                        let ptype = p.ty.as_ref()
                            .map(|ty| {
                                let s = self.type_expr_to_string(ty);
                                // Normalize lowercase "self" to "Self" so downstream
                                // .replace("Self", impl_type) works for params like `other: self`
                                if s == "self" { "Self".to_string() }
                                else if mentions_method_tp(&s) { "_".to_string() }
                                else { s }
                            })
                            .unwrap_or_else(|| "_".to_string());
                        (pname, ptype)
                    })
                    .collect();
                TraitMethodInfo {
                    name: m.name.node.clone(),
                    param_count: m.params.len(),
                    has_default: m.default_impl.is_some(),
                    return_type: m.return_type.as_ref()
                        .map(|ty| {
                            let s = self.type_expr_to_string(ty);
                            if s == "self" { "Self".to_string() }
                            // "_" = unknown (per-call polymorphic), NOT unit
                            else if mentions_method_tp(&s) { "_".to_string() }
                            else { s }
                        })
                        // An UNANNOTATED return is unknown ("_"), not unit:
                        // recording it as "()" fed a Unit return type into HM
                        // signatures, so a correct override of such a method
                        // failed with "expected String, found ()".
                        .unwrap_or_else(|| "_".to_string()),
                    param_types,
                    required_params: {
                        let req = m.params.iter().filter(|p| p.default.is_none()).count();
                        if req < m.params.len() { Some(req) } else { None }
                    },
                }
            })
            .collect();
        let mut merged: Vec<TraitMethodInfo> = Vec::new();
        for m in raw {
            if let Some(prev) = merged.iter_mut().find(|p| p.name == m.name && p.param_count == m.param_count) {
                prev.has_default = prev.has_default || m.has_default;
                if prev.return_type == "_" && m.return_type != "_" {
                    prev.return_type = m.return_type;
                }
                let prev_untyped = prev.param_types.iter().all(|(_, t)| t == "_" || t == "Self");
                let m_typed = m.param_types.iter().any(|(_, t)| t != "_" && t != "Self");
                if prev_untyped && m_typed {
                    prev.param_types = m.param_types;
                }
            } else {
                merged.push(m);
            }
        }
        merged
    }

    /// Look up a trait's info by the name an impl block resolved. Builtin
    /// traits live under their defining module ("stdlib.traits.Ord") while an
    /// impl in another module resolves the bare name ("Ord"): fall back to a
    /// unique suffix match, like the default-method lookup does.
    pub(super) fn resolve_trait_info(&self, trait_name: &str) -> Option<&TraitInfo> {
        if let Some(info) = self.trait_defs.get(trait_name) {
            return Some(info);
        }
        if let Some(info) = self.external_trait_reqs.get(trait_name) {
            return Some(info);
        }
        let suffix = format!(".{}", trait_name);
        for map in [&self.trait_defs, &self.external_trait_reqs] {
            let mut it = map.iter().filter(|(k, _)| k.ends_with(&suffix));
            if let (Some((_, info)), None) = (it.next(), it.next()) {
                return Some(info);
            }
        }
        None
    }

    /// Check that all trait implementations have all required methods.
    /// Uses pending_trait_completeness data recorded during compile_trait_impl_inner.
    /// Called AFTER all impl blocks for the current scope have been pre-registered.
    pub(super) fn check_trait_impl_completeness(&mut self) -> Result<(), CompileError> {
        let pending = std::mem::take(&mut self.pending_trait_completeness);
        for ((unqualified_type_name, trait_name), (seen_methods, span)) in &pending {
            if let Some(trait_info) = self.resolve_trait_info(trait_name) {
                let methods = trait_info.methods.clone();
                for trait_method in &methods {
                    if trait_method.has_default {
                        continue;
                    }
                    if !seen_methods.contains(&trait_method.name) {
                        return Err(CompileError::MissingTraitMethod {
                            method: trait_method.name.clone(),
                            ty: unqualified_type_name.clone(),
                            trait_name: trait_name.clone(),
                            span: *span,
                        });
                    }
                }
            }
        }
        Ok(())
    }
}
