//! Trait definition and implementation compilation.
//!
//! Contains functions for compiling trait definitions, trait implementations,
//! and helper utilities for trait-related type checking.

use super::*;


/// `Self` in a type annotation replaced by the implementing type.
fn subst_self_in_type_expr(te: &TypeExpr, self_type: &TypeExpr) -> TypeExpr {
    let subst = |te: &TypeExpr| subst_self_in_type_expr(te, self_type);
    match te {
        TypeExpr::Name(ident) if ident.node == "Self" => self_type.clone(),
        TypeExpr::Generic(ident, args) => TypeExpr::Generic(ident.clone(), args.iter().map(subst).collect()),
        TypeExpr::Function(params, ret) =>
            TypeExpr::Function(params.iter().map(subst).collect(), Box::new(subst(ret))),
        TypeExpr::Tuple(elems) => TypeExpr::Tuple(elems.iter().map(subst).collect()),
        other => other.clone(),
    }
}

/// Substitute `Self` (as an expression receiver/constructor name) with the
/// implementing type name throughout a trait default-method body, so
/// `Self.mk(v)` and `Self(x)` in a default body resolve to the impl's type.
/// The annotations of its variables get `self_type`.
fn subst_self_in_expr(e: &Expr, repl: &str, self_type: &TypeExpr) -> Expr {
    use nostos_syntax::ast::{AssignTarget, Binding, CallArg, DoStmt, MatchArm, RecordField, Stmt, StringLit, StringPart};
    let id = |i: &nostos_syntax::ast::Ident| -> nostos_syntax::ast::Ident {
        if i.node == "Self" { Spanned::new(repl.to_string(), i.span) } else { i.clone() }
    };
    let bx = |e: &Expr| Box::new(subst_self_in_expr(e, repl, self_type));
    let vec_e = |es: &[Expr]| es.iter().map(|x| subst_self_in_expr(x, repl, self_type)).collect::<Vec<_>>();
    let args_f = |args: &[CallArg]| args.iter().map(|a| match a {
        CallArg::Positional(x) => CallArg::Positional(subst_self_in_expr(x, repl, self_type)),
        CallArg::Named(n, x) => CallArg::Named(n.clone(), subst_self_in_expr(x, repl, self_type)),
    }).collect::<Vec<_>>();
    let arms_f = |arms: &[MatchArm]| arms.iter().map(|a| MatchArm {
        pattern: a.pattern.clone(),
        guard: a.guard.as_ref().map(|g| subst_self_in_expr(g, repl, self_type)),
        body: subst_self_in_expr(&a.body, repl, self_type),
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
        Expr::Map(kvs, sp) => Expr::Map(kvs.iter().map(|(k, v)| (subst_self_in_expr(k, repl, self_type), subst_self_in_expr(v, repl, self_type))).collect(), *sp),
        Expr::Set(es, sp) => Expr::Set(vec_e(es), *sp),
        Expr::Record(n, fs, sp) => Expr::Record(id(n), fs.iter().map(|f| match f {
            RecordField::Positional(x) => RecordField::Positional(subst_self_in_expr(x, repl, self_type)),
            RecordField::Named(fn_, x) => RecordField::Named(fn_.clone(), subst_self_in_expr(x, repl, self_type)),
        }).collect(), *sp),
        Expr::RecordUpdate(n, base, fs, sp) => Expr::RecordUpdate(id(n), bx(base), fs.iter().map(|f| match f {
            RecordField::Positional(x) => RecordField::Positional(subst_self_in_expr(x, repl, self_type)),
            RecordField::Named(fn_, x) => RecordField::Named(fn_.clone(), subst_self_in_expr(x, repl, self_type)),
        }).collect(), *sp),
        Expr::Block(stmts, sp) => Expr::Block(stmts.iter().map(|st| match st {
            Stmt::Expr(x) => Stmt::Expr(subst_self_in_expr(x, repl, self_type)),
            Stmt::Let(b) => Stmt::Let(Binding {
                visibility: b.visibility,
                mutable: b.mutable,
                pattern: b.pattern.clone(),
                ty: b.ty.as_ref().map(|ty| subst_self_in_type_expr(ty, self_type)),
                value: subst_self_in_expr(&b.value, repl, self_type),
                span: b.span,
            }),
            Stmt::Assign(t, x, asp) => Stmt::Assign(match t {
                AssignTarget::Var(i) => AssignTarget::Var(i.clone()),
                AssignTarget::Field(o, f) => AssignTarget::Field(Box::new(subst_self_in_expr(o, repl, self_type)), f.clone()),
                AssignTarget::Index(o, i) => AssignTarget::Index(Box::new(subst_self_in_expr(o, repl, self_type)), Box::new(subst_self_in_expr(i, repl, self_type))),
            }, subst_self_in_expr(x, repl, self_type), *asp),
            Stmt::LocalFnDef(d) => Stmt::LocalFnDef(d.clone()),
        }).collect(), *sp),
        Expr::Try(b, arms, fin, sp) => Expr::Try(bx(b), arms_f(arms), fin.as_ref().map(|f| bx(f)), *sp),
        Expr::Do(stmts, sp) => Expr::Do(stmts.iter().map(|st| match st {
            DoStmt::Bind(pat, x) => DoStmt::Bind(pat.clone(), subst_self_in_expr(x, repl, self_type)),
            DoStmt::Expr(x) => DoStmt::Expr(subst_self_in_expr(x, repl, self_type)),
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
            StringPart::Expr(x) => StringPart::Expr(subst_self_in_expr(x, repl, self_type)),
        }).collect()), *sp),
        other => other.clone(),
    }
}

/// What the types in the declaration of a trait mean in an impl of it.
struct ImplScope {
    trait_name: String,
    /// The type of `self`: `Pack[Item]` in the impl `Pack[Item]: Desc`
    self_type: TypeExpr,
    /// The names of the impl's type parameters
    type_params: Vec<String>,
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
    /// - `{Type}.{method}/{arity}` with the type arguments of an impl that is
    ///   for these only (e.g., "types.Box[Int].label/_"). Inference prefers it.
    /// - fn_asts entry under bare UFCS key for named argument resolution
    pub(super) fn register_ufcs_method(
        &mut self,
        unqualified_type_name: &str,
        qualified_type_name: &str,
        method_name: &str,
        trait_name: &str,
        mut fn_type: nostos_types::FunctionType,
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

        // The bare keys are shared by all impls for the type. An impl for some
        // type arguments must not replace the generic one there. Without a
        // generic one, the receiver can have any type arguments that have an
        // impl, which the trait bound checks.
        let type_with_args = unqualified_type_name.contains('[')
            .then(|| self.impl_head_type(qualified_type_name));
        let has_generic_impl = type_with_args.is_some()
            && self.trait_impls.contains_key(&(bare_qualified.to_string(), trait_name.to_string()));
        let own_keys = self.impl_signatures
            .entry((qualified_type_name.to_string(), trait_name.to_string()))
            .or_default();
        if let Some(self_type) = type_with_args {
            let exact_key = format!("{}.{}{}", self_type.display(), method_name, ufcs_arity_suffix);
            own_keys.insert(exact_key.clone());
            self.trait_method_ufcs_signatures.insert(exact_key, fn_type.clone());
            let self_var = fn_type.max_var_id().map_or(1, |id| id + 1);
            // With variables for the type parameters
            let self_type = fn_type.params.first()
                .filter(|ty| !matches!(ty, nostos_types::Type::Var(_)))
                .cloned()
                .unwrap_or(self_type);
            for ty in fn_type.params.iter_mut().chain([&mut *fn_type.ret]) {
                if *ty == self_type {
                    *ty = nostos_types::Type::Var(self_var);
                }
            }
            fn_type.var_bounds.push((self_var, trait_name.to_string()));
        }
        let mut register = |key: String, fn_type: nostos_types::FunctionType| {
            own_keys.insert(key.clone());
            if has_generic_impl {
                self.trait_method_ufcs_signatures.entry(key).or_insert(fn_type);
            } else {
                self.trait_method_ufcs_signatures.insert(key, fn_type);
            }
        };

        // Register under bare (unqualified) type name
        let bare_ufcs_key = format!("{}.{}", bare_unqualified, method_name);
        let bare_ufcs_fn_name = format!("{}{}", bare_ufcs_key, ufcs_arity_suffix);
        register(bare_ufcs_fn_name.clone(), fn_type.clone());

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
            register(qualified_ufcs_fn_name.clone(), fn_type);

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

    /// The type arguments in the head of an impl that name no type.
    fn unknown_names_in_head<'i>(&self, impl_def: &'i TraitImpl) -> impl Iterator<Item = &'i String> + use<'_, 'i> {
        Self::head_args(impl_def).iter().filter_map(|arg| match arg {
            TypeExpr::Name(name) if !self.names_a_type(&name.node) => Some(&name.node),
            _ => None,
        })
    }

    /// The type arguments in the head of an impl, `Item` in `Pack[Item]: Desc`.
    fn head_args(impl_def: &TraitImpl) -> &[TypeExpr] {
        match &impl_def.ty {
            TypeExpr::Generic(_, args) => args,
            _ => &[],
        }
    }

    /// Whether a name in the head of an impl is a type parameter.
    fn is_impl_type_param(&self, name: &str, impl_def: &TraitImpl, declared: &[String]) -> bool {
        impl_def.when_clause.iter().any(|(bound, _)| bound.node == name)
            || name.chars().all(|c| c.is_ascii_lowercase() || c == '_')
            || (self.visible_type(name).is_none()
                && ((name.len() == 1 && name.starts_with(|c: char| c.is_ascii_uppercase()))
                    || declared.iter().any(|d| d == name)))
            // With a when clause the head has parameters, also those without a bound.
            || (!impl_def.when_clause.is_empty() && !self.names_a_type(name))
    }

    /// The names of an impl's type parameters, and whether the impl is for every
    /// type argument. `Pack[Item]: Desc` is, with the names in its head, and so is
    /// `Pack: Desc`, with those of the type definition. `Duo[Item, Int]: Desc` has
    /// the parameter `Item`, but is not. An impl for every type argument has one
    /// name for each of the parameters in the type definition, `declared`.
    fn impl_type_param_names(&self, impl_def: &TraitImpl, declared: &[String]) -> (Vec<String>, bool) {
        let args = Self::head_args(impl_def);
        let is_param = |name: &str| self.is_impl_type_param(name, impl_def, declared);
        let is_generic = args.iter().all(|arg| matches!(arg, TypeExpr::Name(name) if is_param(&name.node)));
        let mut names: Vec<String> = Vec::new();
        if !is_generic {
            for arg in args {
                arg.for_each_name(&mut |name| {
                    if is_param(name) && !names.iter().any(|n| n == name) {
                        names.push(name.to_string());
                    }
                });
            }
            return (names, false);
        }
        let own_names: Vec<&str> = args.iter()
            .filter_map(|arg| match arg {
                TypeExpr::Name(name) => Some(name.node.as_str()),
                _ => None,
            })
            .collect();
        for (i, param) in self.names_apart_from_types(declared).into_iter().enumerate() {
            // The second name in `Duo[Same, Same]` stands for another type argument.
            let own_name = own_names.get(i).filter(|own| !names.iter().any(|n| n == *own));
            let name = own_name.map_or(param, |own| own.to_string());
            names.push(Self::name_apart_from(name, &names));
        }
        (names, true)
    }

    /// `name`, with a number after it when it is one of `taken`.
    fn name_apart_from(name: String, taken: &[String]) -> String {
        if !taken.contains(&name) {
            return name;
        }
        (1..).map(|n| format!("{}{}", name, n)).find(|n| !taken.contains(n)).unwrap_or(name)
    }

    /// The type `name` with type parameters for arguments, as in `Pack[Item]`.
    fn generic_type_expr(name: &str, params: &[String]) -> TypeExpr {
        if params.is_empty() {
            return Self::parse_type_string_to_type_expr(name);
        }
        let ident = |name: &str| Spanned::new(name.to_string(), Span::default());
        TypeExpr::Generic(ident(name), params.iter().map(|p| TypeExpr::Name(ident(p))).collect())
    }

    /// The names of a type definition's parameters for use outside of it. There,
    /// a type can have the name of a parameter. No type has a lowercase name.
    fn names_apart_from_types(&self, params: &[String]) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for param in params {
            let name = if self.visible_type(param).is_some() { param.to_lowercase() } else { param.clone() };
            names.push(Self::name_apart_from(name, &names));
        }
        names
    }

    /// The scope for one of the methods of an impl. The type parameter `T` of
    /// `each[T](self, x: T)` hides that of the impl, which gets another name there.
    fn method_scope(&self, scope: &ImplScope, method: &FnDef) -> ImplScope {
        let own: Vec<String> = method.type_params.iter().map(|p| p.name.node.clone()).collect();
        let mut names = own.clone();
        for param in &scope.type_params {
            let name = if own.contains(param) { param.to_lowercase() } else { param.clone() };
            names.push(Self::name_apart_from(name, &names));
        }
        let type_params = names.split_off(own.len());
        let renamed = scope.type_params.iter().cloned().zip(type_params.iter().cloned()).collect();
        ImplScope {
            trait_name: scope.trait_name.clone(),
            self_type: self.substitute_type_params(&scope.self_type, &renamed),
            type_params,
        }
    }

    /// A type from the declaration of a trait, as the impl has to write it. A
    /// type in the trait's module can have the name of one of the impl's type
    /// parameters.
    fn trait_type_in_impl(&self, ty: &str, scope: &ImplScope) -> TypeExpr {
        let trait_module = scope.trait_name.rsplit_once('.').map_or("", |(module, _)| module);
        let mut names: HashMap<String, String> = scope.type_params.iter()
            .filter_map(|p| Some((p.clone(), self.type_in_module(trait_module, p)?)))
            .collect();
        names.insert("Self".to_string(), self.type_expr_to_string(&scope.self_type));
        self.substitute_type_params(&Self::parse_type_string_to_type_expr(ty), &names)
    }

    /// The type of parameter number `index` of a method in an impl: its own
    /// annotation or else the one in the trait, `trait_params`.
    fn impl_param_type(
        &self,
        index: usize,
        param: &FnParam,
        trait_params: Option<&Vec<(String, String)>>,
        scope: &ImplScope,
    ) -> Option<TypeExpr> {
        if param.ty.is_some() {
            return param.ty.clone();
        }
        if let Some((name, ty)) = trait_params.and_then(|params| params.get(index)) {
            // Not for a pattern like Circle(r) in the place of `self`: the
            // parent type would break pattern matching dispatch.
            if name == "self" && matches!(param.pattern, Pattern::Var(_)) {
                return Some(scope.self_type.clone());
            }
            if ty != "_" && !ty.contains("->") {
                return Some(self.trait_type_in_impl(ty, scope));
            }
        }
        // Builtin traits (Show, Eq, Hash, Copy) have no trait definition to take
        // parameter types from, but the `self` parameter still has the
        // implementing type. Without it, the monomorphization of a method in an
        // impl with a when clause cannot bind the type parameters (show on
        // Wrap[Int] inferred self as Int).
        match &param.pattern {
            Pattern::Var(id) if index == 0 && id.node == "self" => Some(scope.self_type.clone()),
            _ => None,
        }
    }

    /// The qualified name of the type that `name` stands for in another module.
    fn type_in_module(&self, module: &str, name: &str) -> Option<String> {
        let own = format!("{}.{}", module, name);
        if self.types.contains_key(&own) {
            return Some(own);
        }
        self.module_imports.get(module)?.get(name).filter(|n| self.types.contains_key(*n)).cloned()
    }

    /// The return type that the trait declares for a method, for an impl that
    /// does not write one, with the names in it that stand for any type. None
    /// when the declaration says nothing to check the method against.
    fn trait_return_type_in_impl(&self, return_type: &str, scope: &ImplScope) -> Option<(TypeExpr, Vec<String>)> {
        // "_" mentions a type parameter of the method: polymorphic per call.
        if matches!(return_type, "" | "()" | "_")
            || return_type.starts_with(|c: char| c.is_lowercase())
            || return_type.contains("->")
        {
            return None;
        }
        let ty = self.trait_type_in_impl(return_type, scope);
        // The bare name of a generic type gets its parameters, "Maybe" as
        // "Maybe[a]", to avoid a TypeArityMismatch.
        if let TypeExpr::Name(ident) = &ty {
            let name = self.imports.get(&ident.node).unwrap_or(&ident.node);
            let type_info = self.types.get(&self.qualify_name(name))
                .or_else(|| self.types.get(name))
                .or_else(|| self.types.get(&ident.node));
            if let Some(info) = type_info.filter(|info| !info.type_param_names.is_empty()) {
                if matches!(&scope.self_type, TypeExpr::Generic(name, _) if name.node == ident.node) {
                    return Some((scope.self_type.clone(), vec![]));
                }
                let mut names = scope.type_params.clone();
                for param in self.names_apart_from_types(&info.type_param_names) {
                    names.push(Self::name_apart_from(param, &names));
                }
                let params = names.split_off(scope.type_params.len());
                return Some((Self::generic_type_expr(&ident.node, &params), params));
            }
        }
        Some((ty, vec![]))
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
        // Get the type name from the type expression
        // Use unqualified name for method names (compile_fn_def will add module prefix)
        // Use qualified name for type_traits registration and param_types
        // BUT: builtin types should NOT be qualified (Int, String, etc. are global)
        let unqualified_type_name = self.type_expr_to_string(&impl_def.ty);
        let base_type_name = unqualified_type_name.split('[').next().unwrap_or(&unqualified_type_name);
        let qualified_type_name = if self.is_builtin_type_name(base_type_name) || base_type_name.starts_with('(') {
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
            } else {
                self.qualify_name(&unqualified_type_name)
            }
        };
        let bare_name = |name: &str| name.split('[').next().unwrap_or(name).to_string();
        let bare_unqualified = bare_name(&unqualified_type_name);
        let bare_qualified = bare_name(&qualified_type_name);
        // From `types`, which also has the types that were not compiled here but
        // came from the cache or from the live compiler of the editor.
        let user_type = self.types.get(&bare_qualified)
            .or_else(|| self.types.get(&bare_unqualified));
        // Built-in types like List and Map are not there but are still generic.
        let declared_params: Vec<String> = match user_type {
            Some(info) => info.type_param_names.clone(),
            None => {
                let names: &[&str] = match bare_unqualified.as_str() {
                    "List" | "Set" | "Array" | "Option" | "IO" => &["a"],
                    "Map" => &["k", "v"],
                    "Result" => &["a", "b"],
                    _ => &[],
                };
                names.iter().map(|n| n.to_string()).collect()
            }
        };
        // `None` has no type argument to compile a method for, so Option and
        // Result are treated as the other builtin types.
        let is_user_type = user_type.is_some()
            && !matches!(bare_qualified.rsplit('.').next(), Some("Option" | "Result"));
        // Type args that are VARIABLES (`Pack[T]: Area when T: Area`) do not
        // make the impl concrete: they name the type's params, optionally
        // binding them in the when clause. Only concrete args (Container[Int])
        // specialize the impl. The generic impl goes by the bare type name
        // everywhere, as if written `Pack: Area`.
        let (impl_param_names, is_generic_impl) = self.impl_type_param_names(impl_def, &declared_params);
        let impl_specifies_type_args = !is_generic_impl;
        let (unqualified_type_name, qualified_type_name) = if impl_specifies_type_args {
            (unqualified_type_name, qualified_type_name)
        } else {
            (bare_unqualified, bare_qualified)
        };
        // The type of `self`. A generic impl writes it with its parameters,
        // `Pack[Item]`: that keeps the type name (for field access and trait
        // dispatch) and avoids a TypeArityMismatch with concrete instantiations.
        let self_type = if is_generic_impl {
            Self::generic_type_expr(&unqualified_type_name, &impl_param_names)
        } else {
            impl_def.ty.clone()
        };
        // The bounds in the when clause for each of them. Those of a generic impl
        // go by the names in its head, as in `Duo[Q, R]: Desc when R: Desc`.
        let head_args = Self::head_args(impl_def);
        let param_bounds: Vec<Vec<Ident>> = impl_param_names.iter().enumerate()
            .map(|(i, param)| {
                let name = match head_args.get(i) {
                    Some(TypeExpr::Name(own)) if is_generic_impl => &own.node,
                    _ => param,
                };
                let bounds_of = |is_name: &dyn Fn(&str) -> bool| -> Vec<Ident> {
                    impl_def.when_clause.iter()
                        .filter(|(n, _)| is_name(&n.node))
                        .flat_map(|(_, bounds)| bounds.clone())
                        .collect()
                };
                if impl_def.when_clause.iter().any(|(n, _)| n.node == *name) {
                    bounds_of(&|n| n == name)
                } else {
                    bounds_of(&|n| n.eq_ignore_ascii_case(name))
                }
            })
            .collect();
        // Only the methods of generic impls for user types are monomorphized,
        // so the others do not declare any.
        let impl_type_params: Vec<TypeParam> = impl_param_names.iter().zip(&param_bounds)
            .filter(|_| is_user_type && is_generic_impl)
            .map(|(name, bounds)| TypeParam {
                name: Spanned::new(name.clone(), impl_def.span),
                constraints: bounds.clone(),
            })
            .collect();
        // The bounds of a generic impl are looked up by the names that the type
        // has for its parameters, which the impl can call something else.
        let bound_owners = if is_generic_impl { &declared_params } else { &impl_param_names };
        let when_bounds: Vec<(String, Vec<String>)> = bound_owners.iter().zip(&param_bounds)
            .filter(|(_, bounds)| !bounds.is_empty())
            .map(|(name, bounds)| (name.clone(), bounds.iter().map(|b| b.node.clone()).collect()))
            .collect();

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

        let scope = ImplScope {
            trait_name: trait_name.clone(),
            self_type,
            type_params: impl_param_names,
        };
        let mut impl_def = impl_def.clone();
        for method in &mut impl_def.methods {
            let names = self.method_scope(&scope, method).type_params;
            method.outer_type_params.extend(names);
        }
        let impl_def = &impl_def;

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
            for impl_method in &impl_def.methods {
                let method_name = impl_method.name.node.as_str();
                if let Some(trait_method) = trait_info.methods.iter().find(|m| m.name == method_name) {
                    if let Some(clause) = impl_method.clauses.first() {
                        let impl_param_count = clause.params.len();
                        let trait_param_count = trait_method.param_count;

                        // Check parameter count matches
                        if impl_param_count != trait_param_count {
                            return Err(CompileError::TraitMethodSignatureMismatch {
                                method: method_name.to_string(),
                                ty: unqualified_type_name.clone(),
                                trait_name: trait_name.clone(),
                                detail: format!(
                                    "expected {} parameter(s), found {}",
                                    trait_param_count, impl_param_count
                                ),
                                span: impl_method.name.span,
                            });
                        }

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
        if impl_specifies_type_args && !scope.type_params.is_empty() {
            self.impl_type_params.insert(qualified_type_name.clone(), scope.type_params.clone());
        }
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
        // `Pack[Itm]: Desc` with no type Itm covers every pack, but in its methods
        // the name does not stand for the type argument.
        let has_unknown_names = self.unknown_names_in_head(impl_def).next().is_some();
        let (base_for_traits, short_base) = Self::impl_type_names(&qualified_type_name);
        for base in [base_for_traits, short_base] {
            let pair = (base.to_string(), trait_name.clone());
            if !impl_specifies_type_args && self.partial_type_traits.remove(&pair) {
                self.cached_hm_base_env = None;
            }
            let base_traits = self.type_traits.entry(pair.0.clone()).or_default();
            if !base_traits.contains(&trait_name) {
                base_traits.push(trait_name.clone());
                if impl_specifies_type_args && !has_unknown_names {
                    self.partial_type_traits.insert(pair);
                }
            }
        }

        // Pre-compute trait param types for each method (clone to avoid borrow issues)
        let trait_method_params: HashMap<String, Vec<(String, String)>> = self.trait_defs.get(&trait_name)
            .map(|ti| ti.methods.iter()
                .map(|m| (m.name.clone(), m.param_types.clone()))
                .collect())
            .unwrap_or_default();

        // when-clause bounds become var_bounds on the self type's
        // arg vars, so HM emits HasTrait constraints at call sites
        // (Pack[String].area() fails when the impl needs T: Area).
        let when_var_bounds = |params: &[nostos_types::Type]| -> Vec<(u32, String)> {
            let Some(nostos_types::Type::Named { args, .. }) = params.first() else { return Vec::new() };
            args.iter().zip(&impl_type_params)
                .filter_map(|(arg, tp)| match arg {
                    nostos_types::Type::Var(id) => Some(tp.constraints.iter().map(|b| (*id, b.node.clone()))),
                    _ => None,
                })
                .flatten()
                .collect()
        };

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

            let scope = self.method_scope(&scope, method);

            // Build signature from parameter types, enriched with trait definition types
            let trait_pts = trait_method_params.get(&method_name);
            let param_exprs: Vec<Option<TypeExpr>> = method.clauses.first()
                .map(|clause| clause.params.iter().enumerate()
                    .map(|(i, p)| self.impl_param_type(i, p, trait_pts, &scope))
                    .collect())
                .unwrap_or_default();
            let param_types: Vec<String> = param_exprs.iter()
                .map(|ty| ty.as_ref().map_or_else(|| "_".to_string(), |ty| self.type_expr_to_string(ty)))
                .collect();
            let arity = param_types.len();
            let signature = param_types.join(",");
            let full_name = format!("{}/{}", base_name, signature);

            // Build a signature string for HM inference.
            // This allows cross-module trait methods to be visible to the type inference
            // engine, enabling generic functions to call trait methods on unresolved types.
            let sig_string = {
                let trait_method_info = self.trait_defs.get(&trait_name)
                    .and_then(|ti| ti.methods.iter().find(|m| m.name == method_name));
                let ret_type = trait_method_info
                    .map(|m| {
                        let ty = self.trait_type_in_impl(&m.return_type, &scope);
                        self.type_expr_to_string(&ty)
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
                if fwd_def.type_params.is_empty() {
                    fwd_def.type_params = impl_type_params.clone();
                }
                // Carry the same parameter annotations the compile phase
                // injects (self as the implementing type, trait-declared
                // param types): a monomorphization from this forward AST
                // must infer the body with self's fields and methods known,
                // whatever order the modules compile in.
                for clause in &mut fwd_def.clauses {
                    for (i, param) in clause.params.iter_mut().enumerate() {
                        param.ty = self.impl_param_type(i, param, trait_pts, &scope);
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
                let mut fresh_var = || {
                    trait_var_counter += 1;
                    nostos_types::Type::Var(trait_var_counter)
                };
                // The type parameters in scope, each with a var of its own
                let type_vars: HashMap<String, nostos_types::Type> = scope.type_params.iter()
                    .chain(method.type_params.iter().map(|tp| &tp.name.node))
                    .map(|name| (name.clone(), fresh_var()))
                    .collect();
                let hm_self_type = self.type_expr_to_type_with_params(&scope.self_type, &type_vars);
                let hm_param_types: Vec<nostos_types::Type> = param_exprs.iter()
                    .map(|ty| match ty {
                        Some(ty) => self.type_expr_to_type_with_params(ty, &type_vars),
                        None => fresh_var(),
                    })
                    .collect();

                let trait_return_type = self.trait_defs.get(&trait_name)
                    .and_then(|ti| ti.methods.iter().find(|m| m.name == method_name))
                    .map(|m| m.return_type.as_str());
                if self.functions[&full_name].signature.as_ref() == Some(&sig_string) {
                    let ret = match trait_return_type {
                        Some("()") => nostos_types::Type::Unit,
                        Some(ty) => {
                            let ty = self.trait_type_in_impl(ty, &scope);
                            self.type_expr_to_type_with_params(&ty, &type_vars)
                        }
                        None => fresh_var(),
                    };
                    self.inferred_fn_types.insert(full_name.clone(), (sig_string, nostos_types::FunctionType {
                        type_params: vec![],
                        params: hm_param_types.clone(),
                        ret: Box::new(ret),
                        required_params: None,
                        var_bounds: vec![],
                    }));
                }

                // Get return type from trait definition or method body analysis
                let hm_ret_type = trait_return_type.and_then(|ret_type| {
                    if let Some((ty, open)) = self.trait_return_type_in_impl(ret_type, &scope) {
                        let mut type_vars = type_vars.clone();
                        type_vars.extend(open.into_iter().map(|name| (name, fresh_var())));
                        return Some(self.type_expr_to_type_with_params(&ty, &type_vars));
                    }
                    self.infer_return_type_from_method_body(method, &hm_self_type, &mut fresh_var)
                }).unwrap_or_else(&mut fresh_var);

                let when_var_bounds = when_var_bounds(&hm_param_types);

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
                    &trait_name,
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
                            if let Some(tm) = trait_info.methods.iter_mut().find(|m| m.name == method_name) {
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

        // The default methods that the impl leaves out have signatures of their own
        // too when the type has arguments: another impl for the type can have
        // other bounds, and a call has to find the one for its receiver.
        let has_type_args = matches!(scope.self_type, TypeExpr::Generic(..));
        if let Some(trait_info) = self.trait_defs.get(&trait_name).filter(|_| has_type_args).cloned() {
            let impl_key = (qualified_type_name.clone(), trait_name.clone());
            let bare_name = unqualified_type_name.split('[').next().unwrap_or(&unqualified_type_name);
            for trait_method in trait_info.methods.iter().filter(|m| m.has_default) {
                // The method can be in another block for the same type and trait.
                let ufcs_key = format!("{}.{}/{}", bare_name, trait_method.name, vec!["_"; trait_method.param_count].join(","));
                if self.impl_signatures.get(&impl_key).is_some_and(|keys| keys.contains(&ufcs_key)) {
                    continue;
                }
                let mut last_var = 100u32;
                let mut fresh_var = || {
                    last_var += 1;
                    nostos_types::Type::Var(last_var)
                };
                let type_vars: HashMap<String, nostos_types::Type> = scope.type_params.iter()
                    .map(|name| (name.clone(), fresh_var()))
                    .collect();
                let mut to_type = |declared: &str| {
                    if declared == "_" || declared.contains("->") || declared.starts_with(|c: char| c.is_lowercase()) {
                        return fresh_var();
                    }
                    self.type_expr_to_type_with_params(&self.trait_type_in_impl(declared, &scope), &type_vars)
                };
                let params: Vec<_> = trait_method.param_types.iter()
                    .map(|(name, declared)| to_type(if name == "self" { "Self" } else { declared }))
                    .collect();
                // Nothing declared is "()" here
                let ret = to_type(if trait_method.return_type == "()" { "_" } else { &trait_method.return_type });
                let fn_type = nostos_types::FunctionType {
                    required_params: trait_method.required_params,
                    type_params: vec![],
                    var_bounds: when_var_bounds(&params),
                    params,
                    ret: Box::new(ret),
                };
                self.register_ufcs_method(
                    &unqualified_type_name, &qualified_type_name, &trait_method.name, &trait_name, fn_type, None);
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
            let mut method_groups: Vec<(String, FnDef)> = Vec::new();
            for method in &impl_def.methods {
                let name = method.name.node.clone();
                if let Some(existing) = method_groups.iter_mut().find(|(n, _)| *n == name) {
                    // Merge clauses into existing group
                    existing.1.clauses.extend(method.clauses.clone());
                    // Extend the span to cover all clauses
                    existing.1.span = Span::new(existing.1.span.start, method.span.end);
                } else {
                    method_groups.push((name, method.clone()));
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
            let scope = self.method_scope(&scope, method);
            // For generic types, use parameterized form (e.g., "Box[T]")
            // to preserve type name for field/trait dispatch.
            let self_param_type = if scope.type_params.is_empty() {
                self.type_name_to_type(&qualified_type_name)
            } else {
                let type_params = scope.type_params.iter()
                    .map(|name| (name.clone(), nostos_types::Type::TypeParam(name.clone())))
                    .collect();
                self.type_expr_to_type_with_params(&scope.self_type, &type_params)
            };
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
            if modified_def.type_params.is_empty() {
                modified_def.type_params = impl_type_params.clone();
            }

            // Propagate return type from trait definition to implementation.
            // If the trait defines a return type (e.g., `area(self) -> Int`) but the impl
            // doesn't have one, inject it so type checking catches mismatches.
            // Inject return type from trait definition so type checking catches mismatches.
            // Skip unit "()", type variables (lowercase start), and function types (contain "->").
            // Self is resolved to the implementing type name (e.g., Self -> Counter).
            let trait_return_type = self.trait_defs.get(&trait_name)
                .and_then(|ti| ti.methods.iter().find(|m| m.name == method_name))
                .and_then(|m| self.trait_return_type_in_impl(&m.return_type, &scope));
            if let Some((return_type, open)) = trait_return_type {
                modified_def.outer_type_params.extend(open);
                for clause in &mut modified_def.clauses {
                    if clause.return_type.is_none() {
                        clause.return_type = Some(return_type.clone());
                        // Track that this method had its return type injected
                        // Use fn_def_name since that's what compile_fn_def sees as def.name.node
                        self.trait_return_type_injected.insert(fn_def_name.clone());
                    }
                }
            }

            // Inject parameter types from trait definition into impl methods
            // that lack their own type annotations. This ensures type checking catches
            // mismatches at call sites (e.g., passing String where trait says Int),
            // and that the compiled method's signature matches its forward
            // declaration, so callers do not resolve to the empty placeholder.
            for clause in &mut modified_def.clauses {
                for (i, param) in clause.params.iter_mut().enumerate() {
                    param.ty = self.impl_param_type(i, param, trait_method_params.get(&method_name), &scope);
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
                            self.param_types.insert(name, self_param_type.clone());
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

            // Reduced-arity wrappers for runtime trait dispatch. Dynamic
            // dispatch (CallByName "fmt" resolved as "fmt/A" from runtime arg
            // types) matches impls by exact arity, so an impl method with
            // default parameters is invisible to a dynamic call that omits
            // them. For each arity that leaves out only defaulted parameters,
            // compile a wrapper in this impl's own module context; ordinary
            // call compilation inside it fills this impl's own defaults.
            // register_trait_dispatch_aliases finds the wrappers by the
            // "__dflt" marker. Generic impls compile to stubs and are skipped.
            if modified_def.type_params.is_empty() {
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
                dyn_def.outer_type_params = modified_def.type_param_names().cloned().collect();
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
        let impl_method_names_set: HashSet<String> = impl_def.methods.iter()
            .map(|m| m.name.node.clone())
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
        // As for the methods above, the type arguments of the impl are not in the
        // names. The type of self tells the methods of different impls apart.
        let bare_qualified_type_name = bare_name(&qualified_type_name);
        if let Some(trait_ast) = trait_ast_opt {
            for trait_method in &trait_ast.methods {
                if let Some(ref default_body) = trait_method.default_impl {
                    if !impl_method_names_set.contains(&trait_method.name.node) {
                        // This default method was not overridden - compile it
                        let method_name = &trait_method.name.node;
                        let local_method_name = format!("{}.{}.{}", bare_name(&unqualified_type_name), trait_name, method_name);
                        let compile_fn_def_default_name = self.qualify_name(&local_method_name);
                        // Use correct qualified type name for cross-module trait impls
                        let qualified_method_name = if qualified_type_name.contains('.') && qualified_type_name != self.qualify_name(&unqualified_type_name) {
                            format!("{}.{}.{}", bare_qualified_type_name, trait_name, method_name)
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
                        // the literal "Self" type, causing type mismatches. The names of
                        // the impl's type parameters must not hide types that the author
                        // of the trait used.
                        let mut default_type_params: Vec<String> = Vec::new();
                        for param in &scope.type_params {
                            let is_type = self.type_in_module(&trait_def_module, param).is_some()
                                || self.visible_type(param).is_some();
                            let name = if is_type { param.to_lowercase() } else { param.clone() };
                            default_type_params.push(Self::name_apart_from(name, &default_type_params));
                        }
                        let renamed: HashMap<String, String> = scope.type_params.iter().cloned()
                            .zip(default_type_params.iter().cloned())
                            .collect();
                        let self_type_expr = self.substitute_type_params(&scope.self_type, &renamed);
                        let self_type_name = self.type_expr_to_string(&self_type_expr);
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
                        // As for the methods that the impl has written, self has the type
                        // of the impl, and the body of a generic impl is compiled for the
                        // type arguments of each call. The methods that it calls can be
                        // from another impl for these.
                        let self_type = match &self_type_expr {
                            TypeExpr::Generic(name, args) if is_cross_module_default || compile_in_trait_module => {
                                let name = Spanned::new(bare_qualified_type_name.clone(), name.span);
                                Some(TypeExpr::Generic(name, args.clone()))
                            }
                            TypeExpr::Generic(..) => Some(self_type_expr.clone()),
                            _ => None,
                        };
                        let type_of_self = |pattern: &Pattern|
                            self_type.clone().filter(|_| matches!(pattern, Pattern::Var(id) if id.node == "self"));
                        let subst_params: Vec<FnParam> = trait_method.params.iter().map(|p| {
                            FnParam {
                                pattern: p.pattern.clone(),
                                ty: p.ty.as_ref()
                                    .filter(|t| !mentions_method_tp(&self.type_expr_to_string(t)))
                                    .map(|t| subst_self_in_type_expr(t, &self_type_expr))
                                    .or_else(|| type_of_self(&p.pattern)),
                                default: p.default.clone(),
                            }
                        }).collect();
                        let subst_return_type = trait_method.return_type.as_ref()
                            .filter(|t| !mentions_method_tp(&self.type_expr_to_string(t)))
                            .map(|t| subst_self_in_type_expr(t, &self_type_expr));
                        // The compiled function gets its name from these types too
                        let param_types: Vec<String> = subst_params.iter()
                            .map(|p| p.ty.as_ref().map_or_else(|| "_".to_string(), |t| self.type_expr_to_string(t)))
                            .collect();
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
                            }, self_type.as_ref().unwrap_or(&self_type_expr)),
                            span: trait_method.span,
                        };
                        let synthetic_def = FnDef {
                            visibility: Visibility::Public,
                            doc: None,
                            decorators: vec![],
                            name: Spanned::new(fn_def_name.clone(), trait_method.name.span),
                            type_params: impl_type_params.iter().zip(&default_type_params)
                                .map(|(tp, name)| TypeParam {
                                    name: Spanned::new(name.clone(), tp.name.span),
                                    constraints: tp.constraints.clone(),
                                })
                                .collect(),
                            outer_type_params: default_type_params.into_iter().collect(),
                            clauses: vec![clause],
                            is_template: false,
                            span: trait_method.span,
                        };

                        // Forward declare the function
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
                        // The body has the same spans for all impls, but not the same types.
                        let saved_expr_types = std::mem::take(&mut self.inferred_expr_types);
                        let compile_result = self.compile_fn_def(&synthetic_def);
                        self.inferred_expr_types = saved_expr_types;
                        self.allowed_self_type = saved_allowed_self;

                        if let Some((saved_path, saved_imports)) = saved_ctx {
                            self.module_path = saved_path;
                            self.imports = saved_imports;
                            self.fn_name_already_qualified = false;
                        }
                        compile_result?;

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
                constraints: when_bounds,
                type_params: scope.type_params.clone(),
            };
            self.trait_impls.insert(key, impl_info);
        }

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
                        .unwrap_or_else(|| "()".to_string()),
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
                if prev.return_type == "()" && m.return_type != "()" {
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
