//! Hindley-Milner integration: base-env construction, per-function signature
//! inference (try_hm_inference) with the typed phase-boundary capture,
//! per-function type checking (type_check_fn), and the type formatting and
//! normalization helpers these use.

use super::*;

impl Compiler {
    /// Build the base TypeEnv for HM inference. Contains everything stable during Pass 2:
    /// standard_env, types, traits, impls, builtins, mvars, top_level_bindings,
    /// pending_fn_signatures, trait_method_ufcs_signatures, trait method bare names.
    /// Excludes volatile parts: self.functions, import-based aliases, per-function registrations.
    /// Register every user-defined trait's definition (methods, arities,
    /// supertraits) in `env.traits`, under its qualified and short names.
    /// EVERY inference env needs these: the solver's trait-method checks
    /// (dispatch exemptions, receiver pinning) scan `env.traits`, and an env
    /// that has the impl facts (type_traits) but not the defs answers
    /// "is this a trait method?" with a silent no.
    pub(super) fn register_user_trait_defs(&self, env: &mut nostos_types::TypeEnv) {
        for (trait_name, trait_info) in &self.trait_defs {
            let methods: Vec<nostos_types::TraitMethod> = trait_info.methods.iter()
                .map(|m| {
                    let mut params = vec![
                        ("self".to_string(), nostos_types::Type::TypeParam("Self".to_string()))
                    ];
                    for i in 1..m.param_count {
                        params.push((format!("arg{}", i), nostos_types::Type::TypeParam(format!("T{}", i))));
                    }
                    nostos_types::TraitMethod {
                        name: m.name.clone(),
                        params,
                        ret: if m.return_type.is_empty() || m.return_type == "_" {
                            nostos_types::Type::TypeParam("R".to_string())
                        } else {
                            self.type_name_to_type(&m.return_type)
                        },
                    }
                })
                .collect();

            env.traits.insert(trait_name.clone(), nostos_types::TraitDef {
                name: trait_name.clone(),
                supertraits: trait_info.super_traits.clone(),
                required: methods,
                defaults: vec![],
            });

            if let Some(dot_pos) = trait_name.rfind('.') {
                let short_name = &trait_name[dot_pos + 1..];
                if !env.traits.contains_key(short_name) {
                    if let Some(trait_def) = env.traits.get(trait_name).cloned() {
                        env.traits.insert(short_name.to_string(), trait_def);
                    }
                }
            }
        }
    }

    pub(super) fn build_hm_base_env(&self) -> nostos_types::TypeEnv {
        let mut env = nostos_types::standard_env();
        self.fill_param_names_by_key(&mut env);

        // Register ALL builtins from cached parsed signatures
        for &(name, _sig, ref func_type) in &self.cached_builtin_signatures {
            if env.functions.contains_key(name) {
                continue;
            }
            env.insert_function(name.to_string(), func_type.clone());
        }

        // Register known types from the compiler context
        // Builtin record types (HttpRequest, HttpResponse, ProcessInfo, ...)
        // must be in the environment too: field access on them is otherwise
        // a false NoSuchField once a specialization gives a parameter such a
        // type. A user type of the same name shadows the builtin.
        let builtin_types_not_shadowed = self.builtin_types.iter()
            .filter(|(name, _)| !self.types.contains_key(*name));
        for (name, type_info) in self.types.iter().chain(builtin_types_not_shadowed) {
            let type_params: Vec<nostos_types::TypeParam> = self.type_defs.get(name)
                .map(|td| td.type_params.iter().map(|p| nostos_types::TypeParam {
                    name: p.name.node.clone(),
                    constraints: p.constraints.iter().map(|c| c.node.clone()).collect(),
                }).collect())
                .unwrap_or_else(|| {
                    // Fallback: use type_param_names from TypeInfo (populated from cache/external types)
                    // This handles stdlib types loaded from cache where type_defs is not populated.
                    type_info.type_param_names.iter().map(|n| nostos_types::TypeParam {
                        name: n.clone(),
                        constraints: vec![],
                    }).collect()
                });

            match &type_info.kind {
                TypeInfoKind::Record { fields, mutable } => {
                    let field_types: Vec<(String, nostos_types::Type, bool)> = fields
                        .iter()
                        .map(|(n, ty)| (n.clone(), Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params), false))
                        .collect();
                    env.define_type(
                        name.clone(),
                        nostos_types::TypeDef::Record {
                            params: type_params,
                            fields: field_types,
                            is_mutable: *mutable,
                            is_reactive: false,
                        },
                    );
                }
                TypeInfoKind::Reactive { fields } => {
                    let field_types: Vec<(String, nostos_types::Type, bool)> = fields
                        .iter()
                        .map(|(n, ty)| (n.clone(), Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params), false))
                        .collect();
                    env.define_type(
                        name.clone(),
                        nostos_types::TypeDef::Record {
                            params: type_params,
                            fields: field_types,
                            is_mutable: true,
                            is_reactive: true,
                        },
                    );
                }
                TypeInfoKind::Variant { constructors } => {
                    let ctors: Vec<nostos_types::Constructor> = constructors
                        .iter()
                        .map(|(ctor_name, field_types)| match field_types {
                            VariantFieldsInfo::Unit => {
                                nostos_types::Constructor::Unit(ctor_name.clone())
                            }
                            VariantFieldsInfo::Positional(types) => {
                                nostos_types::Constructor::Positional(
                                    ctor_name.clone(),
                                    types.iter().map(|ty| Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params)).collect(),
                                )
                            }
                            VariantFieldsInfo::Named(fields) => {
                                nostos_types::Constructor::Named(
                                    ctor_name.clone(),
                                    fields.iter().map(|(fname, ty)| (fname.clone(), Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params))).collect(),
                                )
                            }
                        })
                        .collect();
                    env.define_type(
                        name.clone(),
                        nostos_types::TypeDef::Variant {
                            params: type_params,
                            constructors: ctors,
                            is_reactive: false,
                        },
                    );
                }
                TypeInfoKind::ReactiveVariant { constructors } => {
                    let ctors: Vec<nostos_types::Constructor> = constructors
                        .iter()
                        .map(|(ctor_name, field_types)| match field_types {
                            VariantFieldsInfo::Unit => {
                                nostos_types::Constructor::Unit(ctor_name.clone())
                            }
                            VariantFieldsInfo::Positional(types) => {
                                nostos_types::Constructor::Positional(
                                    ctor_name.clone(),
                                    types.iter().map(|ty| Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params)).collect(),
                                )
                            }
                            VariantFieldsInfo::Named(fields) => {
                                nostos_types::Constructor::Named(
                                    ctor_name.clone(),
                                    fields.iter().map(|(fname, ty)| (fname.clone(), Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params))).collect(),
                                )
                            }
                        })
                        .collect();
                    env.define_type(
                        name.clone(),
                        nostos_types::TypeDef::Variant {
                            params: type_params,
                            constructors: ctors,
                            is_reactive: true,
                        },
                    );
                }
            }
        }

        // Register type alias definitions in the HM env for unification-time expansion
        for (alias_name, target_name) in &self.type_alias_targets {
            let target_type = self.type_name_to_type(target_name);
            env.define_type(
                alias_name.clone(),
                nostos_types::TypeDef::Alias {
                    params: vec![],
                    target: target_type,
                },
            );
        }

        // Register user-defined traits in the type environment
        self.register_user_trait_defs(&mut env);

        // Mark types with a hand-written Eq or Hash impl: Map/Set keys are
        // compared and hashed structurally by the VM, so such a type must be
        // rejected as a key instead of silently ignoring the impl there.
        for (type_name, trait_name) in self.trait_impls.keys() {
            let short_trait = trait_name.rsplit('.').next().unwrap_or(trait_name);
            if matches!(short_trait, "Eq" | "Hash") {
                env.user_eq_or_hash_impls.insert(type_name.clone(), short_trait.to_string());
                let short_ty = type_name.rsplit('.').next().unwrap_or(type_name);
                if short_ty != type_name {
                    env.user_eq_or_hash_impls.insert(short_ty.to_string(), short_trait.to_string());
                }
            }
        }

        // Register trait implementations for custom types
        {
            // Hash is NOT blanket-registered: whether a type can be a map key
            // or set element is decided structurally by the type env
            // (a function-typed or reactive field refutes it).
            let builtin_traits = ["Show", "Eq", "Copy"];
            for (type_name, _) in &self.types {
                let for_type = nostos_types::Type::Named {
                    name: type_name.clone(),
                    args: vec![],
                };
                for trait_name in &builtin_traits {
                    env.impls.push(nostos_types::TraitImpl {
                        trait_name: trait_name.to_string(),
                        for_type: for_type.clone(),
                        constraints: vec![],
                    });
                }
            }
            for (type_name, traits) in &self.type_traits {
                // A specialized impl ("Box[Int]: Pretty") must enter the env
                // with its real type args, and the bare "Box" key it also
                // registered is only a dispatch-lookup alias, not a blanket
                // impl: as Named{"Box", []} it covered every instantiation
                // and Box[String] silently passed the Int impl's bound.
                let for_type = if type_name.contains('[') {
                    self.type_name_to_type(type_name)
                } else {
                    nostos_types::Type::Named {
                        name: type_name.clone(),
                        args: vec![],
                    }
                };
                for trait_name in traits {
                    if !builtin_traits.contains(&trait_name.as_str()) {
                        let key = (type_name.clone(), trait_name.clone());
                        if !type_name.contains('[')
                            && self.specialized_impl_alias_keys.contains(&key)
                            && !self.genuine_impl_keys.contains(&key)
                        {
                            continue;
                        }
                        let constraints = self.impl_when_constraints(type_name, trait_name);
                        env.impls.push(nostos_types::TraitImpl {
                            trait_name: trait_name.clone(),
                            for_type: for_type.clone(),
                            constraints,
                        });
                    }
                }
            }
        }

        // Register mvars as bindings (qualified names only).
        // Short local names are registered per-function-call in try_hm_inference,
        // only for mvars belonging to the current module. This prevents stdlib mvars
        // (e.g. rhtml_session.sessions) from polluting user code's type environment.
        for (mvar_name, mvar_info) in &self.mvars {
            let mvar_type = self.type_name_to_type(&mvar_info.type_name);
            env.bindings.insert(mvar_name.clone(), (mvar_type.clone(), true));
            env.nonlocal_bindings.insert(mvar_name.clone());
        }

        // Register compile-time constants under their qualified names, typed
        // by their literal value. Without this, HM has no type for a const
        // read and errors like `Int * STRING_CONST` surface only at runtime.
        for (const_name, const_info) in &self.constants {
            let const_type = self.mvar_init_value_to_type(&const_info.value);
            env.constant_types.insert(const_name.clone(), const_type.clone());
            env.bindings.insert(const_name.clone(), (const_type, false));
            env.nonlocal_bindings.insert(const_name.clone());
        }

        // Register top-level bindings (expensive: involves InferCtx)
        // Lambda bindings are NOT registered here - they are registered via ctx.infer_binding()
        // in try_hm_inference and type_check_fn for proper let-polymorphism support.
        {
            let mut to_infer: Vec<(&str, &str, &nostos_syntax::Expr)> = Vec::new();
            for (binding_name, (binding, _, _)) in &self.top_level_bindings {
                if let Pattern::Var(ident) = &binding.pattern {
                    let bind_name = ident.node.as_str();
                    if let Some(ty_expr) = &binding.ty {
                        let type_str = self.type_expr_to_string(ty_expr);
                        let binding_type = self.type_name_to_type(&type_str);
                        env.bind(bind_name.to_string(), binding_type.clone(), false);
                        env.nonlocal_bindings.insert(bind_name.to_string());
                        if binding_name.as_str() != bind_name {
                            env.bind(binding_name.clone(), binding_type, false);
                            env.nonlocal_bindings.insert(binding_name.clone());
                        }
                    } else if !matches!(&binding.value, nostos_syntax::Expr::Lambda(_, _, _)) {
                        // Skip lambda bindings - registered via ctx.infer_binding() later
                        to_infer.push((bind_name, binding_name.as_str(), &binding.value));
                    }
                }
            }
            if !to_infer.is_empty() {
                let mut tmp_env = env.clone();
                let mut tmp_ctx = InferCtx::new(&mut tmp_env);
                let mut inferred: Vec<(String, String, nostos_types::Type)> = Vec::new();
                for (name, qualified, expr) in &to_infer {
                    if let Ok(ty) = tmp_ctx.infer_expr(expr) {
                        inferred.push((name.to_string(), qualified.to_string(), ty));
                    }
                }
                let _ = tmp_ctx.solve();
                for (name, qualified, ty) in inferred {
                    let resolved = tmp_ctx.apply_full_subst(&ty);
                    env.bind(name.clone(), resolved.clone(), false);
                    env.nonlocal_bindings.insert(name.clone());
                    if qualified != name {
                        env.bind(qualified.clone(), resolved.clone(), false);
                        env.nonlocal_bindings.insert(qualified);
                    }
                }
                // Advance the main env's var counter past all vars used in tmp_env
                // to avoid Var ID aliasing with binding type vars (see type_check_fn fix).
                if tmp_env.next_var > env.next_var {
                    env.next_var = tmp_env.next_var;
                }
            }
        }

        // Register built-in functions with type suffixes for overload resolution
        for &(name, sig, ref fn_type) in &self.cached_builtin_signatures {
            let type_suffix = fn_type.params.iter()
                .map(|p| self.format_type_for_suffix(p))
                .collect::<Vec<_>>()
                .join(",");
            let qualified_name = format!("{}/{}", name, type_suffix);
            env.insert_function(qualified_name, fn_type.clone());
            if !env.functions.contains_key(name) {
                env.insert_function(name.to_string(), fn_type.clone());
            }
            // Also strip constraint prefix (e.g., "Ord a => [a] -> [a]" -> "[a] -> [a]")
            let sig_after_constraint = if let Some(pos) = sig.find("=> ") {
                &sig[pos + 3..]
            } else {
                sig
            };
            if sig_after_constraint.starts_with("[a]") && !name.contains('.') {
                let has_single_type_param = !sig.contains(" b")
                    && !sig.contains("(b");
                let is_numeric_only = matches!(name, "sum" | "product");
                let has_callback_param = sig.contains("(a ->");
                if has_single_type_param && !is_numeric_only && !has_callback_param {
                    let list_qualified = format!("List.{}", name);
                    if !env.functions.contains_key(&list_qualified) {
                        env.insert_function(list_qualified, fn_type.clone());
                    }
                }
            }
        }

        // NOTE: pending_fn_signatures are NOT included in the base env because they need
        // to be filtered against compiled_base_names (from self.functions) which is volatile.
        // They are added per-call in try_hm_inference after the self.functions loop.

        // Register trait method UFCS signatures
        for (fn_name, fn_type) in &self.trait_method_ufcs_signatures {
            if !env.functions.contains_key(fn_name) {
                env.insert_function(fn_name.clone(), fn_type.clone());
            }
        }

        // Register trait methods under bare names with generic signatures
        {
            let mut trait_var_base = 200u32;
            for trait_info in self.trait_defs.values() {
                for method in &trait_info.methods {
                    let method_name = &method.name;
                    let mut params = Vec::new();
                    trait_var_base += 1;
                    params.push(nostos_types::Type::Var(trait_var_base));
                    for _ in 1..method.param_count {
                        trait_var_base += 1;
                        params.push(nostos_types::Type::Var(trait_var_base));
                    }
                    let ret = if method.return_type != "()" && method.return_type != "_" && !method.return_type.is_empty()
                        && !method.return_type.chars().next().map(|c| c.is_lowercase()).unwrap_or(false)
                        && !method.return_type.contains("->")
                    {
                        self.type_name_to_type(&method.return_type)
                    } else {
                        trait_var_base += 1;
                        nostos_types::Type::Var(trait_var_base)
                    };
                    let arity_suffix = if method.param_count == 0 {
                        "/".to_string()
                    } else {
                        format!("/{}", vec!["_"; method.param_count].join(","))
                    };
                    let fn_key = format!("{}{}", method_name, arity_suffix);
                    env.insert_function(fn_key, nostos_types::FunctionType {
                        required_params: method.required_params,
                        type_params: vec![],
                        params,
                        ret: Box::new(ret),
                        var_bounds: vec![],
                    });
                    env.insert_function(method_name.clone(), nostos_types::FunctionType {
                        required_params: method.required_params,
                        type_params: vec![],
                        params: {
                            let mut p = Vec::new();
                            trait_var_base += 1;
                            p.push(nostos_types::Type::Var(trait_var_base));
                            for _ in 1..method.param_count {
                                trait_var_base += 1;
                                p.push(nostos_types::Type::Var(trait_var_base));
                            }
                            p
                        },
                        ret: Box::new(if method.return_type != "()" && method.return_type != "_" && !method.return_type.is_empty()
                            && !method.return_type.chars().next().map(|c| c.is_lowercase()).unwrap_or(false)
                            && !method.return_type.contains("->")
                        {
                            self.type_name_to_type(&method.return_type)
                        } else {
                            trait_var_base += 1;
                            nostos_types::Type::Var(trait_var_base)
                        }),
                        var_bounds: vec![],
                    });
                }
            }
        }

        // Bind REPL local variables
        for (var_name, ty) in &self.local_types {
            env.bind(var_name.clone(), ty.clone(), false);
        }

        Self::register_diverging_fns(&mut env);

        env
    }

    /// Add throw and panic, which never return, to the inference environment.
    fn register_diverging_fns(env: &mut nostos_types::TypeEnv) {
        let ty = nostos_types::FunctionType {
            type_params: vec![
                nostos_types::TypeParam { name: "a".to_string(), constraints: vec![] },
                nostos_types::TypeParam { name: "b".to_string(), constraints: vec![] },
            ],
            params: vec![nostos_types::Type::TypeParam("a".to_string())],
            ret: Box::new(nostos_types::Type::TypeParam("b".to_string())),
            required_params: None,
            var_bounds: vec![],
        };
        env.insert_function("throw".to_string(), ty.clone());
        env.insert_function("panic".to_string(), ty);
    }

    /// Remember the methods that are called on the generic parameters of `def`.
    fn record_param_methods(
        &mut self,
        def: &FnDef,
        param_types: &[nostos_types::Type],
        method_calls: &[(nostos_types::Type, String, Vec<nostos_types::Type>, nostos_types::Type, Option<Span>)],
        ctx: &InferCtx,
    ) {
        let Some(clause) = def.clauses.first() else { return };
        let names: Vec<String> = clause.params.iter()
            .map(|p| match &p.pattern {
                Pattern::Var(ident) => ident.node.clone(),
                _ => "_".to_string(),
            })
            .collect();
        let mut methods: HashMap<String, Vec<String>> = HashMap::new();
        for (name, param_type) in names.iter().zip(param_types) {
            if !matches!(param_type, nostos_types::Type::Var(_) | nostos_types::Type::TypeParam(_)) {
                continue;
            }
            for (receiver, method, ..) in method_calls {
                if &ctx.env.apply_subst(receiver) == param_type {
                    methods.entry(name.clone()).or_default().push(method.clone());
                }
            }
        }
        self.param_methods.insert((self.qualify_name(&def.name.node), names), methods);
    }

    /// Try full Hindley-Milner type inference for a function.
    /// Returns None if inference fails, allowing fallback to AST-based signature.
    /// Also returns resolved expression types for the function body.
    /// The error, when one is returned, comes with the span inference marked
    /// for it, if any.
    pub(super) fn try_hm_inference(&mut self, def: &FnDef) -> (Option<(String, Vec<(Span, nostos_types::Type)>, HashMap<Span, bool>)>, Option<(String, nostos_types::TypeError, Option<Span>)>) {
        // Typed phase boundary: cleared here, set when inference succeeds via
        // the main path below. Storage sites take() it right after they store
        // the display string, under the same function key.
        self.last_inferred_fn_type = None;
        // Use cached base env if available, otherwise build and cache it
        let mut env = if let Some(ref cached) = self.cached_hm_base_env {
            cached.clone()
        } else {
            let base = self.build_hm_base_env();
            self.cached_hm_base_env = Some(base.clone());
            base
        };
        self.fill_param_names_by_key(&mut env);

        // === Per-call additions (volatile, depend on current module or self.functions) ===

        // Register constants that were added AFTER the cache was built (user
        // module consts land in pass 1.5b, often later than the stdlib cache).
        for (const_name, const_info) in &self.constants {
            if !env.constant_types.contains_key(const_name) {
                let const_type = self.mvar_init_value_to_type(&const_info.value);
                env.constant_types.insert(const_name.clone(), const_type.clone());
                env.bind(const_name.clone(), const_type, false);
                env.nonlocal_bindings.insert(const_name.clone());
            }
        }

        // Import aliases are PER-MODULE state (`use lib.{Circle5 as C}`), so
        // they can never live in the cached base env: register capitalized
        // ones (types and constructors) here so pattern-position lookups
        // (lookup_constructor) resolve them like expression positions do.
        // Prefer the imports snapshot taken at the function's registration:
        // late passes re-check with another module current.
        let tryhm_base = self.qualify_name(&def.name.node);
        let tryhm_imports = self.fn_asts_by_base.get(tryhm_base.as_str())
            .and_then(|keys| keys.iter().next())
            .and_then(|k| self.fn_ast_imports.get(k))
            .unwrap_or(&self.imports);
        for (local, qualified) in tryhm_imports {
            if local != qualified
                && local.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                && local.rsplit('.').next() != qualified.rsplit('.').next()
            {
                env.add_type_alias(local.clone(), qualified.clone());
            }
        }

        // Register any type alias definitions that were added AFTER the cache was built.
        // This handles the case where stdlib is compiled first (building the cache), then
        // user type aliases are registered (e.g., `type Env = Map[String, Int]` in mymod),
        // but the cache doesn't know about them. Without this, `env.lookup()` fails for
        // `lookupVar(env: Env, ...) = env.lookup(...)` because Env isn't in env.types.
        for (alias_name, target_name) in &self.type_alias_targets {
            if !env.types.contains_key(alias_name) {
                let target_type = self.type_name_to_type(target_name);
                env.define_type(
                    alias_name.clone(),
                    nostos_types::TypeDef::Alias {
                        params: vec![],
                        target: target_type,
                    },
                );
            }
        }

        // Register short local names for mvars belonging to the current module only.
        // This lets code in rhtml_session.nos use `sessions` directly, while preventing
        // the name from leaking into unrelated user modules.
        {
            let current_prefix = if self.module_path.is_empty() {
                String::new()
            } else {
                format!("{}.", self.module_path.join("."))
            };
            for (mvar_name, mvar_info) in &self.mvars {
                let is_current_module = if current_prefix.is_empty() {
                    // Top-level: only register mvars with no module prefix
                    !mvar_name.contains('.')
                } else {
                    mvar_name.starts_with(&current_prefix)
                };
                if is_current_module {
                    if let Some(dot_pos) = mvar_name.rfind('.') {
                        let local_name = &mvar_name[dot_pos + 1..];
                        if !env.bindings.contains_key(local_name) {
                            let mvar_type = self.type_name_to_type(&mvar_info.type_name);
                            env.bindings.insert(local_name.to_string(), (mvar_type, true));
                            env.nonlocal_bindings.insert(local_name.to_string());
                        }
                    } else {
                        // mvar with no dots - it's a top-level mvar, already registered with full name
                        // (but full name == local_name in this case, already handled above)
                    }
                }
            }
        }

        // Mvars imported with `use module.*` or `use module.{name}` are usable
        // under their short names; bind them like the module's own mvars.
        for (local_name, qualified) in &self.imports {
            if let Some(mvar_info) = self.mvars.get(qualified) {
                if !env.bindings.contains_key(local_name) {
                    let mvar_type = self.type_name_to_type(&mvar_info.type_name);
                    env.bindings.insert(local_name.clone(), (mvar_type, true));
                    env.nonlocal_bindings.insert(local_name.clone());
                }
            }
        }

        // Constants: short names for the current module's own consts, and for
        // consts imported with `use module.{NAME}` / `use module.*`, mirroring
        // the mvar handling above.
        {
            let current_prefix = if self.module_path.is_empty() {
                String::new()
            } else {
                format!("{}.", self.module_path.join("."))
            };
            for (const_name, const_info) in &self.constants {
                let is_current_module = if current_prefix.is_empty() {
                    !const_name.contains('.')
                } else {
                    const_name.starts_with(&current_prefix)
                };
                if is_current_module {
                    if let Some(dot_pos) = const_name.rfind('.') {
                        let local_name = &const_name[dot_pos + 1..];
                        if !env.bindings.contains_key(local_name) {
                            let const_type = self.mvar_init_value_to_type(&const_info.value);
                            env.bindings.insert(local_name.to_string(), (const_type, false));
                            env.nonlocal_bindings.insert(local_name.to_string());
                        }
                    }
                }
            }
            for (local_name, qualified) in &self.imports {
                if let Some(const_info) = self.constants.get(qualified) {
                    if !env.bindings.contains_key(local_name) {
                        let const_type = self.mvar_init_value_to_type(&const_info.value);
                        env.bindings.insert(local_name.clone(), (const_type, false));
                        env.nonlocal_bindings.insert(local_name.clone());
                    }
                }
            }
        }

        // Set current module so resolve_type_name prefers this module's types.
        // E.g., inside module "linked", `List` resolves to `linked.List` if defined there.
        if !self.module_path.is_empty() {
            env.current_module = Some(self.module_path.join("."));
        }

        // Register type aliases from imports (module-specific)
        // This handles type names, type alias targets, AND constructor aliases
        // (e.g., `use stdlib.json.{Integer as JInt}` needs JInt -> stdlib.json.Integer
        //  so HM inference can resolve JInt in Record/constructor expressions)
        for (short_name, qualified_name) in &self.imports {
            let in_types = self.types.contains_key(qualified_name);
            let in_aliases = self.type_alias_targets.contains_key(qualified_name);
            let in_constructors = self.known_constructors.contains(qualified_name);
            if in_types || in_aliases || in_constructors {
                env.add_type_alias(short_name.clone(), qualified_name.clone());
            }
        }

        // Module prefixes this module's `use` statements brought into scope,
        // for import-aware constructor resolution.
        {
            let module_key = if self.module_path.is_empty() {
                String::new()
            } else {
                self.module_path.join(".")
            };
            if let Some(prefixes) = self.module_import_prefixes.get("") {
                env.imported_module_prefixes.extend(prefixes.iter().cloned());
            }
            if !module_key.is_empty() {
                if let Some(prefixes) = self.module_import_prefixes.get(&module_key) {
                    env.imported_module_prefixes.extend(prefixes.iter().cloned());
                }
            }
        }

        // Add type aliases with current module's types taking priority
        self.add_type_aliases_to_env(&mut env);

        // Build a set of trait method names from trait definitions.
        // Used below to avoid registering concrete trait method impls under bare method names
        // (e.g., "display" should not be registered as "(Button) -> String" just because Button
        // implements Showable - it should stay generic so both display(widget) and display(button) work).
        let mut trait_method_names: std::collections::HashSet<String> = self.trait_defs.values()
            .flat_map(|td| td.methods.iter().map(|m| m.name.clone()))
            .collect();
        // Also include builtin trait methods (Show, Eq, etc.) which are not in self.trait_defs
        // but whose concrete impls should NOT overwrite the generic builtins.
        for builtin_method in &["show", "toString", "eq", "hash", "compare", "copy"] {
            trait_method_names.insert(builtin_method.to_string());
        }

        // Register known functions in environment for recursive calls
        // Don't overwrite functions from standard_env (like println) that have trait constraints
        // Sort function names to ensure deterministic processing order - this matters for overloaded
        // functions with different arities. When sorted, "foo/" comes before "foo/_", so the
        // 0-arity version gets registered as the base name "foo" first.
        // TWO-PASS: Process module/stdlib functions first (which register short-name aliases),
        // then user-defined functions second (which can overwrite those aliases).
        // This prevents stdlib functions from shadowing user-defined functions with the same name.
        // E.g., user's `stringify(x) = show(x)` should shadow `stdlib.json.stringify`.
        let mut fn_names: Vec<&String> = self.functions.keys().collect();
        fn_names.sort();
        for pass in 0..2u8 {
        for fn_name_ref in &fn_names {
            let fn_name = *fn_name_ref;
            let base = fn_name.split('/').next().unwrap_or(fn_name);
            let is_user_defined = !base.contains('.');
            // Pass 0: module/stdlib functions; Pass 1: user-defined functions
            if (pass == 0) == is_user_defined { continue; }
            let fn_val = match self.functions.get(fn_name) {
                Some(v) => v,
                None => continue,
            };
            // Note: stdlib functions are registered here from their compiled signature strings,
            // which include HM-inferred trait bounds (e.g., "Ord a => [a] -> [a]" for sort).
            // Previously, stdlib was skipped and only registered from pending_fn_signatures,
            // which lacks inferred trait bounds. This fix allows trait bounds to propagate
            // through generic wrapper functions like: mySort(xs) = xs.sort()
            if env.functions.contains_key(fn_name) && !is_user_defined {
                // Skip module/stdlib functions that would overwrite builtins with proper constraints.
                // User-defined functions (pass 1) should ALWAYS overwrite stdlib aliases
                // so they correctly shadow stdlib functions of the same name.
                continue;
            }
            // Skip placeholder functions - they have no signature yet and would have wrong param types
            // We'll rely on pre-registration for the function being inferred (below)
            if fn_val.signature.is_none() {
                continue;
            }

            // Prefer the TYPED inferred signature (exact Var/TypeParam identity)
            // over re-parsing the display string, which renames type params by
            // letter convention and loses identity. SCOPE (incremental
            // migration): only for signatures WITHOUT a bounds section — the
            // string can encode bounds on hidden vars that do not occur in the
            // plain type ("HasIndex(0, b) a, Concat b => a -> String"), which
            // FunctionType.var_bounds cannot yet represent faithfully. The
            // registration logic below is shared: only the SOURCE differs.
            let func_type = if let Some(ft) = self.typed_env_fn_type(
                fn_name, fn_val.signature.as_deref(), fn_val.required_params)
            {
                ft
            } else if let Some(sig) = fn_val.signature.as_ref() {
                if let Some(mut ft) = self.parse_signature_string(sig) {
                    // Preserve required_params from FunctionValue
                    ft.required_params = fn_val.required_params;
                    ft
                } else {
                    // Fallback: construct from param_types if signature parsing fails
                    let param_types: Vec<nostos_types::Type> = fn_val.param_types
                        .iter()
                        .map(|ty| {
                            if ty == "_" || ty == "?" {
                                env.fresh_var()
                            } else {
                                self.type_name_to_type(ty)
                            }
                        })
                        .collect();
                    let ret_ty = fn_val.return_type.as_ref()
                        .map(|ty| self.type_name_to_type(ty))
                        .unwrap_or_else(|| env.fresh_var());
                    nostos_types::FunctionType { required_params: fn_val.required_params,
                        type_params: vec![],
                        params: param_types,
                        ret: Box::new(ret_ty),
                        var_bounds: vec![],
                    }
                }
            } else {
                continue; // No signature available
            };

            // Insert with full name (e.g., "stdlib.list.optMap/_,_")
            env.insert_function(fn_name.clone(), func_type.clone());

            // Also insert with wildcard arity suffix so lookup_function_with_arity
            // finds the entry with correct trait bounds (overriding pending_fn_signatures
            // which may lack inferred bounds). E.g., "stdlib.list.sort/List[T]" also
            // registers as "stdlib.list.sort/_" so it takes priority over the
            // pending_fn_signatures entry that lacks Ord.
            if let Some(slash_pos) = fn_name.find('/') {
                let base_name = &fn_name[..slash_pos];
                let arity_suffix = &fn_name[slash_pos..]; // e.g., "/List[T]"
                let wildcard_suffix = if func_type.params.is_empty() {
                    "/".to_string()
                } else {
                    format!("/{}", vec!["_"; func_type.params.len()].join(","))
                };
                let wildcard_name = format!("{}{}", base_name, wildcard_suffix);
                // Overwrite any existing wildcard entry (e.g., from pending_fn_signatures),
                // but not that of an overload that accepts more types
                let accepts_more = |entry: Option<&nostos_types::FunctionType>| {
                    use nostos_types::Type;
                    let is_generic = |ty: &Type| matches!(ty, Type::Var(_) | Type::TypeParam(_));
                    entry.is_some_and(|e| {
                        e.params.iter().zip(&func_type.params).any(|(p, own)| is_generic(p) && !is_generic(own))
                    })
                };
                if !accepts_more(env.functions.get(&wildcard_name)) {
                    env.insert_function(wildcard_name, func_type.clone());
                }

                // Insert just name with arity (e.g., "optMap/_,_")
                if let Some(dot_pos) = base_name.rfind('.') {
                    let short_name = &base_name[dot_pos + 1..];
                    // Detect trait method implementations: base_name has form
                    // "Type.Trait.method" or "module.Type.Trait.method" (2+ dots)
                    // and short_name is a known trait method name.
                    // These should NOT be registered under bare method names because
                    // each impl has a concrete type (e.g., "(Widget) -> String") which
                    // would conflict with other impls. UFCS handles dispatch instead.
                    let is_trait_method_impl = trait_method_names.contains(short_name)
                        && base_name.matches('.').count() >= 2;
                    // Scope a user module's short names to the module being
                    // inferred and to its explicit imports. Unscoped bare names
                    // let same-named functions in unrelated files shadow each
                    // other, hash-order dependent (issue #66).
                    let is_user_module = !base_name.starts_with("stdlib.");
                    let fn_module = &base_name[..dot_pos];
                    let in_scope = !is_user_module
                        || fn_module == self.module_path.join(".")
                        || self.imports.get(short_name).is_some_and(|q| q == base_name);
                    if !is_trait_method_impl && in_scope {
                        let short_qualified = format!("{}{}", short_name, arity_suffix);
                        // Always insert with arity suffix for overload resolution
                        env.insert_function(short_qualified, func_type.clone());
                        // Also with wildcard suffix
                        let short_wildcard = format!("{}{}", short_name, wildcard_suffix);
                        if !accepts_more(env.functions.get(&short_wildcard)) {
                            env.insert_function(short_wildcard, func_type.clone());
                        }
                        // Also insert bare name for simple lookups
                        // User module functions (not stdlib) should override builtins
                        // e.g., user's `nat.toInt` should shadow builtin `toInt: a -> Int`
                        if is_user_module || !env.functions.contains_key(short_name) {
                            env.insert_function(short_name.to_string(), func_type);
                        }
                    }
                } else {
                    // Non-module function (e.g., "toStr/_"): register bare name
                    // so Expr::Var("toStr") can find it when used as a function reference
                    if !env.functions.contains_key(base_name) {
                        env.insert_function(base_name.to_string(), func_type);
                    }
                }

                // Register trait method aliases: {Type}.{Method} for UFCS dispatch in HM inference
                // check_pending_method_calls uses get_type_name() which returns short names
                // for Named types (e.g., "Num" not "M.Num"). Register under both forms.
                if let Some(alias) = self.trait_method_type_aliases.get(base_name) {
                    if let Some(fv) = self.functions.get(fn_name).cloned() {
                        if let Some(ft) = fv.signature.as_deref().and_then(|sig| self.parse_signature_string(sig)) {
                            // The signature string does not encode parameter
                            // defaults: carry required_params from the compiled
                            // impl, or a defaulted trailing param makes every
                            // shorter call an arity error in inference.
                            let ft = nostos_types::FunctionType {
                                required_params: fv.required_params,
                                ..ft
                            };
                            // Register full alias: "M.Num.inc"
                            env.insert_function(alias.clone(), ft.clone());
                            // The arity-less alias is ONE slot, so with
                            // arity-overloaded trait methods the last
                            // registered arity wins and the others lose
                            // their solved signature. Register an
                            // arity-suffixed alias per arity too, so
                            // lookup_function_with_arity finds the right
                            // overload with its HM-solved return type.
                            let wild = if ft.params.is_empty() {
                                "/".to_string()
                            } else {
                                format!("/{}", vec!["_"; ft.params.len()].join(","))
                            };
                            env.insert_function(format!("{}{}", alias, wild), ft.clone());
                            // Also register short alias: "Num.inc" (what get_type_name returns)
                            if let Some(dot_pos) = alias.rfind('.') {
                                let method_part = &alias[dot_pos + 1..]; // "inc"
                                let type_part = &alias[..dot_pos]; // "M.Num"
                                if let Some(last_dot) = type_part.rfind('.') {
                                    let short_type = &type_part[last_dot + 1..]; // "Num"
                                    let short_alias = format!("{}.{}", short_type, method_part);
                                    let short_wild = format!("{}{}", short_alias, wild);
                                    if !env.functions.contains_key(&short_wild) {
                                        env.insert_function(short_wild, ft.clone());
                                    }
                                    if !env.functions.contains_key(&short_alias) {
                                        env.insert_function(short_alias, ft);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        } // end for pass in 0..2

        // Register pending function signatures for functions not yet compiled
        // Must come AFTER self.functions loop so compiled_base_names filter works correctly
        let compiled_base_names: std::collections::HashSet<&str> = self.functions.iter()
            .filter(|(k, fv)| fv.signature.is_some() && !k.starts_with("stdlib."))
            .map(|(k, _)| k.split('/').next().unwrap_or(k))
            .collect();

        for (fn_name, fn_type) in &self.pending_fn_signatures {
            let base_name = fn_name.split('/').next().unwrap_or(fn_name);
            if compiled_base_names.contains(base_name) {
                continue;
            }
            let is_user_defined = !base_name.contains('.');
            if is_user_defined || !env.functions.contains_key(fn_name) {
                env.insert_function(fn_name.clone(), fn_type.clone());
            }
            if let Some(slash_pos) = fn_name.find('/') {
                let base_name = &fn_name[..slash_pos];
                let arity_suffix = &fn_name[slash_pos..];
                if let Some(dot_pos) = base_name.rfind('.') {
                    let short_name = &base_name[dot_pos + 1..];
                    // Same scoping as above (issue #66): a user module's short
                    // names are visible only inside that module or via imports.
                    let is_user_module = !base_name.starts_with("stdlib.");
                    let fn_module = &base_name[..dot_pos];
                    let in_scope = !is_user_module
                        || fn_module == self.module_path.join(".")
                        || self.imports.get(short_name).is_some_and(|q| q == base_name);
                    if in_scope {
                        let short_qualified = format!("{}{}", short_name, arity_suffix);
                        if !env.functions.contains_key(&short_qualified) {
                            env.insert_function(short_qualified, fn_type.clone());
                        }
                        if !env.functions.contains_key(short_name) {
                            env.insert_function(short_name.to_string(), fn_type.clone());
                        }
                    }
                } else if is_user_defined {
                    env.insert_function(base_name.to_string(), fn_type.clone());
                }
            }
        }

        // Override function short names based on explicit user imports (module-specific).
        // This fixes the case where both stdlib.html and stdlib.rhtml define functions with
        // the same short name (e.g., `div`). Without this, the alphabetically-first module
        // (html) wins because the big loop above only sets a short name when it's not yet set.
        // With this fix, the explicitly imported module's type overwrites the default.
        // E.g., `use stdlib.rhtml.*` sets imports["div"] = "stdlib.rhtml.div", so we
        // override env["div"] and env["div/_,..."] with rhtml's type.
        {
            let imports_snapshot: Vec<(String, String)> = self.imports.iter()
                .filter(|(_, v)| v.starts_with("stdlib."))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            for (short_name, qualified_base) in &imports_snapshot {
                let prefix = format!("{}/", qualified_base);
                // Find any wildcard entry for the imported qualified base, or fall back to any entry
                let best_key: Option<String> = {
                    let wildcard = env.functions.keys()
                        .find(|k| k.starts_with(&prefix) && {
                            let suffix = &k[prefix.len()..];
                            suffix.is_empty() || suffix.chars().all(|c| c == '_' || c == ',')
                        })
                        .cloned();
                    if wildcard.is_some() { wildcard }
                    else {
                        // Fall back to any key with this prefix (shortest = simplest)
                        env.functions.keys()
                            .filter(|k| k.starts_with(&prefix))
                            .min_by_key(|k| k.len())
                            .cloned()
                    }
                };
                if let Some(bkey) = best_key {
                    if let Some(ft) = env.functions.get(&bkey).cloned() {
                        // Override bare short name with the explicitly imported module's type
                        env.insert_function(short_name.clone(), ft.clone());
                        // Override wildcard arity suffix entries
                        if let Some(slash_pos) = bkey.find('/') {
                            let arity_suffix = &bkey[slash_pos..];
                            // Insert for the exact arity suffix from this key
                            let short_qualified = format!("{}{}", short_name, arity_suffix);
                            env.insert_function(short_qualified, ft.clone());
                            // Also insert wildcard suffix based on function's actual param count
                            let param_count = ft.params.len();
                            if param_count > 0 {
                                let wc_suffix = format!("/{}", vec!["_"; param_count].join(","));
                                if wc_suffix != arity_suffix {
                                    let short_wc = format!("{}{}", short_name, wc_suffix);
                                    env.insert_function(short_wc, ft);
                                }
                            }
                        }
                    }
                }
            }
        }

        // CRITICAL: Update next_var to avoid collisions with type variables in registered functions
        // Signature strings use 'a'->Var(1), 'b'->Var(2), etc. Fresh variables must not collide with these.
        let max_var_in_functions = env.functions.values()
            .filter_map(|ft| ft.max_var_id())
            .filter(|&id| id != u32::MAX) // Sentinel for unknown types
            .max();
        if let Some(max_id) = max_var_in_functions {
            if env.next_var <= max_id {
                env.next_var = max_id.saturating_add(1);
            }
        }

        // Pre-register the function being inferred with fresh type variables for recursion support
        // This allows the function to call itself during type inference
        // Always register (overwrite builtins if needed) so user functions can shadow builtins
        let fn_name = &def.name.node;
        // Build set of explicitly declared type parameters (e.g., El, Key, Val from fn[El, Key, Val])
        // These must map to fresh type variables (not Named{El}) to match what HM inference uses
        let declared_type_params: std::collections::HashSet<String> = def.type_params.iter()
            .map(|tp| tp.name.node.clone())
            .collect();
        if let Some(clause) = def.clauses.first() {
            // Map each declared type param to a fresh var for consistent pre-registration
            let mut type_param_var_map: HashMap<String, nostos_types::Type> = HashMap::new();
            for tp_name in &declared_type_params {
                type_param_var_map.insert(tp_name.clone(), env.fresh_var());
            }
            // Use a loop instead of .map() so we can call env.fresh_var() alongside self methods
            let mut param_types: Vec<nostos_types::Type> = Vec::new();
            for p in &clause.params {
                let ty = if let Some(ty_expr) = &p.ty {
                    // Convert type annotation to Type, replacing declared type params with fresh vars
                    Self::type_expr_to_hm_type(ty_expr, &type_param_var_map, self, &mut env)
                } else {
                    env.fresh_var()
                };
                param_types.push(ty);
            }
            let ret_ty = if let Some(ty) = &clause.return_type {
                Self::type_expr_to_hm_type(ty, &type_param_var_map, self, &mut env)
            } else {
                env.fresh_var()
            };

            // Compute required_params for functions with optional parameters
            let required_count = clause.params.iter()
                .filter(|p| p.default.is_none())
                .count();
            let required_params = if required_count < clause.params.len() {
                Some(required_count)
            } else {
                None
            };

            env.insert_function(
                fn_name.clone(),
                nostos_types::FunctionType { required_params,
                    type_params: vec![],
                    params: param_types,
                    ret: Box::new(ret_ty),
                    var_bounds: vec![],
                },
            );
        }

        // Copy function imports from compiler to TypeEnv for cross-module resolution (per-call, module-specific)
        for (short_name, qualified_name) in &self.imports {
            let is_type = qualified_name.split('.').last()
                .map(|s| s.chars().next().map(|c| c.is_uppercase()).unwrap_or(false))
                .unwrap_or(false);
            if !is_type {
                env.function_aliases.insert(short_name.clone(), qualified_name.clone());
            }
        }

        // Infer non-lambda top-level bindings with self.functions available.
        // This must happen BEFORE creating the main InferCtx so that non-lambda
        // bindings like `addFive = addN(5)` (whose values reference user functions)
        // are correctly typed. In build_hm_base_env, self.functions are absent, so
        // these bindings fail to infer and are left out of env.bindings.
        // Now that self.functions are registered in env, we can infer them correctly.
        {
            let mut non_lambda_to_infer: Vec<(&str, &str, &nostos_syntax::Expr)> = Vec::new();
            for (binding_name, (binding, _, _)) in &self.top_level_bindings {
                if let Pattern::Var(ident) = &binding.pattern {
                    let bind_name = ident.node.as_str();
                    // Skip if already bound (type annotation or base env inferred it)
                    if env.bindings.contains_key(bind_name) {
                        continue;
                    }
                    // Only handle non-lambda bindings; lambdas handled below via infer_binding
                    if !matches!(&binding.value, nostos_syntax::Expr::Lambda(_, _, _)) {
                        non_lambda_to_infer.push((bind_name, binding_name.as_str(), &binding.value));
                    }
                }
            }
            if !non_lambda_to_infer.is_empty() {
                let mut tmp_env = env.clone();
                let mut tmp_ctx = InferCtx::new(&mut tmp_env);
                let mut inferred: Vec<(String, String, nostos_types::Type)> = Vec::new();
                for (name, qualified, expr) in &non_lambda_to_infer {
                    let result = tmp_ctx.infer_expr(expr);
                    if let Ok(ty) = result {
                        inferred.push((name.to_string(), qualified.to_string(), ty));
                    }
                }
                let _ = tmp_ctx.solve();
                for (name, qualified, ty) in inferred {
                    let resolved = tmp_ctx.apply_full_subst(&ty);
                    env.bind(name.clone(), resolved.clone(), false);
                    env.nonlocal_bindings.insert(name.clone());
                    if qualified != name {
                        env.bind(qualified.clone(), resolved.clone(), false);
                        env.nonlocal_bindings.insert(qualified);
                    }
                }
                if tmp_env.next_var > env.next_var {
                    env.next_var = tmp_env.next_var;
                }
            }
        }

        // Create inference context
        let mut ctx = InferCtx::new(&mut env);
        ctx.set_source(self.current_source.clone());

        // Register top-level lambda bindings via infer_binding for let-polymorphism.
        // These are NOT in the cached base env - they must be registered here so that
        // polymorphic_vars tracking works, enabling lambda bindings to be used at multiple types.
        for (_, (binding, _, _)) in &self.top_level_bindings {
            if let Pattern::Var(_) = &binding.pattern {
                if matches!(&binding.value, nostos_syntax::Expr::Lambda(_, _, _)) {
                    let _ = ctx.infer_binding(binding);
                }
            }
        }

        // Infer the function type.
        // If we get UnknownIdent (e.g., a function name not yet defined or intentionally
        // erroneous), register it as a generic function and retry. This allows type info
        // for other expressions in the function to still be collected (e.g., knowing the
        // concrete type of arguments passed to polymorphic callee functions, which enables
        // monomorphization even when the function body has unknown-function errors).
        let func_ty = {
            let mut max_retries = 10;
            let mut result = ctx.infer_function(def);
            let mut retried_names: std::collections::HashSet<String> = std::collections::HashSet::new();
            while let Err(nostos_types::TypeError::UnknownIdent(ref unknown_name)) = result {
                if max_retries == 0 { break; }
                max_retries -= 1;
                // Don't retry for throw/panic (intentionally excluded from env to prevent false positives)
                if matches!(unknown_name.as_str(), "throw" | "panic" | "assert" | "unreachable") {
                    break;
                }
                if retried_names.contains(unknown_name) { break; }
                retried_names.insert(unknown_name.clone());
                // Register the unknown name as a fresh type variable so inference
                // can continue past it. Using a variable (not a function) avoids
                // false "type mismatch" errors when the name is used as a value
                // (e.g., `x + undefinedVar` should remain "unknown variable", not
                // "Int vs (a)->b"). HM will unify the fresh var appropriately based
                // on how it's used (called as function, added, etc.).
                let fresh_ty = env.fresh_var();
                env.bind(unknown_name.clone(), fresh_ty, false);
                // Recreate context with updated env (InferCtx borrows env mutably)
                ctx = InferCtx::new(&mut env);
                ctx.set_source(self.current_source.clone());
                // Re-register top-level lambda bindings
                for (_, (binding, _, _)) in &self.top_level_bindings {
                    if let Pattern::Var(_) = &binding.pattern {
                        if matches!(&binding.value, nostos_syntax::Expr::Lambda(_, _, _)) {
                            let _ = ctx.infer_binding(binding);
                        }
                    }
                }
                result = ctx.infer_function(def);
            }
            match result {
                Ok(ft) => ft,
                Err(e) => {
                    // For specialized variants ('$') the types are concrete, so
                    // an arity mismatch on a method call is real (issue #69,
                    // bug 9: f(line) = line.split() panicked the VM). Other
                    // inference errors stay swallowed as possible false
                    // positives from specialized function types.
                    if def.name.node.contains('$')
                        && matches!(e, nostos_types::TypeError::ArityMismatch { .. } | nostos_types::TypeError::MethodArityMismatch { .. })
                    {
                        return (None, Some((def.name.node.clone(), e, ctx.last_error_span())));
                    }
                    return (None, None);
                }
            }
        };

        // Solve constraints (this can hang on unresolved type vars with HasField)
        if let Err(solve_err) = ctx.solve() {
            // In try_hm_inference, we analyze functions in isolation. Non-specialized
            // functions (no '$' in name) produce many false positives from heterogeneous
            // maps, unresolved generics, etc. Only keep errors from:
            // 1. StructuralMismatch — always reliable (different type constructors)
            // 2. Specialized functions (name contains '$') — types are concrete, so
            //    errors that pass should_suppress() are real, EXCEPT UndefinedMethod
            //    which can arise from named-arg reordering confusing the receiver type
            let keep = match &solve_err {
                nostos_types::TypeError::StructuralMismatch(_, _) => true,
                nostos_types::TypeError::UndefinedMethod { .. } => false,
                _ if def.name.node.contains('$') => !solve_err.should_suppress(),
                _ => false,
            };
            if keep {
                return (None, Some((def.name.node.clone(), solve_err, ctx.last_error_span())));
            }
            return (None, None);
        }

        // When a function has multiple explicit type params (e.g., pair[A, B]),
        // check if HM inference merged distinct type params (e.g., forced A=B
        // through if-then-else branch unification). If so, build a signature
        // using the DECLARED type params for annotated positions and a fresh
        // type var for the return type. This preserves the user's intent that
        // A and B are distinct, while acknowledging the return type depends on
        // runtime values (e.g., if swap then (b,a) else (a,b)).
        if def.type_params.len() >= 2 {
            // Detect merged type params by checking if annotated params resolve to the
            // same canonical type. For each explicit type param name, find which func_ty
            // param position has that annotation, and check if the resolved types are equal.
            let clause = &def.clauses[0];
            let mut tp_resolved: HashMap<String, nostos_types::Type> = HashMap::new();
            let mut merged = false;
            for (i, param) in clause.params.iter().enumerate() {
                if let Some(ty_expr) = &param.ty {
                    let ty_str = self.type_expr_to_string(ty_expr);
                    if def.type_params.iter().any(|tp| tp.name.node == ty_str) {
                        // This param has a TypeParam annotation
                        if i < func_ty.params.len() {
                            let resolved = ctx.apply_full_subst(&func_ty.params[i]);
                            if let Some(prev_resolved) = tp_resolved.get(&ty_str) {
                                // Same TypeParam appears multiple times - check consistency
                                // (not a merge issue, same param)
                            } else {
                                // Check if this resolves to same thing as another TypeParam
                                for (other_name, other_resolved) in &tp_resolved {
                                    if other_name != &ty_str && resolved == *other_resolved {
                                        merged = true;
                                        break;
                                    }
                                }
                                tp_resolved.insert(ty_str, resolved);
                            }
                        }
                    }
                }
                if merged { break; }
            }
            if merged {
                // Build corrected signature preserving distinct type params
                let clause = &def.clauses[0];
                let mut next_letter = b'a';
                let mut tp_to_letter: HashMap<String, char> = HashMap::new();
                let mut param_strs: Vec<String> = Vec::new();

                for (i, param) in clause.params.iter().enumerate() {
                    if let Some(ty_expr) = &param.ty {
                        let ty_str = self.type_expr_to_string(ty_expr);
                        // Check if this is one of the explicit type params
                        if def.type_params.iter().any(|tp| tp.name.node == ty_str) {
                            let letter = *tp_to_letter.entry(ty_str).or_insert_with(|| {
                                let l = next_letter as char;
                                next_letter += 1;
                                l
                            });
                            param_strs.push(letter.to_string());
                        } else {
                            // Concrete type annotation (e.g., Int, String)
                            param_strs.push(ty_str);
                        }
                    } else {
                        // Unannotated param - use HM-resolved type
                        if i < func_ty.params.len() {
                            let resolved = ctx.env.apply_subst(&func_ty.params[i]);
                            let formatted = self.format_resolved_type_simple(&resolved);
                            param_strs.push(formatted);
                        } else {
                            let letter = next_letter as char;
                            next_letter += 1;
                            param_strs.push(letter.to_string());
                        }
                    }
                }

                // Return type: use a fresh type var since the actual return type
                // depends on runtime values and can't be statically determined
                let ret_letter = next_letter as char;
                let ret_str = ret_letter.to_string();

                let type_sig = if param_strs.is_empty() {
                    ret_str
                } else {
                    format!("{} -> {}", param_strs.join(" -> "), ret_str)
                };

                // Collect trait bounds from the inference (they may still be valid)
                let mut bounds: Vec<String> = Vec::new();
                for (tp_name, &tp_letter) in &tp_to_letter {
                    if let Some(var_type) = ctx.get_type_param_mapping(tp_name) {
                        if let nostos_types::Type::Var(var_id) = ctx.env.apply_subst(&var_type) {
                            let trait_names = ctx.get_trait_bounds(var_id);
                            for trait_name in trait_names {
                                bounds.push(format!("{} {}", trait_name, tp_letter));
                            }
                        }
                    }
                }
                bounds.sort();
                bounds.dedup();

                // Extract expr types before returning (merged type params special case)
                let resolved_expr_types: Vec<(Span, nostos_types::Type)> = ctx.take_expr_types()
                    .into_iter()
                    .map(|(span, ty)| (span, ctx.apply_full_subst(&ty)))
                    .filter(|(_, ty)| !matches!(ty, nostos_types::Type::Var(_) | nostos_types::Type::TypeParam(_)))
                    .collect();
                let method_named_like_value = std::mem::take(&mut ctx.method_named_like_value);
                return if bounds.is_empty() {
                    (Some((type_sig, resolved_expr_types, method_named_like_value)), None)
                } else {
                    (Some((format!("{} => {}", bounds.join(", "), type_sig), resolved_expr_types, method_named_like_value)), None)
                };
            }
        }

        // Collect all resolved types for the signature.
        // Use apply_subst (NOT resolve_type_params) to keep TypeParam names intact.
        // resolve_type_params would merge independent type params (e.g., A and B in
        // `if swap then (b,a) else (a,b)`) because Var-based unification merges them.
        let resolved_params: Vec<nostos_types::Type> = func_ty.params
            .iter()
            .map(|ty| ctx.env.apply_subst(ty))
            .collect();
        let resolved_ret = ctx.env.apply_subst(&func_ty.ret);

        // Typed phase boundary: capture the function type EXACTLY as resolved,
        // BEFORE display lettering. Var and TypeParam identity is preserved;
        // trait bounds are carried per var id (for signature vars), and bounds
        // that inference attached to a declared type param's mapped var are
        // folded into that param's constraints.
        {
            let mut sig_var_ids: Vec<u32> = Vec::new();
            for ty in resolved_params.iter().chain(std::iter::once(&resolved_ret)) {
                self.collect_type_vars(ty, &mut sig_var_ids);
            }
            let mut var_bounds: Vec<(u32, String)> = Vec::new();
            for id in &sig_var_ids {
                for b in ctx.get_trait_bounds(*id) {
                    let entry = (*id, b.clone());
                    if !var_bounds.contains(&entry) {
                        var_bounds.push(entry);
                    }
                }
            }
            let mut typed_params: Vec<nostos_types::TypeParam> = def.type_params.iter()
                .map(|tp| nostos_types::TypeParam {
                    name: tp.name.node.clone(),
                    constraints: tp.constraints.iter().map(|c| c.node.clone()).collect(),
                })
                .collect();
            for tp in &mut typed_params {
                if let Some(mapped) = ctx.get_type_param_mapping(&tp.name) {
                    if let nostos_types::Type::Var(id) = ctx.env.apply_subst(&mapped) {
                        for b in ctx.get_trait_bounds(id) {
                            if !tp.constraints.contains(b) {
                                tp.constraints.push(b.clone());
                            }
                        }
                    }
                }
            }
            // Canonicalize TypeParam names: two names whose type_param_mappings
            // resolve to the SAME inference Var denote the SAME parameter —
            // e.g. wrap[U](x: U) = [x] leaves the param as TypeParam("U") and
            // the return element as a synthetic TypeParam("b"), both mapped to
            // one Var. The display lettering used to repair this in the STRING
            // only; here the identity is restored structurally, preferring the
            // declared name.
            let mut tp_names_in_sig: Vec<String> = Vec::new();
            for ty in resolved_params.iter().chain(std::iter::once(&resolved_ret)) {
                self.collect_type_param_names(ty, &mut tp_names_in_sig);
            }
            let mut canonical_of_var: HashMap<u32, String> = HashMap::new();
            for tp in def.type_params.iter() {
                if let Some(mapped) = ctx.get_type_param_mapping(&tp.name.node) {
                    if let nostos_types::Type::Var(id) = ctx.env.apply_subst(&mapped) {
                        canonical_of_var.entry(id).or_insert_with(|| tp.name.node.clone());
                    }
                }
            }
            // Two kinds of TypeParam resolution the display string used to mask:
            //  - mapping resolves to a Var: another NAME for the same parameter
            //    (rename to one canonical name, preferring the declared one);
            //  - mapping resolves to a structured type (List[a], Int, ...):
            //    the SOLUTION lives in type_param_mapping, which apply_subst
            //    cannot see (it is keyed by var id) — substitute it in.
            let mut rename: HashMap<String, String> = HashMap::new();
            let mut solved: HashMap<String, nostos_types::Type> = HashMap::new();
            for name in &tp_names_in_sig {
                if let Some(mapped) = ctx.get_type_param_mapping(name) {
                    match ctx.env.apply_subst(&mapped) {
                        nostos_types::Type::Var(id) => {
                            let canon = canonical_of_var.entry(id).or_insert_with(|| name.clone()).clone();
                            if &canon != name {
                                rename.insert(name.clone(), canon);
                            }
                        }
                        other => {
                            solved.insert(name.clone(), other);
                        }
                    }
                }
            }
            fn resolve_tps(
                ty: &nostos_types::Type,
                rename: &HashMap<String, String>,
                solved: &HashMap<String, nostos_types::Type>,
                canon_vars: &HashMap<u32, String>,
                depth: u32,
            ) -> nostos_types::Type {
                use nostos_types::Type;
                if depth > 32 {
                    return ty.clone();
                }
                match ty {
                    Type::TypeParam(n) => {
                        if let Some(solution) = solved.get(n) {
                            // Guard: a self-referential mapping must not recurse forever.
                            resolve_tps(solution, rename, solved, canon_vars, depth + 1)
                        } else {
                            Type::TypeParam(rename.get(n).cloned().unwrap_or_else(|| n.clone()))
                        }
                    }
                    // A Var that IS some type param's mapped inference var is
                    // that parameter: write it back by name so every occurrence
                    // of the parameter is spelled the same way.
                    Type::Var(id) => match canon_vars.get(id) {
                        Some(n) => Type::TypeParam(n.clone()),
                        None => ty.clone(),
                    },
                    Type::List(e) => Type::List(Box::new(resolve_tps(e, rename, solved, canon_vars, depth))),
                    Type::Array(e) => Type::Array(Box::new(resolve_tps(e, rename, solved, canon_vars, depth))),
                    Type::Set(e) => Type::Set(Box::new(resolve_tps(e, rename, solved, canon_vars, depth))),
                    Type::IO(e) => Type::IO(Box::new(resolve_tps(e, rename, solved, canon_vars, depth))),
                    Type::Map(k, v) => Type::Map(
                        Box::new(resolve_tps(k, rename, solved, canon_vars, depth)),
                        Box::new(resolve_tps(v, rename, solved, canon_vars, depth))),
                    Type::Tuple(es) => Type::Tuple(es.iter().map(|e| resolve_tps(e, rename, solved, canon_vars, depth)).collect()),
                    Type::Named { name, args } => Type::Named {
                        name: name.clone(),
                        args: args.iter().map(|a| resolve_tps(a, rename, solved, canon_vars, depth)).collect(),
                    },
                    Type::Function(ft) => Type::Function(nostos_types::FunctionType {
                        type_params: ft.type_params.clone(),
                        params: ft.params.iter().map(|p| resolve_tps(p, rename, solved, canon_vars, depth)).collect(),
                        ret: Box::new(resolve_tps(&ft.ret, rename, solved, canon_vars, depth)),
                        required_params: ft.required_params,
                        var_bounds: ft.var_bounds.clone(),
                    }),
                    other => other.clone(),
                }
            }
            let (typed_param_types, typed_ret) = if rename.is_empty() && solved.is_empty() && canonical_of_var.is_empty() {
                (resolved_params.clone(), resolved_ret.clone())
            } else {
                (resolved_params.iter().map(|t| resolve_tps(t, &rename, &solved, &canonical_of_var, 0)).collect(),
                 resolve_tps(&resolved_ret, &rename, &solved, &canonical_of_var, 0))
            };
            self.last_inferred_fn_type = Some(nostos_types::FunctionType {
                type_params: typed_params,
                params: typed_param_types,
                ret: Box::new(typed_ret),
                required_params: func_ty.required_params,
                var_bounds,
            });
        }
        // (debug removed)


        // Collect all type variable IDs in order of first appearance
        let mut var_order: Vec<u32> = Vec::new();
        for ty in resolved_params.iter().chain(std::iter::once(&resolved_ret)) {
            self.collect_type_vars(ty, &mut var_order);
        }

        // Collect Named types that look like type parameters (lowercase, no args, not
        // known concrete types). These come from annotations like `p: Pair[a, b]` where
        // `a` and `b` are stored as Named("a") / Named("b") in HM inference.
        // We must reserve their letters so Var letter assignment doesn't collide.
        let mut named_type_param_letters: HashSet<char> = HashSet::new();
        for ty in resolved_params.iter().chain(std::iter::once(&resolved_ret)) {
            self.collect_named_type_param_letters(ty, &mut named_type_param_letters);
        }

        // Create mapping from type var ID to normalized letter, skipping letters
        // reserved by Named type params from annotations
        let mut var_map: HashMap<u32, char> = HashMap::new();
        let mut next_letter_idx: u8 = 0;
        for &id in &var_order {
            // Find next available letter that isn't reserved by annotation type params
            loop {
                let letter = (b'a' + (next_letter_idx % 26)) as char;
                next_letter_idx += 1;
                if !named_type_param_letters.contains(&letter) {
                    var_map.insert(id, letter);
                    break;
                }
            }
        }
        let mut next_var_letter = next_letter_idx as usize;

        // Also collect TypeParam names and map them to normalized letters
        // TypeParams (from explicit annotations) don't have Var IDs directly,
        // but their trait bounds are stored on Vars in type_param_mappings.
        let mut type_param_order: Vec<String> = Vec::new();
        for ty in resolved_params.iter().chain(std::iter::once(&resolved_ret)) {
            self.collect_type_param_names(ty, &mut type_param_order);
        }
        // Assign letters to TypeParams AFTER Var letters to avoid collisions.
        // CRITICAL: a TypeParam that inference bound to a Var (via
        // type_param_mappings) must reuse THAT var's letter. Otherwise
        // wrap[TT](x: TT) = [x] renders as "a -> List[b]" — the parameter
        // (TypeParam) and the return element (the Var it unified with) get
        // different letters, the signature loses the connection, and callers
        // see an unconstrained return type.
        // Two TypeParam names that inference bound to the SAME Var (via
        // type_param_mappings) must share one letter: wrap[TT](x: TT) = [x]
        // leaves the param as TypeParam("TT") and the return element as
        // TypeParam("b"), both mapped to one Var. Lettering them
        // independently rendered "a -> List[b]" and the signature lost the
        // param/return connection, so callers saw an unconstrained result.
        let mut mapped_var_letter: HashMap<u32, char> = HashMap::new();
        let mut type_param_map: HashMap<String, char> = HashMap::new();
        for name in &type_param_order {
            let mapped_var = ctx.get_type_param_mapping(name)
                .map(|m| ctx.env.apply_subst(&m))
                .and_then(|r| if let nostos_types::Type::Var(id) = r { Some(id) } else { None });
            if let Some(var_id) = mapped_var {
                // Reuse the letter of the var itself (if it occurs in the
                // signature) or of an earlier TypeParam with the same var.
                if let Some(&letter) = var_map.get(&var_id).or_else(|| mapped_var_letter.get(&var_id)) {
                    type_param_map.insert(name.clone(), letter);
                    continue;
                }
            }
            let mut letter = (b'a' + (next_var_letter as u8 % 26)) as char;
            // Also skip reserved Named type param letters for TypeParams
            while named_type_param_letters.contains(&letter) {
                next_var_letter += 1;
                letter = (b'a' + (next_var_letter as u8 % 26)) as char;
            }
            next_var_letter += 1;
            if let Some(var_id) = mapped_var {
                mapped_var_letter.insert(var_id, letter);
            }
            type_param_map.insert(name.clone(), letter);
        }

        // Format with normalized type variables (handles both Var and TypeParam)
        let combined_map = (var_map.clone(), type_param_map.clone());
        let mut param_types: Vec<String> = resolved_params.iter()
            .map(|ty| self.format_type_normalized_both(ty, &combined_map.0, &combined_map.1))
            .collect();
        let mut ret_type = self.format_type_normalized_both(&resolved_ret, &combined_map.0, &combined_map.1);

        // Before collecting trait bounds, discover additional type variables from
        // deferred method constraints (HasMethod) that have meaningful trait bounds.
        // The var_map currently only contains vars from the function's parameter/return
        // types. But method calls like `xs.map(x => x + x)` have internal vars (element
        // type) with trait bounds (Num from +) that must be exposed in the signature.
        // Only add vars that have NON-structural bounds (skip HasField/HasMethod) to
        // avoid changing the signature encoding for vars without relevant constraints.
        {
            let deferred_methods_pre = ctx.get_deferred_method_on_var().to_vec();
            for (_ty, _method_name, arg_types, ret_ty, _span) in &deferred_methods_pre {
                for arg_ty in arg_types {
                    let resolved_arg = ctx.env.apply_subst(arg_ty);
                    let mut inner_vars = Vec::new();
                    self.collect_type_vars(&resolved_arg, &mut inner_vars);
                    for var_id in inner_vars {
                        if var_map.contains_key(&var_id) { continue; }
                        // Only add if this var has relevant trait bounds (Num, Ord, Eq, etc.)
                        let bounds = ctx.get_trait_bounds(var_id);
                        let has_relevant_bound = bounds.iter().any(|b|
                            !b.starts_with("HasField(") && !b.starts_with("HasMethod(") && !b.starts_with("HasIndex(")
                        );
                        if has_relevant_bound {
                            loop {
                                let letter = (b'a' + (next_var_letter as u8 % 26)) as char;
                                next_var_letter += 1;
                                if !named_type_param_letters.contains(&letter) {
                                    var_map.insert(var_id, letter);
                                    break;
                                }
                            }
                        }
                    }
                }
                let resolved_ret_m = ctx.env.apply_subst(ret_ty);
                let mut ret_vars = Vec::new();
                self.collect_type_vars(&resolved_ret_m, &mut ret_vars);
                for var_id in ret_vars {
                    if var_map.contains_key(&var_id) { continue; }
                    let bounds = ctx.get_trait_bounds(var_id);
                    let has_relevant_bound = bounds.iter().any(|b|
                        !b.starts_with("HasField(") && !b.starts_with("HasMethod(") && !b.starts_with("HasIndex(")
                    );
                    if has_relevant_bound {
                        loop {
                            let letter = (b'a' + (next_var_letter as u8 % 26)) as char;
                            next_var_letter += 1;
                            if !named_type_param_letters.contains(&letter) {
                                var_map.insert(var_id, letter);
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Collect trait bounds for type variables that appear in the signature.
        // SKIP HasField and HasMethod constraints here - they're handled by dedicated
        // sections below using deferred_has_field/deferred_method_on_var which have
        // correct type variable IDs. The string-form bounds from trait_bounds contain
        // letter references from the CALLEE's signature namespace (e.g., "HasField(value,b)"
        // where 'b' refers to unbox's return type) that would be misinterpreted as letters
        // in THIS function's namespace.
        let mut bounds: Vec<String> = Vec::new();
        for (&var_id, &var_name) in &var_map {
            let trait_names = ctx.get_trait_bounds(var_id);
            for trait_name in trait_names {
                if trait_name.starts_with("HasField(") || trait_name.starts_with("HasMethod(") || trait_name.starts_with("HasIndex(") {
                    continue;
                }
                bounds.push(format!("{} {}", trait_name, var_name));
            }
        }
        // Also collect trait bounds for TypeParams through type_param_mappings.
        // The mapping stores the original Var created for the type param during inference.
        // After solve, apply_subst may resolve the Var to TypeParam("T") (when annotations
        // fully determine the type), making `if let Type::Var` fail. To capture bounds
        // discovered through usage (e.g., Eq from ==), also check the ORIGINAL Var ID.
        for (tp_name, &tp_char) in &type_param_map {
            if let Some(var_type) = ctx.get_type_param_mapping(tp_name) {
                // Try resolved var first
                let var_id_opt = if let nostos_types::Type::Var(var_id) = ctx.env.apply_subst(&var_type) {
                    Some(var_id)
                } else if let nostos_types::Type::Var(var_id) = &var_type {
                    // Var resolved to TypeParam — use original Var ID for bound lookup
                    Some(*var_id)
                } else {
                    None
                };
                if let Some(var_id) = var_id_opt {
                    let trait_names = ctx.get_trait_bounds(var_id);
                    for trait_name in trait_names {
                        if trait_name.starts_with("HasField(") || trait_name.starts_with("HasMethod(") || trait_name.starts_with("HasIndex(") {
                            continue;
                        }
                        bounds.push(format!("{} {}", trait_name, tp_char));
                    }
                }
            }
        }
        // DECLARED bounds come first: `applyScale[T: Scale](x: T, ..)` keeps
        // its Scale clause in the exported signature even when the body adds
        // no inferred bound, so call sites in other modules check the trait
        // (the bound used to be silently dropped across modules).
        for tp in &def.type_params {
            // The letter for the declared param: direct TypeParam mapping, or
            // the letter of the inference Var it was generalized through.
            let letter = type_param_map.get(&tp.name.node).copied().or_else(|| {
                let var_type = ctx.get_type_param_mapping(&tp.name.node)?;
                let var_id = match (ctx.env.apply_subst(&var_type), &var_type) {
                    (nostos_types::Type::Var(id), _) => id,
                    (_, nostos_types::Type::Var(id)) => *id,
                    _ => return None,
                };
                var_map.get(&var_id).copied()
            });
            if let Some(tp_char) = letter {
                for c in &tp.constraints {
                    let clause = format!("{} {}", c.node, tp_char);
                    if !bounds.contains(&clause) {
                        bounds.push(clause);
                    }
                }
            }
        }
        // Also collect trait bounds from deferred_has_trait for TypeParam types.
        // For single-clause functions with type annotations (e.g., contains[T]),
        // the type params stay as TypeParam("T") throughout inference (no Var mapping).
        // Trait constraints (e.g., Eq from x == y) are stored in deferred_has_trait
        // as (TypeParam("T"), "Eq") rather than in trait_bounds (which is keyed by Var ID).
        let deferred_traits = ctx.get_deferred_has_trait().to_vec();
        for (ty, trait_name, _span) in &deferred_traits {
            if trait_name.starts_with("HasField(") || trait_name.starts_with("HasMethod(") || trait_name.starts_with("HasIndex(") {
                continue;
            }
            let resolved = ctx.env.apply_subst(ty);
            if let nostos_types::Type::TypeParam(ref tp_name) = resolved {
                if let Some(&tp_char) = type_param_map.get(tp_name) {
                    bounds.push(format!("{} {}", trait_name, tp_char));
                }
            }
        }
        // Also collect trait bounds for Named type params from annotations.
        // When a function has `f(t: BTree[a], val)` and uses `val < x` where x has type `a`,
        // the Ord bound is on the Var that was unified with Named("a"), but Named("a") doesn't
        // appear in var_map or type_param_map. We need to find these bounds and include them.
        let named_bounds = ctx.get_trait_bounds_for_named_type_params();
        for (named_param, trait_name) in &named_bounds {
            if trait_name.starts_with("HasField(") || trait_name.starts_with("HasMethod(") || trait_name.starts_with("HasIndex(") {
                continue;
            }
            // The Named type param letter is its own name (e.g., "a" maps to letter 'a')
            if let Some(&ch) = named_param.chars().next().as_ref() {
                if named_type_param_letters.contains(&ch) {
                    bounds.push(format!("{} {}", trait_name, ch));
                }
            }
        }
        // Collect HasMethod constraints FIRST (before HasField), because HasMethod
        // adds intermediate return type vars that HasField sources may reference.
        // e.g., getFirst(pairs) = { pair = pairs.head(); pair.0 ++ " items" }
        // → HasMethod(head,b) a, HasField(0,c) b, Concat c => a -> String
        let deferred_methods = ctx.get_deferred_method_on_var().to_vec();
        self.record_param_methods(def, &resolved_params, &deferred_methods, &ctx);
        for (ty, method_name, arg_types, ret_ty, _span) in &deferred_methods {
            let resolved = ctx.env.apply_subst(ty);
            if let nostos_types::Type::Var(var_id) = &resolved {
                if let Some(&var_letter) = var_map.get(var_id) {
                    // Encode arg types using | separator: HasMethod(name|arg1|arg2,retparam) receiver
                    // This enables callers to validate method argument type compatibility.
                    // e.g., hasString(xs) = xs.contains("hello") → HasMethod(contains|String) a
                    let mut encoded_args = Vec::new();
                    for arg_ty in arg_types {
                        let resolved_arg = ctx.env.apply_subst(arg_ty);
                        let arg_str = self.format_type_normalized_both(&resolved_arg, &var_map, &type_param_map);
                        encoded_args.push(arg_str);
                    }
                    let args_suffix = if encoded_args.is_empty() {
                        String::new()
                    } else {
                        format!("|{}", encoded_args.join("|"))
                    };

                    // Check if return type is an unresolved var - if so, encode it
                    let resolved_ret_method = ctx.env.apply_subst(ret_ty);
                    if let nostos_types::Type::Var(ret_var_id) = &resolved_ret_method {
                        let ret_letter = if let Some(&existing) = var_map.get(ret_var_id) {
                            existing
                        } else {
                            // Return type var not in var_map - add it as intermediate
                            let letter = (b'a' + (next_var_letter as u8 % 26)) as char;
                            var_map.insert(*ret_var_id, letter);
                            next_var_letter += 1;
                            letter
                        };
                        bounds.push(format!("HasMethod({}{},{}) {}", method_name, args_suffix, ret_letter, var_letter));
                    } else {
                        // Return type is concrete - no need for result param
                        bounds.push(format!("HasMethod({}{}) {}", method_name, args_suffix, var_letter));
                    }
                }
            }
        }
        // Collect HasField constraints for type variables that are still unresolved
        // These represent field requirements on generic parameters (e.g., r.name in getName(r))
        // Encode the result type param so callers can link field types to return types.
        // e.g., swap(p) = (p.1, p.0) → "HasField(1,b) a, HasField(0,c) a => a -> (b, c)"
        // Source vars may have been added by HasMethod processing above.
        let deferred_fields = ctx.get_deferred_has_field().to_vec();
        // Deduplicate HasField constraints by (resolved_source_var_id, field_name).
        // When a function calls multiple helpers that each access the same field (e.g., .value),
        // each call creates a fresh HasField constraint with an independent result type var.
        // Without dedup, the signature gets redundant constraints like:
        //   HasField(value,b) a, HasField(value,c) a, HasField(value,d) a
        // which causes incorrect unification when the signature is instantiated by callers.
        let mut seen_has_field: HashSet<(u32, String)> = HashSet::new();
        for (ty, field_name, field_ty, _field_span) in &deferred_fields {
            let resolved = ctx.env.apply_subst(ty);
            if let nostos_types::Type::Var(var_id) = &resolved {
                // Source var might be in var_map from params/return or from HasMethod
                let var_letter = if let Some(&existing) = var_map.get(var_id) {
                    existing
                } else {
                    // Source var not in var_map - skip (not reachable from signature)
                    continue;
                };

                // Skip duplicate HasField for same (var, field) pair
                if !seen_has_field.insert((*var_id, field_name.clone())) {
                    continue;
                }

                // Check if the field result type maps to a known type param
                let resolved_field = ctx.env.apply_subst(field_ty);
                if let nostos_types::Type::Var(field_var_id) = &resolved_field {
                    let field_letter = if let Some(&existing) = var_map.get(field_var_id) {
                        existing
                    } else {
                        // Field result var not in var_map - add it as intermediate
                        let letter = (b'a' + (next_var_letter as u8 % 26)) as char;
                        var_map.insert(*field_var_id, letter);
                        next_var_letter += 1;
                        letter
                    };
                    bounds.push(format!("HasField({},{}) {}", field_name, field_letter, var_letter));
                } else {
                    // Field type is concrete. For primitives, encode it in the
                    // bound as HasField(name:Type) so instantiation constrains
                    // the field at every call site: sumAges over List[Prod]
                    // must fail when Prod.age is String and the fold adds Int.
                    // Dropping the type (plain HasField(name)) let such calls
                    // compile and crash at runtime.
                    let concrete = match &resolved_field {
                        nostos_types::Type::Int | nostos_types::Type::Float
                        | nostos_types::Type::String | nostos_types::Type::Bool
                        | nostos_types::Type::Char => Some(resolved_field.display()),
                        _ => None,
                    };
                    match concrete {
                        Some(t) => bounds.push(format!("HasField({}:{}) {}", field_name, t, var_letter)),
                        None => bounds.push(format!("HasField({}) {}", field_name, var_letter)),
                    }
                }
            }
        }
        // Collect literal-index accesses on still-generic containers, e.g. `a[0]` where `a`
        // may be a List or a Tuple. Encoded as "HasIndex(0,b) a" so callers check the
        // element type: f(a) = "(" ++ a[0] called with [1] must fail (Int has no Concat).
        // Processed in recording order, so for a[0][0] the outer access is encoded first
        // and its result var is already in var_map when the inner access is reached.
        let literal_index_accesses = ctx.get_deferred_literal_index_on_var().to_vec();
        let mut seen_has_index: HashSet<(u32, i64)> = HashSet::new();
        for (container_ty, index, elem_ty) in &literal_index_accesses {
            let resolved = ctx.env.apply_subst(container_ty);
            let nostos_types::Type::Var(var_id) = &resolved else { continue };
            let Some(&var_letter) = var_map.get(var_id) else { continue };
            if !seen_has_index.insert((*var_id, *index)) {
                continue;
            }
            let resolved_elem = ctx.env.apply_subst(elem_ty);
            if let nostos_types::Type::Var(elem_var_id) = &resolved_elem {
                let elem_letter = if let Some(&existing) = var_map.get(elem_var_id) {
                    existing
                } else {
                    let letter = (b'a' + (next_var_letter as u8 % 26)) as char;
                    var_map.insert(*elem_var_id, letter);
                    next_var_letter += 1;
                    letter
                };
                bounds.push(format!("HasIndex({},{}) {}", index, elem_letter, var_letter));
            } else {
                // Concrete element type: encode it so callers check it, e.g.
                // f(a) = a[0] + 1 → "HasIndex(0|Int) a", and f(["s"]) must fail.
                let elem_str = self.format_type_normalized_both(&resolved_elem, &var_map, &type_param_map);
                bounds.push(format!("HasIndex({}|{}) {}", index, elem_str, var_letter));
            }
        }
        // Collect trait bounds for vars added during HasMethod/HasField processing.
        // These intermediate vars may carry trait bounds (e.g., Concat on a field result var)
        // that must appear in the signature for callers to check.
        for (&var_id, &var_name) in &var_map {
            if var_order.contains(&var_id) {
                continue; // Already collected in the main trait bounds loop
            }
            let trait_names = ctx.get_trait_bounds(var_id);
            for trait_name in trait_names {
                bounds.push(format!("{} {}", trait_name, var_name));
            }
        }
        bounds.sort(); // Deterministic ordering
        bounds.dedup(); // Remove duplicate bounds (e.g., multiple Ord from multiple < operators)

        // Resolve HasField constraints to concrete types where possible.
        // If a type variable 'a' has HasField(body) a, HasField(id) a, HasField(path) a,
        // find the concrete type that has all those fields (e.g., HttpRequest),
        // substitute 'a' → 'HttpRequest' in param_types/ret_type, and remove those bounds.
        let mut resolved_vars: HashMap<String, String> = HashMap::new(); // letter → concrete type
        {
            // Collect field requirements per type variable letter
            let mut var_fields: HashMap<String, Vec<String>> = HashMap::new();
            for bound in &bounds {
                // Parse "HasField(fieldname) x" or "HasField(fieldname,y) x"
                if bound.starts_with("HasField(") {
                    if let Some(paren_end) = bound.find(')') {
                        let inner = &bound[9..paren_end]; // field name (and optional result param)
                        let field_name = inner.split(',').next().unwrap_or(inner)
                            .split(':').next().unwrap_or(inner).trim();
                        let after_paren = bound[paren_end + 1..].trim();
                        // The variable letter is the last token
                        if let Some(var_letter) = after_paren.split_whitespace().last() {
                            var_fields.entry(var_letter.to_string())
                                .or_default()
                                .push(field_name.to_string());
                        }
                    }
                }
            }

            // For each type variable with field requirements, find a matching concrete type
            for (var_letter, required_fields) in &var_fields {
                if let Some(concrete) = self.find_type_with_fields(required_fields) {
                    resolved_vars.insert(var_letter.clone(), concrete);
                }
            }

            // Resolving `a` to a concrete type also pins each bound's RESULT
            // letter to that type's field type: in "HasField(age,b) a" with a
            // resolved to User, b IS User.age's type (Int). Without this, the
            // bound is dropped below and b stays a free parameter, so
            // setAge(u, n) = { u.age = n; u } accepts a String n and panics
            // at runtime.
            {
                let mut extra: Vec<(String, String)> = Vec::new();
                for bound in &bounds {
                    if !bound.starts_with("HasField(") { continue; }
                    let Some(paren_end) = bound.find(')') else { continue };
                    let inner = &bound[9..paren_end];
                    let Some((field_name, result_letter)) = inner.split_once(',') else { continue };
                    let result_letter = result_letter.trim();
                    let after_paren = bound[paren_end + 1..].trim();
                    let Some(var_letter) = after_paren.split_whitespace().last() else { continue };
                    let Some(concrete) = resolved_vars.get(var_letter) else { continue };
                    if resolved_vars.contains_key(result_letter) { continue; }
                    let td = self.type_defs.get(concrete).or_else(|| {
                        let suffix = format!(".{}", concrete);
                        self.type_defs.iter().find(|(k, _)| k.ends_with(&suffix)).map(|(_, v)| v)
                    });
                    if let Some(td) = td {
                        if let TypeBody::Record(fields) = &td.body {
                            if let Some(f) = fields.iter().find(|f| f.name.node == field_name) {
                                extra.push((result_letter.to_string(), self.type_expr_to_string(&f.ty)));
                            }
                        }
                    }
                }
                for (letter, ty) in extra {
                    resolved_vars.entry(letter).or_insert(ty);
                }
            }

            // Apply substitutions to param_types and ret_type
            if !resolved_vars.is_empty() {
                for pt in param_types.iter_mut() {
                    for (letter, concrete) in &resolved_vars {
                        if pt == letter {
                            *pt = concrete.clone();
                        }
                    }
                }
                if let Some(concrete) = resolved_vars.get(&ret_type) {
                    ret_type = concrete.clone();
                }

                // Remove resolved HasField bounds
                bounds.retain(|b| {
                    if b.starts_with("HasField(") {
                        if let Some(paren_end) = b.find(')') {
                            let after_paren = b[paren_end + 1..].trim();
                            if let Some(var_letter) = after_paren.split_whitespace().last() {
                                return !resolved_vars.contains_key(var_letter);
                            }
                        }
                    }
                    true
                });
                // The string signature was just concretized (e.g. (a) -> b
                // with HasField(age) a became (User) -> Int), but the typed
                // capture still holds the pre-resolution generic vars. Serving
                // that stale capture lets a caller unify the parameter with
                // anything — getAge(42) then compiles and panics at runtime
                // on GetField. Clear it so the string path serves this
                // function (the documented fallback when the capture cannot
                // express the signature).
                self.last_inferred_fn_type = None;
            }
        }

        // Typed phase boundary for BOUNDS-CARRYING signatures: rebuild the
        // typed capture in the exact shape parse_signature_string would
        // produce from the final display string — letter-indexed Vars tied to
        // letter-named type_params (instantiate_function's letter convention)
        // — but converted directly from the resolved types and the letter
        // maps, with no string parsing involved. The constraint clauses are
        // the ones generated just above, already letter-encoded. When a type
        // cannot be expressed in letter form the capture is cleared and the
        // string path serves this function.
        if !bounds.is_empty() {
            fn letter_var(ch: char) -> nostos_types::Type {
                nostos_types::Type::Var((ch as u32) - ('a' as u32) + 1)
            }
            fn to_letter_form(
                ty: &nostos_types::Type,
                var_map: &HashMap<u32, char>,
                type_param_map: &HashMap<String, char>,
                named_letters: &HashSet<char>,
            ) -> Option<nostos_types::Type> {
                use nostos_types::Type;
                Some(match ty {
                    Type::Var(id) => letter_var(*var_map.get(id)?),
                    Type::TypeParam(n) if n == "Self" => ty.clone(),
                    Type::TypeParam(n) => letter_var(*type_param_map.get(n)?),
                    Type::Named { name, args } if args.is_empty()
                        && name.len() == 1
                        && name.chars().next().map(|c| c.is_ascii_lowercase() && named_letters.contains(&c)).unwrap_or(false) =>
                    {
                        letter_var(name.chars().next().unwrap())
                    }
                    Type::List(e) => Type::List(Box::new(to_letter_form(e, var_map, type_param_map, named_letters)?)),
                    Type::Array(e) => Type::Array(Box::new(to_letter_form(e, var_map, type_param_map, named_letters)?)),
                    Type::Set(e) => Type::Set(Box::new(to_letter_form(e, var_map, type_param_map, named_letters)?)),
                    Type::IO(e) => Type::IO(Box::new(to_letter_form(e, var_map, type_param_map, named_letters)?)),
                    Type::Map(k, v) => Type::Map(
                        Box::new(to_letter_form(k, var_map, type_param_map, named_letters)?),
                        Box::new(to_letter_form(v, var_map, type_param_map, named_letters)?),
                    ),
                    Type::Tuple(es) => Type::Tuple(
                        es.iter()
                            .map(|e| to_letter_form(e, var_map, type_param_map, named_letters))
                            .collect::<Option<Vec<_>>>()?,
                    ),
                    Type::Named { name, args } => Type::Named {
                        name: name.clone(),
                        args: args
                            .iter()
                            .map(|a| to_letter_form(a, var_map, type_param_map, named_letters))
                            .collect::<Option<Vec<_>>>()?,
                    },
                    Type::Function(ft) => Type::Function(nostos_types::FunctionType {
                        type_params: ft.type_params.clone(),
                        params: ft
                            .params
                            .iter()
                            .map(|p| to_letter_form(p, var_map, type_param_map, named_letters))
                            .collect::<Option<Vec<_>>>()?,
                        ret: Box::new(to_letter_form(&ft.ret, var_map, type_param_map, named_letters)?),
                        required_params: ft.required_params,
                        var_bounds: ft.var_bounds.clone(),
                    }),
                    other => other.clone(),
                })
            }
            let letter_params: Option<Vec<nostos_types::Type>> = resolved_params
                .iter()
                .map(|t| to_letter_form(t, &var_map, &type_param_map, &named_type_param_letters))
                .collect();
            let letter_ret = to_letter_form(&resolved_ret, &var_map, &type_param_map, &named_type_param_letters);
            self.last_inferred_fn_type = match (letter_params, letter_ret) {
                (Some(lp), Some(lr)) => {
                    // One TypeParam entry per constrained letter, grouped from
                    // the generated clauses ("Num a", "HasField(0,c) a", ...).
                    let mut tps: Vec<nostos_types::TypeParam> = Vec::new();
                    let mut well_formed = true;
                    for clause in &bounds {
                        let mut it = clause.rsplitn(2, ' ');
                        match (it.next(), it.next()) {
                            (Some(name), Some(constraint)) if !name.is_empty() && !constraint.is_empty() => {
                                if let Some(tp) = tps.iter_mut().find(|tp| tp.name == name) {
                                    if !tp.constraints.iter().any(|c| c == constraint) {
                                        tp.constraints.push(constraint.to_string());
                                    }
                                } else {
                                    tps.push(nostos_types::TypeParam {
                                        name: name.to_string(),
                                        constraints: vec![constraint.to_string()],
                                    });
                                }
                            }
                            _ => {
                                well_formed = false;
                                break;
                            }
                        }
                    }
                    if well_formed {
                        Some(nostos_types::FunctionType {
                            type_params: tps,
                            params: lp,
                            ret: Box::new(lr),
                            required_params: func_ty.required_params,
                            var_bounds: vec![],
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            };
        }

        // Format the signature with constraint prefix if there are bounds
        let type_sig = if param_types.is_empty() {
            ret_type
        } else {
            format!("{} -> {}", param_types.join(" -> "), ret_type)
        };

        let sig = if bounds.is_empty() {
            type_sig
        } else {
            format!("{} => {}", bounds.join(", "), type_sig)
        };

        // Extract resolved expression types from inference.
        // Filter to include types with resolved params (for overload selection)
        // even if return type has Vars.
        let resolved_expr_types: Vec<(Span, nostos_types::Type)> = ctx.take_expr_types()
            .into_iter()
            .map(|(span, ty)| (span, ctx.apply_full_subst(&ty)))
            .filter(|(_, ty)| {
                fn is_resolved(ty: &nostos_types::Type) -> bool {
                    match ty {
                        nostos_types::Type::Var(_) | nostos_types::Type::TypeParam(_) => false,
                        nostos_types::Type::List(inner) | nostos_types::Type::Set(inner) |
                        nostos_types::Type::IO(inner) | nostos_types::Type::Array(inner) => is_resolved(inner),
                        nostos_types::Type::Map(k, v) => is_resolved(k) && is_resolved(v),
                        nostos_types::Type::Tuple(elems) => elems.iter().all(is_resolved),
                        // Named types: the base name is always known and sufficient for
                        // trait method dispatch, even if type args contain unresolved vars.
                        nostos_types::Type::Named { .. } => true,
                        nostos_types::Type::Function(ft) => ft.params.iter().all(is_resolved) && is_resolved(&ft.ret),
                        _ => true,
                    }
                }
                fn has_resolved_params(ty: &nostos_types::Type) -> bool {
                    if let nostos_types::Type::Function(ft) = ty {
                        !ft.params.is_empty() && ft.params.iter().all(is_resolved)
                    } else {
                        false
                    }
                }
                is_resolved(ty) || has_resolved_params(ty)
            })
            .collect();

        (Some((sig, resolved_expr_types, std::mem::take(&mut ctx.method_named_like_value))), None)
    }

    /// Whether a solve error from per-function inference is noise from
    /// inference limits rather than a mistake in the code.
    fn type_check_error_suppressed(&self, e: &nostos_types::TypeError) -> bool {
        if let nostos_types::TypeError::StructuralMismatch(t1, t2) = e {
            // Suppress if at least one top-level type is unresolved
            fn is_top_level_unresolved(ty: &nostos_types::Type) -> bool {
                match ty {
                    nostos_types::Type::Var(_) | nostos_types::Type::TypeParam(_) => true,
                    nostos_types::Type::Named { name, .. } => name.starts_with('?'),
                    _ => false,
                }
            }
            // Also suppress when both types share the same top-level constructor
            // but one has unresolved TypeParams inside (e.g., List[TypeParam("a")] vs List[Int]).
            // This is noise from batch inference where a generic function's return type
            // wasn't fully instantiated. But keep errors where constructors differ
            // (e.g., Int vs List[TypeParam]) as those are likely real structural mismatches.
            fn same_top_constructor(t1: &nostos_types::Type, t2: &nostos_types::Type) -> bool {
                use nostos_types::Type;
                matches!((t1, t2),
                    (Type::List(_), Type::List(_)) |
                    (Type::Set(_), Type::Set(_)) |
                    (Type::Map(_, _), Type::Map(_, _)) |
                    (Type::Array(_), Type::Array(_)) |
                    (Type::IO(_), Type::IO(_)) |
                    (Type::Tuple(_), Type::Tuple(_))
                ) || matches!((t1, t2), (Type::Named { name: n1, .. }, Type::Named { name: n2, .. }) if n1 == n2)
            }
            is_top_level_unresolved(t1) || is_top_level_unresolved(t2)
                || (same_top_constructor(t1, t2) && (t1.has_any_type_var() || t2.has_any_type_var()))
        } else if let nostos_types::TypeError::OccursCheck(var, ty_str) = e {
            // OccursCheck in type_check_fn (per-function inference) is reliable.
            // Unlike batch inference, here we infer a single function body in isolation,
            // so cyclic types like `f = (x) => f` (producing `?0 = ?1 -> ?0`) are real.
            // Only suppress if the cycle involves TypeParam names (uppercase letters),
            // which can appear spuriously in multi-clause generic functions.
            // Real cycles involve type variables (?N) cycling through function arrows.
            let is_type_param_only = !var.contains('?') && !ty_str.contains('?');
            is_type_param_only
        } else if e.should_suppress() {
            true
        } else if let nostos_types::TypeError::NoSuchField { ty, field, resolved_type } = e {
            // NoSuchField needs compiler context (type_defs) for full validation
            self.should_suppress_field_error(ty, field, resolved_type)
        } else {
            false
        }
    }

    /// Whether `name(..)` calls a user's function and not the trait method of
    /// that name. A function that is in scope always goes before the method.
    fn function_hides_trait_method(&self, name: &str) -> bool {
        let in_module = (!self.module_path.is_empty())
            .then(|| format!("{}.{}", self.module_path.join("."), name));
        self.has_function_with_base(name)
            || in_module.is_some_and(|name| self.has_function_with_base(&name))
            || self.imports.get(name)
                .is_some_and(|name| !name.starts_with("stdlib.") && self.has_function_with_base(name))
    }

    /// Type check a function definition using Hindley-Milner type inference.
    /// Returns Ok(()) if type checking passes, or a CompileError with details.
    ///
    /// The `qualified_name` parameter is the full module-qualified name of the function
    /// (e.g., "moduleB.main") which is used to prioritize same-module functions when
    /// resolving local names (to avoid cross-module conflicts when functions in different
    /// modules have the same local name but different arities).
    pub fn type_check_fn(&self, def: &FnDef, qualified_name: &str) -> Result<(Vec<(Span, nostos_types::Type)>, HashMap<Span, usize>, Option<HashMap<Span, bool>>), CompileError> {
        let checked = self.type_check_fn_strict(def, qualified_name);
        match &checked {
            Err(_) if Self::has_mixed_collection_and_throws(def) => {
                self.extra_type_errors.borrow_mut().retain(|(name, _, _)| name != qualified_name);
                Ok((vec![], HashMap::new(), None))
            }
            _ => checked,
        }
    }

    /// Whether a function calls throw or panic, and has a map, set or list
    /// literal whose elements are visibly of different types. Such collections are
    /// rejected elsewhere, but accepted in a function that throws.
    fn has_mixed_collection_and_throws(def: &FnDef) -> bool {
        fn kind(e: &Expr) -> Option<std::mem::Discriminant<Expr>> {
            matches!(e, Expr::Int(..) | Expr::Float(..) | Expr::String(..) | Expr::Bool(..) | Expr::Char(..)
                | Expr::Tuple(..) | Expr::List(..) | Expr::Map(..) | Expr::Set(..))
                .then(|| std::mem::discriminant(e))
        }
        fn mixed<'a>(exprs: impl Iterator<Item = &'a Expr>) -> bool {
            let mut kinds = exprs.filter_map(kind);
            kinds.next().is_some_and(|first| kinds.any(|k| k != first))
        }
        let any = |pred: &mut dyn FnMut(&Expr) -> bool| def.clauses.iter().any(|clause| clause.body.any(pred));
        any(&mut |e| match e {
            Expr::Map(pairs, _) => mixed(pairs.iter().map(|(k, _)| k)) || mixed(pairs.iter().map(|(_, v)| v)),
            Expr::Set(items, _) | Expr::List(items, _, _) => mixed(items.iter()),
            _ => false,
        })
            && any(&mut |e| matches!(e, Expr::Call(callee, ..)
                if matches!(&**callee, Expr::Var(name) if matches!(name.node.as_str(), "throw" | "panic"))))
    }

    fn type_check_fn_strict(&self, def: &FnDef, qualified_name: &str) -> Result<(Vec<(Span, nostos_types::Type)>, HashMap<Span, usize>, Option<HashMap<Span, bool>>), CompileError> {
        // Further errors from an earlier check of this function (a probe, or
        // the other pass) are replaced by this check's.
        self.extra_type_errors.borrow_mut().retain(|(name, _, _)| name != qualified_name);
        // Create a fresh type environment for inference
        let mut env = nostos_types::standard_env();
        // Per-overload parameter names: the named-argument overload selection
        // in the solver needs these in EVERY env, including the editor's
        // live-check path, or "b".fmt(n: 9) picks the wrong overload here
        // while compiling fine in the batch paths.
        self.fill_param_names_by_key(&mut env);
        // User trait DEFINITIONS, not only the impl facts registered further
        // down: the solver's trait-method checks scan env.traits, and without
        // the defs this pass dispatched a trait method's call to a same-named
        // local variable (the other pass, with the defs, chose the trait).
        self.register_user_trait_defs(&mut env);

        // Register every compile-time constant by qualified name up front:
        // const reads and const patterns (pins) must resolve in EVERY
        // inference this function runs, including ones that happen before the
        // short-name binding blocks further down. lookup_constant_type
        // resolves short names through env.current_module and aliases.
        for (const_name, const_info) in &self.constants {
            let const_type = self.mvar_init_value_to_type(&const_info.value);
            env.constant_types.insert(const_name.clone(), const_type);
        }

        // Register ALL builtins from cached parsed signatures
        // Don't override functions that are already in standard_env (like println, print, show)
        // because those have manually crafted type params
        for &(name, _sig, ref func_type) in &self.cached_builtin_signatures {
            if env.functions.contains_key(name) {
                continue;
            }
            env.insert_function(name.to_string(), func_type.clone());
        }

        // Register known types from the compiler context
        // Builtin record types (HttpRequest, HttpResponse, ProcessInfo, ...)
        // must be in the environment too: field access on them is otherwise
        // a false NoSuchField once a specialization gives a parameter such a
        // type. A user type of the same name shadows the builtin.
        let builtin_types_not_shadowed = self.builtin_types.iter()
            .filter(|(name, _)| !self.types.contains_key(*name));
        for (name, type_info) in self.types.iter().chain(builtin_types_not_shadowed) {
            // Get type parameters from the original TypeDef if available,
            // falling back to type_param_names from TypeInfo for cached/external types.
            let type_params: Vec<nostos_types::TypeParam> = self.type_defs.get(name)
                .map(|td| td.type_params.iter().map(|p| nostos_types::TypeParam {
                    name: p.name.node.clone(),
                    constraints: p.constraints.iter().map(|c| c.node.clone()).collect(),
                }).collect())
                .unwrap_or_else(|| {
                    // Fallback: use type_param_names from TypeInfo (for stdlib loaded from cache)
                    type_info.type_param_names.iter().map(|n| nostos_types::TypeParam {
                        name: n.clone(),
                        constraints: vec![],
                    }).collect()
                });

            match &type_info.kind {
                TypeInfoKind::Record { fields, mutable } => {
                    let field_types: Vec<(String, nostos_types::Type, bool)> = fields
                        .iter()
                        .map(|(n, ty)| (n.clone(), Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params), false))
                        .collect();
                    env.define_type(
                        name.clone(),
                        nostos_types::TypeDef::Record {
                            params: type_params,
                            fields: field_types,
                            is_mutable: *mutable,
                            is_reactive: false,
                        },
                    );
                }
                TypeInfoKind::Reactive { fields } => {
                    // Reactive records are treated like mutable records in the type system
                    let field_types: Vec<(String, nostos_types::Type, bool)> = fields
                        .iter()
                        .map(|(n, ty)| (n.clone(), Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params), false))
                        .collect();
                    env.define_type(
                        name.clone(),
                        nostos_types::TypeDef::Record {
                            params: type_params,
                            fields: field_types,
                            is_mutable: true,
                            is_reactive: true,
                        },
                    );
                }
                TypeInfoKind::Variant { constructors } => {
                    let ctors: Vec<nostos_types::Constructor> = constructors
                        .iter()
                        .map(|(ctor_name, field_types)| match field_types {
                            VariantFieldsInfo::Unit => {
                                nostos_types::Constructor::Unit(ctor_name.clone())
                            }
                            VariantFieldsInfo::Positional(types) => {
                                nostos_types::Constructor::Positional(
                                    ctor_name.clone(),
                                    types.iter().map(|ty| Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params)).collect(),
                                )
                            }
                            VariantFieldsInfo::Named(fields) => {
                                nostos_types::Constructor::Named(
                                    ctor_name.clone(),
                                    fields.iter().map(|(fname, ty)| (fname.clone(), Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params))).collect(),
                                )
                            }
                        })
                        .collect();
                    env.define_type(
                        name.clone(),
                        nostos_types::TypeDef::Variant {
                            params: type_params,
                            constructors: ctors,
                            is_reactive: false,
                        },
                    );
                }
                TypeInfoKind::ReactiveVariant { constructors } => {
                    // Reactive variants are treated like regular variants in the type system
                    let ctors: Vec<nostos_types::Constructor> = constructors
                        .iter()
                        .map(|(ctor_name, field_types)| match field_types {
                            VariantFieldsInfo::Unit => {
                                nostos_types::Constructor::Unit(ctor_name.clone())
                            }
                            VariantFieldsInfo::Positional(types) => {
                                nostos_types::Constructor::Positional(
                                    ctor_name.clone(),
                                    types.iter().map(|ty| Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params)).collect(),
                                )
                            }
                            VariantFieldsInfo::Named(fields) => {
                                nostos_types::Constructor::Named(
                                    ctor_name.clone(),
                                    fields.iter().map(|(fname, ty)| (fname.clone(), Self::vars_to_type_params(&self.type_name_to_type(ty), &type_params))).collect(),
                                )
                            }
                        })
                        .collect();
                    env.define_type(
                        name.clone(),
                        nostos_types::TypeDef::Variant {
                            params: type_params,
                            constructors: ctors,
                            is_reactive: true,
                        },
                    );
                }
            }
        }

        // Register type alias definitions (e.g., "type Id = Int") in the HM env
        // so that unification can expand aliases to their target types
        for (alias_name, target_name) in &self.type_alias_targets {
            let target_type = self.type_name_to_type(target_name);
            env.define_type(
                alias_name.clone(),
                nostos_types::TypeDef::Alias {
                    params: vec![],
                    target: target_type,
                },
            );
        }

        // Register type aliases from imports (e.g., "Option" -> "stdlib.list.Option")
        // This allows type annotations like "-> Option[Int]" to resolve correctly
        // Also handles constructor aliases (e.g., "JInt" -> "stdlib.json.Integer")
        // self.imports is the CURRENT module's map; late passes re-check a
        // function while another module (or none) is current, so prefer the
        // imports snapshot taken when the function was registered.
        let fn_base = qualified_name.split('/').next().unwrap_or(qualified_name);
        let import_map = self.fn_asts_by_base.get(fn_base)
            .and_then(|keys| keys.iter().next())
            .and_then(|k| self.fn_ast_imports.get(k))
            .unwrap_or(&self.imports);
        for (short_name, qualified_name) in import_map {
            // Add alias if the qualified name is a known type or constructor.
            // known_constructors may key a ctor under its TYPE's module path
            // ("lib.Shape5.Circle5") while the import maps to "lib.Circle5":
            // any capitalized import names a type, constructor or constant,
            // and registering the alias is harmless for constants.
            if self.types.contains_key(qualified_name) || self.type_alias_targets.contains_key(qualified_name)
                || self.known_constructors.contains(qualified_name)
                || qualified_name.rsplit('.').next().is_some_and(|last| last.chars().next().is_some_and(|c| c.is_ascii_uppercase())) {
                env.add_type_alias(short_name.clone(), qualified_name.clone());
            }
        }

        // Add type aliases with current module's types taking priority
        self.add_type_aliases_to_env(&mut env);

        // Register trait implementations for custom types
        // All types implement Hash, Show, Eq, and Copy automatically
        // Hash is NOT blanket-registered: whether a type can be a map key
            // or set element is decided structurally by the type env
            // (a function-typed or reactive field refutes it).
            let builtin_traits = ["Show", "Eq", "Copy"];
        for (type_name, _) in &self.types {
            let for_type = nostos_types::Type::Named {
                name: type_name.clone(),
                args: vec![],
            };
            for trait_name in &builtin_traits {
                env.impls.push(nostos_types::TraitImpl {
                    trait_name: trait_name.to_string(),
                    for_type: for_type.clone(),
                    constraints: vec![],
                });
            }
        }

        // Also register any explicit trait implementations.
        // Same rule as build_hm_base_env: a specialized impl enters with its
        // real type args, and its bare lookup alias is skipped so it does not
        // become a blanket impl.
        for (type_name, traits) in &self.type_traits {
            let for_type = if type_name.contains('[') {
                self.type_name_to_type(type_name)
            } else {
                nostos_types::Type::Named {
                    name: type_name.clone(),
                    args: vec![],
                }
            };
            for trait_name in traits {
                if !builtin_traits.contains(&trait_name.as_str()) {
                    let key = (type_name.clone(), trait_name.clone());
                    if !type_name.contains('[')
                        && self.specialized_impl_alias_keys.contains(&key)
                        && !self.genuine_impl_keys.contains(&key)
                    {
                        continue;
                    }
                    let constraints = self.impl_when_constraints(type_name, trait_name);
                    env.impls.push(nostos_types::TraitImpl {
                        trait_name: trait_name.clone(),
                        for_type: for_type.clone(),
                        constraints,
                    });
                }
            }
        }

        // Mark types with a hand-written Eq or Hash impl (see build_hm_base_env).
        for (type_name, trait_name) in self.trait_impls.keys() {
            let short_trait = trait_name.rsplit('.').next().unwrap_or(trait_name);
            if matches!(short_trait, "Eq" | "Hash") {
                env.user_eq_or_hash_impls.insert(type_name.clone(), short_trait.to_string());
                let short_ty = type_name.rsplit('.').next().unwrap_or(type_name);
                if short_ty != type_name {
                    env.user_eq_or_hash_impls.insert(short_ty.to_string(), short_trait.to_string());
                }
            }
        }

        // Register built-in functions from cached parsed signatures for type inference
        // This enables UFCS type checking (e.g., String.contains expects String -> Bool)
        for &(name, sig, ref fn_type) in &self.cached_builtin_signatures {
            // Create a typed suffix for overload resolution (e.g., "length/String" or "length/List")
            let type_suffix = fn_type.params.iter()
                .map(|p| self.format_type_for_suffix(p))
                .collect::<Vec<_>>()
                .join(",");
            let qualified_name = format!("{}/{}", name, type_suffix);

            // Always register with type suffix (allows multiple overloads)
            env.insert_function(qualified_name, fn_type.clone());

            // Also register under bare name if not already present
            if !env.functions.contains_key(name) {
                env.insert_function(name.to_string(), fn_type.clone());
            }

            // Also register single-param list methods with "List." prefix for UFCS type inference
            // This allows `list.get(0)` to properly propagate element types
            // Note: Multi-param methods (map, fold, etc.) use deferred resolution in check_pending_method_calls
            // because eager registration breaks constraint solving order for higher-order functions
            // Also strip constraint prefix (e.g., "Ord a => [a] -> [a]" -> "[a] -> [a]")
            let sig_after_constraint2 = if let Some(pos) = sig.find("=> ") {
                &sig[pos + 3..]
            } else {
                sig
            };
            if sig_after_constraint2.starts_with("[a]") && !name.contains('.') {
                // Only register methods with pattern "[a] -> ... -> a" (returns element type)
                // Skip methods like map "[a] -> (a -> b) -> [b]" which have multiple type params
                let has_single_type_param = !sig.contains(" b")
                    && !sig.contains("(b");
                // Exclude sum/product: their BUILTINS signatures are [a] -> a (too generic),
                // but the real stdlib types are List[Int] -> Int. Registering the generic type
                // here would bypass the Num check in check_pending_method_calls.
                let is_numeric_only = matches!(name, "sum" | "product");
                // Exclude methods with callback parameters (e.g., filter, any, all, find).
                // These need deferred resolution in check_pending_method_calls because
                // eager registration creates ArityMismatch when lambdas use tuple
                // destructuring: `pairs.filter((a, b) => ...)` creates a 2-param lambda
                // but filter expects `(a) -> Bool` with 1 tuple param.
                let has_callback_param = sig.contains("(a ->");
                if has_single_type_param && !is_numeric_only && !has_callback_param {
                    let qualified_name = format!("List.{}", name);
                    if !env.functions.contains_key(&qualified_name) {
                        env.insert_function(qualified_name, fn_type.clone());
                    }
                }
            }
        }

        // Register known functions FIRST - these have actual inferred types
        // after compilation, not just type variables
        // Sort function names to ensure deterministic processing order - this matters for overloaded
        // functions with different arities. When sorted, "foo/" comes before "foo/_", so the
        // 0-arity version gets registered as the base name "foo" first.
        let mut fn_names_sorted: Vec<&String> = self.functions.keys().collect();
        fn_names_sorted.sort();
        for fn_name in fn_names_sorted {
            let fn_val = match self.functions.get(fn_name) {
                Some(v) => v,
                None => continue,
            };
            // Skip placeholder functions - they have no signature set yet
            // A function has been properly compiled if it has a signature
            if fn_val.signature.is_none() {
                continue;
            }
            // Parse the full signature to get accurate param and return types
            // This is better than using param_types which may contain "?" placeholders
            let fn_type = if let Some(ft) = self.typed_env_fn_type(
                fn_name, fn_val.signature.as_deref(), fn_val.required_params)
            {
                ft
            } else if let Some(sig) = fn_val.signature.as_ref() {
                if let Some(mut parsed) = self.parse_signature_string(sig) {
                    // Use the required_params from FunctionValue (computed during compilation)
                    parsed.required_params = fn_val.required_params;
                    parsed
                } else {
                    // Fallback to building from param_types
                    let param_types: Vec<nostos_types::Type> = fn_val.param_types
                        .iter()
                        .map(|ty| self.type_name_to_type(ty))
                        .collect();
                    let ret_ty = fn_val.return_type.as_ref()
                        .map(|ty| self.type_name_to_type(ty))
                        .unwrap_or_else(|| env.fresh_var());
                    nostos_types::FunctionType { required_params: fn_val.required_params,
                        type_params: vec![],
                        params: param_types,
                        ret: Box::new(ret_ty),
                        var_bounds: vec![],
                    }
                }
            } else {
                // No signature - use param_types as fallback
                let param_types: Vec<nostos_types::Type> = fn_val.param_types
                    .iter()
                    .map(|ty| self.type_name_to_type(ty))
                    .collect();
                let ret_ty = fn_val.return_type.as_ref()
                    .map(|ty| self.type_name_to_type(ty))
                    .unwrap_or_else(|| env.fresh_var());
                nostos_types::FunctionType { required_params: fn_val.required_params,
                    type_params: vec![],
                    params: param_types,
                    ret: Box::new(ret_ty),
                    var_bounds: vec![],
                }
            };

            // Register with full key (e.g., "bar2/")
            if !env.functions.contains_key(fn_name) {
                env.insert_function(fn_name.clone(), fn_type.clone());
            }

            if !env.function_param_names_by_key.contains_key(fn_name.as_str()) {
                let key_names = self.get_param_names_for_key(fn_name);
                if !key_names.is_empty() {
                    env.function_param_names_by_key.insert(fn_name.clone(), key_names);
                }
            }
            // Register param names for named argument resolution in type inference.
            // Extract the base function name (without arity suffix) for lookup.
            let base_name = if let Some(slash_pos) = fn_name.find('/') {
                &fn_name[..slash_pos]
            } else {
                fn_name.as_str()
            };
            if !env.function_param_names.contains_key(base_name) {
                let names = self.get_function_param_names(base_name);
                let param_name_strings: Vec<String> = names.into_iter()
                    .filter_map(|n| n)
                    .collect();
                if !param_name_strings.is_empty() {
                    env.function_param_names.insert(base_name.to_string(), param_name_strings);
                }
            }

            // Register trait method aliases: {Type}.{Method} for UFCS dispatch in HM inference
            // check_pending_method_calls uses get_type_name() which returns short names
            if let Some(alias) = self.trait_method_type_aliases.get(base_name) {
                // Register full alias: "M.Num.inc"
                env.insert_function(alias.clone(), fn_type.clone());
                // Arity-suffixed alias per arity: the arity-less slot holds
                // only the last registered arity of an overloaded trait
                // method (see the sibling registration site above).
                let wild = if fn_type.params.is_empty() {
                    "/".to_string()
                } else {
                    format!("/{}", vec!["_"; fn_type.params.len()].join(","))
                };
                env.insert_function(format!("{}{}", alias, wild), fn_type.clone());
                // Also register short alias: "Num.inc" (what get_type_name returns)
                if let Some(dot_pos) = alias.rfind('.') {
                    let method_part = &alias[dot_pos + 1..]; // "inc"
                    let type_part = &alias[..dot_pos]; // "M.Num"
                    if let Some(last_dot) = type_part.rfind('.') {
                        let short_type = &type_part[last_dot + 1..]; // "Num"
                        let short_alias = format!("{}.{}", short_type, method_part);
                        let short_wild = format!("{}{}", short_alias, wild);
                        if !env.functions.contains_key(&short_wild) {
                            env.insert_function(short_wild, fn_type.clone());
                        }
                        if !env.functions.contains_key(&short_alias) {
                            env.insert_function(short_alias, fn_type);
                        }
                    }
                }
            }
        }

        // Then register pending function signatures (for functions not yet compiled)
        // For mutual recursion support, we need to register these signatures.
        // However, for non-stdlib functions that already have a compiled signature
        // (from try_hm_inference), always prefer the compiled version. The batch
        // enrichment (pending) can be contaminated by call-site types, e.g.:
        //   wrap3(f) = wrap2(f)  -- batch sees wrap3 as a->b due to call-site leak
        //   main() = g = wrap3(inc); g("hello")  -- inc:Int->Int contaminates wrap3
        // The per-function try_hm_inference correctly infers ((a)->b)->((a)->b).
        for (fn_name, fn_type) in &self.pending_fn_signatures {
            if !fn_name.starts_with("stdlib.") {
                // Check exact key match first
                let has_compiled_sig = self.functions.get(fn_name)
                    .and_then(|fv| fv.signature.as_ref()).is_some();
                // Also check base name match: pending may have "wrapper/_" while
                // self.functions has "wrapper/Int" (different arity suffix after compilation
                // resolved the param types). Both refer to the same function.
                // BUT: only skip if the pending entry has "dangling" TypeParams in its return
                // type - TypeParams that don't appear in any parameter. This indicates batch
                // enrichment couldn't determine the return type (e.g., wrapper(x: Int) = double(x)
                // gets ret=TypeParam("a") but no param has TypeParam("a")).
                // For properly generic functions like pair[A,B](a: A, b: B), the TypeParams in
                // the return type also appear in params, so they're linked and useful.
                let has_compiled_sig = has_compiled_sig || {
                    let base_name = fn_name.split('/').next().unwrap_or(fn_name);
                    let base_prefix = format!("{}/", base_name);
                    let another_key_has_sig = self.functions.keys().any(|k| {
                        k.starts_with(&base_prefix) && k != fn_name &&
                        self.functions.get(k).and_then(|fv| fv.signature.as_ref()).is_some()
                    });
                    if another_key_has_sig {
                        // Check if return type has TypeParams that don't appear in params
                        fn collect_type_params(ty: &nostos_types::Type, out: &mut std::collections::HashSet<String>) {
                            match ty {
                                nostos_types::Type::TypeParam(name) => { out.insert(name.clone()); }
                                nostos_types::Type::List(inner) | nostos_types::Type::Set(inner) |
                                nostos_types::Type::IO(inner) | nostos_types::Type::Array(inner) => collect_type_params(inner, out),
                                nostos_types::Type::Map(k, v) => { collect_type_params(k, out); collect_type_params(v, out); }
                                nostos_types::Type::Tuple(elems) => elems.iter().for_each(|e| collect_type_params(e, out)),
                                nostos_types::Type::Named { args, .. } => args.iter().for_each(|a| collect_type_params(a, out)),
                                nostos_types::Type::Function(ft) => {
                                    ft.params.iter().for_each(|p| collect_type_params(p, out));
                                    collect_type_params(&ft.ret, out);
                                }
                                _ => {}
                            }
                        }
                        let mut ret_params = std::collections::HashSet::new();
                        collect_type_params(fn_type.ret.as_ref(), &mut ret_params);
                        if ret_params.is_empty() {
                            true // No TypeParams in return - compiled version is better
                        } else {
                            // Check if any return TypeParam also appears in a parameter
                            let mut param_params = std::collections::HashSet::new();
                            for p in &fn_type.params {
                                collect_type_params(p, &mut param_params);
                            }
                            // If return has TypeParams NOT in params, it's dangling - skip
                            ret_params.iter().all(|rp| !param_params.contains(rp))
                        }
                    } else {
                        false
                    }
                };
                if has_compiled_sig {
                    continue; // Per-function HM inference is always more accurate than batch
                }
            }
            // Check for type variables anywhere in the type (not just top-level)
            // e.g., List(Var(36)) should also be detected as having type vars
            fn has_type_vars_deep(ty: &nostos_types::Type) -> bool {
                match ty {
                    nostos_types::Type::Var(_) => true,
                    nostos_types::Type::List(inner) | nostos_types::Type::Set(inner) |
                    nostos_types::Type::IO(inner) | nostos_types::Type::Array(inner) => has_type_vars_deep(inner),
                    nostos_types::Type::Map(k, v) => has_type_vars_deep(k) || has_type_vars_deep(v),
                    nostos_types::Type::Tuple(elems) => elems.iter().any(has_type_vars_deep),
                    nostos_types::Type::Named { args, .. } => args.iter().any(has_type_vars_deep),
                    nostos_types::Type::Function(ft) => ft.params.iter().any(has_type_vars_deep) || has_type_vars_deep(&ft.ret),
                    _ => false,
                }
            }
            let has_type_vars = fn_type.params.iter().any(|t| has_type_vars_deep(t))
                || has_type_vars_deep(fn_type.ret.as_ref());

            if has_type_vars {
                // Untyped function - only register if not already in env (prefer HM inference)
                if !env.functions.contains_key(fn_name) {
                    // Only register if not in self.functions or self.functions has no signature
                    let has_inferred_sig = self.functions.get(fn_name)
                        .map(|fv| fv.signature.is_some())
                        .unwrap_or(false);
                    if !has_inferred_sig {
                        env.insert_function(fn_name.clone(), fn_type.clone());
                    }
                }
            } else {
                // Fully typed function - register for mutual recursion.
                // BUT: don't overwrite if the existing entry has trait constraints
                // (HasField, HasMethod, Num, Ord, Eq, etc.) in type_params.
                // The pending version from batch enrichment may lack trait bounds that
                // the self.functions version (from per-function try_hm_inference) captured.
                // e.g., double(x) = add(x,x) - self.functions has "Num a => a -> a" but
                // pending has "a -> b" with no bounds because batch enrichment can't
                // propagate bounds through wrapper functions.
                let existing_has_constraints = env.functions.get(fn_name)
                    .map(|existing| existing.type_params.iter().any(|tp| !tp.constraints.is_empty()))
                    .unwrap_or(false)
                    || {
                        // Also check typed overloads with the same base name AND SAME ARITY.
                        // e.g., pending has "stdlib.list.contains/_,_" (wildcard, no Eq)
                        // but self.functions registered "stdlib.list.contains/List[T],T" (typed, WITH Eq).
                        // The wildcard key doesn't match the typed key, so the exact check above misses it.
                        // lookup_function_with_arity tries wildcards FIRST, so registering a
                        // constraint-free wildcard shadows the typed entry with constraints.
                        // IMPORTANT: Only check keys with THE SAME ARITY as fn_name.
                        // Different-arity overloads (e.g., myadd/_,_ vs myadd/_,_,_) must both
                        // be registered independently even if one has constraints.
                        let fn_arity = fn_name.find('/').map(|p| {
                            let suffix = &fn_name[p+1..];
                            if suffix.is_empty() { 0 } else { suffix.split(',').count() }
                        }).unwrap_or(0);
                        let base = fn_name.split('/').next().unwrap_or(fn_name);
                        env.functions_by_base.get(base)
                            .map(|keys| keys.iter().any(|k| {
                                if k == fn_name { return false; }
                                // Only apply constraint check for keys with the SAME arity
                                let k_arity = k.find('/').map(|p| {
                                    let suffix = &k[p+1..];
                                    if suffix.is_empty() { 0 } else { suffix.split(',').count() }
                                }).unwrap_or(0);
                                k_arity == fn_arity && env.functions.get(k)
                                    .map(|ft| ft.type_params.iter().any(|tp| !tp.constraints.is_empty()))
                                    .unwrap_or(false)
                            }))
                            .unwrap_or(false)
                    };
                if !existing_has_constraints {
                    env.insert_function(fn_name.clone(), fn_type.clone());
                }
            }
        }

        // Now register local names, prioritizing functions in the same module as the current function.
        // Extract the current function's module prefix (e.g., "moduleB.main" -> "moduleB.")
        let current_module_prefix: Option<String> = {
            let base_name = qualified_name.split('/').next().unwrap_or(qualified_name);
            if let Some(dot_pos) = base_name.rfind('.') {
                Some(format!("{}.", &base_name[..dot_pos]))
            } else if !self.module_path.is_empty() {
                // An entry function keeps its bare name but still belongs to
                // the module being compiled: without this fallback its own
                // module's functions are invisible under their bare names,
                // and `render(item)` resolved to stdlib.html.render.
                Some(format!("{}.", self.module_path.join(".")))
            } else {
                None
            }
        };

        // Set current module so resolve_type_name prefers this module's types.
        // E.g., inside module "linked", `List` resolves to `linked.List` if defined there.
        if let Some(ref prefix) = current_module_prefix {
            // prefix is e.g. "linked." - strip the trailing dot
            env.current_module = Some(prefix.trim_end_matches('.').to_string());
        }

        // Build trait method names set for type_check_fn (same as try_hm_inference)
        let mut trait_method_names_tc: std::collections::HashSet<String> = self.trait_defs.values()
            .flat_map(|td| td.methods.iter().map(|m| m.name.clone()))
            .collect();
        // Also include builtin trait methods (Show, Eq, etc.) which are not in self.trait_defs
        // but whose concrete impls should NOT overwrite the generic builtins.
        for builtin_method in &["show", "toString", "eq", "hash", "compare", "copy"] {
            trait_method_names_tc.insert(builtin_method.to_string());
        }

        // First pass: register local names for functions NOT in the current module
        // (only if not already present)
        // A foreign USER module's functions are visible under their bare name only
        // when imported; without this scoping, two files that each define a
        // function with the same name shadow each other, hash-order dependent
        // (issue #66). Stdlib short names stay globally visible as before, and
        // functions with no module prefix (top-level/inline) are never "foreign".
        let foreign_visible = |base_name: &str, local_name: &str,
                               imports: &std::collections::HashMap<String, String>| -> bool {
            !base_name.contains('.')
                || base_name.starts_with("stdlib.")
                || imports.get(local_name).is_some_and(|q| q == base_name)
        };
        // Sort to ensure "foo/" (0-arity) comes before "foo/_" (1-arity)
        let mut fn_keys_sorted: Vec<_> = self.functions.keys().cloned().collect();
        fn_keys_sorted.sort();
        for fn_name in &fn_keys_sorted {
            let base_name = fn_name.split('/').next().unwrap_or(fn_name);
            let in_current_module = current_module_prefix.as_ref()
                .map(|prefix| base_name.starts_with(prefix))
                .unwrap_or_else(|| base_name.rfind('.').is_none());

            if !in_current_module {
                let local_name = base_name.rsplit('.').next().unwrap_or(base_name);
                // Skip trait method impls (e.g., Widget.Showable.display) from bare name registration
                let is_trait_method_impl = trait_method_names_tc.contains(local_name)
                    && base_name.matches('.').count() >= 2;
                if !is_trait_method_impl
                    && foreign_visible(base_name, local_name, &self.imports)
                    && !env.functions.contains_key(local_name)
                {
                    if let Some(fn_type) = env.functions.get(fn_name).cloned() {
                        env.insert_function(local_name.to_string(), fn_type);
                    }
                }
            }
        }
        for fn_name in self.pending_fn_signatures.keys() {
            let base_name = fn_name.split('/').next().unwrap_or(fn_name);
            let in_current_module = current_module_prefix.as_ref()
                .map(|prefix| base_name.starts_with(prefix))
                .unwrap_or_else(|| base_name.rfind('.').is_none());

            if !in_current_module {
                if let Some(dot_pos) = base_name.rfind('.') {
                    let local_name_base = &base_name[dot_pos + 1..];
                    // Extract arity suffix from full function name (e.g., "/_,_" from "stdlib.list.map/_,_")
                    let arity_suffix = if let Some(slash_pos) = fn_name.find('/') {
                        &fn_name[slash_pos..]
                    } else {
                        ""
                    };
                    let local_name = format!("{}{}", local_name_base, arity_suffix);
                    // Register local name alias, overwriting any builtin version
                    // This ensures stdlib functions take precedence over builtins
                    // BUT: don't overwrite user-defined functions with stdlib short names
                    // (e.g., user's "stringify/_" should not be overwritten by "stdlib.json.stringify/_")
                    // Check both exact key and base name (user may have "stringify/_" while
                    // stdlib has "stringify/Json" — different arity suffixes)
                    let has_user_defined = self.functions.contains_key(&local_name) || {
                        let base_local = local_name.split('/').next().unwrap_or(&local_name);
                        let base_prefix = format!("{}/", base_local);
                        self.functions.keys().any(|k| {
                            k.starts_with(&base_prefix) && !k.contains('.')
                        })
                    };
                    if !has_user_defined
                        && foreign_visible(base_name, local_name_base, &self.imports)
                    {
                        if let Some(fn_type) = env.functions.get(fn_name).cloned() {
                            env.insert_function(local_name, fn_type);
                        }
                    }
                } else {
                    // Top-level function (no module dots): register under bare name
                    // This ensures functions like "getWidth" are available when type-checking
                    // trait methods that call them (since trait methods are compiled before
                    // regular functions, self.functions entries have no signature yet).
                    if !env.functions.contains_key(base_name) {
                        if let Some(fn_type) = env.functions.get(fn_name).cloned() {
                            env.insert_function(base_name.to_string(), fn_type);
                        }
                    }
                }
            }
        }

        // Second pass: register local names for functions IN the current module
        // (these OVERWRITE any existing local names to ensure same-module priority)
        // Sort ascending so that typed entries (with '/') are processed LAST and win
        // over bare forward-declaration entries (without '/').
        // Example: "getNodes3" (bare, ret=Var(23)) sorted before "getNodes3/" (typed, ret=List[a]).
        // Processing in ascending order: bare first, then typed (last-wins = typed wins).
        for fn_name in fn_keys_sorted.iter() {
            let base_name = fn_name.split('/').next().unwrap_or(fn_name);
            let in_current_module = current_module_prefix.as_ref()
                .map(|prefix| base_name.starts_with(prefix))
                .unwrap_or_else(|| base_name.rfind('.').is_none());

            if in_current_module {
                let local_name = base_name.rsplit('.').next().unwrap_or(base_name);
                // Skip trait method impls from bare name registration
                let is_trait_method_impl = trait_method_names_tc.contains(local_name)
                    && base_name.matches('.').count() >= 2;
                if !is_trait_method_impl {
                    if let Some(fn_type) = env.functions.get(fn_name).cloned() {
                        env.insert_function(local_name.to_string(), fn_type);
                    }
                }
            }
        }
        for fn_name in self.pending_fn_signatures.keys() {
            let base_name = fn_name.split('/').next().unwrap_or(fn_name);
            let in_current_module = current_module_prefix.as_ref()
                .map(|prefix| base_name.starts_with(prefix))
                .unwrap_or_else(|| base_name.rfind('.').is_none());

            if in_current_module {
                // Extract local name base: for "Mod.func" use "func", for "func" use "func"
                let local_name_base = if let Some(dot_pos) = base_name.rfind('.') {
                    &base_name[dot_pos + 1..]
                } else {
                    base_name
                };
                // Extract arity suffix from full function name
                let arity_suffix = if let Some(slash_pos) = fn_name.find('/') {
                    &fn_name[slash_pos..]
                } else {
                    ""
                };
                let local_name = format!("{}{}", local_name_base, arity_suffix);
                if let Some(fn_type) = env.functions.get(fn_name).cloned() {
                    env.insert_function(local_name, fn_type);
                }
            }
        }

        // Override function short names based on explicit user imports.
        // This fixes the case where both stdlib.html and stdlib.rhtml define functions with
        // the same short name (e.g., `div`). The local-name pass above uses "first wins"
        // (alphabetically, html beats rhtml). Here we override based on the user's explicit
        // imports so that `use stdlib.rhtml.*` causes `div` → rhtml div type.
        //
        // IMPORTANT: Use module_imports (per-module imports, stable across passes) NOT
        // self.imports (which gets mutated during Pass 2 and may revert to stale values).
        // module_imports[""] always reflects the user's `use` statements correctly.
        {
            // Collect imports from module_imports[""] and the current function's module imports.
            // This mirrors the logic at lines 30258-30270 for function_aliases setup.
            let module_key = qualified_name.split('/').next().unwrap_or(qualified_name);
            let module_path = if let Some(dot_pos) = module_key.rfind('.') {
                &module_key[..dot_pos]
            } else {
                module_key
            };
            let mut effective_imports: std::collections::HashMap<String, String> = std::collections::HashMap::new();
            if let Some(toplevel) = self.module_imports.get("") {
                for (short, qualified) in toplevel {
                    effective_imports.insert(short.clone(), qualified.clone());
                }
            }
            if !module_path.is_empty() {
                if let Some(mod_imports) = self.module_imports.get(module_path) {
                    for (short, qualified) in mod_imports {
                        effective_imports.insert(short.clone(), qualified.clone());
                    }
                }
            }

            // Record every imported module prefix (functions, types and
            // constructors alike) so constructor resolution can prefer
            // imported modules over non-imported ones. module_imports only
            // carries function imports, so also consult module_import_prefixes,
            // which was collected from ALL imports (types/ctors included).
            for qualified in effective_imports.values() {
                if let Some(pos) = qualified.rfind('.') {
                    env.imported_module_prefixes.insert(qualified[..pos].to_string());
                }
            }
            if let Some(prefixes) = self.module_import_prefixes.get("") {
                env.imported_module_prefixes.extend(prefixes.iter().cloned());
            }
            if !module_path.is_empty() {
                if let Some(prefixes) = self.module_import_prefixes.get(module_path) {
                    env.imported_module_prefixes.extend(prefixes.iter().cloned());
                }
            }

            for (short_name, qualified_base) in &effective_imports {
                if !qualified_base.starts_with("stdlib.") { continue; }
                let prefix = format!("{}/", qualified_base);
                // Look up all type signatures for this qualified function from self.functions
                // (which uses fully qualified keys like "stdlib.rhtml.span/List[RNode],...").
                // We need to register ALL overloads under the short name so that
                // lookup_all_functions_with_arity can find the right one by arity.
                let mut found_any = false;
                let qualified_keys: Vec<_> = self.functions.keys()
                    .filter(|k| k.starts_with(&prefix))
                    .cloned()
                    .collect();
                // Collect signatures to parse (avoids borrow conflicts with self.functions)
                // Also collect required_params from the compiled FunctionValue.
                let sigs_to_parse: Vec<(String, String, Option<usize>)> = qualified_keys.iter()
                    .filter_map(|qkey| {
                        self.functions.get(qkey).and_then(|f| {
                            f.signature.as_ref().map(|s| (qkey.clone(), s.clone(), f.required_params))
                        })
                    })
                    .collect();
                for (qkey, sig, required_params) in sigs_to_parse {
                    // Prefer the typed inferred signature; fall back to parsing.
                    let typed = self.typed_env_fn_type(&qkey, Some(&sig), required_params);
                    if let Some(ft) = typed.or_else(|| {
                        let mut ft = self.parse_signature_string(&sig)?;
                        // Restore required_params from the compiled function
                        // (parse_signature_string always returns None, losing this info)
                        ft.required_params = required_params;
                        Some(ft)
                    }) {
                        // Register under short name (bare) on first occurrence
                        if !found_any {
                            env.insert_function(short_name.clone(), ft.clone());
                            found_any = true;
                        }
                        // Register under arity-suffix short name for overload resolution.
                        // Multiple overloads may have the same param count (e.g. span(List[RNode],...)
                        // and span(String,...) both have 6 params). Register each under:
                        //   1. A typed key: "span/List[RNode],_,_,_,_,_" for exact first-param matching
                        //   2. A wildcard key: "span/_,_,_,_,_,_" (last one wins, but typed keys disambiguate)
                        // lookup_all_functions_with_arity iterates functions_by_base["span"] and returns
                        // all entries whose min_required <= call_arity <= total_params. Since the TypeEnv
                        // stores all entries (typed AND wildcard), the typed entry for the correct overload
                        // is found, while the wildcard serves as a fallback.
                        let param_count = ft.params.len();
                        if param_count > 0 {
                            // Register under typed key using first param type for disambiguation
                            let first_param_type = self.type_to_string_for_key(&ft.params[0]);
                            let rest_wildcards = vec!["_"; param_count - 1].join(",");
                            let typed_key = if param_count == 1 {
                                format!("{}/{}", short_name, first_param_type)
                            } else {
                                format!("{}/{},{}", short_name, first_param_type, rest_wildcards)
                            };
                            env.insert_function(typed_key, ft.clone());
                            // Also register under full-wildcard key (may overwrite, that's ok)
                            let wildcard_suffix = format!("/{}", vec!["_"; param_count].join(","));
                            let short_wildcard = format!("{}{}", short_name, wildcard_suffix);
                            env.insert_function(short_wildcard, ft);
                        }
                    }
                }
                // Fallback: try pending_fn_signatures (for functions not yet compiled or
                // stdlib functions loaded via add_module that have pending signatures).
                if !found_any {
                    let any_key: Option<String> = self.pending_fn_signatures.keys()
                        .filter(|k| k.starts_with(&prefix))
                        .min_by_key(|k| k.len())
                        .cloned();
                    if let Some(akey) = any_key {
                        if let Some(ft) = self.pending_fn_signatures.get(&akey).cloned() {
                            env.insert_function(short_name.clone(), ft.clone());
                            let param_count = ft.params.len();
                            if param_count > 0 {
                                let wildcard_suffix = format!("/{}", vec!["_"; param_count].join(","));
                                let short_wildcard = format!("{}{}", short_name, wildcard_suffix);
                                env.insert_function(short_wildcard, ft);
                            }
                        }
                    }
                }
            }
        }

        // Register trait method UFCS signatures for check_pending_method_calls.
        // Always overwrite: UFCS signatures have carefully assigned var IDs (starting at 100)
        // to avoid collisions between type params and method params. The compiled function's
        // signature (registered via trait_method_type_aliases above) may have incorrect var IDs
        // where e.g. a generic type's param 'a' (Var(1)) collides with method param 'f' (also Var(1)).
        for (fn_name, fn_type) in &self.trait_method_ufcs_signatures {
            env.insert_function(fn_name.clone(), fn_type.clone());
            // Also register under bare name (without arity suffix) because
            // check_pending_method_calls first tries env.functions.get("Type.method")
            // before falling back to lookup_function_with_arity.
            if let Some(slash_pos) = fn_name.find('/') {
                let bare_name = &fn_name[..slash_pos];
                env.insert_function(bare_name.to_string(), fn_type.clone());
            }
        }

        // Register trait methods under bare names with generic signatures.
        // Same logic as in try_hm_inference - prevents concrete impl types from
        // conflicting when trait methods are called in function form.
        {
            let mut trait_var_base = 200u32;
            for trait_info in self.trait_defs.values() {
                for method in &trait_info.methods {
                    let method_name = &method.name;
                    if self.function_hides_trait_method(method_name) {
                        continue;
                    }
                    let mut params = Vec::new();
                    trait_var_base += 1;
                    params.push(nostos_types::Type::Var(trait_var_base));
                    for _ in 1..method.param_count {
                        trait_var_base += 1;
                        params.push(nostos_types::Type::Var(trait_var_base));
                    }
                    let ret = if method.return_type != "()" && method.return_type != "_" && !method.return_type.is_empty()
                        && !method.return_type.chars().next().map(|c| c.is_lowercase()).unwrap_or(false)
                        && !method.return_type.contains("->")
                    {
                        self.type_name_to_type(&method.return_type)
                    } else {
                        trait_var_base += 1;
                        nostos_types::Type::Var(trait_var_base)
                    };
                    let arity_suffix = if method.param_count == 0 {
                        "/".to_string()
                    } else {
                        format!("/{}", vec!["_"; method.param_count].join(","))
                    };
                    let fn_key = format!("{}{}", method_name, arity_suffix);
                    env.insert_function(fn_key, nostos_types::FunctionType {
                        required_params: method.required_params,
                        type_params: vec![],
                        params: params.clone(),
                        ret: Box::new(ret.clone()),
                        var_bounds: vec![],
                    });
                    env.insert_function(method_name.clone(), nostos_types::FunctionType {
                        required_params: method.required_params,
                        type_params: vec![],
                        params: {
                            let mut p = Vec::new();
                            trait_var_base += 1;
                            p.push(nostos_types::Type::Var(trait_var_base));
                            for _ in 1..method.param_count {
                                trait_var_base += 1;
                                p.push(nostos_types::Type::Var(trait_var_base));
                            }
                            p
                        },
                        ret: Box::new(if method.return_type != "()" && method.return_type != "_" && !method.return_type.is_empty()
                            && !method.return_type.chars().next().map(|c| c.is_lowercase()).unwrap_or(false)
                            && !method.return_type.contains("->")
                        {
                            self.type_name_to_type(&method.return_type)
                        } else {
                            trait_var_base += 1;
                            nostos_types::Type::Var(trait_var_base)
                        }),
                        var_bounds: vec![],
                    });
                }
            }
        }

        // Update next_var to avoid collisions with type variables in registered functions
        // This is critical because pending_fn_signatures contains type variables from a different context
        let max_var_in_functions = env.functions.values()
            .filter_map(|ft| ft.max_var_id())
            // Filter out u32::MAX which is used as a sentinel for unknown types
            .filter(|&id| id != u32::MAX)
            .max();
        if let Some(max_id) = max_var_in_functions {
            // Set next_var to be at least max_id + 1 to avoid collisions
            if env.next_var <= max_id {
                env.next_var = max_id.saturating_add(1);
            }
        }

        // Pre-register the function being checked with fresh type variables for recursion support
        // This allows the function to call itself during type inference
        // Always overwrite existing entries - when checking an overload, we need THIS overload's
        // types, not another overload's types that might have been registered earlier
        let fn_name = &def.name.node;
        if let Some(clause) = def.clauses.first() {
            let param_types: Vec<nostos_types::Type> = clause.params
                .iter()
                .map(|p| {
                    if let Some(ty_expr) = &p.ty {
                        self.type_name_to_type(&self.type_expr_to_string(ty_expr))
                    } else {
                        env.fresh_var()
                    }
                })
                .collect();
            let ret_ty = clause.return_type.as_ref()
                .map(|ty| self.type_name_to_type(&self.type_expr_to_string(ty)))
                .unwrap_or_else(|| env.fresh_var());

            // Compute required_params for functions with optional parameters
            let required_count = clause.params.iter()
                .filter(|p| p.default.is_none())
                .count();
            let required_params = if required_count < clause.params.len() {
                Some(required_count)
            } else {
                None
            };

            env.insert_function(
                fn_name.clone(),
                nostos_types::FunctionType { required_params,
                    type_params: vec![],
                    params: param_types,
                    ret: Box::new(ret_ty),
                    var_bounds: vec![],
                },
            );
        }

        // Bind REPL local variables in the TypeEnv for HM inference
        // This allows expressions like `v * 2.0` to know that `v: testvec.Vec`
        // and dispatch correctly to scalar operations
        for (var_name, ty) in &self.local_types {
            env.bind(var_name.clone(), ty.clone(), false);
        }

        // Copy function imports from compiler to TypeEnv for cross-module resolution
        // This allows imported functions like `query` from `stdlib.pool` to be found
        // during type inference even when called by their short name.
        // First: add global imports (from self.imports)
        for (short_name, qualified_name) in &self.imports {
            // Only add function aliases (skip type aliases which are handled separately)
            let is_type = qualified_name.split('.').last()
                .map(|s| s.chars().next().map(|c| c.is_uppercase()).unwrap_or(false))
                .unwrap_or(false);
            if !is_type {
                env.function_aliases.insert(short_name.clone(), qualified_name.clone());
            }
        }
        // Second: overlay per-module imports from module_imports.
        // During second-pass type checking, self.imports may not contain module-specific
        // imports (e.g., `eval` → `types.eval` from `use types.*` in main.nos).
        // The module_imports map, populated during Pass 1.5b and add_module, has the correct
        // per-module imports.
        {
            let module_key = qualified_name.split('/').next().unwrap_or(qualified_name);
            // Extract module path: "main.foo" → "main", "types.eval" → "types"
            // For top-level functions like "main" (no dots), use empty string key "" to find
            // imports saved by add_module for the top-level file.
            let module_path = if let Some(dot_pos) = module_key.rfind('.') {
                &module_key[..dot_pos]
            } else {
                module_key
            };
            // Always check the top-level (empty) imports first, then module-specific imports.
            // This ensures use statements from top-level files are available.
            if let Some(toplevel_imports) = self.module_imports.get("") {
                for (short, qualified) in toplevel_imports {
                    if let Some(pos) = qualified.rfind('.') {
                        env.imported_module_prefixes.insert(qualified[..pos].to_string());
                    }
                    env.function_aliases.insert(short.clone(), qualified.clone());
                }
            }
            if !module_path.is_empty() {
                if let Some(mod_imports) = self.module_imports.get(module_path) {
                    for (short, qualified) in mod_imports {
                        if let Some(pos) = qualified.rfind('.') {
                            env.imported_module_prefixes.insert(qualified[..pos].to_string());
                        }
                        env.function_aliases.insert(short.clone(), qualified.clone());
                    }
                }
            }
            if let Some(prefixes) = self.module_import_prefixes.get("") {
                env.imported_module_prefixes.extend(prefixes.iter().cloned());
            }
            if !module_path.is_empty() {
                if let Some(prefixes) = self.module_import_prefixes.get(module_path) {
                    env.imported_module_prefixes.extend(prefixes.iter().cloned());
                }
            }
        }

        // Register mvars as mutable bindings so type inference can check assignments.
        // E.g., `mvar x: Int = 0` then `x = "hello"` should produce a type error.
        // Register mvars with fully concrete types. Skip bare collection types like `Map`
        // (without type params) as they cause false positives from HM unification.
        // Also remove functions that shadow mvar names to prevent misresolution.
        // Only register short local names for mvars belonging to the current module,
        // to avoid stdlib mvars (e.g. rhtml_session.sessions) polluting user namespaces.
        let current_module_prefix = {
            // Derive the module prefix from qualified_name (e.g. "mymod.main" -> "mymod.")
            let fn_mod = if let Some(dot) = qualified_name.rfind('.') {
                format!("{}.", &qualified_name[..dot])
            } else {
                String::new()
            };
            fn_mod
        };
        for (mvar_name, mvar_info) in &self.mvars {
            let mvar_type = self.type_name_to_type(&mvar_info.type_name);
            let local_name = mvar_name.rfind('.').map(|p| &mvar_name[p+1..]).unwrap_or(mvar_name);
            env.functions.remove(local_name);
            // Skip bare collection types (Map, List, Set without type params)
            // They appear concrete but are actually unparameterized generics
            let is_bare_collection = matches!(&mvar_type,
                nostos_types::Type::Named { name, args } if args.is_empty() &&
                    matches!(name.as_str(), "Map" | "List" | "Set" | "Array")
            );
            if mvar_type.is_concrete() && !is_bare_collection {
                env.bind(mvar_name.clone(), mvar_type.clone(), true);
                // Only register short name if this mvar belongs to the current module.
                // For top-level (empty prefix), only register mvars with no module prefix
                // (i.e., direct top-level mvars, not stdlib module mvars).
                let is_current_module = if current_module_prefix.is_empty() {
                    !mvar_name.contains('.')
                } else {
                    mvar_name.starts_with(&current_module_prefix)
                };
                if is_current_module && !env.bindings.contains_key(local_name) {
                    env.bind(local_name.to_string(), mvar_type, true);
                }
            }
        }

        // Mvars imported with `use module.{name}` / `use module.*` are read and
        // written under their short names too; without this binding their type
        // never reaches inference and errors like `Int + string_mvar` survive
        // to runtime. module_imports carries the per-module aliases saved in
        // pass 1.5b (imports themselves are restored between modules).
        if !current_module_prefix.is_empty() {
            let module_key = current_module_prefix.trim_end_matches('.').to_string();
            if let Some(mod_imports) = self.module_imports.get(&module_key) {
                for (short, qualified) in mod_imports {
                    if let Some(mvar_info) = self.mvars.get(qualified) {
                        if !env.bindings.contains_key(short.as_str()) {
                            let mvar_type = self.type_name_to_type(&mvar_info.type_name);
                            if mvar_type.is_concrete() {
                                env.functions.remove(short.as_str());
                                env.bind(short.clone(), mvar_type, true);
                            }
                        }
                    }
                    // Imported constants, under their short names.
                    if let Some(const_info) = self.constants.get(qualified) {
                        if !env.bindings.contains_key(short.as_str()) {
                            let const_type = self.mvar_init_value_to_type(&const_info.value);
                            env.bind(short.clone(), const_type, false);
                        }
                    }
                }
            }
            // The module's own constants, under their short names.
            for (const_name, const_info) in &self.constants {
                if let Some(rest) = const_name.strip_prefix(&current_module_prefix) {
                    if !rest.contains('.') && !env.bindings.contains_key(rest) {
                        let const_type = self.mvar_init_value_to_type(&const_info.value);
                        env.bind(rest.to_string(), const_type, false);
                    }
                }
            }
        }

        // Infer top-level binding types and register them in the environment.
        // For annotated bindings, use the annotation directly. For unannotated bindings,
        // run HM inference on the binding expression in a separate context to determine the type
        // (e.g., Map[Int, String] for %{1: "a"}). This enables catching errors like
        // `data = %{1: "a"}; main() = data.head()` at compile time.
        // Using a separate context avoids binding errors leaking into function type checking.
        //
        // EXCEPTION: Lambda bindings (e.g., `f = (x) => x`) are NOT pre-registered here.
        // Instead, they are registered via ctx.infer_binding() after the main InferCtx is
        // created, so that let-polymorphism works correctly (polymorphic_vars tracking).
        // This allows lambda bindings to be used at multiple types:
        //   expand = (xs) => xs.flatMap(x => [x, x])
        //   r1 = expand([1, 2, 3])   # Int use
        //   r2 = expand(["a", "b"])  # String use
        let mut lambda_bindings_to_infer: Vec<nostos_syntax::Binding> = Vec::new();
        {
            // Collect unannotated bindings to infer
            let mut to_infer: Vec<(&str, &str, &nostos_syntax::Expr)> = Vec::new();
            for (binding_name, (binding, _, _)) in &self.top_level_bindings {
                if let Pattern::Var(ident) = &binding.pattern {
                    let bind_name = ident.node.as_str();
                    if let Some(ty_expr) = &binding.ty {
                        // Annotated binding - use the annotation directly
                        let type_str = self.type_expr_to_string(ty_expr);
                        let binding_type = self.type_name_to_type(&type_str);
                        env.bind(bind_name.to_string(), binding_type.clone(), false);
                        // Also register with qualified name so Module.binding lookups work
                        if binding_name.as_str() != bind_name {
                            env.bind(binding_name.clone(), binding_type, false);
                        }
                    } else if matches!(&binding.value, nostos_syntax::Expr::Lambda(_, _, _)) {
                        // Lambda bindings are deferred for let-poly support (see above)
                        lambda_bindings_to_infer.push((*binding).clone());
                    } else {
                        to_infer.push((bind_name, binding_name.as_str(), &binding.value));
                    }
                }
            }
            // Infer all unannotated non-lambda bindings in a single temporary context (one clone)
            if !to_infer.is_empty() {
                let mut tmp_env = env.clone();
                let mut tmp_ctx = InferCtx::new(&mut tmp_env);
                let mut inferred: Vec<(String, String, nostos_types::Type)> = Vec::new();
                for (name, qualified, expr) in &to_infer {
                    if let Ok(ty) = tmp_ctx.infer_expr(expr) {
                        inferred.push((name.to_string(), qualified.to_string(), ty));
                    }
                }
                let _ = tmp_ctx.solve();
                for (name, qualified, ty) in inferred {
                    let resolved = tmp_ctx.apply_full_subst(&ty);
                    env.bind(name.clone(), resolved.clone(), false);
                    // Also register with qualified name so Module.binding lookups work
                    if qualified != name {
                        env.bind(qualified, resolved, false);
                    }
                }
                // CRITICAL: Advance the main env's var counter past all vars used in tmp_env.
                // If resolved types contain unresolved Var(id) from tmp_env, and we don't
                // advance next_var, the main InferCtx will generate fresh vars with the same
                // IDs, causing those fresh vars to alias the binding's type vars and producing
                // false type errors (e.g., `myFn = (x) => show(x); myFn(42)` failing with
                // "expected String, found Int").
                if tmp_env.next_var > env.next_var {
                    env.next_var = tmp_env.next_var;
                }
            }
        }

        // Register compile-time constants in the type inference environment
        // so that constant references (e.g., Config.MAX ++ "hello") get proper type checking.
        for (const_name, const_info) in &self.constants {
            let const_type = self.mvar_init_value_to_type(&const_info.value);
            // Register with qualified name (e.g., "Config.MAX")
            env.bind(const_name.clone(), const_type.clone(), false);
            // Also register with local name if it's been imported
            if let Some(dot_pos) = const_name.rfind('.') {
                let local_name = &const_name[dot_pos + 1..];
                if self.imports.get(local_name) == Some(const_name) {
                    env.bind(local_name.to_string(), const_type, false);
                }
            }
        }

        // Without these, a call to throw would end the inference and leave the
        // rest of the function unchecked.
        Self::register_diverging_fns(&mut env);

        // Create inference context
        let mut ctx = InferCtx::new(&mut env);
        ctx.set_source(self.current_source.clone());

        // Register top-level lambda bindings via ctx.infer_binding() for let-polymorphism.
        // This must happen AFTER ctx is created so that polymorphic_vars are tracked in
        // the same InferCtx that will infer the function body. This allows lambda bindings
        // like `expand = (xs) => xs.flatMap(x => [x, x])` to be used at multiple types.
        for binding in &lambda_bindings_to_infer {
            // Ignore errors - they will be caught at use sites or by other checks.
            // We also ignore the returned type since infer_binding registers in env.
            let _ = ctx.infer_binding(binding);
        }

        // Set up implicit conversion functions (e.g., tensorFromList) so the solver
        // accepts type mismatches that can be resolved by auto-inserting conversions.
        {
            let implicit_fns: HashSet<String> = self.pending_fn_signatures.keys()
                .chain(self.functions.keys())
                .filter_map(|name| {
                    let base = name.split('/').next().unwrap_or(name);
                    let local = base.rsplit('.').next().unwrap_or(base);
                    if let Some(from_pos) = local.find("From") {
                        if from_pos > 0 && local[..1].chars().next().map_or(false, |c| c.is_ascii_lowercase()) {
                            return Some(local.to_string());
                        }
                    }
                    None
                })
                .collect();
            if !implicit_fns.is_empty() {
                ctx.set_known_implicit_fns(implicit_fns);
            }
        }

        // Infer the function type - this generates constraints.
        // Retry loop: if inference fails with UnknownIdent (e.g., for a function that is
        // intentionally erroneous), register the unknown name as a fresh type variable and retry.
        // This allows type info for other expressions (e.g., local variable types for
        // monomorphization) to still be collected.
        let span = def.name.span;
        let mut did_retry = false;
        // Names invented here must be re-verified if the body is later
        // abandoned until monomorphization (issue #69, bug 2).
        self.last_unknown_retry_names.borrow_mut().clear();
        let inferred_fn_ty: Option<nostos_types::FunctionType>;
        {
            let mut result = ctx.infer_function(def);
            let mut max_retries = 10usize;
            let mut retried_names: std::collections::HashSet<String> = std::collections::HashSet::new();
            while let Err(nostos_types::TypeError::UnknownIdent(ref unknown_name)) = result {
                if max_retries == 0 { break; }
                max_retries -= 1;
                // Don't retry for intentionally excluded names (throw/panic etc. cause false positives)
                if matches!(unknown_name.as_str(), "throw" | "panic" | "assert" | "unreachable"
                    | "self" | "spawn" | "receive" | "assert_eq" | "assert_ne") {
                    break;
                }
                if retried_names.contains(unknown_name) { break; }
                retried_names.insert(unknown_name.clone());
                // Inference marks the name itself when it cannot find it.
                let name_span = ctx.last_error_span().unwrap_or(span);
                self.last_unknown_retry_names.borrow_mut().push((unknown_name.clone(), name_span));
                let unknown_name_clone = unknown_name.clone();
                drop(ctx);
                let fresh_ty = env.fresh_var();
                env.bind(unknown_name_clone, fresh_ty, false);
                ctx = InferCtx::new(&mut env);
                ctx.set_source(self.current_source.clone());
                for binding in &lambda_bindings_to_infer {
                    let _ = ctx.infer_binding(binding);
                }
                did_retry = true;
                result = ctx.infer_function(def);
            }
            match result {
                Ok(ft) => inferred_fn_ty = Some(ft),
                Err(e) => {
            // Apply the same suppression logic as for solve() errors.
            // HM inference doesn't know about all identifiers (e.g., throw, panic,
            // stdlib functions) or types (e.g., RHtml), so UnknownIdent/UnknownType
            // from inference are noise that should be filtered.
            let suppress = if e.should_suppress() {
                true
            } else if let nostos_types::TypeError::NoSuchField { ref ty, ref field, ref resolved_type } = e {
                self.should_suppress_field_error(ty, field, resolved_type)
            } else {
                false
            };
            if !suppress {
                let error_span = ctx.last_error_span().unwrap_or(span);
                return Err(self.convert_type_error(e, error_span));
            }
            // Inference failed with a suppressed error — constraints are incomplete,
            // so skip solve() and return empty resolved types.
            return Ok((vec![], HashMap::new(), None));
                }
            }
        } // close retry block

        // Phase 2 of two-phase checking: seed this function's own parameter type
        // vars with the CONCRETE parameter types from its enriched signature
        // (phase 1 resolved them from call sites this per-function context never
        // sees). This lets deferred constraints like HasField/Concat resolve
        // against real types: `bad(c) = c.port ++ "!"` with c enriched to a
        // record whose port is Int must fail here, not at runtime. Non-concrete
        // signature types are skipped, so generic functions stay general.
        if let Some(ref inferred) = inferred_fn_ty {
            let prefix = format!("{}/", qualified_name);
            // The signature STRING is the more enriched source here: phase-1
            // batch enrichment can resolve params to concrete types from call
            // sites without re-running per-function inference, so the typed
            // channel may lag behind it. Parse the string first; use the typed
            // params only when no string can be parsed.
            let enriched_sig = self.functions.iter()
                .filter(|(k, _)| k.as_str() == qualified_name || k.starts_with(&prefix))
                .find_map(|(_, fv)| fv.signature.clone());
            if let Some(sig_ft) = enriched_sig.as_ref().and_then(|sig| self.parse_signature_string(sig)) {
                ctx.set_param_seeds(&inferred.params, &sig_ft.params);
            } else {
                let typed_params = self.functions.keys()
                    .find(|k| k.as_str() == qualified_name || k.starts_with(&prefix))
                    .and_then(|k| self.inferred_fn_types.get(k))
                    .map(|(_, ft)| ft.params.clone());
                if let Some(params) = typed_params {
                    ctx.set_param_seeds(&inferred.params, &params);
                }
            }
        }

        // Solve constraints - this is where type mismatches are detected
        let solve_result = ctx.solve();
        if let Err(_e) = solve_result {
            // When we did a retry (registered unknown names as fresh vars), the solve
            // may produce false positive type errors because the fresh vars interact with
            // real types in unexpected ways. The code is already known to be erroneous
            // (it has unknown functions), so suppress ALL solve errors after a retry.
            // The actual error (unknown function) will be reported during body compilation.
            if did_retry {
                // Extract whatever partial type info was collected before the error
                let resolved_expr_types: Vec<(nostos_syntax::Span, nostos_types::Type)> = ctx.take_expr_types()
                    .into_iter()
                    .collect();
                return Ok((resolved_expr_types, std::mem::take(&mut ctx.trimmed_fn_arities), Some(std::mem::take(&mut ctx.method_named_like_value))));
            }
            let e = _e;
            // Before returning the solve error, check for more specific errors that
            // bypass string-based error filters. These produce Mismatch errors.
            if let Some(mismatch_err) = ctx.check_fn_call_mismatches() {
                if !mismatch_err.should_suppress() {
                    let error_span = ctx.last_error_span().unwrap_or(span);
                    return Err(self.convert_type_error(mismatch_err, error_span));
                }
            }
            // Check indirect calls (curried functions, higher-order returns)
            if let Some(mismatch_err) = ctx.check_indirect_call_mismatches() {
                if !mismatch_err.should_suppress() {
                    let error_span = ctx.last_error_span().unwrap_or(span);
                    return Err(self.convert_type_error(mismatch_err, error_span));
                }
            }
            // Check freshened binding var conflicts (let-polymorphism on monomorphic HOF results)
            if let Some(freshened_err) = ctx.check_freshened_binding_conflicts() {
                let error_span = ctx.last_error_span().unwrap_or(span);
                return Err(self.convert_type_error(freshened_err, error_span));
            }
            // Check generic function trait bounds (e.g., Num constraint on String arg).
            // The solve may fail with an UnificationFailed error that gets filtered,
            // but the underlying cause is a trait bound violation which should be reported.
            if let Some(trait_err) = ctx.check_generic_trait_bounds() {
                let error_span = ctx.last_error_span().unwrap_or(span);
                return Err(self.convert_type_error(trait_err, error_span));
            }
            // Check typed binding annotations even when solve fails - structural
            // container mismatches (List vs Set) are real errors regardless of type vars
            if let Some(binding_err) = ctx.check_typed_binding_mismatches() {
                let error_span = ctx.last_error_span().unwrap_or(span);
                return Err(self.convert_type_error(binding_err, error_span));
            }
            // Check binding tuple-pattern arities (e.g. (a, b, c) = (1, 2))
            if let Some(arity_err) = ctx.check_pattern_arity_mismatches() {
                let error_span = ctx.last_error_span().unwrap_or(span);
                return Err(self.convert_type_error(arity_err, error_span));
            }
            // Check branch type mismatches (if-else/match with different container types)
            if let Some(branch_err) = ctx.check_branch_type_mismatches() {
                let error_span = ctx.last_error_span().unwrap_or(span);
                return Err(self.convert_type_error(branch_err, error_span));
            }
            // Suppress errors that are likely HM inference noise using proper Type-based
            // logic instead of string matching on error messages.
            // Exception: StructuralMismatch where top-level constructors clearly differ
            // (e.g., Int vs List) should NOT be suppressed even if inner types are unresolved.
            // should_suppress() uses deep checking (any nested Var) which is needed for
            // try_hm_inference but too aggressive here in type_check_fn.
            // The solver keeps checking after an error, and its further
            // independent errors are reported with the first that is not
            // noise (issue #69, bug 11). When the first is noise, a real one
            // after it is still reported.
            let first_span = ctx.last_error_span().unwrap_or(span);
            let mut found: Vec<(nostos_types::TypeError, Span)> = std::iter::once((e, first_span))
                .chain(ctx.take_additional_errors().into_iter().map(|(x, s)| (x, s.unwrap_or(span))))
                .filter(|(x, _)| !self.type_check_error_suppressed(x))
                .collect();
            if !found.is_empty() {
                let (first, error_span) = found.remove(0);
                // Trait impl methods report only some errors (see the caller),
                // so their further errors are not kept.
                if !def.name.node.contains('.') {
                    for (extra, extra_span) in found {
                        let extra_error = self.convert_type_error(extra, extra_span);
                        self.extra_type_errors.borrow_mut().push((qualified_name.to_string(), error_span, extra_error));
                    }
                }
                return Err(self.convert_type_error(first, error_span));
            }
        }

        // Even if solve succeeded, check for structural mismatches that
        // the unification engine accepted (e.g., due to type variable resolution).
        // Apply should_suppress() to all check results — these functions may produce
        // false positives involving unresolved type variables (e.g., `? vs Int` when
        // a generic function's return type couldn't be determined by isolated HM inference).
        if let Some(mismatch_err) = ctx.check_fn_call_mismatches() {
            if !mismatch_err.should_suppress() {
                let error_span = ctx.last_error_span().unwrap_or(span);
                return Err(self.convert_type_error(mismatch_err, error_span));
            }
        }

        // Check indirect calls (curried functions, higher-order returns)
        if let Some(mismatch_err) = ctx.check_indirect_call_mismatches() {
            if !mismatch_err.should_suppress() {
                let error_span = ctx.last_error_span().unwrap_or(span);
                return Err(self.convert_type_error(mismatch_err, error_span));
            }
        }

        // Check freshened binding var conflicts (let-polymorphism applied to monomorphic HOF results)
        if let Some(freshened_err) = ctx.check_freshened_binding_conflicts() {

            let error_span = ctx.last_error_span().unwrap_or(span);
            return Err(self.convert_type_error(freshened_err, error_span));
        }

        // Check generic function trait bounds (e.g., equal[T: Eq] called with functions)
        if let Some(trait_err) = ctx.check_generic_trait_bounds() {

            let error_span = ctx.last_error_span().unwrap_or(span);
            return Err(self.convert_type_error(trait_err, error_span));
        }

        // Check typed binding annotations (e.g., b: Box[Int] = Box(value: "hello"))
        if let Some(binding_err) = ctx.check_typed_binding_mismatches() {

            let error_span = ctx.last_error_span().unwrap_or(span);
            return Err(self.convert_type_error(binding_err, error_span));
        }

        // Check binding tuple-pattern arities (e.g. (a, b, c) = (1, 2))
        if let Some(arity_err) = ctx.check_pattern_arity_mismatches() {
            let error_span = ctx.last_error_span().unwrap_or(span);
            return Err(self.convert_type_error(arity_err, error_span));
        }

        // Check branch type mismatches (if-else/match with different container types)
        if let Some(branch_err) = ctx.check_branch_type_mismatches() {
            let error_span = ctx.last_error_span().unwrap_or(span);
            return Err(self.convert_type_error(branch_err, error_span));
        }

        // Extract resolved expression types from per-function inference.
        // These may resolve types that the batch inference left as Var/TypeParam
        // because batch inference uses separate type variables for each function's
        // definition (not connected to call-site instantiation).
        let resolved_types: Vec<(Span, nostos_types::Type)> = ctx.take_expr_types()
            .into_iter()
            .map(|(span, ty)| (span, ctx.apply_full_subst(&ty)))
            .filter(|(_, ty)| {
                // Only keep types that are fully resolved (no Vars or TypeParams).
                // Exceptions:
                // - Function types where params are resolved but ret has Vars
                //   are still useful for overload selection (we only need param types).
                // - Named types: the base name is always known and sufficient for
                //   trait method dispatch, even if type args contain unresolved vars.
                fn is_resolved(ty: &nostos_types::Type) -> bool {
                    match ty {
                        nostos_types::Type::Var(_) | nostos_types::Type::TypeParam(_) => false,
                        nostos_types::Type::List(inner) | nostos_types::Type::Set(inner) |
                        nostos_types::Type::IO(inner) | nostos_types::Type::Array(inner) => is_resolved(inner),
                        nostos_types::Type::Map(k, v) => is_resolved(k) && is_resolved(v),
                        nostos_types::Type::Tuple(elems) => elems.iter().all(is_resolved),
                        nostos_types::Type::Named { .. } => true,
                        nostos_types::Type::Function(ft) => ft.params.iter().all(is_resolved) && is_resolved(&ft.ret),
                        _ => true,
                    }
                }
                fn has_resolved_params(ty: &nostos_types::Type) -> bool {
                    if let nostos_types::Type::Function(ft) = ty {
                        !ft.params.is_empty() && ft.params.iter().all(is_resolved)
                    } else {
                        false
                    }
                }
                is_resolved(ty) || has_resolved_params(ty)
            })
            .collect();

        Ok((resolved_types, std::mem::take(&mut ctx.trimmed_fn_arities), Some(std::mem::take(&mut ctx.method_named_like_value))))
    }

    /// Check if a NoSuchField error should be suppressed by consulting the type registry.
    /// This needs compiler context (self.type_defs) which should_suppress() can't access.
    pub(super) fn should_suppress_field_error(&self, ty: &str, field: &str, resolved_type: &Option<nostos_types::Type>) -> bool {
        // Strip type arguments for lookup: "Wrapper[Int]" -> "Wrapper"
        let base_type_name = if let Some(bracket_pos) = ty.find('[') {
            &ty[..bracket_pos]
        } else {
            ty
        };
        // Look up the type - try direct lookup first, then search for qualified versions
        let type_def_lookup = self.type_defs.get(base_type_name).or_else(|| {
            let suffix = format!(".{}", base_type_name);
            self.type_defs.iter()
                .find(|(k, _)| k.ends_with(&suffix))
                .map(|(_, v)| v)
        });
        match type_def_lookup {
            Some(td) => {
                if td.reactive {
                    return true; // Reactive types have runtime intrinsic methods
                }
                match &td.body {
                    TypeBody::Record(fields) => {
                        // If the type HAS the field, suppress (HM false positive)
                        fields.iter().any(|f| f.name.node == field)
                    }
                    TypeBody::Variant(variants) => {
                        // Only suppress for single-constructor variants with the field
                        if variants.len() == 1 {
                            if let VariantFields::Named(fields) = &variants[0].fields {
                                fields.iter().any(|f| f.name.node == field)
                            } else {
                                false
                            }
                        } else {
                            false // Multi-constructor: never suppress
                        }
                    }
                    _ => true, // Alias/Empty type - suppress
                }
            }
            None => {
                // Type not in registry - use structural Type when available
                if let Some(ref resolved) = resolved_type {
                    use nostos_types::Type;
                    match resolved {
                        // Primitives can't have fields - report error
                        Type::Int | Type::Float | Type::Bool | Type::String | Type::Char
                        | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64
                        | Type::UInt8 | Type::UInt16 | Type::UInt32 | Type::UInt64
                        | Type::Float32 | Type::Float64 | Type::BigInt | Type::Decimal
                        | Type::Unit => false,
                        // Functions can't have fields - report error
                        Type::Function(_) => false,
                        // Collections can't have fields - UNLESS the field is an uppercase
                        // builtin namespace name used in chaining like val.Map.insert(k,v).
                        // In that case suppress so codegen can handle the pattern.
                        Type::List(_) | Type::Map(_, _) | Type::Set(_) => {
                            // Suppress if field is a known builtin namespace (Map, Set, String, etc.)
                            field.chars().next().is_some_and(|c| c.is_uppercase())
                                && BUILTIN_METHODS.keys().any(|(base, _)| *base == field)
                        }
                        // Tuples: check if field index is in bounds
                        Type::Tuple(elems) => {
                            field.parse::<usize>().map_or(true, |idx| idx < elems.len())
                        }
                        // Unknown/other types - suppress (may be valid)
                        _ => true,
                    }
                } else {
                    // String fallback for when resolved_type is not available
                    let primitives = ["Int", "Float", "Bool", "String", "Char",
                        "Int8", "Int16", "Int32", "Int64",
                        "UInt8", "UInt16", "UInt32", "UInt64",
                        "Float32", "Float64", "BigInt", "Decimal"];
                    let is_tuple_type = ty.starts_with('(') && ty.contains(',');
                    let is_tuple_oob = is_tuple_type && {
                        let mut depth = 0;
                        let mut count = 1usize;
                        for c in ty.chars() {
                            match c {
                                '(' | '[' => depth += 1,
                                ')' | ']' => depth -= 1,
                                ',' if depth == 1 => count += 1,
                                _ => {}
                            }
                        }
                        field.parse::<usize>().map_or(true, |idx| idx >= count)
                    };
                    let is_function_type = ty.contains("->") && !is_tuple_type;
                    let is_no_field_type = ty == "Unit" || ty == "Function" || ty == "Record";
                    let is_collection_type = ty.starts_with("Map[")
                        || ty.starts_with("Set[")
                        || ty.starts_with("List[");
                    // When field is an uppercase builtin namespace (e.g., "Map" in val.Map.insert()),
                    // suppress so codegen can handle the chained module-qualified UFCS pattern.
                    let is_namespace_sugar = field.chars().next().is_some_and(|c| c.is_uppercase())
                        && BUILTIN_METHODS.keys().any(|(base, _)| *base == field);
                    !(primitives.contains(&ty) || is_function_type || is_tuple_oob
                        || is_no_field_type || (is_collection_type && !is_namespace_sugar))
                }
            }
        }
    }

    /// Convert a TypeError to a CompileError, using richer error types when available.
    pub(super) fn convert_type_error(&self, e: nostos_types::TypeError, error_span: Span) -> CompileError {
        use nostos_types::TypeError;

        match e {
            TypeError::ArgumentTypeMismatch { function_name, arg_index, expected, found } => {
                // Try to get the function definition span for secondary label
                // Functions are stored with signature suffixes (e.g., "add/Int,Int"),
                // so we search for any function that starts with the base name
                let prefix = format!("{}/", function_name);
                let definition_span = self.functions.iter()
                    .find(|(k, _)| k.starts_with(&prefix) || *k == &function_name)
                    .and_then(|(_, f)| f.source_span)
                    .map(|(start, end)| Span::new(start, end));

                CompileError::ArgumentTypeMismatch {
                    arg_index,
                    expected,
                    found,
                    span: error_span,
                    definition_span,
                    function_name,
                }
            }
            // For all other errors, use the generic TypeError
            other => CompileError::TypeError {
                message: other.to_string(),
                span: error_span,
            }
        }
    }

    // NOTE: is_type_variable_only_error has been removed. Type error filtering now
    // happens in type_check_fn via TypeError::should_suppress(), which operates on
    // the actual Type enum values instead of parsing error message strings.

    /// Check if a function definition is recursive (calls itself)
    pub(super) fn is_recursive_fn(def: &FnDef) -> bool {
        let fn_name = &def.name.node;
        for clause in &def.clauses {
            if Self::expr_contains_call(&clause.body, fn_name) {
                return true;
            }
        }
        false
    }

    /// Check if an expression contains a call to the given function name
    pub(super) fn expr_contains_call(expr: &Expr, fn_name: &str) -> bool {
        match expr {
            Expr::Call(callee, _type_args, args, _) => {
                // Check if this is a direct call to fn_name
                if let Expr::Var(ident) = callee.as_ref() {
                    if ident.node == fn_name {
                        return true;
                    }
                }
                // Check callee and all argument expressions
                if Self::expr_contains_call(callee, fn_name) {
                    return true;
                }
                args.iter().any(|a| Self::expr_contains_call(Self::call_arg_expr(a), fn_name))
            }
            Expr::BinOp(lhs, _, rhs, _) => {
                Self::expr_contains_call(lhs, fn_name) ||
                Self::expr_contains_call(rhs, fn_name)
            }
            Expr::UnaryOp(_, e, _) => Self::expr_contains_call(e, fn_name),
            Expr::If(cond, then_br, else_br, _) => {
                Self::expr_contains_call(cond, fn_name) ||
                Self::expr_contains_call(then_br, fn_name) ||
                Self::expr_contains_call(else_br, fn_name)
            }
            Expr::Match(scrutinee, arms, _) => {
                if Self::expr_contains_call(scrutinee, fn_name) {
                    return true;
                }
                arms.iter().any(|arm| Self::expr_contains_call(&arm.body, fn_name))
            }
            Expr::Block(stmts, _) => {
                for stmt in stmts {
                    match stmt {
                        Stmt::Let(binding) => {
                            if Self::expr_contains_call(&binding.value, fn_name) {
                                return true;
                            }
                        }
                        Stmt::Expr(e) => {
                            if Self::expr_contains_call(e, fn_name) {
                                return true;
                            }
                        }
                        Stmt::Assign(_, e, _) => {
                            if Self::expr_contains_call(e, fn_name) {
                                return true;
                            }
                        }
                        Stmt::LocalFnDef(fn_def) => {
                            if fn_def.clauses.iter().any(|c| Self::expr_contains_call(&c.body, fn_name)) {
                                return true;
                            }
                        }
                    }
                }
                false
            }
            Expr::Lambda(_, body, _) => Self::expr_contains_call(body, fn_name),
            Expr::Try(body, arms, finally, _) => {
                Self::expr_contains_call(body, fn_name) ||
                arms.iter().any(|arm| Self::expr_contains_call(&arm.body, fn_name)) ||
                finally.as_ref().map(|f| Self::expr_contains_call(f, fn_name)).unwrap_or(false)
            }
            Expr::String(string_lit, _) => {
                // Check string interpolation parts
                match string_lit {
                    StringLit::Interpolated(parts) => parts.iter().any(|p| {
                        match p {
                            StringPart::Expr(e) => Self::expr_contains_call(e, fn_name),
                            _ => false,
                        }
                    }),
                    StringLit::Plain(_) => false,
                }
            }
            Expr::Tuple(elems, _) => elems.iter().any(|e| Self::expr_contains_call(e, fn_name)),
            Expr::List(elems, _, _) => elems.iter().any(|e| Self::expr_contains_call(e, fn_name)),
            Expr::MethodCall(receiver, _, args, _) => {
                Self::expr_contains_call(receiver, fn_name) ||
                args.iter().any(|a| Self::expr_contains_call(Self::call_arg_expr(a), fn_name))
            }
            Expr::FieldAccess(e, _, _) => Self::expr_contains_call(e, fn_name),
            Expr::Index(e, idx, _) => {
                Self::expr_contains_call(e, fn_name) ||
                Self::expr_contains_call(idx, fn_name)
            }
            _ => false, // Literals and other terminal expressions
        }
    }

    /// Check if a function definition calls any function that has untyped parameters.
    /// This is used to defer type errors for functions that depend on not-yet-inferred functions.
    pub(super) fn calls_function_with_untyped_params(&self, def: &FnDef) -> bool {
        for clause in &def.clauses {
            if self.expr_calls_function_with_untyped_params(&clause.body) {
                return true;
            }
        }
        false
    }

    /// Check if an expression calls any function with untyped params.
    pub(super) fn expr_calls_function_with_untyped_params(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Call(func, _type_args, args, _) => {
                // Extract function name - handle both Var and FieldAccess (module.function)
                let called_name = match func.as_ref() {
                    Expr::Var(ident) => Some(ident.node.clone()),
                    Expr::FieldAccess(base, field, _) => {
                        // Check for module.function pattern
                        if let Expr::Var(base_ident) = base.as_ref() {
                            Some(format!("{}.{}", base_ident.node, field.node))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                if let Some(name) = called_name {
                    // Look up the function to see if it has untyped params or overloads
                    // Collect unique signatures to detect true overloads
                    let mut seen_signatures: std::collections::HashSet<String> = std::collections::HashSet::new();
                    let mut has_untyped = false;

                    for (fn_name, fn_val) in &self.functions {
                        let base_name = fn_name.split('/').next().unwrap_or(fn_name);
                        if base_name == &name || fn_name == &name {
                            // Extract signature part (after /)
                            let signature = fn_name.split('/').nth(1).unwrap_or("");
                            seen_signatures.insert(signature.to_string());

                            // Check if any param type is "?" or "_" (untyped)
                            // OR a type variable (single lowercase letter like "a", "b", etc.)
                            // Type variables indicate polymorphic functions whose types
                            // are inferred at each call site.
                            // Only skip this check if function has a fully inferred signature
                            // AND all param_types are concrete (not "?" or "_" or type variables)
                            if fn_val.param_types.iter().any(|t| {
                                t == "?" || t == "_" ||
                                // Single lowercase letter = type variable (polymorphic)
                                (t.len() == 1 && t.chars().next().map(|c| c.is_ascii_lowercase()).unwrap_or(false))
                            }) {
                                has_untyped = true;
                            }
                        }
                    }

                    // Also check fn_asts for pending function definitions (not in self.functions yet)
                    for fn_name in self.fn_asts.keys() {
                        let base_name = fn_name.split('/').next().unwrap_or(fn_name);
                        if base_name == &name {
                            let signature = fn_name.split('/').nth(1).unwrap_or("");
                            seen_signatures.insert(signature.to_string());
                        }
                    }

                    // If function has multiple distinct overloads (different signatures), defer type checking
                    // because we can't know which overload to use until later
                    if seen_signatures.len() > 1 {
                        return true;
                    }

                    if has_untyped {
                        return true;
                    }
                }
                // Recursively check arguments
                args.iter().any(|a| self.expr_calls_function_with_untyped_params(Self::call_arg_expr(a))) ||
                self.expr_calls_function_with_untyped_params(func)
            }
            Expr::BinOp(left, _, right, _) => {
                self.expr_calls_function_with_untyped_params(left) ||
                self.expr_calls_function_with_untyped_params(right)
            }
            Expr::UnaryOp(_, e, _) => self.expr_calls_function_with_untyped_params(e),
            Expr::If(cond, then_branch, else_branch, _) => {
                self.expr_calls_function_with_untyped_params(cond) ||
                self.expr_calls_function_with_untyped_params(then_branch) ||
                self.expr_calls_function_with_untyped_params(else_branch)
            }
            Expr::Match(e, arms, _) => {
                self.expr_calls_function_with_untyped_params(e) ||
                arms.iter().any(|arm| self.expr_calls_function_with_untyped_params(&arm.body))
            }
            Expr::Block(stmts, _) => {
                stmts.iter().any(|stmt| match stmt {
                    Stmt::Let(binding) => self.expr_calls_function_with_untyped_params(&binding.value),
                    Stmt::Expr(e) => self.expr_calls_function_with_untyped_params(e),
                    Stmt::Assign(_, e, _) => self.expr_calls_function_with_untyped_params(e),
                    Stmt::LocalFnDef(fn_def) => fn_def.clauses.iter().any(|c| self.expr_calls_function_with_untyped_params(&c.body)),
                })
            }
            Expr::Lambda(_, body, _) => self.expr_calls_function_with_untyped_params(body),
            Expr::Try(body, arms, finally, _) => {
                self.expr_calls_function_with_untyped_params(body) ||
                arms.iter().any(|arm| self.expr_calls_function_with_untyped_params(&arm.body)) ||
                finally.as_ref().map(|f| self.expr_calls_function_with_untyped_params(f)).unwrap_or(false)
            }
            Expr::Tuple(elems, _) | Expr::List(elems, _, _) => {
                elems.iter().any(|e| self.expr_calls_function_with_untyped_params(e))
            }
            Expr::MethodCall(receiver, _, args, _) => {
                self.expr_calls_function_with_untyped_params(receiver) ||
                args.iter().any(|a| self.expr_calls_function_with_untyped_params(Self::call_arg_expr(a)))
            }
            Expr::FieldAccess(e, _, _) => self.expr_calls_function_with_untyped_params(e),
            Expr::Index(e, idx, _) => {
                self.expr_calls_function_with_untyped_params(e) ||
                self.expr_calls_function_with_untyped_params(idx)
            }
            _ => false,
        }
    }

    /// Collect all type variable IDs in order of first appearance.
    pub(super) fn collect_type_vars(&self, ty: &nostos_types::Type, vars: &mut Vec<u32>) {
        match ty {
            nostos_types::Type::Var(id) => {
                if !vars.contains(id) {
                    vars.push(*id);
                }
            }
            nostos_types::Type::Tuple(elems) => {
                for e in elems {
                    self.collect_type_vars(e, vars);
                }
            }
            nostos_types::Type::List(elem) | nostos_types::Type::Array(elem)
            | nostos_types::Type::Set(elem) | nostos_types::Type::IO(elem) => {
                self.collect_type_vars(elem, vars);
            }
            nostos_types::Type::Map(k, v) => {
                self.collect_type_vars(k, vars);
                self.collect_type_vars(v, vars);
            }
            nostos_types::Type::Function(f) => {
                for p in &f.params {
                    self.collect_type_vars(p, vars);
                }
                self.collect_type_vars(&f.ret, vars);
            }
            nostos_types::Type::Named { args, .. } => {
                for a in args {
                    self.collect_type_vars(a, vars);
                }
            }
            nostos_types::Type::Record(rec) => {
                for (_, t, _) in &rec.fields {
                    self.collect_type_vars(t, vars);
                }
            }
            _ => {}
        }
    }

    /// Collect all TypeParam names from a type, in order of first appearance.
    pub(super) fn collect_type_param_names(&self, ty: &nostos_types::Type, names: &mut Vec<String>) {
        match ty {
            nostos_types::Type::TypeParam(name) => {
                if !names.contains(name) {
                    names.push(name.clone());
                }
            }
            nostos_types::Type::Tuple(elems) => {
                for e in elems {
                    self.collect_type_param_names(e, names);
                }
            }
            nostos_types::Type::List(elem) | nostos_types::Type::Array(elem)
            | nostos_types::Type::Set(elem) | nostos_types::Type::IO(elem) => {
                self.collect_type_param_names(elem, names);
            }
            nostos_types::Type::Map(k, v) => {
                self.collect_type_param_names(k, names);
                self.collect_type_param_names(v, names);
            }
            nostos_types::Type::Function(f) => {
                for p in &f.params {
                    self.collect_type_param_names(p, names);
                }
                self.collect_type_param_names(&f.ret, names);
            }
            nostos_types::Type::Named { args, .. } => {
                for a in args {
                    self.collect_type_param_names(a, names);
                }
            }
            _ => {}
        }
    }

    /// Collect single-char lowercase Named type names that are type parameters from annotations.
    /// When a function has `p: Pair[a, b]` and `a`/`b` are not in current_type_params,
    /// HM inference stores them as `Named("a", [])` / `Named("b", [])`. We need to know
    /// these letters to avoid collisions when assigning letters to Var IDs in signatures.
    pub(super) fn collect_named_type_param_letters(&self, ty: &nostos_types::Type, letters: &mut HashSet<char>) {
        match ty {
            nostos_types::Type::Named { name, args } => {
                // A Named type with no args and a single lowercase letter name
                // is a type parameter from an annotation (e.g., Named("a", []))
                if args.is_empty() && name.len() == 1 {
                    let ch = name.chars().next().unwrap();
                    if ch.is_ascii_lowercase() {
                        letters.insert(ch);
                    }
                }
                for a in args {
                    self.collect_named_type_param_letters(a, letters);
                }
            }
            nostos_types::Type::Tuple(elems) => {
                for e in elems {
                    self.collect_named_type_param_letters(e, letters);
                }
            }
            nostos_types::Type::List(elem) | nostos_types::Type::Array(elem)
            | nostos_types::Type::Set(elem) | nostos_types::Type::IO(elem) => {
                self.collect_named_type_param_letters(elem, letters);
            }
            nostos_types::Type::Map(k, v) => {
                self.collect_named_type_param_letters(k, letters);
                self.collect_named_type_param_letters(v, letters);
            }
            nostos_types::Type::Function(f) => {
                for p in &f.params {
                    self.collect_named_type_param_letters(p, letters);
                }
                self.collect_named_type_param_letters(&f.ret, letters);
            }
            nostos_types::Type::Record(rec) => {
                for (_, t, _) in &rec.fields {
                    self.collect_named_type_param_letters(t, letters);
                }
            }
            _ => {}
        }
    }

    /// Format a type using both Var and TypeParam mappings to normalized letters.
    pub(super) fn format_type_normalized_both(&self, ty: &nostos_types::Type, var_map: &HashMap<u32, char>, tp_map: &HashMap<String, char>) -> String {
        match ty {
            nostos_types::Type::Var(id) => {
                if let Some(&c) = var_map.get(id) {
                    c.to_string()
                } else {
                    format!("?{}", id)
                }
            }
            nostos_types::Type::TypeParam(name) => {
                if let Some(&c) = tp_map.get(name) {
                    c.to_string()
                } else {
                    name.clone()
                }
            }
            nostos_types::Type::List(elem) => format!("List[{}]", self.format_type_normalized_both(elem, var_map, tp_map)),
            nostos_types::Type::Array(elem) => format!("Array[{}]", self.format_type_normalized_both(elem, var_map, tp_map)),
            nostos_types::Type::Set(elem) => format!("Set[{}]", self.format_type_normalized_both(elem, var_map, tp_map)),
            nostos_types::Type::Map(k, v) => format!("Map[{}, {}]",
                self.format_type_normalized_both(k, var_map, tp_map),
                self.format_type_normalized_both(v, var_map, tp_map)),
            nostos_types::Type::Tuple(elems) => {
                let parts: Vec<String> = elems.iter()
                    .map(|e| self.format_type_normalized_both(e, var_map, tp_map))
                    .collect();
                format!("({})", parts.join(", "))
            }
            nostos_types::Type::Function(f) => {
                let params: Vec<String> = f.params.iter()
                    .map(|p| self.format_type_normalized_both(p, var_map, tp_map))
                    .collect();
                let ret = self.format_type_normalized_both(&f.ret, var_map, tp_map);
                // Wrap entire function type in outer parentheses so it's a single unit
                // when used as a parameter in another function signature
                if params.is_empty() {
                    format!("(() -> {})", ret)
                } else {
                    format!("(({}) -> {})", params.join(", "), ret)
                }
            }
            nostos_types::Type::Named { name, args } => {
                // Strip stdlib prefix for readability, but keep user module prefixes
                // so A.Point and B.Point are distinguishable in error messages
                let display_name = if name.starts_with("stdlib.") {
                    name.rsplit('.').next().unwrap_or(name)
                } else {
                    name.as_str()
                };
                if args.is_empty() {
                    display_name.to_string()
                } else {
                    let type_args: Vec<String> = args.iter()
                        .map(|a| self.format_type_normalized_both(a, var_map, tp_map))
                        .collect();
                    format!("{}[{}]", display_name, type_args.join(", "))
                }
            }
            nostos_types::Type::IO(inner) => format!("IO[{}]", self.format_type_normalized_both(inner, var_map, tp_map)),
            _ => ty.display(),
        }
    }

    /// Format a type for use in function name suffix (for overload resolution).
    /// E.g., "String", "List", "_" for type variables.
    pub(super) fn format_type_for_suffix(&self, ty: &nostos_types::Type) -> String {
        match ty {
            nostos_types::Type::Var(_) | nostos_types::Type::TypeParam(_) => "_".to_string(),
            nostos_types::Type::Int | nostos_types::Type::Int64 => "Int".to_string(),
            nostos_types::Type::Int8 => "Int8".to_string(),
            nostos_types::Type::Int16 => "Int16".to_string(),
            nostos_types::Type::Int32 => "Int32".to_string(),
            nostos_types::Type::UInt8 => "UInt8".to_string(),
            nostos_types::Type::UInt16 => "UInt16".to_string(),
            nostos_types::Type::UInt32 => "UInt32".to_string(),
            nostos_types::Type::UInt64 => "UInt64".to_string(),
            nostos_types::Type::Float | nostos_types::Type::Float64 => "Float".to_string(),
            nostos_types::Type::Float32 => "Float32".to_string(),
            nostos_types::Type::BigInt => "BigInt".to_string(),
            nostos_types::Type::Decimal => "Decimal".to_string(),
            nostos_types::Type::Bool => "Bool".to_string(),
            nostos_types::Type::Char => "Char".to_string(),
            nostos_types::Type::String => "String".to_string(),
            nostos_types::Type::Unit => "Unit".to_string(),
            nostos_types::Type::Never => "Never".to_string(),
            nostos_types::Type::Pid => "Pid".to_string(),
            nostos_types::Type::Ref => "Ref".to_string(),
            nostos_types::Type::List(_) => "List".to_string(),
            nostos_types::Type::Array(_) => "Array".to_string(),
            nostos_types::Type::Set(_) => "Set".to_string(),
            nostos_types::Type::Map(_, _) => "Map".to_string(),
            nostos_types::Type::Tuple(_) => "Tuple".to_string(),
            nostos_types::Type::Function(_) => "Fn".to_string(),
            nostos_types::Type::Named { name, .. } => name.clone(),
            nostos_types::Type::Variant(vt) => vt.name.clone(),
            nostos_types::Type::Record(_) => "Record".to_string(),
            nostos_types::Type::IO(_) => "IO".to_string(),
        }
    }

    /// Format a type with normalized type variable names.
    pub(super) fn format_type_normalized(&self, ty: &nostos_types::Type, var_map: &HashMap<u32, char>) -> String {
        match ty {
            nostos_types::Type::Var(id) => {
                var_map.get(id).map(|c| c.to_string()).unwrap_or_else(|| format!("?{}", id))
            }
            nostos_types::Type::Int => "Int".to_string(),
            nostos_types::Type::Int8 => "Int8".to_string(),
            nostos_types::Type::Int16 => "Int16".to_string(),
            nostos_types::Type::Int32 => "Int32".to_string(),
            nostos_types::Type::Int64 => "Int64".to_string(),
            nostos_types::Type::UInt8 => "UInt8".to_string(),
            nostos_types::Type::UInt16 => "UInt16".to_string(),
            nostos_types::Type::UInt32 => "UInt32".to_string(),
            nostos_types::Type::UInt64 => "UInt64".to_string(),
            nostos_types::Type::Float => "Float".to_string(),
            nostos_types::Type::Float32 => "Float32".to_string(),
            nostos_types::Type::Float64 => "Float64".to_string(),
            nostos_types::Type::BigInt => "BigInt".to_string(),
            nostos_types::Type::Decimal => "Decimal".to_string(),
            nostos_types::Type::Bool => "Bool".to_string(),
            nostos_types::Type::Char => "Char".to_string(),
            nostos_types::Type::String => "String".to_string(),
            nostos_types::Type::Unit => "()".to_string(),
            nostos_types::Type::Never => "Never".to_string(),
            nostos_types::Type::Pid => "Pid".to_string(),
            nostos_types::Type::Ref => "Ref".to_string(),
            nostos_types::Type::TypeParam(name) => name.clone(),
            nostos_types::Type::Tuple(elems) => {
                let inner: Vec<String> = elems.iter()
                    .map(|t| self.format_type_normalized(t, var_map))
                    .collect();
                format!("({})", inner.join(", "))
            }
            nostos_types::Type::List(elem) => {
                format!("List[{}]", self.format_type_normalized(elem, var_map))
            }
            nostos_types::Type::Array(elem) => {
                format!("Array[{}]", self.format_type_normalized(elem, var_map))
            }
            nostos_types::Type::Set(elem) => {
                format!("Set[{}]", self.format_type_normalized(elem, var_map))
            }
            nostos_types::Type::Map(k, v) => {
                format!("Map[{}, {}]",
                    self.format_type_normalized(k, var_map),
                    self.format_type_normalized(v, var_map))
            }
            nostos_types::Type::Function(f) => {
                let params: Vec<String> = f.params.iter()
                    .map(|t| self.format_type_normalized(t, var_map))
                    .collect();
                let ret = self.format_type_normalized(&f.ret, var_map);
                // Wrap entire function type in parentheses so it's a single unit
                // when used as a parameter in another function signature
                if params.is_empty() {
                    format!("(() -> {})", ret)
                } else {
                    format!("(({}) -> {})", params.join(", "), ret)
                }
            }
            nostos_types::Type::Named { name, args } => {
                if args.is_empty() {
                    name.clone()
                } else {
                    let args_str: Vec<String> = args.iter()
                        .map(|t| self.format_type_normalized(t, var_map))
                        .collect();
                    format!("{}[{}]", name, args_str.join(", "))
                }
            }
            nostos_types::Type::Record(rec) => {
                if let Some(name) = &rec.name {
                    name.clone()
                } else {
                    let fields: Vec<String> = rec.fields.iter()
                        .map(|(n, t, _)| format!("{}: {}", n, self.format_type_normalized(t, var_map)))
                        .collect();
                    format!("{{{}}}", fields.join(", "))
                }
            }
            nostos_types::Type::Variant(v) => v.name.clone(),
            nostos_types::Type::IO(inner) => {
                format!("IO[{}]", self.format_type_normalized(inner, var_map))
            }
        }
    }

    /// Format a resolved type to a simple string for signature building.
    /// Used when building corrected signatures for functions with merged type params.
    pub(super) fn format_resolved_type_simple(&self, ty: &nostos_types::Type) -> String {
        // Delegate to format_type_normalized with empty var_map.
        // Unresolved Vars will show as "_" (wildcard).
        let empty_map: HashMap<u32, char> = HashMap::new();
        let result = self.format_type_normalized(ty, &empty_map);
        // Replace ?N patterns with "_" for cleaner signatures
        if result.starts_with('?') {
            "_".to_string()
        } else {
            result
        }
    }

    /// Convert a type name string to a nostos_types::Type.
    /// Handles parameterized types like "List[Int]" and "Map[String, Int]".
    /// Convert a compile-time constant value to its corresponding type.
    /// Used to register constants in the HM inference environment.
    pub(super) fn mvar_init_value_to_type(&self, value: &MvarInitValue) -> nostos_types::Type {
        match value {
            MvarInitValue::Unit => nostos_types::Type::Unit,
            MvarInitValue::Bool(_) => nostos_types::Type::Bool,
            MvarInitValue::Int(_) => nostos_types::Type::Int,
            MvarInitValue::Int8(_) => nostos_types::Type::Int8,
            MvarInitValue::Int16(_) => nostos_types::Type::Int16,
            MvarInitValue::Int32(_) => nostos_types::Type::Int32,
            MvarInitValue::UInt8(_) => nostos_types::Type::UInt8,
            MvarInitValue::UInt16(_) => nostos_types::Type::UInt16,
            MvarInitValue::UInt32(_) => nostos_types::Type::UInt32,
            MvarInitValue::UInt64(_) => nostos_types::Type::UInt64,
            MvarInitValue::BigInt(_) => nostos_types::Type::BigInt,
            MvarInitValue::Float(_) => nostos_types::Type::Float,
            MvarInitValue::Float32(_) => nostos_types::Type::Float32,
            MvarInitValue::Decimal(_) => nostos_types::Type::Decimal,
            MvarInitValue::String(_) => nostos_types::Type::String,
            MvarInitValue::Char(_) => nostos_types::Type::Char,
            MvarInitValue::EmptyList => nostos_types::Type::List(Box::new(nostos_types::Type::Var(0))),
            MvarInitValue::IntList(_) => nostos_types::Type::List(Box::new(nostos_types::Type::Int)),
            MvarInitValue::FloatList(_) => nostos_types::Type::List(Box::new(nostos_types::Type::Float)),
            MvarInitValue::BoolList(_) => nostos_types::Type::List(Box::new(nostos_types::Type::Bool)),
            MvarInitValue::StringList(_) => nostos_types::Type::List(Box::new(nostos_types::Type::String)),
            MvarInitValue::Tuple(items) => {
                nostos_types::Type::Tuple(items.iter().map(|i| self.mvar_init_value_to_type(i)).collect())
            }
            MvarInitValue::List(items) => {
                if let Some(first) = items.first() {
                    nostos_types::Type::List(Box::new(self.mvar_init_value_to_type(first)))
                } else {
                    nostos_types::Type::List(Box::new(nostos_types::Type::Var(0)))
                }
            }
            MvarInitValue::Variant { type_name, .. } => {
                nostos_types::Type::Named { name: type_name.clone(), args: vec![] }
            }
            MvarInitValue::Record(type_name, _) => {
                // A variant constructor's value has the PARENT type
                // (`const level = Info` is a Level, not an "Info"), and a
                // record name resolves to its registered type key.
                let local = type_name.rsplit('.').next().unwrap_or(type_name);
                let mut names: Vec<_> = self.types.keys().collect();
                names.sort();
                let parent = names.iter().find_map(|ty| {
                    let info = self.types.get(*ty)?;
                    let ctors = match &info.kind {
                        TypeInfoKind::Variant { constructors } => constructors,
                        _ => return None,
                    };
                    if ctors.iter().any(|(c, _)| c == type_name || c == local) {
                        Some((*ty).clone())
                    } else {
                        None
                    }
                });
                let name = parent.unwrap_or_else(|| {
                    let resolved = self.resolve_name(type_name);
                    if self.types.contains_key(&resolved) { resolved } else { type_name.clone() }
                });
                nostos_types::Type::Named { name, args: vec![] }
            }
            MvarInitValue::EmptyMap => nostos_types::Type::Map(
                Box::new(nostos_types::Type::Var(0)),
                Box::new(nostos_types::Type::Var(0)),
            ),
            MvarInitValue::Map(entries) => {
                if let Some((k, v)) = entries.first() {
                    nostos_types::Type::Map(
                        Box::new(self.mvar_init_value_to_type(k)),
                        Box::new(self.mvar_init_value_to_type(v)),
                    )
                } else {
                    nostos_types::Type::Map(
                        Box::new(nostos_types::Type::Var(0)),
                        Box::new(nostos_types::Type::Var(0)),
                    )
                }
            }
        }
    }

    /// Convert Var IDs back to TypeParam names for type definition fields.
    /// When lowercase type params like `a`, `b` are used in type definitions,
    /// `type_name_to_type` converts them to Var(1), Var(2) etc. But for HM
    /// type definitions, they need to be TypeParam("a"), TypeParam("b") etc.
    pub(super) fn vars_to_type_params(ty: &nostos_types::Type, type_params: &[nostos_types::TypeParam]) -> nostos_types::Type {
        if type_params.is_empty() {
            return ty.clone();
        }
        // Build mapping: Var(id) -> TypeParam(name) for lowercase single-letter params
        let var_to_param: std::collections::HashMap<u32, String> = type_params.iter()
            .filter_map(|tp| {
                if tp.name.len() == 1 {
                    let ch = tp.name.chars().next().unwrap();
                    if ch.is_ascii_lowercase() {
                        let var_id = (ch as u32) - ('a' as u32) + 1;
                        return Some((var_id, tp.name.clone()));
                    }
                }
                None
            })
            .collect();
        if var_to_param.is_empty() {
            return ty.clone();
        }
        Self::replace_vars_with_params(ty, &var_to_param)
    }

    pub(super) fn replace_vars_with_params(ty: &nostos_types::Type, map: &std::collections::HashMap<u32, String>) -> nostos_types::Type {
        match ty {
            nostos_types::Type::Var(id) => {
                if let Some(name) = map.get(id) {
                    nostos_types::Type::TypeParam(name.clone())
                } else {
                    ty.clone()
                }
            }
            nostos_types::Type::List(inner) => {
                nostos_types::Type::List(Box::new(Self::replace_vars_with_params(inner, map)))
            }
            nostos_types::Type::Array(inner) => {
                nostos_types::Type::Array(Box::new(Self::replace_vars_with_params(inner, map)))
            }
            nostos_types::Type::Set(inner) => {
                nostos_types::Type::Set(Box::new(Self::replace_vars_with_params(inner, map)))
            }
            nostos_types::Type::IO(inner) => {
                nostos_types::Type::IO(Box::new(Self::replace_vars_with_params(inner, map)))
            }
            nostos_types::Type::Map(k, v) => {
                nostos_types::Type::Map(
                    Box::new(Self::replace_vars_with_params(k, map)),
                    Box::new(Self::replace_vars_with_params(v, map)),
                )
            }
            nostos_types::Type::Tuple(elems) => {
                nostos_types::Type::Tuple(elems.iter().map(|e| Self::replace_vars_with_params(e, map)).collect())
            }
            nostos_types::Type::Named { name, args } => {
                nostos_types::Type::Named {
                    name: name.clone(),
                    args: args.iter().map(|a| Self::replace_vars_with_params(a, map)).collect(),
                }
            }
            nostos_types::Type::Function(ft) => {
                nostos_types::Type::Function(nostos_types::FunctionType {
                    params: ft.params.iter().map(|p| Self::replace_vars_with_params(p, map)).collect(),
                    ret: Box::new(Self::replace_vars_with_params(&ft.ret, map)),
                    type_params: ft.type_params.clone(),
                    var_bounds: ft.var_bounds.clone(),
                    required_params: ft.required_params,
                })
            }
            _ => ty.clone(),
        }
    }
}
