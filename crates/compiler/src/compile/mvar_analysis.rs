//! Mvar access analysis: which mvars a function reads and writes, naked
//! reads, compare-and-set detection, and local-binding collection used to
//! separate locals from mvar references.

use super::*;

impl Compiler {
    pub(super) fn collect_mvar_access(&self, expr: &Expr, reads: &mut HashSet<String>, writes: &mut HashSet<String>) {
        match expr {
            Expr::Var(ident) => {
                let name = self.resolve_name(&ident.node);
                if self.mvars.contains_key(&name) {
                    reads.insert(name);
                }
            }
            // Binary operations
            Expr::BinOp(left, _, right, _) => {
                self.collect_mvar_access(left, reads, writes);
                self.collect_mvar_access(right, reads, writes);
            }
            // Unary operations
            Expr::UnaryOp(_, operand, _) => {
                self.collect_mvar_access(operand, reads, writes);
            }
            // If expression (else branch is not optional in this AST)
            Expr::If(cond, then_branch, else_branch, _) => {
                self.collect_mvar_access(cond, reads, writes);
                self.collect_mvar_access(then_branch, reads, writes);
                self.collect_mvar_access(else_branch, reads, writes);
            }
            // Block expression
            Expr::Block(stmts, _) => {
                for stmt in stmts {
                    self.collect_mvar_access_stmt(stmt, reads, writes);
                }
            }
            // Do block
            Expr::Do(do_stmts, _) => {
                for do_stmt in do_stmts {
                    match do_stmt {
                        DoStmt::Bind(_, expr) => self.collect_mvar_access(expr, reads, writes),
                        DoStmt::Expr(expr) => self.collect_mvar_access(expr, reads, writes),
                    }
                }
            }
            // Function call
            Expr::Call(func, _type_args, args, _) => {
                self.collect_mvar_access(func, reads, writes);
                for arg in args {
                    let expr = match arg {
                        CallArg::Positional(e) | CallArg::Named(_, e) => e,
                    };
                    self.collect_mvar_access(expr, reads, writes);
                }
            }
            // Method call
            Expr::MethodCall(receiver, _, args, _) => {
                self.collect_mvar_access(receiver, reads, writes);
                for arg in args {
                    let expr = match arg {
                        CallArg::Positional(e) | CallArg::Named(_, e) => e,
                    };
                    self.collect_mvar_access(expr, reads, writes);
                }
            }
            // Field access
            Expr::FieldAccess(obj, _, _) => {
                self.collect_mvar_access(obj, reads, writes);
            }
            // Index access
            Expr::Index(obj, idx, _) => {
                self.collect_mvar_access(obj, reads, writes);
                self.collect_mvar_access(idx, reads, writes);
            }
            // List literal
            Expr::List(items, spread, _) => {
                for item in items {
                    self.collect_mvar_access(item, reads, writes);
                }
                if let Some(spread_expr) = spread {
                    self.collect_mvar_access(spread_expr, reads, writes);
                }
            }
            // Tuple
            Expr::Tuple(items, _) => {
                for item in items {
                    self.collect_mvar_access(item, reads, writes);
                }
            }
            // Record literal
            Expr::Record(_, fields, _) => {
                for field in fields {
                    match field {
                        RecordField::Positional(expr) => self.collect_mvar_access(expr, reads, writes),
                        RecordField::Named(_, expr) => self.collect_mvar_access(expr, reads, writes),
                    }
                }
            }
            // Record update
            Expr::RecordUpdate(_, base, fields, _) => {
                self.collect_mvar_access(base, reads, writes);
                for field in fields {
                    match field {
                        RecordField::Positional(expr) => self.collect_mvar_access(expr, reads, writes),
                        RecordField::Named(_, expr) => self.collect_mvar_access(expr, reads, writes),
                    }
                }
            }
            // Match expression
            Expr::Match(scrutinee, arms, _) => {
                self.collect_mvar_access(scrutinee, reads, writes);
                for arm in arms {
                    if let Some(guard) = &arm.guard {
                        self.collect_mvar_access(guard, reads, writes);
                    }
                    self.collect_mvar_access(&arm.body, reads, writes);
                }
            }
            // Lambda
            Expr::Lambda(_, body, _) => {
                self.collect_mvar_access(body, reads, writes);
            }
            // Try-catch
            Expr::Try(try_expr, catch_arms, finally_expr, _) => {
                self.collect_mvar_access(try_expr, reads, writes);
                for arm in catch_arms {
                    if let Some(guard) = &arm.guard {
                        self.collect_mvar_access(guard, reads, writes);
                    }
                    self.collect_mvar_access(&arm.body, reads, writes);
                }
                if let Some(finally) = finally_expr {
                    self.collect_mvar_access(finally, reads, writes);
                }
            }
            // Spawn
            Expr::Spawn(_, func, args, _) => {
                self.collect_mvar_access(func, reads, writes);
                for arg in args {
                    self.collect_mvar_access(arg, reads, writes);
                }
            }
            // While loop
            Expr::While(cond, body, _) => {
                self.collect_mvar_access(cond, reads, writes);
                self.collect_mvar_access(body, reads, writes);
            }
            // For loop
            Expr::For(_, start, end, body, _) => {
                self.collect_mvar_access(start, reads, writes);
                self.collect_mvar_access(end, reads, writes);
                self.collect_mvar_access(body, reads, writes);
            }
            // Send
            Expr::Send(target, msg, _) => {
                self.collect_mvar_access(target, reads, writes);
                self.collect_mvar_access(msg, reads, writes);
            }
            // Receive
            Expr::Receive(arms, timeout, _) => {
                for arm in arms {
                    if let Some(guard) = &arm.guard {
                        self.collect_mvar_access(guard, reads, writes);
                    }
                    self.collect_mvar_access(&arm.body, reads, writes);
                }
                if let Some((timeout_expr, timeout_body)) = timeout {
                    self.collect_mvar_access(timeout_expr, reads, writes);
                    self.collect_mvar_access(timeout_body, reads, writes);
                }
            }
            // Break with optional value
            Expr::Break(value, _) => {
                if let Some(val) = value {
                    self.collect_mvar_access(val, reads, writes);
                }
            }
            // Return with optional value
            Expr::Return(value, _) => {
                if let Some(val) = value {
                    self.collect_mvar_access(val, reads, writes);
                }
            }
            // Map literal
            Expr::Map(pairs, _) => {
                for (key, value) in pairs {
                    self.collect_mvar_access(key, reads, writes);
                    self.collect_mvar_access(value, reads, writes);
                }
            }
            // Set literal
            Expr::Set(items, _) => {
                for item in items {
                    self.collect_mvar_access(item, reads, writes);
                }
            }
            // Try_ (simple try without catch)
            Expr::Try_(try_expr, _) => {
                self.collect_mvar_access(try_expr, reads, writes);
            }
            // Quote/Splice (macro-like)
            Expr::Quote(expr, _) => {
                self.collect_mvar_access(expr, reads, writes);
            }
            Expr::Splice(expr, _) => {
                self.collect_mvar_access(expr, reads, writes);
            }
            // TypeAscription - transparent, recurse into inner
            Expr::TypeAscription(expr, _, _) => {
                self.collect_mvar_access(expr, reads, writes);
            }
            // Literals and other expressions that don't contain mvar access
            Expr::Unit(_) | Expr::Bool(_, _) | Expr::Int(_, _) | Expr::Float(_, _)
            | Expr::String(_, _) | Expr::Char(_, _) | Expr::Wildcard(_) | Expr::Continue(_)
            | Expr::Int8(_, _) | Expr::Int16(_, _) | Expr::Int32(_, _)
            | Expr::UInt8(_, _) | Expr::UInt16(_, _) | Expr::UInt32(_, _) | Expr::UInt64(_, _)
            | Expr::Float32(_, _) | Expr::BigInt(_, _) | Expr::Decimal(_, _) => {}
        }
    }

    /// Collect mvar accesses from a statement.
    #[allow(dead_code)]
    pub(super) fn collect_mvar_access_stmt(&self, stmt: &Stmt, reads: &mut HashSet<String>, writes: &mut HashSet<String>) {
        match stmt {
            Stmt::Expr(expr) => {
                self.collect_mvar_access(expr, reads, writes);
            }
            Stmt::Let(binding) => {
                // Check if binding target is an mvar (for reassignment)
                if let Pattern::Var(ident) = &binding.pattern {
                    let name = self.resolve_name(&ident.node);
                    if self.mvars.contains_key(&name) {
                        writes.insert(name);
                    }
                }
                self.collect_mvar_access(&binding.value, reads, writes);
            }
            Stmt::Assign(target, value, _) => {
                if let AssignTarget::Var(ident) = target {
                    let name = self.resolve_name(&ident.node);
                    if self.mvars.contains_key(&name) {
                        writes.insert(name);
                    }
                }
                self.collect_mvar_access(value, reads, writes);
            }
            Stmt::LocalFnDef(fn_def) => {
                for clause in &fn_def.clauses {
                    self.collect_mvar_access(&clause.body, reads, writes);
                }
            }
        }
    }

    /// Analyze a function clause to find all mvar accesses.
    #[allow(dead_code)]
    pub(super) fn analyze_fn_clause_mvar_access(&self, clause: &FnClause) -> (HashSet<String>, HashSet<String>) {
        let mut reads = HashSet::new();
        let mut writes = HashSet::new();

        // Analyze guard if present
        if let Some(guard) = &clause.guard {
            self.collect_mvar_access(guard, &mut reads, &mut writes);
        }

        // Analyze body
        self.collect_mvar_access(&clause.body, &mut reads, &mut writes);

        (reads, writes)
    }

    /// Analyze all clauses of a function definition to find mvar accesses.
    #[allow(dead_code)]
    pub(super) fn analyze_fn_def_mvar_access(&self, def: &FnDef) -> (HashSet<String>, HashSet<String>) {
        let mut reads = HashSet::new();
        let mut writes = HashSet::new();

        for clause in &def.clauses {
            let (clause_reads, clause_writes) = self.analyze_fn_clause_mvar_access(clause);
            reads.extend(clause_reads);
            writes.extend(clause_writes);
        }

        (reads, writes)
    }

    /// Collect all mvar names referenced in an expression (for atomic update detection).
    pub(super) fn collect_mvar_refs(&self, expr: &Expr) -> std::collections::HashSet<String> {
        let mut refs = std::collections::HashSet::new();
        self.collect_mvar_refs_inner(expr, &mut refs);
        refs
    }

    /// Collect all mvar names WRITTEN in an expression (for nested write detection).
    /// This detects patterns like `x = { x = 5; ... }` which would deadlock.
    pub(super) fn collect_mvar_writes(&self, expr: &Expr) -> std::collections::HashSet<String> {
        let mut writes = std::collections::HashSet::new();
        self.collect_mvar_writes_inner(expr, &mut writes);
        writes
    }

    pub(super) fn collect_mvar_writes_inner(&self, expr: &Expr, writes: &mut std::collections::HashSet<String>) {
        match expr {
            Expr::Block(stmts, _) => {
                for stmt in stmts {
                    match stmt {
                        Stmt::Expr(e) => self.collect_mvar_writes_inner(e, writes),
                        Stmt::Let(binding) => {
                            // Check if this is an mvar assignment (not a new local binding)
                            if let Pattern::Var(ident) = &binding.pattern {
                                if self.locals.get(&ident.node).is_none() {
                                    let mvar_name = self.resolve_name(&ident.node);
                                    if self.mvars.contains_key(&mvar_name) {
                                        writes.insert(mvar_name);
                                    }
                                }
                            }
                            // Also recurse into the value expression
                            self.collect_mvar_writes_inner(&binding.value, writes);
                        }
                        Stmt::Assign(target, value, _) => {
                            // Check if target is an mvar
                            if let AssignTarget::Var(ident) = target {
                                if self.locals.get(&ident.node).is_none() {
                                    let mvar_name = self.resolve_name(&ident.node);
                                    if self.mvars.contains_key(&mvar_name) {
                                        writes.insert(mvar_name);
                                    }
                                }
                            }
                            self.collect_mvar_writes_inner(value, writes);
                        }
                        Stmt::LocalFnDef(fn_def) => { for c in &fn_def.clauses { self.collect_mvar_writes_inner(&c.body, writes); } }
                    }
                }
            }
            Expr::If(cond, then_branch, else_branch, _) => {
                self.collect_mvar_writes_inner(cond, writes);
                self.collect_mvar_writes_inner(then_branch, writes);
                self.collect_mvar_writes_inner(else_branch, writes);
            }
            Expr::Match(scrutinee, arms, _) => {
                self.collect_mvar_writes_inner(scrutinee, writes);
                for arm in arms {
                    self.collect_mvar_writes_inner(&arm.body, writes);
                }
            }
            Expr::BinOp(left, _, right, _) => {
                self.collect_mvar_writes_inner(left, writes);
                self.collect_mvar_writes_inner(right, writes);
            }
            Expr::UnaryOp(_, operand, _) => {
                self.collect_mvar_writes_inner(operand, writes);
            }
            Expr::Call(func, _type_args, args, _) => {
                self.collect_mvar_writes_inner(func, writes);
                for arg in args {
                    let expr = match arg {
                        CallArg::Positional(e) | CallArg::Named(_, e) => e,
                    };
                    self.collect_mvar_writes_inner(expr, writes);
                }
            }
            Expr::Tuple(elems, _) => {
                for e in elems {
                    self.collect_mvar_writes_inner(e, writes);
                }
            }
            Expr::List(elems, tail, _) => {
                for e in elems {
                    self.collect_mvar_writes_inner(e, writes);
                }
                if let Some(t) = tail {
                    self.collect_mvar_writes_inner(t, writes);
                }
            }
            Expr::Lambda(_, body, _) => {
                self.collect_mvar_writes_inner(body, writes);
            }
            _ => {}
        }
    }

    pub(super) fn collect_mvar_refs_inner(&self, expr: &Expr, refs: &mut std::collections::HashSet<String>) {
        match expr {
            Expr::Var(ident) => {
                let name = &ident.node;
                let resolved = self.resolve_name(name);
                if self.mvars.contains_key(&resolved) && !self.locals.contains_key(name) {
                    refs.insert(resolved);
                }
            }
            Expr::BinOp(left, _, right, _) => {
                self.collect_mvar_refs_inner(left, refs);
                self.collect_mvar_refs_inner(right, refs);
            }
            Expr::UnaryOp(_, operand, _) => {
                self.collect_mvar_refs_inner(operand, refs);
            }
            Expr::Call(func, _type_args, args, _) => {
                self.collect_mvar_refs_inner(func, refs);
                for arg in args {
                    let expr = match arg {
                        CallArg::Positional(e) | CallArg::Named(_, e) => e,
                    };
                    self.collect_mvar_refs_inner(expr, refs);
                }
            }
            Expr::If(cond, then_branch, else_branch, _) => {
                self.collect_mvar_refs_inner(cond, refs);
                self.collect_mvar_refs_inner(then_branch, refs);
                self.collect_mvar_refs_inner(else_branch, refs);
            }
            Expr::Block(stmts, _) => {
                for stmt in stmts {
                    match stmt {
                        Stmt::Expr(e) => self.collect_mvar_refs_inner(e, refs),
                        Stmt::Let(binding) => self.collect_mvar_refs_inner(&binding.value, refs),
                        Stmt::Assign(_, e, _) => self.collect_mvar_refs_inner(e, refs),
                        Stmt::LocalFnDef(fn_def) => { for c in &fn_def.clauses { self.collect_mvar_refs_inner(&c.body, refs); } }
                    }
                }
            }
            Expr::Tuple(elems, _) => {
                for e in elems {
                    self.collect_mvar_refs_inner(e, refs);
                }
            }
            Expr::List(elems, tail, _) => {
                for e in elems {
                    self.collect_mvar_refs_inner(e, refs);
                }
                if let Some(t) = tail {
                    self.collect_mvar_refs_inner(t, refs);
                }
            }
            Expr::Index(coll, idx, _) => {
                self.collect_mvar_refs_inner(coll, refs);
                self.collect_mvar_refs_inner(idx, refs);
            }
            Expr::FieldAccess(obj, _, _) => {
                self.collect_mvar_refs_inner(obj, refs);
            }
            Expr::MethodCall(obj, _, args, _) => {
                self.collect_mvar_refs_inner(obj, refs);
                for arg in args {
                    let expr = match arg {
                        CallArg::Positional(e) | CallArg::Named(_, e) => e,
                    };
                    self.collect_mvar_refs_inner(expr, refs);
                }
            }
            Expr::Lambda(_, body, _) => {
                self.collect_mvar_refs_inner(body, refs);
            }
            Expr::Match(scrutinee, arms, _) => {
                self.collect_mvar_refs_inner(scrutinee, refs);
                for arm in arms {
                    self.collect_mvar_refs_inner(&arm.body, refs);
                }
            }
            // Record construction/update: `c = Counter(n: c.n + 1)` must see
            // the read of c inside the field expressions, or the atomic
            // read-modify-write lock is silently skipped (lost updates).
            Expr::Record(_, fields, _) => {
                for field in fields {
                    match field {
                        RecordField::Positional(e) | RecordField::Named(_, e) => {
                            self.collect_mvar_refs_inner(e, refs);
                        }
                    }
                }
            }
            Expr::RecordUpdate(_, base, fields, _) => {
                self.collect_mvar_refs_inner(base, refs);
                for field in fields {
                    match field {
                        RecordField::Positional(e) | RecordField::Named(_, e) => {
                            self.collect_mvar_refs_inner(e, refs);
                        }
                    }
                }
            }
            Expr::Map(pairs, _) => {
                for (k, v) in pairs {
                    self.collect_mvar_refs_inner(k, refs);
                    self.collect_mvar_refs_inner(v, refs);
                }
            }
            Expr::Set(items, _) => {
                for e in items {
                    self.collect_mvar_refs_inner(e, refs);
                }
            }
            Expr::String(lit, _) => {
                if let nostos_syntax::ast::StringLit::Interpolated(parts) = lit {
                    for part in parts {
                        if let nostos_syntax::ast::StringPart::Expr(e) = part {
                            self.collect_mvar_refs_inner(e, refs);
                        }
                    }
                }
            }
            Expr::Try(try_expr, catch_arms, finally_expr, _) => {
                self.collect_mvar_refs_inner(try_expr, refs);
                for arm in catch_arms {
                    self.collect_mvar_refs_inner(&arm.body, refs);
                }
                if let Some(f) = finally_expr {
                    self.collect_mvar_refs_inner(f, refs);
                }
            }
            Expr::TypeAscription(e, _, _) => {
                self.collect_mvar_refs_inner(e, refs);
            }
            _ => {}
        }
    }

    /// Detect compare-and-set patterns: mvar read in a condition that guards a write to that mvar.
    /// Returns Some(mvar_name) if dangerous pattern found, None otherwise.
    pub(super) fn detect_compare_and_set_pattern(&self, expr: &Expr, fn_locals: &std::collections::HashSet<String>) -> Option<String> {
        match expr {
            Expr::If(cond, then_branch, else_branch, _) => {
                // Collect mvar reads in the condition
                let cond_reads = self.collect_mvar_refs_with_locals(cond, fn_locals);

                // Only collect NON-self-updating writes in branches.
                // Self-updating writes like `x = x + 1` are safe atomic operations even
                // when the condition reads x - no lock is needed because the write itself
                // re-reads the current value atomically.
                let then_writes = self.collect_non_self_updating_writes(then_branch, fn_locals);
                let else_writes = self.collect_non_self_updating_writes(else_branch, fn_locals);

                // Check if any mvar read in condition is NON-self-updated in a branch
                for mvar in &cond_reads {
                    if then_writes.contains(mvar) || else_writes.contains(mvar) {
                        return Some(mvar.clone());
                    }
                }

                // Recursively check branches
                if let Some(m) = self.detect_compare_and_set_pattern(then_branch, fn_locals) {
                    return Some(m);
                }
                if let Some(m) = self.detect_compare_and_set_pattern(else_branch, fn_locals) {
                    return Some(m);
                }
                // Also check condition for nested if/match
                self.detect_compare_and_set_pattern(cond, fn_locals)
            }
            Expr::Match(scrutinee, arms, _) => {
                // Collect mvar reads in the scrutinee
                let scrutinee_reads = self.collect_mvar_refs_with_locals(scrutinee, fn_locals);

                // Check each arm - only flag non-self-updating writes
                for arm in arms {
                    let arm_writes = self.collect_non_self_updating_writes(&arm.body, fn_locals);
                    for mvar in &scrutinee_reads {
                        if arm_writes.contains(mvar) {
                            return Some(mvar.clone());
                        }
                    }

                    // Recursively check arm body
                    if let Some(m) = self.detect_compare_and_set_pattern(&arm.body, fn_locals) {
                        return Some(m);
                    }
                }
                // Also check scrutinee for nested if/match
                self.detect_compare_and_set_pattern(scrutinee, fn_locals)
            }
            Expr::Block(stmts, _) => {
                for stmt in stmts {
                    match stmt {
                        Stmt::Expr(e) => {
                            if let Some(m) = self.detect_compare_and_set_pattern(e, fn_locals) {
                                return Some(m);
                            }
                        }
                        Stmt::Let(binding) => {
                            if let Some(m) = self.detect_compare_and_set_pattern(&binding.value, fn_locals) {
                                return Some(m);
                            }
                        }
                        Stmt::Assign(_, value, _) => {
                            if let Some(m) = self.detect_compare_and_set_pattern(value, fn_locals) {
                                return Some(m);
                            }
                        }
                        Stmt::LocalFnDef(fn_def) => {
                            for c in &fn_def.clauses {
                                if let Some(m) = self.detect_compare_and_set_pattern(&c.body, fn_locals) {
                                    return Some(m);
                                }
                            }
                        }
                    }
                }
                None
            }
            Expr::Lambda(_, body, _) => {
                self.detect_compare_and_set_pattern(body, fn_locals)
            }
            _ => None,
        }
    }

    /// Collect mvar refs using fn_locals for pre-analysis (before self.locals is populated)
    pub(super) fn collect_mvar_refs_with_locals(&self, expr: &Expr, fn_locals: &std::collections::HashSet<String>) -> std::collections::HashSet<String> {
        let mut refs = std::collections::HashSet::new();
        self.collect_mvar_refs_with_locals_inner(expr, &mut refs, fn_locals);
        refs
    }

    pub(super) fn collect_mvar_refs_with_locals_inner(&self, expr: &Expr, refs: &mut std::collections::HashSet<String>, fn_locals: &std::collections::HashSet<String>) {
        match expr {
            Expr::Var(ident) => {
                let name = &ident.node;
                if fn_locals.contains(name) {
                    return;
                }
                let resolved = self.resolve_name(name);
                if self.mvars.contains_key(&resolved) {
                    refs.insert(resolved);
                }
            }
            Expr::BinOp(left, _, right, _) => {
                self.collect_mvar_refs_with_locals_inner(left, refs, fn_locals);
                self.collect_mvar_refs_with_locals_inner(right, refs, fn_locals);
            }
            Expr::UnaryOp(_, operand, _) => {
                self.collect_mvar_refs_with_locals_inner(operand, refs, fn_locals);
            }
            Expr::Call(func, _type_args, args, _) => {
                self.collect_mvar_refs_with_locals_inner(func, refs, fn_locals);
                for arg in args {
                    let expr = match arg {
                        CallArg::Positional(e) | CallArg::Named(_, e) => e,
                    };
                    self.collect_mvar_refs_with_locals_inner(expr, refs, fn_locals);
                }
            }
            Expr::If(cond, then_branch, else_branch, _) => {
                self.collect_mvar_refs_with_locals_inner(cond, refs, fn_locals);
                self.collect_mvar_refs_with_locals_inner(then_branch, refs, fn_locals);
                self.collect_mvar_refs_with_locals_inner(else_branch, refs, fn_locals);
            }
            Expr::Block(stmts, _) => {
                for stmt in stmts {
                    match stmt {
                        Stmt::Expr(e) => self.collect_mvar_refs_with_locals_inner(e, refs, fn_locals),
                        Stmt::Let(binding) => self.collect_mvar_refs_with_locals_inner(&binding.value, refs, fn_locals),
                        Stmt::Assign(_, e, _) => self.collect_mvar_refs_with_locals_inner(e, refs, fn_locals),
                        Stmt::LocalFnDef(fn_def) => { for c in &fn_def.clauses { self.collect_mvar_refs_with_locals_inner(&c.body, refs, fn_locals); } }
                    }
                }
            }
            Expr::Tuple(elems, _) => {
                for e in elems {
                    self.collect_mvar_refs_with_locals_inner(e, refs, fn_locals);
                }
            }
            Expr::List(elems, tail, _) => {
                for e in elems {
                    self.collect_mvar_refs_with_locals_inner(e, refs, fn_locals);
                }
                if let Some(t) = tail {
                    self.collect_mvar_refs_with_locals_inner(t, refs, fn_locals);
                }
            }
            Expr::Index(coll, idx, _) => {
                self.collect_mvar_refs_with_locals_inner(coll, refs, fn_locals);
                self.collect_mvar_refs_with_locals_inner(idx, refs, fn_locals);
            }
            Expr::FieldAccess(obj, _, _) => {
                self.collect_mvar_refs_with_locals_inner(obj, refs, fn_locals);
            }
            Expr::MethodCall(obj, _, args, _) => {
                self.collect_mvar_refs_with_locals_inner(obj, refs, fn_locals);
                for arg in args {
                    let expr = match arg {
                        CallArg::Positional(e) | CallArg::Named(_, e) => e,
                    };
                    self.collect_mvar_refs_with_locals_inner(expr, refs, fn_locals);
                }
            }
            Expr::Lambda(_, body, _) => {
                self.collect_mvar_refs_with_locals_inner(body, refs, fn_locals);
            }
            Expr::Match(scrutinee, arms, _) => {
                self.collect_mvar_refs_with_locals_inner(scrutinee, refs, fn_locals);
                for arm in arms {
                    self.collect_mvar_refs_with_locals_inner(&arm.body, refs, fn_locals);
                }
            }
            _ => {}
        }
    }

    /// Collect mvar writes using fn_locals for pre-analysis
    pub(super) fn collect_mvar_writes_with_locals(&self, expr: &Expr, fn_locals: &std::collections::HashSet<String>) -> std::collections::HashSet<String> {
        let mut writes = std::collections::HashSet::new();
        self.collect_mvar_writes_with_locals_inner(expr, &mut writes, fn_locals);
        writes
    }

    pub(super) fn collect_mvar_writes_with_locals_inner(&self, expr: &Expr, writes: &mut std::collections::HashSet<String>, fn_locals: &std::collections::HashSet<String>) {
        match expr {
            Expr::Block(stmts, _) => {
                for stmt in stmts {
                    match stmt {
                        Stmt::Expr(e) => self.collect_mvar_writes_with_locals_inner(e, writes, fn_locals),
                        Stmt::Let(binding) => {
                            // Check if this is an mvar write
                            if let Pattern::Var(ident) = &binding.pattern {
                                if !fn_locals.contains(&ident.node) {
                                    let mvar_name = self.resolve_name(&ident.node);
                                    if self.mvars.contains_key(&mvar_name) {
                                        writes.insert(mvar_name);
                                    }
                                }
                            }
                            self.collect_mvar_writes_with_locals_inner(&binding.value, writes, fn_locals);
                        }
                        Stmt::Assign(target, value, _) => {
                            if let AssignTarget::Var(ident) = target {
                                if !fn_locals.contains(&ident.node) {
                                    let mvar_name = self.resolve_name(&ident.node);
                                    if self.mvars.contains_key(&mvar_name) {
                                        writes.insert(mvar_name);
                                    }
                                }
                            }
                            self.collect_mvar_writes_with_locals_inner(value, writes, fn_locals);
                        }
                        Stmt::LocalFnDef(fn_def) => { for c in &fn_def.clauses { self.collect_mvar_writes_with_locals_inner(&c.body, writes, fn_locals); } }
                    }
                }
            }
            Expr::If(cond, then_branch, else_branch, _) => {
                self.collect_mvar_writes_with_locals_inner(cond, writes, fn_locals);
                self.collect_mvar_writes_with_locals_inner(then_branch, writes, fn_locals);
                self.collect_mvar_writes_with_locals_inner(else_branch, writes, fn_locals);
            }
            Expr::Match(scrutinee, arms, _) => {
                self.collect_mvar_writes_with_locals_inner(scrutinee, writes, fn_locals);
                for arm in arms {
                    self.collect_mvar_writes_with_locals_inner(&arm.body, writes, fn_locals);
                }
            }
            Expr::Lambda(_, body, _) => {
                self.collect_mvar_writes_with_locals_inner(body, writes, fn_locals);
            }
            _ => {}
        }
    }

    /// Collect all local variable names bound in an expression (for pre-analysis).
    /// This includes let bindings, function parameters, and pattern bindings.
    pub(super) fn collect_local_bindings(&self, expr: &Expr) -> std::collections::HashSet<String> {
        let mut locals = std::collections::HashSet::new();
        self.collect_local_bindings_inner(expr, &mut locals);
        locals
    }

    pub(super) fn collect_local_bindings_inner(&self, expr: &Expr, locals: &mut std::collections::HashSet<String>) {
        match expr {
            Expr::Block(stmts, _) => {
                for stmt in stmts {
                    match stmt {
                        Stmt::Expr(e) => self.collect_local_bindings_inner(e, locals),
                        Stmt::Let(binding) => {
                            // Collect names from the pattern, but NOT if they're mvars
                            // (mvar assignments look like let bindings syntactically)
                            if let Pattern::Var(ident) = &binding.pattern {
                                let resolved = self.resolve_name(&ident.node);
                                if !self.mvars.contains_key(&resolved) {
                                    locals.insert(ident.node.clone());
                                }
                            } else {
                                // For complex patterns, collect all names
                                self.collect_pattern_names(&binding.pattern, locals);
                            }
                            self.collect_local_bindings_inner(&binding.value, locals);
                        }
                        Stmt::Assign(_, value, _) => {
                            self.collect_local_bindings_inner(value, locals);
                        }
                        Stmt::LocalFnDef(fn_def) => {
                            locals.insert(fn_def.name.node.clone());
                            for c in &fn_def.clauses { self.collect_local_bindings_inner(&c.body, locals); }
                        }
                    }
                }
            }
            Expr::If(cond, then_branch, else_branch, _) => {
                self.collect_local_bindings_inner(cond, locals);
                self.collect_local_bindings_inner(then_branch, locals);
                self.collect_local_bindings_inner(else_branch, locals);
            }
            Expr::Match(scrutinee, arms, _) => {
                self.collect_local_bindings_inner(scrutinee, locals);
                for arm in arms {
                    self.collect_pattern_names(&arm.pattern, locals);
                    self.collect_local_bindings_inner(&arm.body, locals);
                }
            }
            Expr::Lambda(params, body, _) => {
                for param in params {
                    self.collect_pattern_names(param, locals);
                }
                self.collect_local_bindings_inner(body, locals);
            }
            Expr::BinOp(left, _, right, _) => {
                self.collect_local_bindings_inner(left, locals);
                self.collect_local_bindings_inner(right, locals);
            }
            Expr::UnaryOp(_, operand, _) => {
                self.collect_local_bindings_inner(operand, locals);
            }
            Expr::Call(func, _type_args, args, _) => {
                self.collect_local_bindings_inner(func, locals);
                for arg in args {
                    let expr = match arg {
                        CallArg::Positional(e) | CallArg::Named(_, e) => e,
                    };
                    self.collect_local_bindings_inner(expr, locals);
                }
            }
            Expr::Tuple(elems, _) | Expr::List(elems, None, _) => {
                for e in elems {
                    self.collect_local_bindings_inner(e, locals);
                }
            }
            Expr::List(elems, Some(tail), _) => {
                for e in elems {
                    self.collect_local_bindings_inner(e, locals);
                }
                self.collect_local_bindings_inner(tail, locals);
            }
            _ => {}
        }
    }

    pub(super) fn collect_pattern_names(&self, pattern: &Pattern, locals: &mut std::collections::HashSet<String>) {
        match pattern {
            Pattern::Var(ident) => { locals.insert(ident.node.clone()); }
            Pattern::Tuple(pats, _) => {
                for p in pats { self.collect_pattern_names(p, locals); }
            }
            Pattern::Record(fields, _) => {
                for field in fields {
                    match field {
                        nostos_syntax::RecordPatternField::Punned(ident) => {
                            locals.insert(ident.node.clone());
                        }
                        nostos_syntax::RecordPatternField::Named(_, p) => {
                            self.collect_pattern_names(p, locals);
                        }
                        nostos_syntax::RecordPatternField::Rest(_) => {}
                    }
                }
            }
            Pattern::List(list_pat, _) => {
                match list_pat {
                    nostos_syntax::ListPattern::Empty => {}
                    nostos_syntax::ListPattern::Cons(pats, tail) => {
                        for p in pats { self.collect_pattern_names(p, locals); }
                        if let Some(t) = tail { self.collect_pattern_names(t, locals); }
                    }
                }
            }
            Pattern::Or(pats, _) => {
                for p in pats { self.collect_pattern_names(p, locals); }
            }
            Pattern::Variant(_, fields, _) => {
                match fields {
                    nostos_syntax::VariantPatternFields::Unit => {}
                    nostos_syntax::VariantPatternFields::Positional(pats) => {
                        for p in pats { self.collect_pattern_names(p, locals); }
                    }
                    nostos_syntax::VariantPatternFields::Named(named_fields) => {
                        for field in named_fields {
                            match field {
                                nostos_syntax::RecordPatternField::Punned(ident) => {
                                    locals.insert(ident.node.clone());
                                }
                                nostos_syntax::RecordPatternField::Named(_, p) => {
                                    self.collect_pattern_names(p, locals);
                                }
                                nostos_syntax::RecordPatternField::Rest(_) => {}
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Collect "non-self-updating" mvar writes - writes where RHS does NOT contain the mvar.
    /// These are dangerous because they might depend on a stale naked read.
    /// Example: `mvar = x + 1` where x was bound from a previous read of mvar.
    /// Safe pattern: `mvar = mvar + 1` (self-updating, RHS contains mvar)
    pub(super) fn collect_non_self_updating_writes(&self, expr: &Expr, fn_locals: &std::collections::HashSet<String>) -> std::collections::HashSet<String> {
        let mut writes = std::collections::HashSet::new();
        self.collect_non_self_updating_writes_inner(expr, &mut writes, fn_locals);
        writes
    }

    pub(super) fn collect_non_self_updating_writes_inner(&self, expr: &Expr, writes: &mut std::collections::HashSet<String>, fn_locals: &std::collections::HashSet<String>) {
        match expr {
            Expr::Block(stmts, _) => {
                for stmt in stmts {
                    match stmt {
                        Stmt::Expr(e) => self.collect_non_self_updating_writes_inner(e, writes, fn_locals),
                        Stmt::Let(binding) => {
                            // Check if this is an mvar assignment (not a local binding)
                            if let Pattern::Var(ident) = &binding.pattern {
                                // Skip if this is a local variable in this function
                                if !fn_locals.contains(&ident.node) && self.locals.get(&ident.node).is_none() {
                                    let mvar_name = self.resolve_name(&ident.node);
                                    if self.mvars.contains_key(&mvar_name) {
                                        // Check if RHS contains this mvar
                                        let refs_in_rhs = self.collect_mvar_refs(&binding.value);
                                        if !refs_in_rhs.contains(&mvar_name) {
                                            // RHS does NOT contain mvar - non-self-updating
                                            writes.insert(mvar_name);
                                        }
                                    }
                                }
                            }
                            // Also recurse into the value expression
                            self.collect_non_self_updating_writes_inner(&binding.value, writes, fn_locals);
                        }
                        Stmt::Assign(target, value, _) => {
                            // Check if target is an mvar
                            if let AssignTarget::Var(ident) = target {
                                // Skip if this is a local variable in this function
                                if !fn_locals.contains(&ident.node) && self.locals.get(&ident.node).is_none() {
                                    let mvar_name = self.resolve_name(&ident.node);
                                    if self.mvars.contains_key(&mvar_name) {
                                        // Check if RHS contains this mvar
                                        let refs_in_rhs = self.collect_mvar_refs(value);
                                        if !refs_in_rhs.contains(&mvar_name) {
                                            // RHS does NOT contain mvar - non-self-updating
                                            writes.insert(mvar_name);
                                        }
                                    }
                                }
                            }
                            self.collect_non_self_updating_writes_inner(value, writes, fn_locals);
                        }
                        Stmt::LocalFnDef(fn_def) => { for c in &fn_def.clauses { self.collect_non_self_updating_writes_inner(&c.body, writes, fn_locals); } }
                    }
                }
            }
            Expr::If(cond, then_branch, else_branch, _) => {
                self.collect_non_self_updating_writes_inner(cond, writes, fn_locals);
                self.collect_non_self_updating_writes_inner(then_branch, writes, fn_locals);
                self.collect_non_self_updating_writes_inner(else_branch, writes, fn_locals);
            }
            Expr::Match(scrutinee, arms, _) => {
                self.collect_non_self_updating_writes_inner(scrutinee, writes, fn_locals);
                for arm in arms {
                    self.collect_non_self_updating_writes_inner(&arm.body, writes, fn_locals);
                }
            }
            Expr::BinOp(left, _, right, _) => {
                self.collect_non_self_updating_writes_inner(left, writes, fn_locals);
                self.collect_non_self_updating_writes_inner(right, writes, fn_locals);
            }
            Expr::UnaryOp(_, operand, _) => {
                self.collect_non_self_updating_writes_inner(operand, writes, fn_locals);
            }
            Expr::Call(func, _type_args, args, _) => {
                self.collect_non_self_updating_writes_inner(func, writes, fn_locals);
                for arg in args {
                    let expr = match arg {
                        CallArg::Positional(e) | CallArg::Named(_, e) => e,
                    };
                    self.collect_non_self_updating_writes_inner(expr, writes, fn_locals);
                }
            }
            Expr::Tuple(elems, _) => {
                for e in elems {
                    self.collect_non_self_updating_writes_inner(e, writes, fn_locals);
                }
            }
            Expr::List(elems, tail, _) => {
                for e in elems {
                    self.collect_non_self_updating_writes_inner(e, writes, fn_locals);
                }
                if let Some(t) = tail {
                    self.collect_non_self_updating_writes_inner(t, writes, fn_locals);
                }
            }
            Expr::Lambda(_, body, _) => {
                self.collect_non_self_updating_writes_inner(body, writes, fn_locals);
            }
            _ => {}
        }
    }

    /// Collect "naked" mvar reads - reads that are NOT inside an atomic write to the same mvar.
    /// For `mvar = mvar + 1`, the read of mvar is NOT naked (it's part of an atomic update).
    /// For `x = mvar; mvar = x + 1`, the read of mvar IS naked (dangerous pattern).
    pub(super) fn collect_mvar_naked_reads(&self, expr: &Expr, fn_locals: &std::collections::HashSet<String>) -> std::collections::HashSet<String> {
        let mut naked_reads = std::collections::HashSet::new();
        self.collect_mvar_naked_reads_inner(expr, &mut naked_reads, None, fn_locals);
        naked_reads
    }

    pub(super) fn collect_mvar_naked_reads_inner(
        &self,
        expr: &Expr,
        naked_reads: &mut std::collections::HashSet<String>,
        in_assignment_to: Option<&str>,
        fn_locals: &std::collections::HashSet<String>,
    ) {
        match expr {
            Expr::Var(ident) => {
                let name = &ident.node;
                // Skip if this is a local variable in this function
                if fn_locals.contains(name) {
                    return;
                }
                let resolved = self.resolve_name(name);
                if self.mvars.contains_key(&resolved) && !self.locals.contains_key(name) {
                    // This is a read of an mvar.
                    // It's "naked" if we're NOT inside an assignment to this same mvar.
                    if in_assignment_to != Some(&resolved) {
                        naked_reads.insert(resolved);
                    }
                }
            }
            Expr::Block(stmts, _) => {
                for stmt in stmts {
                    match stmt {
                        Stmt::Expr(e) => self.collect_mvar_naked_reads_inner(e, naked_reads, None, fn_locals),
                        Stmt::Let(binding) => {
                            // Check if this is an mvar assignment (not a local binding)
                            if let Pattern::Var(ident) = &binding.pattern {
                                // Skip if this is a local variable in this function
                                if !fn_locals.contains(&ident.node) && self.locals.get(&ident.node).is_none() {
                                    let mvar_name = self.resolve_name(&ident.node);
                                    if self.mvars.contains_key(&mvar_name) {
                                        // This is `mvar = expr` - recurse with mvar as context
                                        self.collect_mvar_naked_reads_inner(
                                            &binding.value,
                                            naked_reads,
                                            Some(&mvar_name),
                                            fn_locals,
                                        );
                                        continue;
                                    }
                                }
                            }
                            // Not an mvar assignment, recurse normally
                            self.collect_mvar_naked_reads_inner(&binding.value, naked_reads, None, fn_locals);
                        }
                        Stmt::Assign(target, value, _) => {
                            // Check if target is an mvar
                            if let AssignTarget::Var(ident) = target {
                                // Skip if this is a local variable in this function
                                if !fn_locals.contains(&ident.node) && self.locals.get(&ident.node).is_none() {
                                    let mvar_name = self.resolve_name(&ident.node);
                                    if self.mvars.contains_key(&mvar_name) {
                                        // This is `mvar = expr` - recurse with mvar as context
                                        self.collect_mvar_naked_reads_inner(
                                            value,
                                            naked_reads,
                                            Some(&mvar_name),
                                            fn_locals,
                                        );
                                        continue;
                                    }
                                }
                            }
                            // Not an mvar assignment, recurse normally
                            self.collect_mvar_naked_reads_inner(value, naked_reads, None, fn_locals);
                        }
                        Stmt::LocalFnDef(fn_def) => { for c in &fn_def.clauses { self.collect_mvar_naked_reads_inner(&c.body, naked_reads, None, fn_locals); } }
                    }
                }
            }
            Expr::BinOp(left, _, right, _) => {
                self.collect_mvar_naked_reads_inner(left, naked_reads, in_assignment_to, fn_locals);
                self.collect_mvar_naked_reads_inner(right, naked_reads, in_assignment_to, fn_locals);
            }
            Expr::UnaryOp(_, operand, _) => {
                self.collect_mvar_naked_reads_inner(operand, naked_reads, in_assignment_to, fn_locals);
            }
            Expr::Call(func, _type_args, args, _) => {
                self.collect_mvar_naked_reads_inner(func, naked_reads, in_assignment_to, fn_locals);
                for arg in args {
                    let expr = match arg {
                        CallArg::Positional(e) | CallArg::Named(_, e) => e,
                    };
                    self.collect_mvar_naked_reads_inner(expr, naked_reads, in_assignment_to, fn_locals);
                }
            }
            Expr::If(cond, then_branch, else_branch, _) => {
                self.collect_mvar_naked_reads_inner(cond, naked_reads, in_assignment_to, fn_locals);
                self.collect_mvar_naked_reads_inner(then_branch, naked_reads, in_assignment_to, fn_locals);
                self.collect_mvar_naked_reads_inner(else_branch, naked_reads, in_assignment_to, fn_locals);
            }
            Expr::Tuple(elems, _) => {
                for e in elems {
                    self.collect_mvar_naked_reads_inner(e, naked_reads, in_assignment_to, fn_locals);
                }
            }
            Expr::List(elems, tail, _) => {
                for e in elems {
                    self.collect_mvar_naked_reads_inner(e, naked_reads, in_assignment_to, fn_locals);
                }
                if let Some(t) = tail {
                    self.collect_mvar_naked_reads_inner(t, naked_reads, in_assignment_to, fn_locals);
                }
            }
            Expr::Index(coll, idx, _) => {
                self.collect_mvar_naked_reads_inner(coll, naked_reads, in_assignment_to, fn_locals);
                self.collect_mvar_naked_reads_inner(idx, naked_reads, in_assignment_to, fn_locals);
            }
            Expr::FieldAccess(obj, _, _) => {
                self.collect_mvar_naked_reads_inner(obj, naked_reads, in_assignment_to, fn_locals);
            }
            Expr::MethodCall(obj, _, args, _) => {
                self.collect_mvar_naked_reads_inner(obj, naked_reads, in_assignment_to, fn_locals);
                for arg in args {
                    let expr = match arg {
                        CallArg::Positional(e) | CallArg::Named(_, e) => e,
                    };
                    self.collect_mvar_naked_reads_inner(expr, naked_reads, in_assignment_to, fn_locals);
                }
            }
            Expr::Lambda(_, body, _) => {
                // Lambda starts fresh context (not inside any assignment)
                self.collect_mvar_naked_reads_inner(body, naked_reads, None, fn_locals);
            }
            Expr::Match(scrutinee, arms, _) => {
                self.collect_mvar_naked_reads_inner(scrutinee, naked_reads, in_assignment_to, fn_locals);
                for arm in arms {
                    self.collect_mvar_naked_reads_inner(&arm.body, naked_reads, in_assignment_to, fn_locals);
                }
            }
            _ => {}
        }
    }
}
