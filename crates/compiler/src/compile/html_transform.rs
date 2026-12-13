//! Html(...)/Rhtml(...) scope transforms: resolving bare tag names to
//! their stdlib.html / stdlib.rhtml equivalents.

use super::*;

impl Compiler {
    /// HTML tag names and helper functions that should be resolved from stdlib.html
    /// when inside an Html(...) scope.
    pub(super) const HTML_SCOPED_NAMES: &'static [&'static str] = &[
        // Helpers
        "text", "raw", "el", "empty", "render",
        // Type constructors
        "Element", "Text", "Raw", "Empty",
        // Container tags (overloaded: tag(List[Html]) and tag(String))
        "div", "span", "p", "h1", "h2", "h3", "h4", "h5", "h6",
        "ul", "ol", "li", "table", "thead", "tbody", "tr", "th", "td",
        "form", "nav", "header", "footer", "section", "article", "aside",
        "headEl", "body", "button", "label",  // headEl avoids conflict with stdlib head()
        // Text-only tags
        "title", "strong", "em", "code", "pre", "small",
        // Self-closing tags
        "br", "hr", "img", "input", "meta", "linkTag",
        // Elements with required attrs (overloaded)
        "a",
    ];

    /// Transform an expression inside Html(...) to resolve bare HTML tag names
    /// to their qualified stdlib.html.* equivalents.
    /// IMPORTANT: Only transforms names that are being CALLED as functions, not variable references.
    pub(super) fn transform_html_expr(&self, expr: &Expr) -> Expr {
        match expr {
            // Transform function calls where the function is a bare HTML tag name
            // e.g., div([...]) -> stdlib.html.div([...])
            // But NOT: h2(title) where title is a variable -> h2(title) stays as-is for the arg
            Expr::Call(func, type_args, args, span) => {
                // Transform function if it's a bare HTML tag name
                let new_func = if let Expr::Var(ident) = func.as_ref() {
                    if Self::HTML_SCOPED_NAMES.contains(&ident.node.as_str()) {
                        // Transform `div` to `stdlib.html.div`
                        let fn_span = ident.span;
                        let stdlib_var = Expr::Var(Spanned::new("stdlib".to_string(), fn_span));
                        let html_access = Expr::FieldAccess(
                            Box::new(stdlib_var),
                            Spanned::new("html".to_string(), fn_span),
                            fn_span,
                        );
                        Expr::FieldAccess(
                            Box::new(html_access),
                            ident.clone(),
                            fn_span,
                        )
                    } else {
                        // Not an HTML tag, keep as-is
                        func.as_ref().clone()
                    }
                } else {
                    // Function is not a simple Var, recurse
                    self.transform_html_expr(func)
                };
                // Recursively transform arguments
                let new_args: Vec<CallArg> = args.iter().map(|a| {
                    match a {
                        CallArg::Positional(e) => CallArg::Positional(self.transform_html_expr(e)),
                        CallArg::Named(name, e) => CallArg::Named(name.clone(), self.transform_html_expr(e)),
                    }
                }).collect();
                Expr::Call(Box::new(new_func), type_args.clone(), new_args, *span)
            }

            // Bare variable references are NOT transformed - they might be local variables
            // e.g., h2(title) where title is a parameter stays as h2(title)
            Expr::Var(_) => expr.clone(),

            // Recursively transform method calls
            Expr::MethodCall(obj, method, args, span) => {
                let new_obj = self.transform_html_expr(obj);
                let new_args: Vec<CallArg> = args.iter().map(|a| {
                    match a {
                        CallArg::Positional(e) => CallArg::Positional(self.transform_html_expr(e)),
                        CallArg::Named(name, e) => CallArg::Named(name.clone(), self.transform_html_expr(e)),
                    }
                }).collect();
                Expr::MethodCall(Box::new(new_obj), method.clone(), new_args, *span)
            }

            // Transform if expressions
            Expr::If(cond, then_branch, else_branch, span) => {
                Expr::If(
                    Box::new(self.transform_html_expr(cond)),
                    Box::new(self.transform_html_expr(then_branch)),
                    Box::new(self.transform_html_expr(else_branch)),
                    *span,
                )
            }

            // Transform match expressions
            Expr::Match(scrutinee, arms, span) => {
                let new_scrutinee = self.transform_html_expr(scrutinee);
                let new_arms: Vec<MatchArm> = arms.iter().map(|arm| {
                    MatchArm {
                        pattern: arm.pattern.clone(),
                        guard: arm.guard.as_ref().map(|g| self.transform_html_expr(g)),
                        body: self.transform_html_expr(&arm.body),
                        span: arm.span,
                    }
                }).collect();
                Expr::Match(Box::new(new_scrutinee), new_arms, *span)
            }

            // Transform lists
            Expr::List(items, tail, span) => {
                let new_items: Vec<Expr> = items.iter().map(|i| self.transform_html_expr(i)).collect();
                let new_tail = tail.as_ref().map(|t| Box::new(self.transform_html_expr(t)));
                Expr::List(new_items, new_tail, *span)
            }

            // Transform tuples
            Expr::Tuple(items, span) => {
                let new_items: Vec<Expr> = items.iter().map(|i| self.transform_html_expr(i)).collect();
                Expr::Tuple(new_items, *span)
            }

            // Transform maps
            Expr::Map(pairs, span) => {
                let new_pairs: Vec<(Expr, Expr)> = pairs.iter().map(|(k, v)| {
                    (self.transform_html_expr(k), self.transform_html_expr(v))
                }).collect();
                Expr::Map(new_pairs, *span)
            }

            // Transform sets
            Expr::Set(items, span) => {
                let new_items: Vec<Expr> = items.iter().map(|i| self.transform_html_expr(i)).collect();
                Expr::Set(new_items, *span)
            }

            // Transform binary operations
            Expr::BinOp(left, op, right, span) => {
                Expr::BinOp(
                    Box::new(self.transform_html_expr(left)),
                    *op,
                    Box::new(self.transform_html_expr(right)),
                    *span,
                )
            }

            // Transform unary operations
            Expr::UnaryOp(op, operand, span) => {
                Expr::UnaryOp(*op, Box::new(self.transform_html_expr(operand)), *span)
            }

            // Transform lambdas
            Expr::Lambda(params, body, span) => {
                Expr::Lambda(params.clone(), Box::new(self.transform_html_expr(body)), *span)
            }

            // Transform blocks
            Expr::Block(stmts, span) => {
                let new_stmts: Vec<Stmt> = stmts.iter().map(|stmt| {
                    match stmt {
                        Stmt::Expr(e) => Stmt::Expr(self.transform_html_expr(e)),
                        Stmt::Let(binding) => Stmt::Let(Binding {
                            visibility: binding.visibility,
                            mutable: binding.mutable,
                            pattern: binding.pattern.clone(),
                            ty: binding.ty.clone(),
                            value: self.transform_html_expr(&binding.value),
                            span: binding.span,
                        }),
                        Stmt::Assign(target, val, s) => {
                            Stmt::Assign(target.clone(), self.transform_html_expr(val), *s)
                        }
                        Stmt::LocalFnDef(fn_def) => Stmt::LocalFnDef(fn_def.clone()),
                    }
                }).collect();
                Expr::Block(new_stmts, *span)
            }

            // Transform field access
            Expr::FieldAccess(obj, field, span) => {
                Expr::FieldAccess(Box::new(self.transform_html_expr(obj)), field.clone(), *span)
            }

            // Transform index access
            Expr::Index(obj, idx, span) => {
                Expr::Index(
                    Box::new(self.transform_html_expr(obj)),
                    Box::new(self.transform_html_expr(idx)),
                    *span,
                )
            }

            // Transform record construction
            Expr::Record(name, fields, span) => {
                let new_fields: Vec<RecordField> = fields.iter().map(|f| {
                    match f {
                        RecordField::Positional(e) => RecordField::Positional(self.transform_html_expr(e)),
                        RecordField::Named(n, e) => RecordField::Named(n.clone(), self.transform_html_expr(e)),
                    }
                }).collect();
                Expr::Record(name.clone(), new_fields, *span)
            }

            // Transform record update
            Expr::RecordUpdate(name, base, fields, span) => {
                let new_base = self.transform_html_expr(base);
                let new_fields: Vec<RecordField> = fields.iter().map(|f| {
                    match f {
                        RecordField::Positional(e) => RecordField::Positional(self.transform_html_expr(e)),
                        RecordField::Named(n, e) => RecordField::Named(n.clone(), self.transform_html_expr(e)),
                    }
                }).collect();
                Expr::RecordUpdate(name.clone(), Box::new(new_base), new_fields, *span)
            }

            // Transform try expressions
            Expr::Try(body, arms, finally, span) => {
                let new_body = self.transform_html_expr(body);
                let new_arms: Vec<MatchArm> = arms.iter().map(|arm| {
                    MatchArm {
                        pattern: arm.pattern.clone(),
                        guard: arm.guard.as_ref().map(|g| self.transform_html_expr(g)),
                        body: self.transform_html_expr(&arm.body),
                        span: arm.span,
                    }
                }).collect();
                let new_finally = finally.as_ref().map(|f| Box::new(self.transform_html_expr(f)));
                Expr::Try(Box::new(new_body), new_arms, new_finally, *span)
            }

            // Transform while loops
            Expr::While(cond, body, span) => {
                Expr::While(
                    Box::new(self.transform_html_expr(cond)),
                    Box::new(self.transform_html_expr(body)),
                    *span,
                )
            }

            // Transform for loops
            Expr::For(var, start, end, body, span) => {
                Expr::For(
                    var.clone(),
                    Box::new(self.transform_html_expr(start)),
                    Box::new(self.transform_html_expr(end)),
                    Box::new(self.transform_html_expr(body)),
                    *span,
                )
            }

            // Transform break with value
            Expr::Break(val, span) => {
                Expr::Break(val.as_ref().map(|v| Box::new(self.transform_html_expr(v))), *span)
            }

            // Transform return with value
            Expr::Return(val, span) => {
                Expr::Return(val.as_ref().map(|v| Box::new(self.transform_html_expr(v))), *span)
            }

            // Transform try? expressions
            Expr::Try_(inner, span) => {
                Expr::Try_(Box::new(self.transform_html_expr(inner)), *span)
            }

            // Transform send expressions
            Expr::Send(pid, msg, span) => {
                Expr::Send(
                    Box::new(self.transform_html_expr(pid)),
                    Box::new(self.transform_html_expr(msg)),
                    *span,
                )
            }

            // Transform spawn expressions
            Expr::Spawn(kind, func, args, span) => {
                let new_func = self.transform_html_expr(func);
                let new_args: Vec<Expr> = args.iter().map(|a| self.transform_html_expr(a)).collect();
                Expr::Spawn(*kind, Box::new(new_func), new_args, *span)
            }

            // Transform receive expressions
            Expr::Receive(arms, timeout, span) => {
                let new_arms: Vec<MatchArm> = arms.iter().map(|arm| {
                    MatchArm {
                        pattern: arm.pattern.clone(),
                        guard: arm.guard.as_ref().map(|g| self.transform_html_expr(g)),
                        body: self.transform_html_expr(&arm.body),
                        span: arm.span,
                    }
                }).collect();
                let new_timeout = timeout.as_ref().map(|(t, body)| {
                    (Box::new(self.transform_html_expr(t)), Box::new(self.transform_html_expr(body)))
                });
                Expr::Receive(new_arms, new_timeout, *span)
            }

            // Transform do blocks
            Expr::Do(stmts, span) => {
                let new_stmts: Vec<DoStmt> = stmts.iter().map(|stmt| {
                    match stmt {
                        DoStmt::Expr(e) => DoStmt::Expr(self.transform_html_expr(e)),
                        DoStmt::Bind(pat, e) => DoStmt::Bind(pat.clone(), self.transform_html_expr(e)),
                    }
                }).collect();
                Expr::Do(new_stmts, *span)
            }

            // Transform quote expressions
            Expr::Quote(inner, span) => {
                Expr::Quote(Box::new(self.transform_html_expr(inner)), *span)
            }

            // Transform splice expressions
            Expr::Splice(inner, span) => {
                Expr::Splice(Box::new(self.transform_html_expr(inner)), *span)
            }

            // Transform TypeAscription
            Expr::TypeAscription(inner, ty, span) => {
                Expr::TypeAscription(Box::new(self.transform_html_expr(inner)), ty.clone(), *span)
            }

            // Transform string interpolations
            Expr::String(lit, span) => {
                match lit {
                    StringLit::Plain(_) => expr.clone(),
                    StringLit::Interpolated(parts) => {
                        let new_parts: Vec<StringPart> = parts.iter().map(|p| {
                            match p {
                                StringPart::Lit(s) => StringPart::Lit(s.clone()),
                                StringPart::Expr(e) => StringPart::Expr(self.transform_html_expr(e)),
                            }
                        }).collect();
                        Expr::String(StringLit::Interpolated(new_parts), *span)
                    }
                }
            }

            // All other expressions pass through unchanged
            _ => expr.clone(),
        }
    }

    /// RHTML tag names and helper functions that should be resolved from stdlib.rhtml
    /// when inside an RHtml(...) scope.
    pub(super) const RHTML_SCOPED_NAMES: &'static [&'static str] = &[
        // Helpers
        "text", "raw", "el", "empty", "render", "component",
        // Type constructors
        "Element", "Text", "Raw", "Empty", "Component",
        // Container tags (overloaded: tag(List[RNode]) and tag(String))
        "div", "span", "p", "h1", "h2", "h3", "h4", "h5", "h6",
        "ul", "ol", "li", "table", "thead", "tbody", "tr", "th", "td",
        "form", "nav", "header", "footer", "section", "article", "aside",
        "headEl", "body", "button", "label", "html",
        // Text-only tags
        "title", "strong", "em", "code", "pre", "small",
        // Self-closing tags
        "br", "hr", "img", "input", "meta", "linkTag",
        // Elements with required attrs (overloaded)
        "a",
    ];

    /// Transform an expression inside RHtml(...) to resolve bare HTML tag names
    /// to their qualified stdlib.rhtml.* equivalents.
    /// IMPORTANT: Only transforms names that are being CALLED as functions, not variable references.
    pub(super) fn transform_rhtml_expr(&self, expr: &Expr) -> Expr {
        match expr {
            // Transform function calls where the function is a bare HTML tag name
            Expr::Call(func, type_args, args, span) => {
                let new_func = if let Expr::Var(ident) = func.as_ref() {
                    if Self::RHTML_SCOPED_NAMES.contains(&ident.node.as_str()) {
                        // Transform `div` to `stdlib.rhtml.div` using FieldAccess chain
                        // (same approach as HTML transform for consistent function resolution)
                        let fn_span = ident.span;
                        let stdlib_var = Expr::Var(Spanned::new("stdlib".to_string(), fn_span));
                        let rhtml_access = Expr::FieldAccess(
                            Box::new(stdlib_var),
                            Spanned::new("rhtml".to_string(), fn_span),
                            fn_span,
                        );
                        Expr::FieldAccess(
                            Box::new(rhtml_access),
                            ident.clone(),
                            fn_span,
                        )
                    } else {
                        func.as_ref().clone()
                    }
                } else {
                    self.transform_rhtml_expr(func)
                };
                let new_args: Vec<CallArg> = args.iter().map(|a| {
                    match a {
                        CallArg::Positional(e) => CallArg::Positional(self.transform_rhtml_expr(e)),
                        CallArg::Named(name, e) => CallArg::Named(name.clone(), self.transform_rhtml_expr(e)),
                    }
                }).collect();
                Expr::Call(Box::new(new_func), type_args.clone(), new_args, *span)
            }

            Expr::Var(_) => expr.clone(),

            Expr::MethodCall(obj, method, args, span) => {
                let new_obj = self.transform_rhtml_expr(obj);
                let new_args: Vec<CallArg> = args.iter().map(|a| {
                    match a {
                        CallArg::Positional(e) => CallArg::Positional(self.transform_rhtml_expr(e)),
                        CallArg::Named(name, e) => CallArg::Named(name.clone(), self.transform_rhtml_expr(e)),
                    }
                }).collect();
                Expr::MethodCall(Box::new(new_obj), method.clone(), new_args, *span)
            }

            Expr::If(cond, then_branch, else_branch, span) => {
                Expr::If(
                    Box::new(self.transform_rhtml_expr(cond)),
                    Box::new(self.transform_rhtml_expr(then_branch)),
                    Box::new(self.transform_rhtml_expr(else_branch)),
                    *span,
                )
            }

            Expr::Match(scrutinee, arms, span) => {
                let new_scrutinee = self.transform_rhtml_expr(scrutinee);
                let new_arms: Vec<MatchArm> = arms.iter().map(|arm| {
                    MatchArm {
                        pattern: arm.pattern.clone(),
                        guard: arm.guard.as_ref().map(|g| self.transform_rhtml_expr(g)),
                        body: self.transform_rhtml_expr(&arm.body),
                        span: arm.span,
                    }
                }).collect();
                Expr::Match(Box::new(new_scrutinee), new_arms, *span)
            }

            Expr::List(items, tail, span) => {
                let new_items: Vec<Expr> = items.iter().map(|i| self.transform_rhtml_expr(i)).collect();
                let new_tail = tail.as_ref().map(|t| Box::new(self.transform_rhtml_expr(t)));
                Expr::List(new_items, new_tail, *span)
            }

            Expr::Tuple(items, span) => {
                let new_items: Vec<Expr> = items.iter().map(|i| self.transform_rhtml_expr(i)).collect();
                Expr::Tuple(new_items, *span)
            }

            Expr::Map(pairs, span) => {
                let new_pairs: Vec<(Expr, Expr)> = pairs.iter().map(|(k, v)| {
                    (self.transform_rhtml_expr(k), self.transform_rhtml_expr(v))
                }).collect();
                Expr::Map(new_pairs, *span)
            }

            Expr::Set(items, span) => {
                let new_items: Vec<Expr> = items.iter().map(|i| self.transform_rhtml_expr(i)).collect();
                Expr::Set(new_items, *span)
            }

            Expr::BinOp(left, op, right, span) => {
                Expr::BinOp(
                    Box::new(self.transform_rhtml_expr(left)),
                    *op,
                    Box::new(self.transform_rhtml_expr(right)),
                    *span,
                )
            }

            Expr::UnaryOp(op, operand, span) => {
                Expr::UnaryOp(*op, Box::new(self.transform_rhtml_expr(operand)), *span)
            }

            Expr::Lambda(_params, _body, _span) => {
                // DO NOT transform lambda bodies - they contain user code, not HTML
                // The component function receives a lambda that returns RHtmlResult,
                // and the lambda body should be compiled normally (may call RHtml itself)
                expr.clone()
            }

            Expr::Block(stmts, span) => {
                let new_stmts: Vec<Stmt> = stmts.iter().map(|stmt| {
                    match stmt {
                        Stmt::Expr(e) => Stmt::Expr(self.transform_rhtml_expr(e)),
                        Stmt::Let(binding) => Stmt::Let(Binding {
                            visibility: binding.visibility,
                            mutable: binding.mutable,
                            pattern: binding.pattern.clone(),
                            ty: binding.ty.clone(),
                            value: self.transform_rhtml_expr(&binding.value),
                            span: binding.span,
                        }),
                        Stmt::Assign(target, val, s) => {
                            Stmt::Assign(target.clone(), self.transform_rhtml_expr(val), *s)
                        }
                        Stmt::LocalFnDef(fn_def) => Stmt::LocalFnDef(fn_def.clone()),
                    }
                }).collect();
                Expr::Block(new_stmts, *span)
            }

            Expr::FieldAccess(obj, field, span) => {
                Expr::FieldAccess(Box::new(self.transform_rhtml_expr(obj)), field.clone(), *span)
            }

            Expr::Index(obj, idx, span) => {
                Expr::Index(
                    Box::new(self.transform_rhtml_expr(obj)),
                    Box::new(self.transform_rhtml_expr(idx)),
                    *span,
                )
            }

            Expr::Record(name, fields, span) => {
                let new_fields: Vec<RecordField> = fields.iter().map(|f| {
                    match f {
                        RecordField::Positional(e) => RecordField::Positional(self.transform_rhtml_expr(e)),
                        RecordField::Named(n, e) => RecordField::Named(n.clone(), self.transform_rhtml_expr(e)),
                    }
                }).collect();
                Expr::Record(name.clone(), new_fields, *span)
            }

            Expr::RecordUpdate(name, base, fields, span) => {
                let new_base = self.transform_rhtml_expr(base);
                let new_fields: Vec<RecordField> = fields.iter().map(|f| {
                    match f {
                        RecordField::Positional(e) => RecordField::Positional(self.transform_rhtml_expr(e)),
                        RecordField::Named(n, e) => RecordField::Named(n.clone(), self.transform_rhtml_expr(e)),
                    }
                }).collect();
                Expr::RecordUpdate(name.clone(), Box::new(new_base), new_fields, *span)
            }

            Expr::String(lit, span) => {
                match lit {
                    StringLit::Plain(_) => expr.clone(),
                    StringLit::Interpolated(parts) => {
                        let new_parts: Vec<StringPart> = parts.iter().map(|p| {
                            match p {
                                StringPart::Lit(s) => StringPart::Lit(s.clone()),
                                StringPart::Expr(e) => StringPart::Expr(self.transform_rhtml_expr(e)),
                            }
                        }).collect();
                        Expr::String(StringLit::Interpolated(new_parts), *span)
                    }
                }
            }

            _ => expr.clone(),
        }
    }
}
