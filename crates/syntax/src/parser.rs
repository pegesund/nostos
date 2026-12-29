//! Parser for the Nostos programming language using chumsky.

use chumsky::prelude::*;

use crate::ast::*;
use crate::lexer::{Token, string_token_text, unescape_interpolated};

/// Parse error type
pub type ParseError<'a> = Simple<Token>;

/// Create an identifier from a token span.
fn make_ident(name: String, span: Span) -> Ident {
    Spanned::new(name, span)
}

/// Convert chumsky span to our Span
fn to_span(span: std::ops::Range<usize>) -> Span {
    Span::new(span.start, span.end)
}

/// Check if an expression looks like a type annotation rather than a default value.
/// Used to disambiguate `f(a: Int)` (type annotation) from `f(a: someValue)` (default value).
///
/// Type annotations recognized:
/// - Uppercase variable: `Int`, `String`, `MyType`
/// - Empty record/constructor: `Int`, `Maybe` (already covered by Var)
/// - List type: `[Int]`, `[String]` → Expr::List([Expr::Var("Int")], None, _)
/// - Generic type: `Map[K, V]`, `Option[T]` → Expr::Call(Var("Map"), [Var("K"),...], ...)
/// - Tuple type: `(Int, String)` → Expr::Tuple([...])
/// - Unit type: `()` → Expr::Unit
fn expr_looks_like_type(expr: &Expr) -> bool {
    match expr {
        // Simple type name: `Int`, `String`, `MyType` (uppercase) OR type variable like `a`, `b` (single lowercase letter)
        // Type variables are conventionally single lowercase letters (a, b, c, t, etc.).
        // This handles `inner(x: a) -> a = body` where `a` is a type param from the enclosing generic function.
        // Without this, `inner(x: a)` is mistakenly parsed as a default parameter `x = a`.
        Expr::Var(id) => {
            id.node.starts_with(|c: char| c.is_uppercase())
            || (id.node.len() == 1 && id.node.chars().next().map(|c| c.is_lowercase()).unwrap_or(false))
        },
        // Uppercase names parsed as Expr::Record with no fields: `Int`, `Maybe`, `List`
        // This happens for uppercase identifiers that the parser treats as record constructors.
        Expr::Record(id, fields, _) => fields.is_empty() && id.node.starts_with(|c: char| c.is_uppercase()),
        // List type: `[Int]`, `[String]` - a list with exactly one uppercase-type element and no tail
        Expr::List(elems, tail, _) => {
            tail.is_none() && elems.len() == 1 && expr_looks_like_type(&elems[0])
        }
        // Generic type: `List[Int]`, `Map[String, Int]`, `Option[Int]`
        // In expression context, `List[Int]` parses as Expr::Index(base, idx, ...)
        // `Map[String, Int]` parses as Expr::Index(base, List([String, Int], None, span))
        // Single-arg with tuple: `List[(Int, String)]` parses as Expr::Index(base, Tuple([Int, String]))
        // where base and idx may be Expr::Var OR Expr::Record (uppercase names parse as Records).
        // We detect this pattern: uppercase_name[type_expr] or uppercase_name[type1, type2, ...]
        Expr::Index(base, idx, _) => {
            let base_name = match base.as_ref() {
                Expr::Var(id) => Some(&id.node),
                Expr::Record(id, fields, _) if fields.is_empty() => Some(&id.node),
                _ => None,
            };
            if let Some(name) = base_name {
                if !name.starts_with(|c: char| c.is_uppercase()) {
                    return false;
                }
                // Multi-arg generics (e.g., Map[K, V]) are represented as List nodes,
                // single-arg are stored directly (including tuple args like (Int, String)).
                match idx.as_ref() {
                    Expr::List(elems, None, _) => elems.iter().all(expr_looks_like_type),
                    _ => expr_looks_like_type(idx),
                }
            } else {
                false
            }
        }
        // Generic type with type_args: f[Type](args) form (rarely used for types)
        Expr::Call(func, type_args, call_args, _) => {
            // If it's a call with type arguments (subscript form like Map[K,V])
            // and no regular call args, it's a generic type
            if !type_args.is_empty() && call_args.is_empty() {
                if let Expr::Var(id) = func.as_ref() {
                    return id.node.starts_with(|c: char| c.is_uppercase());
                }
            }
            false
        }
        // Tuple type: `(Int, String)`
        Expr::Tuple(elems, _) => !elems.is_empty() && elems.iter().all(expr_looks_like_type),
        // Unit type: `()`
        Expr::Unit(_) => true,
        _ => false,
    }
}

/// Convert an expression that looks like a type into a TypeExpr.
/// Used to preserve type annotations in local function definitions.
fn expr_to_type_expr(expr: &Expr) -> Option<TypeExpr> {
    match expr {
        Expr::Var(id) => Some(TypeExpr::Name(id.clone())),
        Expr::Record(id, fields, _) if fields.is_empty() => Some(TypeExpr::Name(id.clone())),
        // List type: [Int] → List[Int] (TypeExpr::Generic("List", [Int]))
        Expr::List(elems, tail, span) if tail.is_none() && elems.len() == 1 => {
            expr_to_type_expr(&elems[0]).map(|inner| {
                TypeExpr::Generic(
                    Spanned { node: "List".to_string(), span: *span },
                    vec![inner],
                )
            })
        }
        // Generic type: List[Int] → TypeExpr::Generic("List", [Int])
        // Multi-arg: Map[K, V] is encoded as Index(Map, List([K, V], None, span))
        // Single tuple arg: List[(Int, String)] is encoded as Index(List, Tuple([Int, String]))
        Expr::Index(base, idx, _span) => {
            let base_name = match base.as_ref() {
                Expr::Var(id) => Some(id.clone()),
                Expr::Record(id, fields, _) if fields.is_empty() => Some(id.clone()),
                _ => None,
            };
            if let Some(base_ident) = base_name {
                let args: Option<Vec<TypeExpr>> = match idx.as_ref() {
                    // Multi-arg generic (e.g., Map[K, V]): items stored as List node
                    Expr::List(elems, None, _) => elems.iter().map(expr_to_type_expr).collect(),
                    // Single type arg (including tuple types like (Int, String))
                    _ => expr_to_type_expr(idx).map(|t| vec![t]),
                };
                args.map(|a| TypeExpr::Generic(base_ident, a))
            } else {
                None
            }
        }
        Expr::Tuple(elems, _) if !elems.is_empty() => {
            let types: Option<Vec<TypeExpr>> = elems.iter().map(expr_to_type_expr).collect();
            types.map(TypeExpr::Tuple)
        }
        Expr::Unit(_) => Some(TypeExpr::Unit),
        _ => None,
    }
}

/// Build an else-branch expression from a chain of (expr, Option<assign_rhs>) pairs.
/// Handles chained `if cond then VAR = expr else if ... else VAR = expr` patterns.
/// Each pair represents an `else expr (= assign_rhs)?` that was parsed.
///
/// Examples:
///   [(x, Some(2))] → Block[x = 2]
///   [(if c then y, Some(e)), (z, Some(e2))] → if c then {y = e} else {z = e2}
fn build_else_chain_expr(chain: &[(Expr, Option<Expr>)]) -> Expr {
    if chain.is_empty() {
        return Expr::Unit(Span::new(0, 0));
    }

    let (ref else_expr, ref maybe_assign) = chain[0];
    let rest = &chain[1..];

    match maybe_assign {
        Some(assign_rhs) => {
            if let Expr::If(cond, then_branch, _default_else, if_span) = else_expr {
                // else if cond then VAR = assign_rhs (else ...)
                // Rewrite: if cond then { VAR = assign_rhs } else <rest>
                let new_then = make_assign_block(then_branch, assign_rhs);
                let new_else = if rest.is_empty() {
                    // Use default else (Unit)
                    Box::new(Expr::Unit(Span::new(if_span.end, if_span.end)))
                } else {
                    Box::new(build_else_chain_expr(rest))
                };
                Expr::If(cond.clone(), Box::new(new_then), new_else, *if_span)
            } else {
                // else VAR = assign_rhs → { VAR = assign_rhs }
                make_assign_block(else_expr, assign_rhs)
            }
        }
        None => {
            // No assignment on this else branch - it's a plain expression
            // (e.g., `else someExpr` or `else if cond then { ... } else { ... }`)
            else_expr.clone()
        }
    }
}

/// Create a Block expression wrapping an assignment: `{ lhs = rhs }`.
fn make_assign_block(lhs: &Expr, rhs: &Expr) -> Expr {
    let lhs_span = get_span(lhs);
    let rhs_span = get_span(rhs);
    let block_span = Span::new(lhs_span.start, rhs_span.end);

    let stmt = if let Some(pat) = expr_to_pattern(lhs.clone()) {
        Stmt::Let(Binding {
            visibility: Visibility::Private,
            mutable: false,
            pattern: pat,
            ty: None,
            value: rhs.clone(),
            span: block_span,
        })
    } else {
        let target = match lhs {
            Expr::FieldAccess(obj, field, _) => Some(AssignTarget::Field(obj.clone(), field.clone())),
            Expr::Index(coll, idx, _) => Some(AssignTarget::Index(coll.clone(), idx.clone())),
            Expr::Var(name) => Some(AssignTarget::Var(name.clone())),
            _ => None,
        };
        match target {
            Some(t) => Stmt::Assign(t, rhs.clone(), block_span),
            None => Stmt::Expr(lhs.clone()),
        }
    };
    Expr::Block(vec![stmt], block_span)
}

/// Convert an expression to a pattern (for when we parsed something as an expression
/// but it turned out to be a let binding with `=`).
fn expr_to_pattern(expr: Expr) -> Option<Pattern> {
    match expr {
        Expr::Var(id) => Some(Pattern::Var(id)),
        Expr::Int(n, span) => Some(Pattern::Int(n, span)),
        Expr::Float(f, span) => Some(Pattern::Float(f, span)),
        Expr::String(StringLit::Plain(s), span) => Some(Pattern::String(s, span)),
        Expr::Char(c, span) => Some(Pattern::Char(c, span)),
        Expr::Bool(b, span) => Some(Pattern::Bool(b, span)),
        Expr::Unit(span) => Some(Pattern::Unit(span)),
        Expr::Wildcard(span) => Some(Pattern::Wildcard(span)),
        // Negative integer literals: -1, -42, etc.
        Expr::UnaryOp(UnaryOp::Neg, inner, span) => {
            match *inner {
                Expr::Int(n, _) => Some(Pattern::Int(-n, span)),
                _ => None,
            }
        }
        Expr::Tuple(exprs, span) => {
            let pats: Option<Vec<Pattern>> = exprs.into_iter().map(expr_to_pattern).collect();
            pats.map(|p| Pattern::Tuple(p, span))
        }
        Expr::List(exprs, tail, span) => {
            let pats: Option<Vec<Pattern>> = exprs.into_iter().map(expr_to_pattern).collect();
            let tail_pat: Option<Option<Box<Pattern>>> = match tail {
                Some(t) => expr_to_pattern(*t).map(|p| Some(Box::new(p))),
                None => Some(None),
            };
            match (pats, tail_pat) {
                (Some(heads), Some(tail)) => {
                    if heads.is_empty() && tail.is_none() {
                        Some(Pattern::List(ListPattern::Empty, span))
                    } else {
                        Some(Pattern::List(ListPattern::Cons(heads, tail), span))
                    }
                }
                _ => None,
            }
        }
        Expr::Record(name, fields, span) => {
            // If there are no fields, this is a unit variant pattern: None, Circle, etc.
            if fields.is_empty() {
                return Some(Pattern::Variant(name, VariantPatternFields::Unit, span));
            }
            // Check if all fields are Named (e.g., from Point(x: a, y: b) in call arg context)
            let all_named = fields.iter().all(|f| matches!(f, RecordField::Named(_, _)));
            if all_named {
                let pat_fields: Option<Vec<RecordPatternField>> = fields
                    .into_iter()
                    .map(|f| match f {
                        RecordField::Named(field_ident, value_expr) => {
                            // If the value is Var with the same name, it's a pun: {x} means {x: x}
                            if let Expr::Var(ref var_name) = value_expr {
                                if var_name.node == field_ident.node {
                                    return Some(RecordPatternField::Punned(field_ident));
                                }
                            }
                            // Otherwise Named(ident, pattern)
                            expr_to_pattern(value_expr).map(|pat| RecordPatternField::Named(field_ident, pat))
                        }
                        _ => unreachable!(),
                    })
                    .collect();
                pat_fields.map(|pf| Pattern::Variant(name, VariantPatternFields::Named(pf), span))
            } else {
                // All positional fields
                let pat_fields: Option<Vec<Pattern>> = fields
                    .into_iter()
                    .map(|f| match f {
                        RecordField::Positional(e) => expr_to_pattern(e),
                        RecordField::Named(_, _) => None, // Mixed named/positional not supported
                    })
                    .collect();
                pat_fields.map(|pf| {
                    Pattern::Variant(name, VariantPatternFields::Positional(pf), span)
                })
            }
        }
        // Complex expressions (with operators, calls, etc.) cannot be patterns
        _ => None,
    }
}


/// Parser for visibility modifier.
/// Returns Public if `pub` keyword is present, Private otherwise.
fn visibility() -> impl Parser<Token, Visibility, Error = Simple<Token>> + Clone {
    just(Token::Pub)
        .or_not()
        .map(|pub_token| {
            if pub_token.is_some() {
                Visibility::Public
            } else {
                Visibility::Private
            }
        })
}

/// Parser for identifiers (lowercase).
fn ident() -> impl Parser<Token, Ident, Error = Simple<Token>> + Clone {
    filter_map(|span, tok| match tok {
        Token::LowerIdent(s) => Ok(make_ident(s, to_span(span))),
        Token::SelfKw => Ok(make_ident("self".to_string(), to_span(span))),
        // panic is a builtin function, not a reserved keyword
        Token::Panic => Ok(make_ident("panic".to_string(), to_span(span))),
        // 'to' is used as a separator in for-loops (for x = 1 to 10) but is not truly
        // reserved as an identifier - allow it as a variable/pattern name
        Token::To => Ok(make_ident("to".to_string(), to_span(span))),
        // 'from' is used in extern declarations (extern fn foo() -> T from "lib") but is not truly
        // reserved as an identifier - allow it as a variable/pattern name
        Token::From => Ok(make_ident("from".to_string(), to_span(span))),
        Token::Test | Token::Type | Token::Var | Token::Mvar | Token::If | Token::Then | Token::Else |
        Token::Match | Token::When | Token::Trait | Token::Module | Token::End |
        Token::Use | Token::Private | Token::Pub | Token::Try | Token::Catch |
        Token::Finally | Token::Do | Token::While | Token::For |
        Token::Break | Token::Continue | Token::Return | Token::Spawn | Token::SpawnLink |
        Token::SpawnMonitor | Token::Receive | Token::After |
        Token::Extern | Token::Quote | Token::Template =>
            Err(Simple::custom(span, format!("'{}' is a reserved keyword", tok))),
        _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
    })
}

/// Parser for type names (uppercase).
fn type_name() -> impl Parser<Token, Ident, Error = Simple<Token>> + Clone {
    filter_map(|span, tok| match tok {
        Token::UpperIdent(s) => Ok(make_ident(s, to_span(span))),
        Token::SelfType => Ok(make_ident("Self".to_string(), to_span(span))),
        _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
    })
}

/// Parser for qualified type names (e.g., Module.Type or just Type).
/// Supports dotted paths like M.Pt for module-qualified type annotations,
/// including lowercase module segments (zmoney.Money, a.b.Type): each
/// prefix segment is a lowercase identifier followed by a dot, and the
/// type path proper starts at the first uppercase segment.
fn qualified_type_name() -> impl Parser<Token, Ident, Error = Simple<Token>> + Clone {
    let lower_seg = filter_map(|span, tok| match tok {
        Token::LowerIdent(s) => Ok(make_ident(s, to_span(span))),
        _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
    });
    lower_seg
        .then_ignore(just(Token::Dot))
        .repeated()
        .then(type_name().then(
            just(Token::Dot)
                .ignore_then(type_name())
                .repeated(),
        ))
        .map_with_span(|(mods, (first, rest)), span| {
            if mods.is_empty() && rest.is_empty() {
                first
            } else {
                let mut name = String::new();
                for m in mods {
                    name.push_str(&m.node);
                    name.push('.');
                }
                name.push_str(&first.node);
                for part in rest {
                    name.push('.');
                    name.push_str(&part.node);
                }
                make_ident(name, to_span(span))
            }
        })
}

/// Parser for any identifier (lower or upper).
fn any_ident() -> impl Parser<Token, Ident, Error = Simple<Token>> + Clone {
    filter_map(|span, tok| match tok {
        Token::LowerIdent(s) => Ok(make_ident(s, to_span(span))),
        Token::UpperIdent(s) => Ok(make_ident(s, to_span(span))),
        Token::SelfKw => Ok(make_ident("self".to_string(), to_span(span))),
        Token::SelfType => Ok(make_ident("Self".to_string(), to_span(span))),
        // Soft keywords: `to` (for-loop separator) and `from` (extern decls)
        // are valid identifiers elsewhere, exactly as ident() treats them, so
        // method/field names like Set.from(...) parse.
        Token::To => Ok(make_ident("to".to_string(), to_span(span))),
        Token::From => Ok(make_ident("from".to_string(), to_span(span))),
        _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
    })
}

/// Parse a string into a StringLit, handling `${expr}` interpolation.
/// `base` is the byte offset of the string's content in the source file
/// (the token start plus the opening quote). Interpolation segments are
/// parsed standalone, so without rebasing every segment's spans would start
/// at 0 and collide across segments — two `${x.m()}` calls in one module
/// would share a span, corrupting span-keyed method-resolution tables. The
/// segment text is padded with `base + segment offset` blanks before
/// parsing, which the lexer skips, so token spans land at (near-)real file
/// positions.
fn parse_string_lit(s: &str, base: usize) -> StringLit {
    if !s.contains("${") {
        return StringLit::Plain(s.to_string());
    }

    // The lexer keeps such a string as it is in the source (see
    // string_token_content): a backslash escapes the next character in a
    // literal part, so only an unescaped `${` starts an interpolation.
    let mut parts: Vec<StringPart> = Vec::new();
    let mut lit_start = 0;
    let mut i = 0;
    while i < s.len() {
        let c = s[i..].chars().next().unwrap();
        if c == '\\' {
            i += 1 + s[i + 1..].chars().next().map_or(0, char::len_utf8);
            continue;
        }
        if c == '$' && s[i + 1..].starts_with('{') {
            let expr_start = i + 2;
            if let Some(end) = crate::lexer::interpolation_end(s, expr_start) {
                if i > lit_start {
                    parts.push(StringPart::Lit(unescape_interpolated(&s[lit_start..i])));
                }
                let expr_str = &s[expr_start..end];
                // Parse the expression at its position in the file.
                let padded = format!("{}{}", " ".repeat(base + expr_start), expr_str);
                match crate::parser::parse_expr(&padded) {
                    (Some(expr), errors) if errors.is_empty() => parts.push(StringPart::Expr(expr)),
                    // Couldn't parse, treat as literal
                    _ => parts.push(StringPart::Lit(format!("${{{}}}", expr_str))),
                }
                i = end + 1;
                lit_start = i;
                continue;
            }
        }
        i += c.len_utf8();
    }
    if lit_start < s.len() {
        parts.push(StringPart::Lit(unescape_interpolated(&s[lit_start..])));
    }

    if parts.is_empty() {
        StringLit::Plain(String::new())
    } else if parts.len() == 1 {
        if let StringPart::Lit(s) = &parts[0] {
            StringLit::Plain(s.clone())
        } else {
            StringLit::Interpolated(parts)
        }
    } else {
        StringLit::Interpolated(parts)
    }
}

/// Parser for type expressions.
fn type_expr() -> impl Parser<Token, TypeExpr, Error = Simple<Token>> + Clone {
    recursive(|ty| {
        // Unit type: ()
        let unit = just(Token::LParen)
            .then(just(Token::RParen))
            .map(|_| TypeExpr::Unit);

        let simple = qualified_type_name().map(TypeExpr::Name);

        // Lowercase type variable (e.g., `a` in `type Tree[a] = Leaf(a)`)
        let type_var = ident().map(TypeExpr::Name);

        let generic = qualified_type_name()
            .then(
                ty.clone()
                    .separated_by(just(Token::Comma))
                    .allow_trailing()
                    .delimited_by(just(Token::LBracket), just(Token::RBracket)),
            )
            .map(|(name, args)| TypeExpr::Generic(name, args));

        let record = ident()
            .then_ignore(just(Token::Colon))
            .then(ty.clone())
            .separated_by(just(Token::Comma))
            .allow_trailing()
            .delimited_by(just(Token::LBrace), just(Token::RBrace))
            .map(TypeExpr::Record);

        // Tuple type: (Int, String) - at least 2 elements
        let tuple = ty
            .clone()
            .separated_by(just(Token::Comma))
            .at_least(2)
            .delimited_by(just(Token::LParen), just(Token::RParen))
            .map(TypeExpr::Tuple);

        // List type shorthand: [Int] -> List[Int]
        let list_type = ty
            .clone()
            .delimited_by(just(Token::LBracket), just(Token::RBracket))
            .map(|inner| {
                let list_name = Spanned::new("List".to_string(), Span::default());
                TypeExpr::Generic(list_name, vec![inner])
            });

        let atom = choice((unit, generic, simple, type_var, record, tuple, list_type));

        // Function type: T -> U or (T, U) -> V
        let params = ty
            .clone()
            .separated_by(just(Token::Comma))
            .delimited_by(just(Token::LParen), just(Token::RParen))
            .or(atom.clone().map(|t| vec![t]));

        params
            .clone()
            .then(just(Token::RightArrow).ignore_then(ty.clone()).or_not())
            .map(|(params, ret)| {
                if let Some(ret) = ret {
                    TypeExpr::Function(params, Box::new(ret))
                } else if params.len() == 1 {
                    params.into_iter().next().unwrap()
                } else {
                    TypeExpr::Tuple(params)
                }
            })
    })
}

/// Parser for type expressions that must start with an uppercase type name or `(` (tuple).
/// Used in trait impl headers (`Type: Trait`) to prevent ambiguity with bindings.
/// Accepts: `TypeName`, `TypeName[T, U]`, qualified names like `mod.TypeName`,
/// tuple types `(T, U)`, and list types `[T]`.
/// Does NOT accept bare lowercase identifiers, preventing `x: Int = 5` from being
/// mistakenly parsed as a trait impl.
fn concrete_type_expr() -> impl Parser<Token, TypeExpr, Error = Simple<Token>> + Clone {
    recursive(|ty| {
        let generic = qualified_type_name()
            .then(
                ty.clone()
                    .separated_by(just(Token::Comma))
                    .allow_trailing()
                    .delimited_by(just(Token::LBracket), just(Token::RBracket)),
            )
            .map(|(name, args)| TypeExpr::Generic(name, args));

        let simple = qualified_type_name().map(TypeExpr::Name);

        // List type: [T]
        let list_type = ty.clone()
            .delimited_by(just(Token::LBracket), just(Token::RBracket))
            .map(|inner| {
                let list_name = Spanned::new("List".to_string(), Span::default());
                TypeExpr::Generic(list_name, vec![inner])
            });

        // Tuple type: (T, U, V) - starts with `(` so cannot be confused with a binding
        let tuple_type = ty.clone()
            .separated_by(just(Token::Comma))
            .at_least(1)
            .delimited_by(just(Token::LParen), just(Token::RParen))
            .map(|elems: Vec<TypeExpr>| {
                if elems.len() == 1 {
                    elems.into_iter().next().unwrap()
                } else {
                    TypeExpr::Tuple(elems)
                }
            });

        choice((generic, simple, list_type, tuple_type))
    })
}

/// Parser for patterns.
fn pattern() -> impl Parser<Token, Pattern, Error = Simple<Token>> + Clone {
    recursive(|pat| {
        let wildcard =
            just(Token::Underscore).map_with_span(|_, span| Pattern::Wildcard(to_span(span)));

        let var = ident().map(Pattern::Var);

        // Unit pattern: ()
        let unit = just(Token::LParen)
            .then(just(Token::RParen))
            .map_with_span(|_, span| Pattern::Unit(to_span(span)));

        // Integer patterns (including hex and binary and typed)
        let int = filter_map(|span, tok| match tok {
            Token::Int(n) => Ok(Pattern::Int(n, to_span(span))),
            Token::HexInt(n) => Ok(Pattern::Int(n, to_span(span))),
            Token::BinInt(n) => Ok(Pattern::Int(n, to_span(span))),
            Token::Int8(n) => Ok(Pattern::Int8(n, to_span(span))),
            Token::Int16(n) => Ok(Pattern::Int16(n, to_span(span))),
            Token::Int32(n) => Ok(Pattern::Int32(n, to_span(span))),
            Token::UInt8(n) => Ok(Pattern::UInt8(n, to_span(span))),
            Token::UInt16(n) => Ok(Pattern::UInt16(n, to_span(span))),
            Token::UInt32(n) => Ok(Pattern::UInt32(n, to_span(span))),
            Token::UInt64(n) => Ok(Pattern::UInt64(n, to_span(span))),
            Token::BigInt(s) => Ok(Pattern::BigInt(s, to_span(span))),
            Token::OutOfRangeInt(s) => {
                let msg = crate::lexer::typed_int_overflow_error(&s)
                    .unwrap_or_else(|| format!("integer literal `{}` is out of range", s));
                Err(Simple::custom(span, msg))
            }
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        });

        // Negative integer patterns: -1, -42, etc.
        let neg_int = just(Token::Minus)
            .ignore_then(filter_map(|span, tok| match tok {
                Token::Int(n) => Ok(Pattern::Int(-n, to_span(span))),
                Token::Int8(n) => Ok(Pattern::Int8(-n, to_span(span))),
                Token::Int16(n) => Ok(Pattern::Int16(-n, to_span(span))),
                Token::Int32(n) => Ok(Pattern::Int32(-n, to_span(span))),
                _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
            }))
            .map_with_span(|pat, span| {
                // Adjust the span to include the minus sign
                match pat {
                    Pattern::Int(n, _) => Pattern::Int(n, to_span(span)),
                    Pattern::Int8(n, _) => Pattern::Int8(n, to_span(span)),
                    Pattern::Int16(n, _) => Pattern::Int16(n, to_span(span)),
                    Pattern::Int32(n, _) => Pattern::Int32(n, to_span(span)),
                    other => other,
                }
            });

        // Range patterns: 1..10 (exclusive) or 1..=10 (inclusive)
        // Helper to parse a raw (positive) integer value
        let raw_int = filter_map(|_span, tok| match tok {
            Token::Int(n) => Ok(n),
            Token::HexInt(n) => Ok(n),
            Token::BinInt(n) => Ok(n),
            _ => Err(Simple::expected_input_found(_span, vec![], Some(tok))),
        });

        // Signed integer for ranges: can be negative (-5) or positive (5)
        let signed_int = just(Token::Minus)
            .ignore_then(raw_int)
            .map(|n| -n)
            .or(raw_int);

        // Inclusive range: 1..=10 or -10..=0
        let range_inclusive = signed_int.clone()
            .then_ignore(just(Token::DotDotEq))
            .then(signed_int.clone())
            .map_with_span(|(start, end), span| Pattern::Range(start, end, true, to_span(span)));

        // Exclusive range: 1..10 or -10..0
        let range_exclusive = signed_int.clone()
            .then_ignore(just(Token::DotDot))
            .then(signed_int.clone())
            .map_with_span(|(start, end), span| Pattern::Range(start, end, false, to_span(span)));

        let float = filter_map(|span, tok| match tok {
            Token::Float(s) => Ok(Pattern::Float(s.parse().unwrap_or(0.0), to_span(span))),
            Token::Float32(s) => Ok(Pattern::Float32(s.parse().unwrap_or(0.0), to_span(span))),
            Token::Decimal(s) => Ok(Pattern::Decimal(s, to_span(span))),
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        });

        let string = filter_map(|span, tok| match tok {
            Token::String(s) | Token::SingleQuoteString(s) => Ok(Pattern::String(string_token_text(&s), to_span(span))),
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        });

        let char_pat = filter_map(|span, tok| match tok {
            Token::Char(c) => Ok(Pattern::Char(c, to_span(span))),
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        });

        let bool_pat = filter_map(|span, tok| match tok {
            Token::True => Ok(Pattern::Bool(true, to_span(span))),
            Token::False => Ok(Pattern::Bool(false, to_span(span))),
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        });

        // Pin pattern: ^ident
        let pin = just(Token::Caret)
            .ignore_then(ident())
            .map_with_span(|id, span| Pattern::Pin(Box::new(Expr::Var(id)), to_span(span)));

        // Tuple pattern (a, b) and grouped pattern (p) in ONE parser:
        // separate alternatives re-parse the inner pattern once each, which
        // is exponential in paren depth.
        let tuple = pat
            .clone()
            .separated_by(just(Token::Comma))
            .at_least(1)
            .delimited_by(just(Token::LParen), just(Token::RParen))
            .map_with_span(|mut pats, span| {
                if pats.len() == 1 {
                    pats.pop().unwrap()
                } else {
                    Pattern::Tuple(pats, to_span(span))
                }
            });

        // Record pattern field
        let record_field = choice((
            // Named: name: pattern
            ident()
                .then_ignore(just(Token::Colon))
                .then(pat.clone())
                .map(|(name, pat)| RecordPatternField::Named(name, pat)),
            // Rest: _
            just(Token::Underscore).map_with_span(|_, span| RecordPatternField::Rest(to_span(span))),
            // Punned: just name
            ident().map(RecordPatternField::Punned),
        ));

        let record = record_field
            .clone()
            .separated_by(just(Token::Comma))
            .allow_trailing()
            .delimited_by(just(Token::LBrace), just(Token::RBrace))
            .map_with_span(|fields, span| Pattern::Record(fields, to_span(span)));

        // Variant pattern: Some(x), None, Circle{radius: r}
        let variant_positional = type_name()
            .then(
                pat.clone()
                    .separated_by(just(Token::Comma))
                    .delimited_by(just(Token::LParen), just(Token::RParen)),
            )
            .map_with_span(|(name, args), span| {
                Pattern::Variant(name, VariantPatternFields::Positional(args), to_span(span))
            });

        // Variant with named fields using braces: Circle{radius: r}
        let variant_named_braces = type_name()
            .then(
                record_field.clone()
                    .separated_by(just(Token::Comma))
                    .allow_trailing()
                    .delimited_by(just(Token::LBrace), just(Token::RBrace)),
            )
            .map_with_span(|(name, fields), span| {
                Pattern::Variant(name, VariantPatternFields::Named(fields), to_span(span))
            });

        // Variant with named fields using parens: Point(x: a, y: b)
        // Must have at least one colon to distinguish from positional
        let named_field_paren = ident()
            .then_ignore(just(Token::Colon))
            .then(pat.clone())
            .map(|(name, pat)| RecordPatternField::Named(name, pat));

        let variant_named_parens = type_name()
            .then(
                named_field_paren
                    .separated_by(just(Token::Comma))
                    .at_least(1)
                    .allow_trailing()
                    .delimited_by(just(Token::LParen), just(Token::RParen)),
            )
            .map_with_span(|(name, fields), span| {
                Pattern::Variant(name, VariantPatternFields::Named(fields), to_span(span))
            });

        // Unit variant (just name, no args)
        let variant_unit = type_name()
            .map_with_span(|name, span| {
                Pattern::Variant(name, VariantPatternFields::Unit, to_span(span))
            });

        // Combined named variant: try parens first (Point(x: a)), then braces (Point{x: a})
        let variant_named = variant_named_parens.or(variant_named_braces);


        // Map pattern: %{key: pat, ...}
        // Keys must be literals or pinned variables
        let map_key = choice((
            filter_map(|span, tok| match tok {
                Token::Int(n) => Ok(Expr::Int(n, to_span(span))),
                Token::String(s) | Token::SingleQuoteString(s) => Ok(Expr::String(StringLit::Plain(string_token_text(&s)), to_span(span))),
                Token::True => Ok(Expr::Bool(true, to_span(span))),
                Token::False => Ok(Expr::Bool(false, to_span(span))),
                Token::Char(c) => Ok(Expr::Char(c, to_span(span))),
                _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
            }),
            just(Token::Caret).ignore_then(ident()).map(Expr::Var),
        ));

        let map_entry = map_key
            .then_ignore(just(Token::Colon))
            .then(pat.clone());

        let map_pat = just(Token::Percent)
            .ignore_then(
                map_entry
                    .separated_by(just(Token::Comma))
                    .allow_trailing()
                    .delimited_by(just(Token::LBrace), just(Token::RBrace))
            )
            .map_with_span(|entries, span| Pattern::Map(entries, to_span(span)));

        // Set pattern: #{pat, ...}
        let set_pat = just(Token::Hash)
            .ignore_then(
                pat.clone()
                    .separated_by(just(Token::Comma))
                    .allow_trailing()
                    .delimited_by(just(Token::LBrace), just(Token::RBrace))
            )
            .map_with_span(|elems, span| Pattern::Set(elems, to_span(span)));

        // Base patterns (without or and without list) - used for list element patterns
        // Order matters: ranges must come before neg_int/int to match `-10..0` before just `-10`
        // Note: neg_int must come before int to properly parse negative literals
        let literals = choice((wildcard.clone(), bool_pat, range_inclusive.clone(), range_exclusive.clone(), neg_int.clone(), int, float, string, char_pat)).boxed();
        let base_containers = choice((unit.clone(), tuple.clone(), record.clone(), map_pat.clone(), set_pat.clone())).boxed();
        let variants_box = choice((pin.clone(), variant_positional.clone(), variant_named.clone(), variant_unit.clone(), var.clone())).boxed();
        let base_no_list = choice((literals.clone(), base_containers.clone(), variants_box.clone())).boxed();

        // List pattern: [], [h | t], [a, b, c], [[nested | _] | _]
        // String cons pattern: ["prefix" | rest] - when all elements are strings and there's a tail
        // Note: list elements use base_with_list to include nested lists but not Or patterns
        let list_empty = just(Token::LBracket)
            .then(just(Token::RBracket))
            .map_with_span(|_, span| Pattern::List(ListPattern::Empty, to_span(span)));

        // Nested empty list
        let nested_list_empty = just(Token::LBracket)
            .then(just(Token::RBracket))
            .map_with_span(|_, span| Pattern::List(ListPattern::Empty, to_span(span)));

        // Nested cons list - elements use base_no_list to avoid | being parsed as Or
        let nested_list_cons = base_no_list.clone()
            .separated_by(just(Token::Comma))
            .at_least(1)
            .then(just(Token::Pipe).ignore_then(pat.clone()).or_not())
            .delimited_by(just(Token::LBracket), just(Token::RBracket))
            .map_with_span(|(elems, tail), span| {
                Pattern::List(ListPattern::Cons(elems, tail.map(Box::new)), to_span(span))
            });

        // For list elements, we need to include nested list patterns
        // But we need to be careful: nested list elements should also use base_no_list
        // to avoid ambiguity with | operator
        let list_element = choice((
            base_no_list.clone(),
            nested_list_empty,
            nested_list_cons,
        )).boxed();

        let list_cons = list_element
            .clone()
            .separated_by(just(Token::Comma))
            .at_least(1)
            .then(just(Token::Pipe).ignore_then(pat.clone()).or_not())
            .delimited_by(just(Token::LBracket), just(Token::RBracket))
            .map_with_span(|(elems, tail), span| {
                // Check if all elements are string literals and there's a tail
                // If so, this is a string cons pattern like ["hello" | rest]
                let all_strings: Option<Vec<String>> = elems.iter().map(|p| {
                    match p {
                        Pattern::String(s, _) => Some(s.clone()),
                        _ => None,
                    }
                }).collect();

                match (all_strings, tail) {
                    (Some(strings), Some(tail_pat)) => {
                        // This is a string cons pattern
                        Pattern::StringCons(
                            StringPattern::Cons(strings, Box::new(tail_pat)),
                            to_span(span)
                        )
                    }
                    (_, tail) => {
                        // Regular list pattern
                        Pattern::List(ListPattern::Cons(elems, tail.map(Box::new)), to_span(span))
                    }
                }
            });

        // Full containers including list patterns
        let containers = choice((unit, list_empty, list_cons, tuple, record, map_pat, set_pat)).boxed();
        let variants_final = choice((pin, variant_positional, variant_named, variant_unit, var)).boxed();
        let base = choice((literals, containers, variants_final));

        // Or pattern: pattern | pattern | pattern
        // Note: This needs careful precedence handling
        base.clone()
            .then(
                just(Token::Pipe)
                    .ignore_then(base.clone())
                    .repeated()
            )
            .map_with_span(|(first, rest), span| {
                if rest.is_empty() {
                    first
                } else {
                    let mut pats = vec![first];
                    pats.extend(rest);
                    Pattern::Or(pats, to_span(span))
                }
            })
    })
    .boxed()
}

/// Skip zero or more newline tokens (for use within expressions)
fn skip_newlines() -> impl Parser<Token, (), Error = Simple<Token>> + Clone {
    just(Token::Newline).repeated().ignored()
}

/// Parser for expressions.
pub fn expr() -> impl Parser<Token, Expr, Error = Simple<Token>> + Clone {
    recursive(|expr| {
        // Skip newlines at the start of expression parsing
        let expr = skip_newlines().ignore_then(expr.clone());
        // Integer literals (including hex, binary, and typed variants)
        let int = filter_map(|span, tok| match tok {
            Token::Int(n) => Ok(Expr::Int(n, to_span(span))),
            Token::HexInt(n) => Ok(Expr::Int(n, to_span(span))),
            Token::BinInt(n) => Ok(Expr::Int(n, to_span(span))),
            Token::Int8(n) => Ok(Expr::Int8(n, to_span(span))),
            Token::Int16(n) => Ok(Expr::Int16(n, to_span(span))),
            Token::Int32(n) => Ok(Expr::Int32(n, to_span(span))),
            Token::UInt8(n) => Ok(Expr::UInt8(n, to_span(span))),
            Token::UInt16(n) => Ok(Expr::UInt16(n, to_span(span))),
            Token::UInt32(n) => Ok(Expr::UInt32(n, to_span(span))),
            Token::UInt64(n) => Ok(Expr::UInt64(n, to_span(span))),
            Token::BigInt(s) => Ok(Expr::BigInt(s, to_span(span))),
            Token::OutOfRangeInt(s) => {
                let msg = crate::lexer::typed_int_overflow_error(&s)
                    .unwrap_or_else(|| format!("integer literal `{}` is out of range", s));
                Err(Simple::custom(span, msg))
            }
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        });

        let float = filter_map(|span, tok| match tok {
            Token::Float(s) => Ok(Expr::Float(s.parse().unwrap_or(0.0), to_span(span))),
            Token::Float32(s) => Ok(Expr::Float32(s.parse().unwrap_or(0.0), to_span(span))),
            Token::Decimal(s) => Ok(Expr::Decimal(s, to_span(span))),
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        });

        let string = filter_map(|span: std::ops::Range<usize>, tok| match tok {
            Token::String(s) | Token::SingleQuoteString(s) => {
                let base = span.start + 1;
                Ok(Expr::String(parse_string_lit(&s, base), to_span(span)))
            }
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        });

        let char_expr = filter_map(|span, tok| match tok {
            Token::Char(c) => Ok(Expr::Char(c, to_span(span))),
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        });

        let bool_expr = filter_map(|span, tok| match tok {
            Token::True => Ok(Expr::Bool(true, to_span(span))),
            Token::False => Ok(Expr::Bool(false, to_span(span))),
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        });

        let var = ident().map(Expr::Var);

        // Unit: ()
        let unit = just(Token::LParen)
            .then(just(Token::RParen))
            .map_with_span(|_, span| Expr::Unit(to_span(span)));

        // Wildcard: _ (for use in destructuring patterns like `(a, _) = expr`)
        let wildcard = just(Token::Underscore)
            .map_with_span(|_, span| Expr::Wildcard(to_span(span)));

        // Separator for collection elements: comma optionally surrounded by newlines
        // This allows multi-line lists, tuples, etc.
        let nl = just(Token::Newline).repeated();
        let comma_sep = nl.clone().ignore_then(just(Token::Comma)).then_ignore(nl.clone());

        // Tuple (a, b, c) and grouped (expr) in ONE parser: trying them as
        // separate alternatives re-parsed the inner expression once per
        // alternative, which is exponential in paren depth (20 nested parens
        // used to take over a minute).
        let tuple = nl.clone()
            .ignore_then(expr.clone())
            .separated_by(comma_sep.clone())
            .at_least(1)
            .then_ignore(nl.clone())
            .delimited_by(just(Token::LParen), just(Token::RParen))
            .map_with_span(|mut exprs, span| {
                if exprs.len() == 1 {
                    exprs.pop().unwrap()
                } else {
                    Expr::Tuple(exprs, to_span(span))
                }
            });

        // Bracketed forms share ONE parse of the leading element: [a..b]
        // ranges, [a, b, c] lists and [h | t] cons used to be separate
        // alternatives that each re-parsed the head expression, which is
        // exponential in nesting depth ([[...[1]...]] 20 deep hung).
        // [start..end] desugars to range(start, end + 1); ..= is the same.
        let range_rest = just(Token::DotDotEq).or(just(Token::DotDot))
            .ignore_then(nl.clone())
            .ignore_then(expr.clone())
            .then_ignore(nl.clone())
            .then_ignore(just(Token::RBracket));
        let list_rest = comma_sep.clone()
            .ignore_then(expr.clone())
            .repeated()
            .then(nl.clone().ignore_then(just(Token::Pipe)).ignore_then(nl.clone()).ignore_then(expr.clone()).or_not())
            .then_ignore(nl.clone())
            .then_ignore(just(Token::RBracket));
        let bracket_tail = choice((
            range_rest.map(|end| (Some(end), vec![], None)),
            list_rest.map(|(rest, tail)| (None, rest, tail)),
        ));
        let empty_list = just(Token::LBracket)
            .ignore_then(nl.clone())
            .ignore_then(just(Token::RBracket))
            .map_with_span(|_, span| Expr::List(vec![], None, to_span(span)));
        let list = just(Token::LBracket)
            .ignore_then(nl.clone())
            .ignore_then(expr.clone())
            .then(bracket_tail)
            .map_with_span(|(head, (range_end, rest, tail)), span| {
                let s = to_span(span);
                match range_end {
                    Some(end) => {
                        let end_plus_one = Expr::BinOp(
                            Box::new(end),
                            BinOp::Add,
                            Box::new(Expr::Int(1, s)),
                            s,
                        );
                        Expr::Call(
                            Box::new(Expr::Var(Ident { node: "range".to_string(), span: s })),
                            vec![],
                            vec![
                                CallArg::Positional(head),
                                CallArg::Positional(end_plus_one),
                            ],
                            s,
                        )
                    }
                    None => {
                        let mut elems = vec![head];
                        elems.extend(rest);
                        Expr::List(elems, tail.map(Box::new), s)
                    }
                }
            });
        let list = empty_list.or(list);

        // Map literal: %{"key": value, "key2": value2}
        let map_entry = nl.clone()
            .ignore_then(expr.clone())
            .then_ignore(just(Token::Colon))
            .then(nl.clone().ignore_then(expr.clone()));
        let map = just(Token::Percent)
            .ignore_then(
                map_entry
                    .separated_by(comma_sep.clone())
                    .allow_trailing()
                    .then_ignore(nl.clone())
                    .delimited_by(just(Token::LBrace), just(Token::RBrace))
            )
            .map_with_span(|entries, span| Expr::Map(entries, to_span(span)));

        // Set literal: #{1, 2, 3}
        let set = just(Token::Hash)
            .ignore_then(
                nl.clone()
                    .ignore_then(expr.clone())
                    .separated_by(comma_sep.clone())
                    .allow_trailing()
                    .then_ignore(nl.clone())
                    .delimited_by(just(Token::LBrace), just(Token::RBrace))
            )
            .map_with_span(|elems, span| Expr::Set(elems, to_span(span)));

        // Record field
        let record_field = nl.clone().ignore_then(choice((
            ident()
                .then_ignore(just(Token::Colon))
                .then(nl.clone().ignore_then(expr.clone()))
                .map(|(name, val)| RecordField::Named(name, val)),
            expr.clone().map(RecordField::Positional),
        )));

        // Record/Variant construction: Point(3.0, 4.0) or Point(x: 3.0, y: 4.0)
        let record = type_name()
            .then(
                record_field
                    .separated_by(comma_sep.clone())
                    .allow_trailing()
                    .then_ignore(nl.clone())
                    .delimited_by(just(Token::LParen), just(Token::RParen)),
            )
            .map_with_span(|(name, fields), span| Expr::Record(name, fields, to_span(span)));

        // Unit variant: None, True, False (uppercase identifiers without parens)
        // Note: must come after `record` in choice to prefer record with args
        let unit_variant = type_name()
            .map_with_span(|name, span| Expr::Record(name, vec![], to_span(span)));

        // Block: { stmt; stmt; expr }
        // A statement is either a let binding or an expression.
        // Let binding: [var] pattern = expr
        // Expression: any expression
        //
        // The challenge is distinguishing `(a, b) = expr` (let binding with tuple pattern)
        // from `(a, b)` (tuple expression).
        //
        // Strategy: Parse as full expression first, then check for `=`.
        // If `=` found, convert the expression to a pattern (if possible).
        // This way we parse `a + b` correctly as an expression, and `(a, b) = x`
        // correctly as a let binding.

        // Mutable let binding: var pattern = expr or var pattern: Type = expr
        let mutable_binding = just(Token::Var)
            .ignore_then(pattern())
            .then(just(Token::Colon).ignore_then(type_expr()).or_not())
            .then_ignore(just(Token::Eq))
            .then(expr.clone())
            .map_with_span(|((pat, ty), value), span| {
                Stmt::Let(Binding {
                    visibility: Visibility::Private,
                    mutable: true,
                    pattern: pat,
                    ty,
                    value,
                    span: to_span(span),
                })
            });

        // Typed immutable binding: pattern: Type = expr
        let typed_immutable_binding = pattern()
            .then_ignore(just(Token::Colon))
            .then(type_expr())
            .then_ignore(just(Token::Eq))
            .then(expr.clone())
            .map_with_span(|((pat, ty), value), span| {
                Stmt::Let(Binding {
                    visibility: Visibility::Private,
                    mutable: false,
                    pattern: pat,
                    ty: Some(ty),
                    value,
                    span: to_span(span),
                })
            });

        // For statements without `var`, we parse as expression first
        // Then if followed by `=`, try to convert to pattern for let binding
        // or to an assignment target (for arr[i] = x, record.field = x)
        let expr_or_binding = expr.clone()
            .then(
                // Optionally parse `-> type_expr` for local function return type annotation:
                // `inner(y: Int) -> Int = y * 2`
                just(Token::RightArrow)
                    .ignore_then(type_expr())
                    .or_not()
            )
            .then({
                // Parse `= expr` followed by optional chained `else` branches.
                // Handles `if cond then VAR = expr else ...` patterns where the parser
                // splits as `(if cond then VAR) = expr else ...`.
                // Each else branch: `else expr (= expr)?`
                // We support up to 4 levels of else-chaining for practical code.
                // The chain is collected into a Vec<(Expr, Option<Expr>)>.
                let else_assign = skip_newlines()
                    .ignore_then(just(Token::Else))
                    .ignore_then(skip_newlines())
                    .ignore_then(expr.clone())
                    .then(just(Token::Eq).ignore_then(expr.clone()).or_not());

                just(Token::Eq)
                    .ignore_then(expr.clone())
                    .then(
                        else_assign.clone()
                            .then(else_assign.clone().or_not())
                            .then(else_assign.clone().or_not())
                            .then(else_assign.clone().or_not())
                            .map(|(((first, second), third), fourth)| {
                                let mut chain = vec![first];
                                if let Some(s) = second { chain.push(s); }
                                if let Some(t) = third { chain.push(t); }
                                if let Some(f) = fourth { chain.push(f); }
                                chain
                            })
                            .or_not()
                    )
                    .or_not()
            })
            .validate(|((lhs, maybe_return_type), maybe_rhs_else), span, emit| {
                // An `else` chain after `lhs = rhs` is only meaningful when
                // lhs is an if-expression (`if c then x = 1 else x = 2`).
                // Anywhere else it used to be silently dropped (issue #82,
                // case 1): report it instead.
                if let Some((_, Some(_))) = &maybe_rhs_else {
                    if !matches!(lhs, Expr::If(..)) {
                        emit(Simple::custom(
                            span,
                            "`else` cannot follow this assignment; only `if cond then x = a else x = b` uses it",
                        ));
                    }
                }
                ((lhs, maybe_return_type), maybe_rhs_else)
            })
            .map_with_span(|((lhs, maybe_return_type), maybe_rhs_else), span| {
                match maybe_rhs_else {
                    Some((rhs, maybe_else)) => {
                        // Have `=`, first try to convert lhs to pattern (for let binding)
                        if let Some(pat) = expr_to_pattern(lhs.clone()) {
                            Stmt::Let(Binding {
                                visibility: Visibility::Private,
                                mutable: false,
                                pattern: pat,
                                ty: None,
                                value: rhs,
                                span: to_span(span.clone()),
                            })
                        } else {
                            // Can't be a pattern - try to convert to AssignTarget
                            let target = match &lhs {
                                Expr::Index(coll, idx, _) => {
                                    Some(AssignTarget::Index(coll.clone(), idx.clone()))
                                }
                                Expr::FieldAccess(obj, field, _) => {
                                    Some(AssignTarget::Field(obj.clone(), field.clone()))
                                }
                                Expr::Var(name) => {
                                    Some(AssignTarget::Var(name.clone()))
                                }
                                _ => None,
                            };
                            match target {
                                Some(t) => Stmt::Assign(t, rhs, to_span(span)),
                                None => {
                                    // Check for `if cond then VAR = expr` pattern.
                                    // The parser sees `if cond then VAR` as the if-expression
                                    // (with VAR as then-branch), then `= expr` as an assignment.
                                    // Rewrite: move the assignment into the if's then-branch.
                                    if let Expr::If(cond, then_branch, else_branch, if_span) = lhs {
                                        // Rewrite `if cond then VAR = expr` → `if cond then { VAR = expr }`
                                        // Build the assignment statement the same way the block
                                        // parser would if the user wrote braces:
                                        // `if c then { x = expr }` parses x=expr as Stmt::Let
                                        // when x is a simple variable (expr_to_pattern succeeds).
                                        let assign_stmt = if let Some(pat) = expr_to_pattern((*then_branch).clone()) {
                                            let rhs_span = get_span(&rhs);
                                            let then_start = get_span(then_branch.as_ref()).start;
                                            Some(Stmt::Let(Binding {
                                                visibility: Visibility::Private,
                                                mutable: false,
                                                pattern: pat,
                                                ty: None,
                                                value: rhs.clone(),
                                                span: Span::new(then_start, rhs_span.end),
                                            }))
                                        } else {
                                            // Try AssignTarget for field/index assignment
                                            let target = match then_branch.as_ref() {
                                                Expr::FieldAccess(obj, field, _) => Some(AssignTarget::Field(obj.clone(), field.clone())),
                                                Expr::Index(coll, idx, _) => Some(AssignTarget::Index(coll.clone(), idx.clone())),
                                                _ => None,
                                            };
                                            target.map(|t| {
                                                let assign_span = Span::new(get_span(then_branch.as_ref()).start, get_span(&rhs).end);
                                                Stmt::Assign(t, rhs.clone(), assign_span)
                                            })
                                        };
                                        if let Some(stmt) = assign_stmt {
                                            let block_span = Span::new(get_span(then_branch.as_ref()).start, get_span(&rhs).end);
                                            let new_then = Expr::Block(vec![stmt], block_span);
                                            // Use explicit else branch if consumed, otherwise use
                                            // the original (default () from no-else desugaring).
                                            let final_else = match maybe_else {
                                                Some(else_chain) => {
                                                    // Build the else-branch from the chain of
                                                    // (expr, Option<assign_rhs>) pairs.
                                                    // Process from last to first (right-to-left)
                                                    // to build nested if-else-if correctly.
                                                    Box::new(build_else_chain_expr(&else_chain))
                                                },
                                                None => else_branch,
                                            };
                                            Stmt::Expr(Expr::If(cond, Box::new(new_then), final_else, if_span))
                                        } else {
                                            // then-branch is not an assignable expression
                                            Stmt::Expr(Expr::If(cond, then_branch, else_branch, if_span))
                                        }
                                    } else if let Expr::Call(func_expr, type_args, call_args, call_span) = lhs.clone() {
                                        // Check if this is a local function definition: f(a, b) = body
                                        // Desugar to: f = (a, b) => body
                                        if type_args.is_empty() {
                                            if let Expr::Var(fn_name) = *func_expr {
                                                // Check if any arg has a default value (Named arg in local fn context).
                                                // Named args here are either:
                                                // - Type annotations: f(a: Int) = body → Named("a", Var("Int"))
                                                // - Default values: f(a, b = 5) = body → Named("b", Lit(5))
                                                // We detect default params by checking if Named value is NOT an uppercase var
                                                // (which would indicate a type annotation).
                                                let has_defaults = call_args.iter().any(|arg| {
                                                    if let CallArg::Named(_, expr) = arg {
                                                        // If it's NOT a type name, treat as default value.
                                                        // Type annotations:
                                                        //   f(a: Int) → Named("a", Var("Int"))  -- uppercase simple type
                                                        //   f(a: [Int]) → Named("a", List([Var("Int")]))  -- list type
                                                        //   f(a: Map[K,V]) → Named("a", Call(...))  -- generic type
                                                        // Default values: f(a, b = 5) → Named("b", Lit(5))
                                                        let is_type_annotation = expr_looks_like_type(expr);
                                                        !is_type_annotation
                                                    } else {
                                                        false
                                                    }
                                                });

                                                if has_defaults {
                                                    // Has default params: create a LocalFnDef so the compiler
                                                    // can properly handle default parameter values.
                                                    let fn_params: Option<Vec<FnParam>> = call_args.into_iter().map(|arg| {
                                                        match arg {
                                                            CallArg::Positional(expr) => {
                                                                expr_to_pattern(expr).map(|pat| FnParam { pattern: pat, ty: None, default: None })
                                                            }
                                                            CallArg::Named(param_name, value_expr) => {
                                                                // Typed with default: `f(b: Int = 2)` was parsed as the
                                                                // default wrapped in a type ascription.
                                                                if let Expr::TypeAscription(default, ty, _) = value_expr {
                                                                    return Some(FnParam { pattern: Pattern::Var(param_name), ty: Some(ty), default: Some(*default) });
                                                                }
                                                                // Check if this looks like a type annotation
                                                                let is_type_annotation = expr_looks_like_type(&value_expr);
                                                                if is_type_annotation {
                                                                    // Type annotation: `f(a: Int)` → param with no default
                                                                    let ty = expr_to_type_expr(&value_expr);
                                                                    Some(FnParam { pattern: Pattern::Var(param_name), ty, default: None })
                                                                } else {
                                                                    // Default value: `f(a, b = 5)` → param with default
                                                                    Some(FnParam { pattern: Pattern::Var(param_name), ty: None, default: Some(value_expr) })
                                                                }
                                                            }
                                                        }
                                                    }).collect();

                                                    if let Some(params) = fn_params {
                                                        let clause = FnClause {
                                                            params,
                                                            guard: None,
                                                            return_type: maybe_return_type.clone(),
                                                            body: rhs,
                                                            span: call_span,
                                                        };
                                                        let fn_def = FnDef {
                                                            visibility: Visibility::Private,
                                                            doc: None,
                                                            decorators: vec![],
                                                            span: to_span(span.clone()),
                                                            name: fn_name,
                                                            type_params: vec![],
                                                            outer_type_params: Default::default(),
                                                            clauses: vec![clause],
                                                            is_template: false,
                                                        };
                                                        Stmt::LocalFnDef(fn_def)
                                                    } else {
                                                        Stmt::Expr(lhs)
                                                    }
                                                } else {
                                                    // No defaults: desugar to lambda.
                                                    // For type-annotated params (e.g., `helper(i: Int, acc: Int)`),
                                                    // wrap the pattern in Pattern::TypeAnnotated to preserve type info
                                                    // for the compiler's type inference (e.g., for method dispatch).
                                                    let params: Option<Vec<Pattern>> = call_args.into_iter().map(|arg| {
                                                        match arg {
                                                            CallArg::Positional(expr) => expr_to_pattern(expr),
                                                            CallArg::Named(param_name, type_expr) => {
                                                                // Named args are type-annotated params:
                                                                // helper(i: Int) → Pattern::TypeAnnotated(Var("i"), TypeExpr::Name("Int"), span)
                                                                let base_pat = Pattern::Var(param_name.clone());
                                                                if let Some(ty_expr) = expr_to_type_expr(&type_expr) {
                                                                    Some(Pattern::TypeAnnotated(Box::new(base_pat), ty_expr, param_name.span))
                                                                } else {
                                                                    Some(base_pat)
                                                                }
                                                            }
                                                        }
                                                    }).collect();
                                                    if let Some(param_patterns) = params {
                                                        let lambda = Expr::Lambda(param_patterns, Box::new(rhs), call_span);
                                                        Stmt::Let(Binding {
                                                            visibility: Visibility::Private,
                                                            mutable: false,
                                                            pattern: Pattern::Var(fn_name),
                                                            ty: None,
                                                            value: lambda,
                                                            span: to_span(span.clone()),
                                                        })
                                                    } else {
                                                        Stmt::Expr(lhs)
                                                    }
                                                }
                                            } else {
                                                // LHS can't be a pattern or assignment target - syntax error
                                                // For now, just treat as expression (will fail later)
                                                Stmt::Expr(lhs)
                                            }
                                        } else {
                                            // Has type args - not a simple local function
                                            Stmt::Expr(lhs)
                                        }
                                    } else {
                                        // LHS can't be a pattern or assignment target - syntax error
                                        // For now, just treat as expression (will fail later)
                                        Stmt::Expr(lhs)
                                    }
                                }
                            }
                        }
                    }
                    None => Stmt::Expr(lhs),
                }
            });

        let stmt = mutable_binding.or(typed_immutable_binding).or(expr_or_binding);

        // Parse statements separated by newlines, commas or semicolons.
        // The separator can be any combination of these. A colon is NOT a
        // separator: it made `s:` + newline + `String = ...` parse as two
        // statements and hid a forgotten comma before a map literal
        // (issue #82, cases 2 and 3).
        let separator = choice((
            just(Token::Newline),
            just(Token::Comma),
            just(Token::Semicolon),
        )).repeated().at_least(1);

        // Skip leading newlines inside block
        let leading_newlines = just(Token::Newline).repeated();

        let block = leading_newlines.clone()
            .ignore_then(
                stmt.clone()
                    .separated_by(separator)
                    .allow_trailing()
            )
            .then_ignore(leading_newlines)
            .delimited_by(just(Token::LBrace), just(Token::RBrace))
            .map_with_span(|stmts, span| {
                if stmts.is_empty() {
                    // Empty block is equivalent to unit
                    Expr::Unit(to_span(span))
                } else {
                    Expr::Block(stmts, to_span(span))
                }
            });

        // Lambda: x => expr or (a, b) => expr or () => expr
        // Also supports type-annotated params: (x: Int) => expr, (a: String, b: Int) => expr
        // Type annotations are stored in the pattern as TypeAnnotated for type checking.
        let lambda_param = pattern()
            .then(just(Token::Colon).ignore_then(type_expr()).or_not())
            .map_with_span(|(pat, type_annotation), span| {
                match type_annotation {
                    Some(ty) => {
                        let s = to_span(span);
                        Pattern::TypeAnnotated(Box::new(pat), ty, s)
                    }
                    None => pat,
                }
            });

        let lambda_params = choice((
            // Empty parens: () => expr (must be first to avoid parsing as unit pattern)
            just(Token::LParen)
                .ignore_then(just(Token::RParen))
                .to(vec![]),
            // Multiple params in parens: (a, b) => expr or (a: Int, b: String) => expr
            lambda_param.clone()
                .separated_by(just(Token::Comma))
                .delimited_by(just(Token::LParen), just(Token::RParen)),
            // Single param without parens: x => expr (no type annotation without parens)
            pattern().map(|p| vec![p]),
        ));

        let lambda = lambda_params
            .then(just(Token::RightArrow).ignore_then(type_expr()).or_not())
            .then_ignore(just(Token::FatArrow))
            .then(expr.clone())
            .map_with_span(|((params, ret_ty), body), span| {
                let s = to_span(span);
                let body_expr = match ret_ty {
                    Some(ty) => Expr::TypeAscription(Box::new(body), ty, s),
                    None => body,
                };
                Expr::Lambda(params, Box::new(body_expr), s)
            });

        // If expression - skip newlines after then/else keywords
        // Note: "then" keyword is optional (both "if x then y else z" and "if x y else z" work)
        let if_expr = just(Token::If)
            .ignore_then(skip_newlines().ignore_then(expr.clone()))
            .then_ignore(skip_newlines())
            .then_ignore(just(Token::Then).or_not())
            .then(skip_newlines().ignore_then(expr.clone()))
            .then(
                skip_newlines()
                    .ignore_then(just(Token::Else))
                    .ignore_then(skip_newlines())
                    .ignore_then(expr.clone())
                    .or_not(), // Make the else branch optional
            )
            .map_with_span(|((cond, then_branch), else_branch_opt), span| {
                let else_branch = else_branch_opt.unwrap_or_else(|| {
                    let then_span = get_span(&then_branch);
                    Expr::Unit(Span::new(then_span.end, then_span.end))
                });
                Expr::If(
                    Box::new(cond),
                    Box::new(then_branch),
                    Box::new(else_branch),
                    to_span(span),
                )
            });

        // Skip newlines helper (for use in control flow constructs)
        let nl = skip_newlines();

        // Match arm: pattern -> expr or pattern when guard -> expr
        // Allows optional trailing comma after each arm for single-line style
        // The body is parsed as a stmt (not just expr) so that assignments like
        // `Some(x) -> total = total + x` work without requiring braces.
        // Also allows | as arm separator for inline style: { A -> 1 | B -> 2 }
        let match_arm = nl.clone()
            .ignore_then(just(Token::Pipe).or_not())  // Allow leading | as arm separator
            .ignore_then(pattern())
            .then(just(Token::When).ignore_then(expr.clone()).or_not())
            .then_ignore(just(Token::RightArrow))
            .then(stmt.clone())
            .then_ignore(just(Token::Comma).or(just(Token::Semicolon)).or(just(Token::Pipe)).or_not())  // Allow comma, semicolon, or trailing | separator
            .map_with_span(|((pat, guard), body_stmt), span| {
                let body = match body_stmt {
                    Stmt::Expr(e) => e,
                    other => {
                        // Wrap Let/Assign in a Block so match arm body stays Expr
                        let s = to_span(span.clone());
                        Expr::Block(vec![other], s)
                    }
                };
                MatchArm {
                    pattern: pat,
                    guard,
                    body,
                    span: to_span(span),
                }
            });

        // Match expression: match expr { pattern -> body, ... }
        let match_expr = just(Token::Match)
            .ignore_then(expr.clone())
            .then_ignore(nl.clone())
            .then_ignore(just(Token::LBrace))
            .then(match_arm.clone().repeated().at_least(1))
            .then_ignore(nl.clone())
            .then_ignore(just(Token::RBrace))
            .map_with_span(|(scrutinee, arms), span| {
                Expr::Match(Box::new(scrutinee), arms, to_span(span))
            });

        // Try expression: try { stmts } catch? { pattern -> expr } finally? { expr }
        // catch and finally are both optional, but at least one must be present
        // The body is parsed as a block expression (handles multiple statements)
        // Binder sugar: `catch e { body }` / `catch _ { body }` is a
        // single-arm catch equivalent to `catch { e -> body }`.
        let catch_binder = choice((
            just(Token::Underscore).map_with_span(|_, span| Pattern::Wildcard(to_span(span))),
            ident().map(Pattern::Var),
        ));
        let catch_binder_block = nl.clone()
            .ignore_then(just(Token::Catch))
            .ignore_then(catch_binder)
            .then(expr.clone())
            .map_with_span(|(pat, body), span| {
                vec![MatchArm { pattern: pat, guard: None, body, span: to_span(span) }]
            });

        let catch_block = choice((
            nl.clone()
                .ignore_then(just(Token::Catch))
                .ignore_then(nl.clone())
                .ignore_then(just(Token::LBrace))
                .ignore_then(match_arm.clone().repeated())
                .then_ignore(nl.clone())
                .then_ignore(just(Token::RBrace)),
            catch_binder_block,
        ))
            .or_not();

        let finally_block = nl.clone()
            .ignore_then(just(Token::Finally))
            .ignore_then(nl.clone())
            .ignore_then(expr.clone())  // Parse block expression
            .or_not();

        let try_expr = just(Token::Try)
            .ignore_then(nl.clone())
            .ignore_then(expr.clone())  // Parse block expression: { stmt1; stmt2; ... }
            .then(catch_block)
            .then(finally_block)
            .map_with_span(|((body, catches), finally), span| {
                Expr::Try(Box::new(body), catches.unwrap_or_default(), finally.map(Box::new), to_span(span))
            });

        // Do block: do stmt; stmt; ... end
        let do_stmt = choice((
            // Bind: pattern = expr
            nl.clone().ignore_then(pattern())
                .then_ignore(just(Token::Eq))
                .then(expr.clone())
                .map(|(pat, e)| DoStmt::Bind(pat, e)),
            // Expression
            nl.clone().ignore_then(expr.clone()).map(DoStmt::Expr),
        ));

        let do_block = just(Token::Do)
            .ignore_then(do_stmt.repeated())
            .then_ignore(nl.clone())
            .then_ignore(just(Token::End))
            .map_with_span(|stmts, span| Expr::Do(stmts, to_span(span)));

        // Detect invalid receive(pid) syntax and give a clear error message
        let receive_bad_syntax = just(Token::Receive)
            .then(just(Token::LParen))
            .try_map(|(_, _), span| -> Result<Expr, Simple<Token>> {
                Err(Simple::custom(span, "`receive` requires a block with pattern arms: `receive { pattern -> expr }`\nDid you mean to use `receive { msg -> msg }` to receive any message?\nNote: `receive` is not a function — it cannot be called with parentheses."))
            });

        // Receive expression (concurrency): receive { pattern -> expr, after timeout -> expr }
        let receive_expr = just(Token::Receive)
            .ignore_then(nl.clone())
            .ignore_then(just(Token::LBrace))
            .ignore_then(match_arm.clone().repeated())
            .then(
                nl.clone()
                    .ignore_then(just(Token::After))
                    .ignore_then(nl.clone().ignore_then(expr.clone()))
                    .then_ignore(just(Token::RightArrow))
                    .then(nl.clone().ignore_then(expr.clone()))
                    .or_not(),
            )
            .then_ignore(nl.clone())
            .then_ignore(just(Token::RBrace))
            .map_with_span(|(arms, timeout), span| {
                let timeout = timeout.map(|(t, body)| (Box::new(t), Box::new(body)));
                Expr::Receive(arms, timeout, to_span(span))
            });

        // While loop: while cond { body }
        let while_expr = just(Token::While)
            .ignore_then(skip_newlines().ignore_then(expr.clone()))
            .then(skip_newlines().ignore_then(expr.clone()))
            .map_with_span(|(cond, body), span| {
                Expr::While(Box::new(cond), Box::new(body), to_span(span))
            });

        // For loop: for var = start to end { body }
        let for_expr = just(Token::For)
            .ignore_then(skip_newlines().ignore_then(ident()))
            .then_ignore(skip_newlines())
            .then_ignore(just(Token::Eq))
            .then(skip_newlines().ignore_then(expr.clone()))
            .then_ignore(skip_newlines())
            .then_ignore(just(Token::To))
            .then(skip_newlines().ignore_then(expr.clone()))
            .then(skip_newlines().ignore_then(expr.clone()))
            .map_with_span(|(((var, start), end), body), span| {
                Expr::For(var, Box::new(start), Box::new(end), Box::new(body), to_span(span))
            });

        // Break: break or break expr (expr must be on the same line, i.e., no newline before it)
        // Using filter(...).rewind() as a lookahead: succeeds if the next token is not a newline
        // without consuming it, allowing the optional expr to be parsed on the same line.
        let same_line_expr = filter(|t: &Token| *t != Token::Newline)
            .rewind()
            .ignore_then(expr.clone());
        let break_expr = just(Token::Break)
            .ignore_then(same_line_expr.clone().or_not())
            .map_with_span(|val, span| {
                Expr::Break(val.map(Box::new), to_span(span))
            });

        // Continue
        let continue_expr = just(Token::Continue)
            .map_with_span(|_, span| Expr::Continue(to_span(span)));

        // Return: return or return expr (expr must be on the same line)
        let return_expr = just(Token::Return)
            .ignore_then(same_line_expr.clone().or_not())
            .map_with_span(|val, span| {
                Expr::Return(val.map(Box::new), to_span(span))
            });

        // Spawn expressions
        let spawn_kind = choice((
            just(Token::SpawnMonitor).to(SpawnKind::Monitored),
            just(Token::SpawnLink).to(SpawnKind::Linked),
            just(Token::Spawn).to(SpawnKind::Normal),
        ));

        // spawn(expr) or spawn { block } - block is treated as zero-param thunk
        let spawn_expr = spawn_kind
            .then(choice((
                expr.clone().delimited_by(just(Token::LParen), just(Token::RParen)),
                block.clone(),
            )))
            .map_with_span(|(kind, func), span| {
                Expr::Spawn(kind, Box::new(func), vec![], to_span(span))
            });

        // Quote expression - quote(expr) or quote { block }
        let quote_expr = just(Token::Quote)
            .ignore_then(choice((
                expr.clone().delimited_by(just(Token::LParen), just(Token::RParen)),
                block.clone(),
            )))
            .map_with_span(|inner, span| Expr::Quote(Box::new(inner), to_span(span)));

        // Primary expressions - split into groups to reduce type complexity
        // Skip newlines at the start of any primary expression
        let control_flow = skip_newlines().ignore_then(choice((if_expr, match_expr, try_expr, do_block, receive_bad_syntax, receive_expr, while_expr, for_expr, break_expr, continue_expr, return_expr))).boxed();
        // Note: splice_expr is added below after primary is defined
        let special_no_splice = skip_newlines().ignore_then(choice((spawn_expr, quote_expr, lambda))).boxed();
        let lit = skip_newlines().ignore_then(choice((bool_expr, int, float, string, char_expr))).boxed();
        let collections = skip_newlines().ignore_then(choice((map, set, record, unit_variant, tuple, unit, list, block))).boxed();
        // Note: splice is now handled after postfix operations for proper precedence

        let simple = skip_newlines().ignore_then(choice((wildcard, var))).boxed();

        let primary = choice((control_flow, special_no_splice, lit, collections, simple));

        // Postfix: function calls, method calls, field access, try operator
        // For call args, allow newlines around commas
        let call_nl = just(Token::Newline).repeated();
        let call_comma = call_nl.clone().ignore_then(just(Token::Comma)).then_ignore(call_nl.clone());

        // Call argument: either `name: expr` (named), `name = expr` (default param syntax), or just `expr` (positional)
        // Note: `name = expr` is used in local function definitions with defaults: add(a, b = 5) = body
        let call_arg = call_nl.clone().ignore_then(choice((
            // `name: Type = default` - a typed parameter with a default in a
            // local function definition (`helper(a: Int, b: Int = 2) = ...`).
            // Encoded as the default wrapped in a type ascription; the local
            // function desugaring unpacks it. In a real call the form is
            // an ascribed named argument, which evaluates to the value.
            ident()
                .then_ignore(just(Token::Colon))
                .then(call_nl.clone().ignore_then(expr.clone()))
                .then_ignore(just(Token::Eq))
                .then(call_nl.clone().ignore_then(expr.clone()))
                .try_map(|((name, ty_expr), default), span| {
                    match expr_to_type_expr(&ty_expr) {
                        Some(ty) => {
                            let sp = to_span(span);
                            Ok(CallArg::Named(name, Expr::TypeAscription(Box::new(default), ty, sp)))
                        }
                        None => Err(Simple::custom(span, "expected a type before `=`")),
                    }
                }),
            ident()
                .then_ignore(just(Token::Colon))
                .then(call_nl.clone().ignore_then(expr.clone()))
                .map(|(name, val)| CallArg::Named(name, val)),
            ident()
                .then_ignore(just(Token::Eq))
                .then(call_nl.clone().ignore_then(expr.clone()))
                .map(|(name, val)| CallArg::Named(name, val)),
            expr.clone().map(CallArg::Positional),
        )));
        let call_args = call_arg
            .separated_by(call_comma.clone())
            .then_ignore(call_nl.clone())
            .delimited_by(just(Token::LParen), just(Token::RParen));

        // Record field args for qualified record construction: .TypeName(base, field: value)
        let postfix_record_field = call_nl.clone().ignore_then(choice((
            ident()
                .then_ignore(just(Token::Colon))
                .then(call_nl.clone().ignore_then(expr.clone()))
                .map(|(name, val)| RecordField::Named(name, val)),
            expr.clone().map(RecordField::Positional),
        )));
        let record_field_args = postfix_record_field
            .separated_by(call_comma.clone())
            .allow_trailing()
            .then_ignore(call_nl.clone())
            .delimited_by(just(Token::LParen), just(Token::RParen));

        // Type arguments for type-applied calls: f[Type](args)
        let type_args = type_expr()
            .separated_by(just(Token::Comma))
            .allow_trailing()
            .delimited_by(just(Token::LBracket), just(Token::RBracket));

        let postfix = primary.then(
            choice((
                // Type-applied function call: f[Type](x, y)
                type_args.clone()
                    .then(call_args.clone())
                    .map_with_span(|(type_args, args), span| (PostfixOp::Call(type_args, args), to_span(span))),
                // Regular function call: f(x, y)
                call_args
                    .clone()
                    .map_with_span(|args, span| (PostfixOp::Call(vec![], args), to_span(span))),
                // Qualified record construction: .TypeName(base, field: value)
                // Must come before regular method call to handle record field syntax
                skip_newlines()
                    .ignore_then(just(Token::Dot))
                    .ignore_then(type_name())
                    .then(record_field_args.clone())
                    .map_with_span(|(name, fields), span| (PostfixOp::QualifiedRecord(name, fields), to_span(span))),
                // Chained tuple index: .0.1 — lexer greedily tokenizes this as Dot + Float("0.1")
                // We detect this and produce a ChainedTupleAccess so both indices are applied.
                skip_newlines()
                    .ignore_then(just(Token::Dot))
                    .ignore_then(
                        select! { Token::Float(s) => s }
                            .try_map(|s, span| {
                                // Only treat as chained tuple access if both parts are non-negative integers
                                let parts: Vec<&str> = s.splitn(2, '.').collect();
                                if parts.len() == 2 && parts[0].parse::<u64>().is_ok() && parts[1].parse::<u64>().is_ok() {
                                    Ok((parts[0].to_string(), parts[1].to_string()))
                                } else {
                                    Err(Simple::custom(span, "not a chained tuple access"))
                                }
                            })
                    )
                    .map_with_span(|(a, b), span| (PostfixOp::ChainedTupleAccess(a, b), to_span(span))),
                // Method call or field access: .foo or .foo(args) or tuple index .0 .1
                // Allow newlines before . for multi-line method chaining
                skip_newlines()
                    .ignore_then(just(Token::Dot))
                    .ignore_then(
                        // Accept either an identifier (upper or lower) or an integer (for tuple indexing)
                        // We use any_ident() to allow module paths like Outer.Inner.value()
                        any_ident().or(
                            select! { Token::Int(n) => n }
                                .map_with_span(|n, span| Ident { node: n.to_string(), span: to_span(span) })
                        )
                    )
                    .then(call_args.clone().or_not())
                    .map_with_span(|(name, args), span| match args {
                        Some(args) => (PostfixOp::MethodCall(name, args), to_span(span)),
                        None => (PostfixOp::FieldAccess(name), to_span(span)),
                    }),
                // Index: arr[i] or multi-type-param: Map[K, V]
                // We allow comma-separated exprs to support generic types like Map[K, V] in
                // local function parameter type annotations (e.g., go(m: Map[String, Int]) = ...)
                expr.clone()
                    .separated_by(just(Token::Comma))
                    .at_least(1)
                    .delimited_by(just(Token::LBracket), just(Token::RBracket))
                    .map_with_span(|items, span| {
                        let s = to_span(span.clone());
                        if items.len() == 1 {
                            (PostfixOp::Index(items.into_iter().next().unwrap()), s)
                        } else {
                            // Multiple type params: represent as List (with no tail) so
                            // expr_to_type_expr can distinguish this from a user-written
                            // tuple type arg like List[(Int, String)].
                            // e.g., Map[String, Int] -> Index(Map, List([String, Int]))
                            // This avoids confusing Map[K, V] with List[(K, V)].
                            let list_span = to_span(span);
                            (PostfixOp::Index(Expr::List(items, None, list_span)), s)
                        }
                    }),
                // Try operator: expr?
                just(Token::Question)
                    .map_with_span(|_, span| (PostfixOp::Try, to_span(span))),
            ))
            .repeated(),
        );

        let postfix = postfix.foldl(|lhs, (op, span)| match op {
            PostfixOp::Call(type_args, args) => {
                let full_span = get_span(&lhs).merge(span);
                Expr::Call(Box::new(lhs), type_args, args, full_span)
            }
            PostfixOp::MethodCall(name, args) => {
                let full_span = get_span(&lhs).merge(span);
                // If the "method name" is a numeric tuple index (e.g., pair.0(42)),
                // desugar to Call(FieldAccess(lhs, "0"), args) instead of MethodCall.
                // This allows calling functions stored in tuple fields.
                if name.node.chars().all(|c| c.is_ascii_digit()) {
                    let field_access = Expr::FieldAccess(Box::new(lhs), name, full_span);
                    Expr::Call(Box::new(field_access), vec![], args, full_span)
                } else {
                    Expr::MethodCall(Box::new(lhs), name, args, full_span)
                }
            }
            PostfixOp::FieldAccess(name) => {
                let full_span = get_span(&lhs).merge(span);
                Expr::FieldAccess(Box::new(lhs), name, full_span)
            }
            PostfixOp::Index(idx) => {
                let full_span = get_span(&lhs).merge(span);
                Expr::Index(Box::new(lhs), Box::new(idx), full_span)
            }
            PostfixOp::Try => {
                let full_span = get_span(&lhs).merge(span);
                Expr::Try_(Box::new(lhs), full_span)
            }
            PostfixOp::QualifiedRecord(type_name, fields) => {
                // lhs is the module path (e.g., stdlib.rhtml), type_name is the type (e.g., RHtmlResult)
                // We need to extract the path and combine with type_name to form a qualified type name
                let full_span = get_span(&lhs).merge(span);
                let qualified_name = extract_qualified_path(&lhs, &type_name.node);
                let qualified_ident = Ident { node: qualified_name, span: full_span };
                Expr::Record(qualified_ident, fields, full_span)
            }
            PostfixOp::ChainedTupleAccess(outer_idx, inner_idx) => {
                // t.0.1 was lexed as t . Float("0.1") — apply two FieldAccess ops
                let full_span = get_span(&lhs).merge(span);
                let outer_ident = Ident { node: outer_idx, span: full_span };
                let inner_ident = Ident { node: inner_idx, span: full_span };
                let outer_access = Expr::FieldAccess(Box::new(lhs), outer_ident, full_span);
                Expr::FieldAccess(Box::new(outer_access), inner_ident, full_span)
            }
        });

        // `return`, `break` and `continue` are not values: calling one, as in
        // `return(x: 42, y: 10)`, used to parse as Call(Return, args) and the
        // arguments were lost (issue #82, case 4). Walk the postfix spine and
        // report it. (`return(expr)` with a plain expression never gets here:
        // the expression after `return` consumes the parentheses.)
        let postfix = postfix.validate(|e, span, emit| {
            let mut cur = &e;
            loop {
                match cur {
                    Expr::Call(callee, _, _, _) => {
                        let kw = match callee.as_ref() {
                            Expr::Return(_, _) => Some("return"),
                            Expr::Break(_, _) => Some("break"),
                            Expr::Continue(_) => Some("continue"),
                            _ => None,
                        };
                        if let Some(kw) = kw {
                            emit(Simple::custom(
                                span.clone(),
                                format!("`{}` is not a function and cannot be called with named or multiple arguments", kw),
                            ));
                        }
                        cur = callee;
                    }
                    Expr::MethodCall(recv, _, _, _) => cur = recv,
                    Expr::FieldAccess(obj, _, _) => cur = obj,
                    Expr::Index(coll, _, _) => cur = coll,
                    Expr::Try_(inner, _) => cur = inner,
                    _ => break,
                }
            }
            e
        });

        // Splice: ~expr (only valid inside quote)
        // Has lower precedence than postfix so ~eval("...") parses as ~(eval("..."))
        let splice = just(Token::Tilde)
            .repeated()
            .then(postfix)
            .foldr(|_, rhs| {
                let span = get_span(&rhs);
                Expr::Splice(Box::new(rhs), span)
            })
            .boxed();

        // Unary: -x, !x
        let unary = choice((
            just(Token::Minus).to(UnaryOp::Neg),
            just(Token::Bang).to(UnaryOp::Not),
            just(Token::Not).to(UnaryOp::Not),
        ))
        .repeated()
        .then(splice)
        .foldr(|op, rhs| {
            let span = get_span(&rhs);
            Expr::UnaryOp(op, Box::new(rhs), span)
        })
        .boxed(); // Box to reduce type complexity

        // Binary operators with precedence
        // Skip newlines after operators to allow multi-line expressions
        let nl = skip_newlines();

        // ** (right associative)
        let power = unary.clone().then(
            just(Token::StarStar)
                .to(BinOp::Pow)
                .then(nl.clone().ignore_then(unary.clone()))
                .repeated(),
        );
        let power = power.foldl(|lhs, (op, rhs)| {
            let span = get_span(&lhs).merge(get_span(&rhs));
            Expr::BinOp(Box::new(lhs), op, Box::new(rhs), span)
        });

        // * / %
        let factor = power.clone().then(
            choice((
                just(Token::Star).to(BinOp::Mul),
                just(Token::Slash).to(BinOp::Div),
                just(Token::Percent).to(BinOp::Mod),
            ))
            .then(nl.clone().ignore_then(power))
            .repeated(),
        );
        let factor = factor.foldl(|lhs, (op, rhs)| {
            let span = get_span(&lhs).merge(get_span(&rhs));
            Expr::BinOp(Box::new(lhs), op, Box::new(rhs), span)
        });

        // + -
        let term = factor.clone().then(
            choice((
                just(Token::Plus).to(BinOp::Add),
                just(Token::Minus).to(BinOp::Sub),
            ))
            .then(nl.clone().ignore_then(factor))
            .repeated(),
        );
        let term = term.foldl(|lhs, (op, rhs)| {
            let span = get_span(&lhs).merge(get_span(&rhs));
            Expr::BinOp(Box::new(lhs), op, Box::new(rhs), span)
        })
        .boxed(); // Box to reduce type complexity

        // :: (cons - higher precedence than ++, RIGHT-ASSOCIATIVE)
        // 1 :: 2 :: [3] should parse as 1 :: (2 :: [3]) not (1 :: 2) :: [3]
        let cons = term
            .clone()
            .then(just(Token::ColonColon).ignore_then(nl.clone()).ignore_then(term.clone()).repeated())
            .map(|(first, rest)| {
                if rest.is_empty() {
                    first
                } else {
                    // Fold from right: [1, 2, 3] with base [] becomes 1 :: (2 :: (3 :: []))
                    let mut items: Vec<_> = std::iter::once(first).chain(rest).collect();
                    // Start from the rightmost item and work backwards
                    let mut result = items.pop().unwrap();
                    while let Some(item) = items.pop() {
                        let span = get_span(&item).merge(get_span(&result));
                        result = Expr::BinOp(Box::new(item), BinOp::Cons, Box::new(result), span);
                    }
                    result
                }
            });

        // ++
        let concat = cons
            .clone()
            .then(just(Token::PlusPlus).to(BinOp::Concat).then(nl.clone().ignore_then(cons)).repeated());
        let concat = concat.foldl(|lhs, (op, rhs)| {
            let span = get_span(&lhs).merge(get_span(&rhs));
            Expr::BinOp(Box::new(lhs), op, Box::new(rhs), span)
        });

        // == != < > <= >=
        let comparison = concat.clone().then(
            choice((
                just(Token::EqEq).to(BinOp::Eq),
                just(Token::NotEq).to(BinOp::NotEq),
                just(Token::LtEq).to(BinOp::LtEq),
                just(Token::GtEq).to(BinOp::GtEq),
                just(Token::Lt).to(BinOp::Lt),
                just(Token::Gt).to(BinOp::Gt),
            ))
            .then(nl.clone().ignore_then(concat))
            .repeated(),
        );
        let comparison = comparison.foldl(|lhs, (op, rhs)| {
            let span = get_span(&lhs).merge(get_span(&rhs));
            Expr::BinOp(Box::new(lhs), op, Box::new(rhs), span)
        })
        .boxed(); // Box to reduce type complexity

        // &&
        let and = comparison
            .clone()
            .then(just(Token::AndAnd).to(BinOp::And).then(nl.clone().ignore_then(comparison)).repeated());
        let and = and.foldl(|lhs, (op, rhs)| {
            let span = get_span(&lhs).merge(get_span(&rhs));
            Expr::BinOp(Box::new(lhs), op, Box::new(rhs), span)
        });

        // ||
        let or = and
            .clone()
            .then(just(Token::OrOr).to(BinOp::Or).then(nl.clone().ignore_then(and)).repeated());
        let or = or.foldl(|lhs, (op, rhs)| {
            let span = get_span(&lhs).merge(get_span(&rhs));
            Expr::BinOp(Box::new(lhs), op, Box::new(rhs), span)
        });

        // |> (pipe operator)
        // Allow newlines before |> so multi-line pipe chains can use leading |>
        // (consistent with how method chains allow leading . on a new line)
        let pipe = or
            .clone()
            .then(nl.clone().ignore_then(just(Token::PipeRight)).to(BinOp::Pipe).then(nl.clone().ignore_then(or)).repeated());
        let pipe = pipe.foldl(|lhs, (op, rhs)| {
            let span = get_span(&lhs).merge(get_span(&rhs));
            Expr::BinOp(Box::new(lhs), op, Box::new(rhs), span)
        });

        // Send: pid <- msg
        pipe
            .clone()
            .then(just(Token::LeftArrow).ignore_then(nl.clone().ignore_then(pipe.clone())).or_not())
            .map(|(lhs, rhs)| {
                if let Some(rhs) = rhs {
                    let span = get_span(&lhs).merge(get_span(&rhs));
                    Expr::Send(Box::new(lhs), Box::new(rhs), span)
                } else {
                    lhs
                }
            })
    })
    .boxed()
}

/// Helper enum for postfix operations during parsing.
#[derive(Clone)]
enum PostfixOp {
    Call(Vec<TypeExpr>, Vec<CallArg>),  // (type_args, value_args) - supports named args
    MethodCall(Ident, Vec<CallArg>),    // supports named args
    FieldAccess(Ident),
    Index(Expr),
    Try,
    /// Qualified record construction: .TypeName(base, field: value)
    /// The Ident is the type name (uppercase), Vec<RecordField> are the fields
    QualifiedRecord(Ident, Vec<RecordField>),
    /// Chained tuple access that the lexer ate as a float: .0.1 becomes Float("0.1")
    /// Stores (outer_index, inner_index) as strings
    ChainedTupleAccess(String, String),
}

/// Extract a qualified path from an expression chain and append a type name.
/// E.g., for `stdlib.rhtml` (as FieldAccess chain) and type_name "RHtmlResult",
/// returns "stdlib.rhtml.RHtmlResult"
fn extract_qualified_path(expr: &Expr, type_name: &str) -> String {
    fn extract_path(expr: &Expr) -> String {
        match expr {
            Expr::Var(ident) => ident.node.clone(),
            Expr::FieldAccess(base, field, _) => {
                let base_path = extract_path(base);
                format!("{}.{}", base_path, field.node)
            }
            // Empty record expression (uppercase identifier parsed as record constructor)
            Expr::Record(name, fields, _) if fields.is_empty() => name.node.clone(),
            _ => String::new(),
        }
    }
    let path = extract_path(expr);
    if path.is_empty() {
        type_name.to_string()
    } else {
        format!("{}.{}", path, type_name)
    }
}

/// Get span from an expression.
fn get_span(expr: &Expr) -> Span {
    match expr {
        Expr::Int(_, s) => *s,
        Expr::Int8(_, s) => *s,
        Expr::Int16(_, s) => *s,
        Expr::Int32(_, s) => *s,
        Expr::UInt8(_, s) => *s,
        Expr::UInt16(_, s) => *s,
        Expr::UInt32(_, s) => *s,
        Expr::UInt64(_, s) => *s,
        Expr::BigInt(_, s) => *s,
        Expr::Float(_, s) => *s,
        Expr::Float32(_, s) => *s,
        Expr::Decimal(_, s) => *s,
        Expr::String(_, s) => *s,
        Expr::Char(_, s) => *s,
        Expr::Bool(_, s) => *s,
        Expr::Unit(s) => *s,
        Expr::Wildcard(s) => *s,
        Expr::Var(id) => id.span,
        Expr::BinOp(_, _, _, s) => *s,
        Expr::UnaryOp(_, _, s) => *s,
        Expr::Call(_, _, _, s) => *s,
        Expr::MethodCall(_, _, _, s) => *s,
        Expr::FieldAccess(_, _, s) => *s,
        Expr::Index(_, _, s) => *s,
        Expr::Lambda(_, _, s) => *s,
        Expr::If(_, _, _, s) => *s,
        Expr::Match(_, _, s) => *s,
        Expr::Tuple(_, s) => *s,
        Expr::List(_, _, s) => *s,
        Expr::Map(_, s) => *s,
        Expr::Set(_, s) => *s,
        Expr::Record(_, _, s) => *s,
        Expr::RecordUpdate(_, _, _, s) => *s,
        Expr::Block(_, s) => *s,
        Expr::Try(_, _, _, s) => *s,
        Expr::Do(_, s) => *s,
        Expr::Receive(_, _, s) => *s,
        Expr::Spawn(_, _, _, s) => *s,
        Expr::Send(_, _, s) => *s,
        Expr::Try_(_, s) => *s,
        Expr::Quote(_, s) => *s,
        Expr::Splice(_, s) => *s,
        Expr::While(_, _, s) => *s,
        Expr::For(_, _, _, _, s) => *s,
        Expr::Break(_, s) => *s,
        Expr::Continue(s) => *s,
        Expr::Return(_, s) => *s,
        Expr::TypeAscription(_, _, s) => *s,
    }
}

/// Parser for type parameters: `[T]` or `[K: Eq + Hash, V]`
fn type_params() -> impl Parser<Token, Vec<TypeParam>, Error = Simple<Token>> + Clone {
    let constraint = type_name();
    let constraints = constraint
        .separated_by(just(Token::Plus))
        .at_least(1);

    let param = any_ident()
        .then(just(Token::Colon).ignore_then(constraints).or_not())
        .map(|(name, constraints)| TypeParam {
            name,
            constraints: constraints.unwrap_or_default(),
        });

    param
        .separated_by(just(Token::Comma))
        .delimited_by(just(Token::LBracket), just(Token::RBracket))
        .or_not()
        .map(|params| params.unwrap_or_default())
}

/// Parser for function parameter (pattern with optional type and default value).
/// Syntax: `pattern`, `pattern: Type`, `pattern = default`, `pattern: Type = default`
fn fn_param() -> impl Parser<Token, FnParam, Error = Simple<Token>> + Clone {
    pattern()
        .then(just(Token::Colon).ignore_then(type_expr()).or_not())
        .then(just(Token::Eq).ignore_then(expr()).or_not())
        .map(|((pattern, ty), default)| FnParam { pattern, ty, default })
}

/// Parser for a function definition.
fn fn_def() -> impl Parser<Token, FnDef, Error = Simple<Token>> + Clone {
    visibility()
        .then(ident())
        .then(type_params())  // Optional type parameters: [T: Hash, U]
        .then(
            fn_param()
                .separated_by(just(Token::Comma))
                .delimited_by(just(Token::LParen), just(Token::RParen)),
        )
        .then(just(Token::When).ignore_then(expr()).or_not())
        .then(just(Token::RightArrow).ignore_then(type_expr()).or_not())
        .then_ignore(skip_newlines())
        .then_ignore(just(Token::Eq))
        .then_ignore(skip_newlines())
        .then(expr())
        .map_with_span(|((((((vis, name), type_params), params), guard), return_type), body), span| {
            let clause = FnClause {
                params,
                guard,
                return_type,
                body,
                span: to_span(span.clone()),
            };
            FnDef {
                visibility: vis,
                doc: None,
                decorators: vec![],
                span: to_span(span),
                name,
                type_params,
                outer_type_params: Default::default(),
                clauses: vec![clause],
                is_template: false,
            }
        })
}

/// Parser for a template function definition.
fn template_def() -> impl Parser<Token, FnDef, Error = Simple<Token>> + Clone {
    just(Token::Pub)
        .or_not()
        .then_ignore(just(Token::Template))
        .then(ident())
        .then(type_params())
        .then(
            fn_param()
                .separated_by(just(Token::Comma))
                .delimited_by(just(Token::LParen), just(Token::RParen)),
        )
        .then(just(Token::When).ignore_then(expr()).or_not())
        .then(just(Token::RightArrow).ignore_then(type_expr()).or_not())
        .then_ignore(skip_newlines())
        .then_ignore(just(Token::Eq))
        .then_ignore(skip_newlines())
        .then(expr())
        .map_with_span(|((((((vis, name), type_params), params), guard), return_type), body), span| {
            let clause = FnClause {
                params,
                guard,
                return_type,
                body,
                span: to_span(span.clone()),
            };
            FnDef {
                visibility: if vis.is_some() { Visibility::Public } else { Visibility::Private },
                doc: None,
                decorators: vec![],
                span: to_span(span),
                name,
                type_params,
                outer_type_params: Default::default(),
                clauses: vec![clause],
                is_template: true,
            }
        })
}

/// Parser for a decorator: @name or @name(args)
fn decorator() -> impl Parser<Token, Decorator, Error = Simple<Token>> + Clone {
    just(Token::At)
        .ignore_then(ident())
        .then(
            expr()
                .separated_by(just(Token::Comma))
                .delimited_by(just(Token::LParen), just(Token::RParen))
                .or_not()
        )
        .map_with_span(|(name, args), span| Decorator {
            name,
            args: args.unwrap_or_default(),
            span: to_span(span),
        })
}

/// Parser for a function with decorators: @dec1 @dec2 fn_name(...) = ...
fn decorated_fn_def() -> impl Parser<Token, FnDef, Error = Simple<Token>> + Clone {
    decorator()
        .then_ignore(skip_newlines())
        .repeated()
        .at_least(1)
        .then(fn_def())
        .map(|(decorators, mut fn_def)| {
            fn_def.decorators = decorators;
            fn_def
        })
}

/// Parser for variant fields.
fn variant_fields() -> impl Parser<Token, VariantFields, Error = Simple<Token>> + Clone {
    let nl = just(Token::Newline).repeated();
    let comma_sep = nl.clone().ignore_then(just(Token::Comma)).then_ignore(nl.clone());

    let positional = nl.clone()
        .ignore_then(type_expr())
        .separated_by(comma_sep.clone())
        .at_least(1)
        .then_ignore(nl.clone())
        .delimited_by(just(Token::LParen), just(Token::RParen))
        .map(VariantFields::Positional);

    let field = just(Token::Private)
        .or_not()
        .then(ident())
        .then_ignore(just(Token::Colon))
        .then(type_expr())
        .map(|((private, name), ty)| Field {
            private: private.is_some(),
            name,
            ty,
        });

    let named = nl.clone()
        .ignore_then(field)
        .separated_by(comma_sep)
        .allow_trailing()
        .then_ignore(nl.clone())
        .delimited_by(just(Token::LBrace), just(Token::RBrace))
        .map(VariantFields::Named);

    choice((positional, named))
        .or_not()
        .map(|fields| fields.unwrap_or(VariantFields::Unit))
}

/// Parser for type body (record, variant, alias, or empty).
fn type_body() -> impl Parser<Token, TypeBody, Error = Simple<Token>> + Clone {
    let nl = just(Token::Newline).repeated();
    let comma_sep = nl.clone().ignore_then(just(Token::Comma)).then_ignore(nl.clone());

    let field = just(Token::Private)
        .or_not()
        .then(ident())
        .then_ignore(just(Token::Colon))
        .then(type_expr())
        .map(|((private, name), ty)| Field {
            private: private.is_some(),
            name,
            ty,
        });

    let record = nl.clone()
        .ignore_then(field)
        .separated_by(comma_sep)
        .allow_trailing()
        .then_ignore(nl.clone())
        .delimited_by(just(Token::LBrace), just(Token::RBrace))
        .map(TypeBody::Record);

    let variant_item = type_name()
        .then(variant_fields())
        .map(|(name, fields)| Variant { name, fields });

    // Variants: | Variant1 | Variant2(T) | Variant3{field: Type}
    // Can start with | or not. Allow newlines before/between variants.
    let variant_sep = nl.clone().then(just(Token::Pipe)).then(nl.clone());

    // Case 1: Explicit pipe prefix → always a variant (even single: | Foo)
    // Parse as: | Item1 (| Item2 (| Item3 ...)?)
    let pipe_prefixed_item = nl.clone()
        .ignore_then(just(Token::Pipe))
        .then_ignore(nl.clone())
        .ignore_then(variant_item.clone());
    let variant_with_pipe = pipe_prefixed_item.clone()
        .then(pipe_prefixed_item.repeated())
        .map(|(first, rest)| {
            let mut variants = vec![first];
            variants.extend(rest);
            TypeBody::Variant(variants)
        });

    // Case 2: No pipe prefix, first item has fields → variant (single or multi)
    // e.g., Wrap(Int) or Ok(value) | Err(msg)
    let variant_item_with_fields = type_name()
        .then(variant_fields())
        .try_map(|(name, fields), span| {
            match &fields {
                VariantFields::Unit => Err(Simple::custom(span, "expected variant fields")),
                _ => Ok(Variant { name, fields }),
            }
        });
    let variant_no_pipe_with_fields = variant_item_with_fields
        .then(variant_sep.clone().ignore_then(variant_item.clone()).repeated())
        .map(|(first, rest)| {
            let mut variants = vec![first];
            variants.extend(rest);
            TypeBody::Variant(variants)
        });

    // Case 3: No pipe prefix, multiple items → multi-constructor variant
    // e.g., type Color = Red | Green | Blue
    let variant_no_pipe_multi = variant_item.clone()
        .then(variant_sep.ignore_then(variant_item).repeated().at_least(1))
        .map(|(first, rest)| {
            let mut variants = vec![first];
            variants.extend(rest);
            TypeBody::Variant(variants)
        });

    // Type alias: just a type expression (includes single bare name like `Int`)
    let alias = type_expr().map(TypeBody::Alias);

    choice((record, variant_with_pipe, variant_no_pipe_with_fields, variant_no_pipe_multi, alias))
}

/// Parser for type definition.
/// Supports: `type Name = ...`, `var type Name = ...`, `reactive Name = ...`
fn type_def() -> impl Parser<Token, TypeDef, Error = Simple<Token>> + Clone {
    // Regular type: [var] type Name = ...
    let regular_type = {
        let mutable = just(Token::Var).or_not().map(|v| v.is_some());

        visibility()
            .then(mutable)
            .then_ignore(just(Token::Type))
            .then(type_name())
            .then(type_params())
            .then(just(Token::Eq).ignore_then(type_body()).or_not())
            .map_with_span(|((((vis, mutable), name), type_params), body), span| TypeDef {
                visibility: vis,
                doc: None,
                decorators: vec![],
                mutable,
                reactive: false,
                name,
                type_params,
                body: body.unwrap_or(TypeBody::Empty),
                span: to_span(span),
            })
    };

    // Reactive type: reactive Name = { ... }
    let reactive_type = visibility()
        .then_ignore(just(Token::Reactive))
        .then(type_name())
        .then(type_params())
        .then(just(Token::Eq).ignore_then(type_body()).or_not())
        .map_with_span(|(((vis, name), type_params), body), span| TypeDef {
            visibility: vis,
            doc: None,
            decorators: vec![],
            mutable: false,
            reactive: true,
            name,
            type_params,
            body: body.unwrap_or(TypeBody::Empty),
            span: to_span(span),
        });

    choice((reactive_type, regular_type))
}

/// Parser for a type definition with decorators: @derive(Eq, Hash) type Name = ...
fn decorated_type_def() -> impl Parser<Token, TypeDef, Error = Simple<Token>> + Clone {
    decorator()
        .then_ignore(skip_newlines())
        .repeated()
        .at_least(1)
        .then(type_def())
        .map(|(decorators, mut type_def)| {
            type_def.decorators = decorators;
            type_def
        })
}

/// Parser for a binding (top-level or local).
/// Supports: `x = 5`, `x: Int = 5`, `var x = 5`, `var x: Int = 5`
/// Also supports: `pub x = 5`, `pub var x = 5` for module-level bindings
fn binding() -> impl Parser<Token, Binding, Error = Simple<Token>> + Clone {
    let mutable = just(Token::Var).or_not().map(|v| v.is_some());

    // Parse pattern with optional type annotation (TypeScript/Rust-style: name: Type = value)
    // Syntax: `visibility? var? pattern (: Type)? = expr`
    visibility()
        .then(mutable)
        .then(pattern())
        .then(just(Token::Colon).ignore_then(type_expr()).or_not())
        .then_ignore(just(Token::Eq))
        .then(expr())
        .map_with_span(|((((visibility, mutable), pattern), ty), value), span| Binding {
            visibility,
            mutable,
            pattern,
            ty,
            value,
            span: to_span(span),
        })
}


/// Parser for module-level mutable variable definition (mvar).
/// Syntax: `mvar name: Type = expr` or `pub mvar name: Type = expr`
/// Type annotation is required for thread-safe shared state.
fn mvar_def() -> impl Parser<Token, MvarDef, Error = Simple<Token>> + Clone {
    let visibility = just(Token::Pub).or_not().map(|v| {
        if v.is_some() { Visibility::Public } else { Visibility::Private }
    });

    visibility
        .then_ignore(just(Token::Mvar))
        .then(ident())
        .then_ignore(just(Token::Colon))
        .then(type_expr())
        .then_ignore(just(Token::Eq))
        .then(expr())
        .map_with_span(|(((vis, name), ty), value), span| MvarDef {
            visibility: vis,
            name,
            ty,
            value,
            span: to_span(span),
        })
}

/// Parser for constant definition.
/// Syntax: `const NAME = literal` or `pub const NAME = literal`
/// Constants can use any identifier (lowercase or UPPERCASE).
fn const_def() -> impl Parser<Token, ConstDef, Error = Simple<Token>> + Clone {
    let visibility = just(Token::Pub).or_not().map(|v| {
        if v.is_some() { Visibility::Public } else { Visibility::Private }
    });

    visibility
        .then_ignore(just(Token::Const))
        .then(any_ident())  // Allow both lowercase and UPPERCASE names
        .then(just(Token::Colon).ignore_then(type_expr()).or_not())
        .then_ignore(just(Token::Eq))
        .then(expr())  // We accept any expr but will validate it's a literal at compile time
        .map_with_span(|(((vis, name), ty), value), span| ConstDef {
            visibility: vis,
            name,
            ty,
            value,
            span: to_span(span),
        })
}

/// Parser for method/operator names (identifiers or operators like ==, !=, <, etc.)
fn method_name() -> impl Parser<Token, Ident, Error = Simple<Token>> + Clone {
    choice((
        ident(),
        filter_map(|span, tok| {
            let name = match &tok {
                Token::EqEq => "==",
                Token::NotEq => "!=",
                Token::Lt => "<",
                Token::Gt => ">",
                Token::LtEq => "<=",
                Token::GtEq => ">=",
                Token::Plus => "+",
                Token::Minus => "-",
                Token::Star => "*",
                Token::Slash => "/",
                Token::Percent => "%",
                Token::StarStar => "**",
                Token::PlusPlus => "++",
                Token::PipeRight => "|>",
                _ => return Err(Simple::expected_input_found(span, vec![], Some(tok))),
            };
            Ok(make_ident(name.to_string(), to_span(span)))
        }),
    ))
}

/// Parser for trait definition.
/// Syntax: `trait Name ... end` or `pub trait Name ... end`
fn trait_def() -> impl Parser<Token, TraitDef, Error = Simple<Token>> + Clone {
    let nl = just(Token::Newline).repeated();

    let visibility = just(Token::Pub).or_not().map(|v| {
        if v.is_some() { Visibility::Public } else { Visibility::Private }
    });

    let super_traits = just(Token::Colon)
        .ignore_then(type_name().separated_by(just(Token::Comma)))
        .or_not()
        .map(|t| t.unwrap_or_default());

    let method_param = pattern()
        .then(just(Token::Colon).ignore_then(type_expr()).or_not())
        .then(just(Token::Eq).ignore_then(expr()).or_not())
        .map(|((pattern, ty), default)| FnParam { pattern, ty, default });

    // Method-level type params may carry bounds like [T: Base + Show]; the
    // bound is enforced structurally by the method body's usage (a call on a
    // value of type T needs the impl at monomorphization), so only the names
    // are recorded here, as in TraitMethod::type_params.
    let method_type_params = type_name()
        .then(
            just(Token::Colon)
                .ignore_then(type_name().separated_by(just(Token::Plus)).at_least(1))
                .or_not(),
        )
        .map(|(name, _bounds)| name)
        .separated_by(just(Token::Comma))
        .delimited_by(just(Token::LBracket), just(Token::RBracket))
        .or_not()
        .map(|t| t.unwrap_or_default());

    let method = nl.clone()
        .ignore_then(method_name())
        .then(method_type_params)
        .then(
            method_param
                .separated_by(just(Token::Comma))
                .delimited_by(just(Token::LParen), just(Token::RParen)),
        )
        .then(just(Token::RightArrow).ignore_then(type_expr()).or_not())
        .then(just(Token::Eq).ignore_then(expr()).or_not())
        .map_with_span(|((((name, type_params), params), return_type), default_impl), span| TraitMethod {
            name,
            type_params,
            params,
            return_type,
            default_impl,
            span: to_span(span),
        });

    visibility
        .then_ignore(just(Token::Trait))
        .then(type_name())
        .then(super_traits)
        .then(method.repeated())
        .then_ignore(nl.clone())
        .then_ignore(just(Token::End).or_not())
        .map_with_span(|(((vis, name), super_traits), methods), span| TraitDef {
            visibility: vis,
            doc: None,
            name,
            super_traits,
            methods,
            span: to_span(span),
        })
}

/// Parser for trait implementation.
fn trait_impl() -> impl Parser<Token, TraitImpl, Error = Simple<Token>> + Clone {
    let nl = just(Token::Newline).repeated();

    // The constrained name is a type parameter, which is written in uppercase
    // (`when T: Desc`), but accept lowercase too for backwards compatibility.
    let constraint = type_name()
        .or(ident())
        .then_ignore(just(Token::Colon))
        .then(type_name().separated_by(just(Token::Plus)).at_least(1));

    // `when` must be followed by at least one constraint: with zero allowed,
    // `Box[T]: Desc when T: Desc` used to parse as an empty when-clause followed
    // by a SECOND trait impl `T: Desc`, which silently stole the methods.
    let when_clause = just(Token::When)
        .ignore_then(constraint.separated_by(just(Token::Comma)).at_least(1))
        .or_not()
        .map(|w| w.unwrap_or_default());

    // Trait method definitions must NOT have `pub` visibility — `pub` signals
    // the start of a new top-level item, not a trait method.  Using fn_def()
    // here would greedily consume `pub foo() = …` that comes AFTER the trait
    // impl block, silently hiding it from the module's public exports.
    // We create a variant of fn_def that never accepts `pub`.
    let trait_method_def = ident()
        .then(type_params())
        .then(
            fn_param()
                .separated_by(just(Token::Comma))
                .delimited_by(just(Token::LParen), just(Token::RParen)),
        )
        .then(just(Token::When).ignore_then(expr()).or_not())
        .then(just(Token::RightArrow).ignore_then(type_expr()).or_not())
        .then_ignore(skip_newlines())
        .then_ignore(just(Token::Eq))
        .then_ignore(skip_newlines())
        .then(expr())
        .map_with_span(|(((((name, type_params), params), guard), return_type), body), span| {
            let clause = FnClause {
                params,
                guard,
                return_type,
                body,
                span: to_span(span.clone()),
            };
            FnDef {
                visibility: Visibility::Private,
                doc: None,
                decorators: vec![],
                span: to_span(span),
                name,
                type_params,
                outer_type_params: Default::default(),
                clauses: vec![clause],
                is_template: false,
            }
        });

    // Allow newlines between function definitions in trait impls
    let fn_with_nl = nl.clone().ignore_then(trait_method_def);

    // Allow optional `pub` before `Type: Trait` — the keyword is discarded since
    // trait impls inherit visibility from the trait definition itself.
    // Use concrete_type_expr() (not type_expr()) to prevent parsing lowercase bindings
    // like `y: Int = 5` as trait impls.
    just(Token::Pub)
        .or_not()
        .ignore_then(concrete_type_expr())
        .then_ignore(just(Token::Colon))
        .then(type_name())
        .then(when_clause)
        .then(fn_with_nl.repeated())
        .then_ignore(nl.clone())
        .then_ignore(just(Token::End).or_not())
        .map_with_span(|(((ty, trait_name), when_clause), methods), span| TraitImpl {
            ty,
            trait_name,
            when_clause,
            methods,
            span: to_span(span),
        })
}

/// Parser for use statement.
/// Supports three syntaxes:
/// 1. `use module.path.*` - import all public functions
/// 2. `use module.path.{name1, name2}` - import multiple names (can be multi-line)
/// 3. `use module.path.name` or `use module.path.name as alias` - import single name
fn use_stmt() -> impl Parser<Token, UseStmt, Error = Simple<Token>> + Clone {
    let nl = just(Token::Newline).repeated();
    let comma_sep = nl.clone().ignore_then(just(Token::Comma)).then_ignore(nl.clone());

    let use_item = any_ident()
        .then(
            just(Token::LowerIdent("as".to_string()))
                .ignore_then(any_ident())
                .or_not(),
        )
        .map(|(name, alias)| UseItem { name, alias });

    let braced_imports = nl.clone()
        .ignore_then(use_item)
        .separated_by(comma_sep)
        .allow_trailing()
        .then_ignore(nl.clone())
        .delimited_by(just(Token::LBrace), just(Token::RBrace))
        .map(UseImports::Named);

    // Option 1: use module.path.* or use module.path.{a, b}
    let with_braces_or_star = just(Token::Use)
        .ignore_then(any_ident().separated_by(just(Token::Dot)).at_least(1))
        .then_ignore(just(Token::Dot))
        .then(choice((
            just(Token::Star).to(UseImports::All),
            braced_imports,
        )))
        .map_with_span(|(path, imports), span| UseStmt {
            path,
            imports,
            span: to_span(span),
        });

    // Option 2: use module.path.name or use module.path.name as alias
    let single_import = just(Token::Use)
        .ignore_then(any_ident().separated_by(just(Token::Dot)).at_least(2))
        .then(
            just(Token::LowerIdent("as".to_string()))
                .ignore_then(any_ident())
                .or_not()
        )
        .map_with_span(|(mut path, alias), span| {
            let name = path.pop().unwrap();
            UseStmt {
                path,
                imports: UseImports::Named(vec![UseItem { name, alias }]),
                span: to_span(span),
            }
        });

    // Option 3: bare `use module` with no dot — emit a helpful error
    let bare_import = just(Token::Use)
        .ignore_then(any_ident())
        .validate(|name, span, emit| {
            let n = name.node.clone();
            emit(Simple::custom(
                span.clone(),
                format!(
                    "bare `use {n}` is not valid — use `use {n}.*` to import all public names, or `use {n}.{{SomeName}}` to import specific names"
                ),
            ));
            UseStmt {
                path: vec![name],
                imports: UseImports::All,
                span: to_span(span),
            }
        });

    with_braces_or_star.or(single_import).or(bare_import)
}

/// Parser for test definition.
fn test_def() -> impl Parser<Token, TestDef, Error = Simple<Token>> + Clone {
    just(Token::Test)
        .ignore_then(filter_map(|span, tok| match tok {
            Token::String(s) | Token::SingleQuoteString(s) => Ok(string_token_text(&s)),
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        }))
        .then_ignore(just(Token::Eq))
        .then(expr())
        .map_with_span(|(name, body), span| TestDef {
            name,
            body,
            span: to_span(span),
        })
}

/// Parser for extern declaration.
fn extern_decl() -> impl Parser<Token, ExternDecl, Error = Simple<Token>> + Clone {
    let extern_type = just(Token::Extern)
        .then(just(Token::Type))
        .ignore_then(type_name())
        .map(|name| ExternKind::Type { name });

    let extern_param = ident()
        .then_ignore(just(Token::Colon))
        .then(type_expr());

    let extern_fn = just(Token::Extern)
        .ignore_then(ident())
        .then(
            extern_param
                .separated_by(just(Token::Comma))
                .delimited_by(just(Token::LParen), just(Token::RParen)),
        )
        .then_ignore(just(Token::RightArrow))
        .then(type_expr())
        .then_ignore(just(Token::From))
        .then(filter_map(|span, tok| match tok {
            Token::String(s) | Token::SingleQuoteString(s) => Ok(string_token_text(&s)),
            _ => Err(Simple::expected_input_found(span, vec![], Some(tok))),
        }))
        .map(|(((name, params), return_type), from)| ExternKind::Function {
            name,
            params,
            return_type,
            from,
        });

    choice((extern_type, extern_fn)).map_with_span(|kind, span| ExternDecl {
        kind,
        span: to_span(span),
    })
}

/// Parser for top-level items (using recursive for nested modules).
fn item() -> impl Parser<Token, Item, Error = Simple<Token>> + Clone {
    recursive(|item| {
        // Skip newlines between items
        let nl = just(Token::Newline).repeated();

        // Clone the recursive reference for use in module_def
        // Each item in a module can be preceded by newlines
        let item_with_nl = nl.clone().ignore_then(item.clone());

        // Module definition (uses recursive item)
        let module_def = visibility()
            .then_ignore(just(Token::Module))
            .then(type_name())
            .then(item_with_nl.clone().repeated())
            .then_ignore(nl.clone())
            .then_ignore(just(Token::End))
            .map_with_span(|((vis, name), items), span| {
                Item::ModuleDef(ModuleDef {
                    visibility: vis,
                    name,
                    items,
                    span: to_span(span),
                })
            })
            .boxed();

        choice((
            module_def,  // Must be first to handle nested modules
            decorated_type_def().map(Item::TypeDef),  // Decorated types (before type_def)
            type_def().map(Item::TypeDef),
            trait_def().map(Item::TraitDef),
            mvar_def().map(Item::MvarDef),  // Must be before trait_impl to parse 'mvar x = ...'
            const_def().map(Item::ConstDef),  // Must be before trait_impl to parse 'const x = ...'
            trait_impl().map(Item::TraitImpl),  // Must be after const_def since uppercase names can match
            test_def().map(Item::Test),
            extern_decl().map(Item::Extern),
            use_stmt().map(Item::Use),
            template_def().map(Item::FnDef),  // Template functions (before fn_def)
            decorated_fn_def().map(Item::FnDef),  // Decorated functions (before fn_def)
            fn_def().map(Item::FnDef),
            binding().map(Item::Binding),
        ))
    })
    .boxed()
}

/// Parser for a complete module/file.
fn module() -> impl Parser<Token, Module, Error = Simple<Token>> + Clone {
    // Skip newlines between and around items
    let newlines = just(Token::Newline).repeated();

    newlines.clone()
        .ignore_then(
            item()
                .then_ignore(newlines.clone())
                .repeated()
        )
        .then_ignore(end())
        .map(|items| Module { name: None, items })
}

/// Scan a token list for OutOfRangeInt tokens and convert them to parse errors.
/// Returns the errors found. These should be reported alongside any parse errors.
/// Check whether the negated value of a typed int literal text is in range.
/// For example, "32768i16" negated is -32768 which IS in range for Int16.
fn negated_in_range(text: &str) -> bool {
    if let Some(d) = text.strip_suffix("i8") {
        let n: i64 = d.replace('_', "").parse().unwrap_or(i64::MAX);
        n <= 128  // -128 is valid for i8
    } else if let Some(d) = text.strip_suffix("i16") {
        let n: i64 = d.replace('_', "").parse().unwrap_or(i64::MAX);
        n <= 32768  // -32768 is valid for i16
    } else if let Some(d) = text.strip_suffix("i32") {
        let n: i64 = d.replace('_', "").parse().unwrap_or(i64::MAX);
        n <= 2147483648  // -2147483648 is valid for i32
    } else {
        false  // unsigned types can't be negated into range
    }
}

/// Whether a token can END an expression. A `-` right after such a token is
/// the binary operator, so a following out-of-range literal must NOT absorb
/// it: `a - 128i8` is a subtraction with an invalid literal, not `a (-128i8)`.
fn token_ends_expr(tok: &Token) -> bool {
    matches!(
        tok,
        Token::LowerIdent(_)
            | Token::UpperIdent(_)
            | Token::Int(_)
            | Token::HexInt(_)
            | Token::BinInt(_)
            | Token::Int8(_)
            | Token::Int16(_)
            | Token::Int32(_)
            | Token::UInt8(_)
            | Token::UInt16(_)
            | Token::UInt32(_)
            | Token::UInt64(_)
            | Token::BigInt(_)
            | Token::OutOfRangeInt(_)
            | Token::Float(_)
            | Token::Float32(_)
            | Token::String(_)
            | Token::SingleQuoteString(_)
            | Token::Char(_)
            | Token::RParen
            | Token::RBracket
            | Token::RBrace
            | Token::SelfKw
    )
}

/// Whether the Minus at index `i` is in PREFIX position (negation), judged by
/// the token before it.
fn minus_is_prefix(tokens: &[(Token, std::ops::Range<usize>)], i: usize) -> bool {
    i == 0 || !token_ends_expr(&tokens[i - 1].0)
}

/// Scan the token list for LexError tokens (characters the lexer does not
/// recognise) and convert them to parse errors. They used to be silently
/// dropped, so `\x + 1` compiled as `x + 1` (issue #82, case 5).
fn extract_lex_errors(tokens: &[(Token, std::ops::Range<usize>)]) -> Vec<Simple<Token>> {
    tokens.iter().filter_map(|(tok, span)| {
        if let Token::LexError(s) = tok {
            Some(Simple::custom(span.clone(), format!("unrecognised character `{}`", s)))
        } else {
            None
        }
    }).collect()
}

fn extract_out_of_range_int_errors(tokens: &[(Token, std::ops::Range<usize>)]) -> Vec<Simple<Token>> {
    tokens.iter().enumerate().filter_map(|(i, (tok, span))| {
        if let Token::OutOfRangeInt(s) = tok {
            // Check if preceded by a PREFIX Minus token - if so, -value might be in range
            let preceded_by_minus =
                i > 0 && tokens[i - 1].0 == Token::Minus && minus_is_prefix(tokens, i - 1);
            if preceded_by_minus && negated_in_range(s) {
                // -32768i16 is valid even though 32768i16 overflows: allow it
                return None;
            }
            let msg = crate::lexer::typed_int_overflow_error(s)
                .unwrap_or_else(|| format!("integer literal `{}` is out of range", s));
            Some(Simple::custom(span.clone(), msg))
        } else {
            None
        }
    }).collect()
}

/// Transform token stream: merge `Minus` + `OutOfRangeInt` into a single negative typed int
/// token when the negated value is in range (e.g., `-128i8` is valid).
fn merge_negated_out_of_range_ints(tokens: Vec<(Token, std::ops::Range<usize>)>) -> Vec<(Token, std::ops::Range<usize>)> {
    let mut result = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i].0 == Token::Minus && i + 1 < tokens.len() && minus_is_prefix(&tokens, i) {
            if let Token::OutOfRangeInt(ref s) = tokens[i + 1].0 {
                if negated_in_range(s) {
                    // Merge the two tokens into a single negative typed int token
                    let merged_span = tokens[i].1.start..tokens[i + 1].1.end;
                    let new_tok = if let Some(d) = s.strip_suffix("i8") {
                        let n: i64 = d.replace('_', "").parse().unwrap_or(0);
                        Token::Int8((-n) as i8)
                    } else if let Some(d) = s.strip_suffix("i16") {
                        let n: i64 = d.replace('_', "").parse().unwrap_or(0);
                        Token::Int16((-n) as i16)
                    } else if let Some(d) = s.strip_suffix("i32") {
                        let n: i64 = d.replace('_', "").parse().unwrap_or(0);
                        Token::Int32((-n) as i32)
                    } else {
                        // Shouldn't happen if negated_in_range returned true
                        result.push(tokens[i].clone());
                        i += 1;
                        continue;
                    };
                    result.push((new_tok, merged_span));
                    i += 2;
                    continue;
                }
            }
        }
        result.push(tokens[i].clone());
        i += 1;
    }
    result
}

/// Parse source code into a module.
pub fn parse(source: &str) -> (Option<Module>, Vec<Simple<Token>>) {
    // Filter out comment tokens - they're kept for syntax highlighting only
    let tokens: Vec<_> = crate::lexer::lex(source)
        .filter(|(tok, _)| !matches!(tok, Token::Comment | Token::MultiLineComment))
        .collect();

    // Merge `-128i8` style negated out-of-range literals into single tokens
    let tokens = merge_negated_out_of_range_ints(tokens);
    let len = source.len();

    // Pre-check for out-of-range typed integer literals and report them immediately
    let mut out_of_range_errors = extract_out_of_range_int_errors(&tokens);
    if !out_of_range_errors.is_empty() {
        // Return the out-of-range errors directly without parsing further
        return (None, out_of_range_errors);
    }

    // Pre-check for characters the lexer did not recognise
    let lex_errors = extract_lex_errors(&tokens);
    if !lex_errors.is_empty() {
        return (None, lex_errors);
    }

    let (result, errors) = module().parse_recovery(chumsky::Stream::from_iter(
        len..len + 1,
        tokens.clone().into_iter(),
    ));

    // When parsing failed and the token stream has an unmatched `(`, `[` or `{`,
    // the grammar's own error usually blames correct code far from the mistake
    // (newlines are skipped inside parentheses). Report the unclosed opener instead.
    if !errors.is_empty() {
        if let Some(unclosed) = unclosed_delimiter_error(&tokens, source) {
            return (result, vec![unclosed]);
        }
    }

    // A syntax error anywhere in a lambda body makes the lambda alternative
    // fail; the enclosing parser then re-parses the parameter as a plain
    // expression and blames the `=>`, however deep the real mistake is
    // (issue #69, bug 13). When the failure is "unexpected `=>`", re-parse
    // the tokens after the arrow as an expression and report the error
    // inside the body instead. A body that parses cleanly keeps the
    // original error (the mistake is elsewhere).
    if errors.len() == 1 && matches!(errors[0].found(), Some(Token::FatArrow)) {
        let arrow_end = errors[0].span().end;
        let body_tokens: Vec<_> = tokens
            .iter()
            .filter(|(_, sp)| sp.start >= arrow_end)
            .cloned()
            .collect();
        if !body_tokens.is_empty() {
            let (_, body_errors) = expr().parse_recovery(chumsky::Stream::from_iter(
                len..len + 1,
                body_tokens.into_iter(),
            ));
            if let Some(be) = body_errors.into_iter().max_by_key(|e| e.span().start) {
                if be.span().start > arrow_end {
                    return (result, vec![be]);
                }
            }
        }
    }

    // An assignment in expression position (`setN(x) = n = x`) fails with a
    // bare "unexpected `=`". Say what to do about it (issue #84): an
    // assignment is a statement and must be inside a block.
    let errors: Vec<Simple<Token>> = errors
        .into_iter()
        .map(|e| {
            if matches!(e.found(), Some(Token::Eq)) {
                Simple::custom(
                    e.span(),
                    "unexpected `=`: an assignment cannot be used as an expression here; wrap it in a block, e.g. `{ x = ... }`",
                )
            } else {
                e
            }
        })
        .collect();
    let mut errors = errors;

    errors.append(&mut out_of_range_errors);
    (result, errors)
}

/// A delimiter that has been opened but not yet closed, for
/// `unclosed_delimiter_error`.
struct OpenDelimiter {
    tok: Token,
    close: Token,
    span: std::ops::Range<usize>,
    line: usize,
    indent: usize,
}

fn closing_delimiter(open: &Token) -> Option<Token> {
    match open {
        Token::LParen => Some(Token::RParen),
        Token::LBracket => Some(Token::RBracket),
        Token::LBrace => Some(Token::RBrace),
        _ => None,
    }
}

fn is_closing_delimiter(tok: &Token) -> bool {
    matches!(tok, Token::RParen | Token::RBracket | Token::RBrace)
}

/// Indentation of the line containing `pos`, in columns. A tab advances to
/// the next multiple of four, so a body indented with tabs under a line
/// indented with spaces still counts as deeper.
fn indent_at(source: &str, pos: usize) -> usize {
    let start = source[..pos.min(source.len())].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let mut columns = 0;
    for c in source[start..].chars() {
        match c {
            ' ' => columns += 1,
            '\t' => columns = (columns / 4 + 1) * 4,
            _ => break,
        }
    }
    columns
}

/// The span just after the token that ends at `end`, where a missing closing
/// delimiter belongs. It covers the next character (usually the line break)
/// so that renderers and editors have something to underline, and is empty
/// at the end of the input.
fn missing_closer_span(end: usize, source: &str) -> std::ops::Range<usize> {
    match source.get(end..).and_then(|rest| rest.chars().next()) {
        Some(c) => end..end + c.len_utf8(),
        None => source.len()..source.len(),
    }
}

/// When a `(`, `[` or `{` is never closed, the parser skips newlines inside
/// the delimiter and fails much later, often at a token far from the mistake
/// and without mentioning the delimiter (issue #64). This walks the tokens
/// with a stack of open delimiters and, if they do not balance, returns an
/// error placed where the closing delimiter is missing, with the opener as a
/// secondary label.
///
/// A closing delimiter of the wrong kind closes the nearest opener of its
/// kind, so only the openers above that one are unclosed. Indentation tells
/// which of them and where. A delimiter that is still open when a later line
/// starts at the same or a smaller indentation than the line it was opened
/// on, with something other than a closing delimiter, was most likely meant
/// to be closed at the end of the line before. When several delimiters are
/// open, the earliest such one is blamed. Without that hint, the closer is
/// missing just before the closing delimiter of the wrong kind (when that is
/// on a later line) or at the end of the input.
///
/// Returns `None` when the delimiters balance, or when the first problem is
/// a closing delimiter that matches nothing open (a stray closer, which the
/// parser reports at the right place). Strings (including interpolations) are single tokens, so
/// delimiters inside them never reach this check.
fn unclosed_delimiter_error(
    tokens: &[(Token, std::ops::Range<usize>)],
    source: &str,
) -> Option<Simple<Token>> {
    let mut stack: Vec<OpenDelimiter> = Vec::new();
    // Openers that the indentation suggests were never closed, with the end
    // offset of the last token before the line that gave them away. Earliest
    // first.
    let mut suspects: Vec<(usize, usize)> = Vec::new();
    let mut line = 1usize;
    let mut scanned = 0usize;
    let mut prev_line = 0usize;
    // End offset of the previous (non-newline) token.
    let mut prev_end = 0usize;

    let error_at = |open: &OpenDelimiter, at: std::ops::Range<usize>, found: Option<Token>| {
        Simple::unclosed_delimiter(open.span.clone(), open.tok.clone(), at, open.close.clone(), found)
    };
    // The earliest suspect that is still open, if any.
    let suspect = |stack: &[OpenDelimiter], suspects: &[(usize, usize)]| -> Option<(usize, usize)> {
        suspects.iter().find_map(|(start, missing_at)| {
            stack.iter().position(|o| o.span.start == *start).map(|idx| (idx, *missing_at))
        })
    };

    for (tok, span) in tokens {
        if *tok == Token::Newline {
            continue;
        }
        if span.start >= scanned {
            line += source[scanned..span.start].matches('\n').count();
            scanned = span.start;
        }
        if line != prev_line {
            if !is_closing_delimiter(tok) {
                let indent = indent_at(source, span.start);
                let newly_suspect = stack.iter().rev().find(|o| {
                    o.line < line
                        && o.indent >= indent
                        && !suspects.iter().any(|(start, _)| *start == o.span.start)
                });
                if let Some(o) = newly_suspect {
                    suspects.push((o.span.start, prev_end));
                }
            }
            prev_line = line;
        }

        if let Some(close) = closing_delimiter(tok) {
            stack.push(OpenDelimiter {
                tok: tok.clone(),
                close,
                span: span.clone(),
                line,
                indent: indent_at(source, span.start),
            });
        } else if is_closing_delimiter(tok) {
            match stack.last() {
                None => return None,
                Some(open) if open.close == *tok => {
                    stack.pop();
                }
                Some(innermost) => {
                    // The closer belongs to the nearest opener of its kind.
                    // Only the openers above that one can be unclosed. With
                    // no opener of its kind, a closer on the innermost
                    // opener's line is the wrong closer for it. On a later
                    // line it is stray, and the parser reports it at the
                    // right place.
                    let Some(matching) = stack.iter().rposition(|o| o.close == *tok) else {
                        if innermost.line == line {
                            return Some(error_at(innermost, span.clone(), Some(tok.clone())));
                        }
                        return None;
                    };
                    if let Some((idx, missing_at)) = suspect(&stack[matching + 1..], &suspects) {
                        let at = missing_closer_span(missing_at, source);
                        return Some(error_at(&stack[matching + 1 + idx], at, None));
                    }
                    // A closer of the wrong kind on the opener's own line is
                    // the mistake itself. On a later line, the missing closer
                    // belongs at the end of the line before it.
                    if innermost.line == line {
                        return Some(error_at(innermost, span.clone(), Some(tok.clone())));
                    }
                    let at = missing_closer_span(prev_end, source);
                    return Some(error_at(innermost, at, None));
                }
            }
        }
        prev_end = span.end;
    }

    if stack.is_empty() {
        return None;
    }
    if let Some((idx, missing_at)) = suspect(&stack, &suspects) {
        let at = missing_closer_span(missing_at, source);
        return Some(error_at(&stack[idx], at, None));
    }
    let innermost = stack.last().unwrap();
    Some(error_at(innermost, missing_closer_span(prev_end, source), None))
}

/// Parse a single expression (useful for REPL).
pub fn parse_expr(source: &str) -> (Option<Expr>, Vec<Simple<Token>>) {
    // Filter out comment tokens - they're kept for syntax highlighting only
    let tokens: Vec<_> = crate::lexer::lex(source)
        .filter(|(tok, _)| !matches!(tok, Token::Comment | Token::MultiLineComment))
        .collect();

    // Merge `-128i8` style negated out-of-range literals into single tokens
    let tokens = merge_negated_out_of_range_ints(tokens);
    let len = source.len();

    // Pre-check for out-of-range typed integer literals
    let out_of_range_errors = extract_out_of_range_int_errors(&tokens);
    if !out_of_range_errors.is_empty() {
        return (None, out_of_range_errors);
    }

    // Pre-check for characters the lexer did not recognise
    let lex_errors = extract_lex_errors(&tokens);
    if !lex_errors.is_empty() {
        return (None, lex_errors);
    }

    let (result, errors) = expr()
        .then_ignore(end())
        .parse_recovery(chumsky::Stream::from_iter(len..len + 1, tokens.clone().into_iter()));

    if !errors.is_empty() {
        if let Some(unclosed) = unclosed_delimiter_error(&tokens, source) {
            return (result, vec![unclosed]);
        }
    }

    (result, errors)
}
