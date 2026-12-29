//! AST types for the Nostos programming language.
//!
//! Comprehensive AST covering all syntax from the language specification.

use std::fmt;

/// A span in the source code, used for error reporting.
/// Includes file_id to distinguish spans from different files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Span {
    /// File identifier (0 = unknown/default, non-zero = specific file)
    pub file_id: u32,
    pub start: usize,
    pub end: usize,
}

impl Span {
    /// Create a new span with default file_id (0).
    /// This is backward-compatible with existing code.
    pub fn new(start: usize, end: usize) -> Self {
        Self { file_id: 0, start, end }
    }

    /// Create a new span with explicit file_id.
    pub fn with_file(file_id: u32, start: usize, end: usize) -> Self {
        Self { file_id, start, end }
    }

    /// Set the file_id for this span.
    pub fn in_file(self, file_id: u32) -> Self {
        Self { file_id, ..self }
    }

    pub fn merge(self, other: Span) -> Span {
        // Only merge spans from the same file
        debug_assert!(self.file_id == other.file_id || self.file_id == 0 || other.file_id == 0,
            "Cannot merge spans from different files");
        Span {
            file_id: if self.file_id != 0 { self.file_id } else { other.file_id },
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }
}

impl From<std::ops::Range<usize>> for Span {
    fn from(range: std::ops::Range<usize>) -> Self {
        Span::new(range.start, range.end)
    }
}

/// A node with source location information.
#[derive(Debug, Clone, PartialEq)]
pub struct Spanned<T> {
    pub node: T,
    pub span: Span,
}

impl<T> Spanned<T> {
    pub fn new(node: T, span: Span) -> Self {
        Self { node, span }
    }
}

/// An identifier.
pub type Ident = Spanned<String>;

/// Visibility of an item in a module.
/// Items are private by default and must be marked `pub` to be visible outside the module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Visibility {
    /// Private to the current module (default)
    #[default]
    Private,
    /// Publicly visible outside the module
    Public,
}

impl Visibility {
    pub fn is_public(&self) -> bool {
        matches!(self, Visibility::Public)
    }
}

/// A complete source file / module.
#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    pub name: Option<Ident>,
    pub items: Vec<Item>,
}

/// Top-level items in a module.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    /// Type definition
    TypeDef(TypeDef),
    /// Function definition
    FnDef(FnDef),
    /// Trait definition
    TraitDef(TraitDef),
    /// Trait implementation
    TraitImpl(TraitImpl),
    /// Module definition
    ModuleDef(ModuleDef),
    /// Use statement
    Use(UseStmt),
    /// Top-level binding
    Binding(Binding),
    /// Module-level mutable variable (thread-safe with RwLock)
    MvarDef(MvarDef),
    /// Constant definition (compile-time constant)
    ConstDef(ConstDef),
    /// Test definition
    Test(TestDef),
    /// Extern declaration (FFI)
    Extern(ExternDecl),
}

impl Item {
    /// Get the span of this item.
    pub fn span(&self) -> Span {
        match self {
            Item::TypeDef(def) => def.span,
            Item::FnDef(def) => def.span,
            Item::TraitDef(def) => def.span,
            Item::TraitImpl(impl_) => impl_.span,
            Item::ModuleDef(def) => def.span,
            Item::Use(stmt) => stmt.span,
            Item::Binding(binding) => binding.span,
            Item::MvarDef(def) => def.span,
            Item::ConstDef(def) => def.span,
            Item::Test(test) => test.span,
            Item::Extern(ext) => ext.span,
        }
    }
}

// =============================================================================
// Type Definitions
// =============================================================================

/// A type definition.
#[derive(Debug, Clone, PartialEq)]
pub struct TypeDef {
    pub visibility: Visibility,
    pub doc: Option<String>,
    /// Decorators applied to this type (e.g., @derive(Eq, Hash))
    pub decorators: Vec<Decorator>,
    pub mutable: bool,
    pub reactive: bool,
    pub name: Ident,
    pub type_params: Vec<TypeParam>,
    pub body: TypeBody,
    pub span: Span,
}

/// Type parameter with optional constraints: `K: Eq + Hash`
#[derive(Debug, Clone, PartialEq)]
pub struct TypeParam {
    pub name: Ident,
    pub constraints: Vec<Ident>,
}

/// The body of a type definition.
#[derive(Debug, Clone, PartialEq)]
pub enum TypeBody {
    /// Record type: `{x: Float, y: Float}`
    Record(Vec<Field>),
    /// Variant/Sum type: `None | Some(T)`
    Variant(Vec<Variant>),
    /// Type alias: `type Handler = (Request) -> Response`
    Alias(TypeExpr),
    /// Empty type (Never): `type Never =`
    Empty,
}

/// A field in a record type.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub private: bool,
    pub name: Ident,
    pub ty: TypeExpr,
}

/// A variant in a sum type.
#[derive(Debug, Clone, PartialEq)]
pub struct Variant {
    pub name: Ident,
    /// Unit variant, positional fields, or named fields
    pub fields: VariantFields,
}

/// Fields in a variant.
#[derive(Debug, Clone, PartialEq)]
pub enum VariantFields {
    /// Unit variant: `None`, `North`
    Unit,
    /// Positional fields: `Some(T)`, `Cons(T, List[T])`
    Positional(Vec<TypeExpr>),
    /// Named fields: `Circle{radius: Float}`
    Named(Vec<Field>),
}

/// A type expression.
#[derive(Debug, Clone, PartialEq)]
pub enum TypeExpr {
    /// Simple type name: `Int`, `Float`
    Name(Ident),
    /// Generic type: `Option[T]`, `Map[K, V]`
    Generic(Ident, Vec<TypeExpr>),
    /// Function type: `(Int, Int) -> Int`
    Function(Vec<TypeExpr>, Box<TypeExpr>),
    /// Record type inline: `{x: Int, y: Int}`
    Record(Vec<(Ident, TypeExpr)>),
    /// Tuple type: `(Int, String)`
    Tuple(Vec<TypeExpr>),
    /// Unit type: `()`
    Unit,
}

// =============================================================================
// Function Definitions
// =============================================================================

/// A decorator applied to a function: @name or @name(args)
#[derive(Debug, Clone, PartialEq)]
pub struct Decorator {
    pub name: Ident,
    pub args: Vec<Expr>,
    pub span: Span,
}

/// A function definition with one or more clauses.
#[derive(Debug, Clone, PartialEq)]
pub struct FnDef {
    pub visibility: Visibility,
    pub doc: Option<String>,
    /// Decorators applied to this function (e.g., @logged, @memoize)
    pub decorators: Vec<Decorator>,
    pub name: Ident,
    /// Type parameters with optional trait bounds: `[T: Hash, U]`
    pub type_params: Vec<TypeParam>,
    /// Type parameters that annotations can use although `type_params` does
    /// not list them: those of the impl around a method, and those that a
    /// specialised copy no longer declares.
    pub outer_type_params: std::collections::HashSet<String>,
    pub clauses: Vec<FnClause>,
    /// Whether this is a template (compile-time) function
    pub is_template: bool,
    pub span: Span,
}

/// A single clause of a function definition.
#[derive(Debug, Clone, PartialEq)]
pub struct FnClause {
    pub params: Vec<FnParam>,
    pub guard: Option<Expr>,
    pub return_type: Option<TypeExpr>,
    pub body: Expr,
    pub span: Span,
}

/// A function parameter (pattern with optional type and default value).
#[derive(Debug, Clone, PartialEq)]
pub struct FnParam {
    pub pattern: Pattern,
    pub ty: Option<TypeExpr>,
    /// Optional default value for this parameter.
    /// Parameters with defaults can be omitted in calls.
    pub default: Option<Expr>,
}

// =============================================================================
// Patterns
// =============================================================================

/// A pattern for matching values.
#[derive(Debug, Clone, PartialEq)]
pub enum Pattern {
    /// Wildcard: `_`
    Wildcard(Span),
    /// Variable binding: `x`, `name`
    Var(Ident),
    /// Integer literal: `0`, `1`, `42` (default Int64)
    Int(i64, Span),
    /// Typed integer patterns
    Int8(i8, Span),
    Int16(i16, Span),
    Int32(i32, Span),
    UInt8(u8, Span),
    UInt16(u16, Span),
    UInt32(u32, Span),
    UInt64(u64, Span),
    /// BigInt pattern
    BigInt(String, Span),
    /// Float literal: `3.14` (default Float64)
    Float(f64, Span),
    /// Float32 pattern
    Float32(f32, Span),
    /// Decimal pattern
    Decimal(String, Span),
    /// String literal: `"hello"`
    String(String, Span),
    /// Char literal: `'a'`
    Char(char, Span),
    /// Boolean literal: `true`, `false`
    Bool(bool, Span),
    /// Unit: `()`
    Unit(Span),
    /// Tuple pattern: `(a, b)`
    Tuple(Vec<Pattern>, Span),
    /// List pattern: `[]`, `[h | t]`, `[a, b | rest]`
    List(ListPattern, Span),
    /// String cons pattern: `["prefix" | rest]` for string matching
    StringCons(StringPattern, Span),
    /// Record pattern: `{x, y}`, `{name: n}`
    Record(Vec<RecordPatternField>, Span),
    /// Map pattern: `%{"key": pat, "k2": p2}`
    Map(Vec<(Expr, Pattern)>, Span),
    /// Set pattern: `#{1, 2, x}`
    Set(Vec<Pattern>, Span),
    /// Variant pattern: `Some(x)`, `None`, `Circle{radius: r}`
    Variant(Ident, VariantPatternFields, Span),
    /// Pin pattern: `^expected`
    Pin(Box<Expr>, Span),
    /// Or pattern: `0 | 1 | 2`
    Or(Vec<Pattern>, Span),
    /// Range pattern: `1..10` (exclusive) or `1..=10` (inclusive)
    Range(i64, i64, bool, Span),  // (start, end, inclusive, span)
    /// Type-annotated pattern: `x: Int` in lambda params `(x: Int) => ...`
    TypeAnnotated(Box<Pattern>, TypeExpr, Span),
}

impl Pattern {
    /// Get the span of this pattern.
    pub fn span(&self) -> Span {
        match self {
            Pattern::Wildcard(s) => *s,
            Pattern::Var(ident) => ident.span,
            Pattern::Int(_, s) => *s,
            Pattern::Int8(_, s) => *s,
            Pattern::Int16(_, s) => *s,
            Pattern::Int32(_, s) => *s,
            Pattern::UInt8(_, s) => *s,
            Pattern::UInt16(_, s) => *s,
            Pattern::UInt32(_, s) => *s,
            Pattern::UInt64(_, s) => *s,
            Pattern::BigInt(_, s) => *s,
            Pattern::Float(_, s) => *s,
            Pattern::Float32(_, s) => *s,
            Pattern::Decimal(_, s) => *s,
            Pattern::String(_, s) => *s,
            Pattern::Char(_, s) => *s,
            Pattern::Bool(_, s) => *s,
            Pattern::Unit(s) => *s,
            Pattern::Tuple(_, s) => *s,
            Pattern::List(_, s) => *s,
            Pattern::StringCons(_, s) => *s,
            Pattern::Record(_, s) => *s,
            Pattern::Map(_, s) => *s,
            Pattern::Set(_, s) => *s,
            Pattern::Variant(_, _, s) => *s,
            Pattern::Pin(_, s) => *s,
            Pattern::Or(_, s) => *s,
            Pattern::Range(_, _, _, s) => *s,
            Pattern::TypeAnnotated(_, _, s) => *s,
        }
    }

    /// Get a simple variable name if this pattern is a simple variable binding.
    /// Returns None for complex patterns like tuples, wildcards, etc.
    pub fn simple_name(&self) -> Option<String> {
        match self {
            Pattern::Var(ident) => Some(ident.node.clone()),
            Pattern::TypeAnnotated(inner, _, _) => inner.simple_name(),
            _ => None,
        }
    }
}

/// Fields in a variant pattern.
#[derive(Debug, Clone, PartialEq)]
pub enum VariantPatternFields {
    /// Unit: `None`
    Unit,
    /// Positional: `Some(x)`, `Cons(h, t)`
    Positional(Vec<Pattern>),
    /// Named: `Circle{radius: r}`
    Named(Vec<RecordPatternField>),
}

/// A list pattern.
#[derive(Debug, Clone, PartialEq)]
pub enum ListPattern {
    /// Empty list: `[]`
    Empty,
    /// Cons pattern: `[h | t]` or `[a, b | rest]`
    Cons(Vec<Pattern>, Option<Box<Pattern>>),
}

/// A string pattern for character-wise matching.
#[derive(Debug, Clone, PartialEq)]
pub enum StringPattern {
    /// Empty string pattern: `""`
    Empty,
    /// String cons pattern: `["h" | rest]` where elements are string literals and tail is variable
    /// The Vec contains string literal patterns (each must be single char or string prefix)
    /// The Option<Box<Pattern>> is the rest of the string (must bind to a variable)
    Cons(Vec<String>, Box<Pattern>),
}

/// A field in a record pattern.
#[derive(Debug, Clone, PartialEq)]
pub enum RecordPatternField {
    /// Punned: `{x}` means `{x: x}`
    Punned(Ident),
    /// Named: `{name: n}`
    Named(Ident, Pattern),
    /// Rest: `{name, _}` - the `_` captures remaining fields
    Rest(Span),
}

// =============================================================================
// Expressions
// =============================================================================

/// An expression.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Integer literal (default Int64)
    Int(i64, Span),
    /// Typed integer literals
    Int8(i8, Span),
    Int16(i16, Span),
    Int32(i32, Span),
    UInt8(u8, Span),
    UInt16(u16, Span),
    UInt32(u32, Span),
    UInt64(u64, Span),
    /// BigInt literal
    BigInt(String, Span),
    /// Float literal (default Float64)
    Float(f64, Span),
    /// Float32 literal
    Float32(f32, Span),
    /// Decimal literal
    Decimal(String, Span),
    /// String literal (possibly with interpolations)
    String(StringLit, Span),
    /// Character literal
    Char(char, Span),
    /// Boolean literal
    Bool(bool, Span),
    /// Unit value: `()`
    Unit(Span),
    /// Wildcard: `_` (only valid in pattern contexts, but parsed as expression first)
    Wildcard(Span),
    /// Variable reference
    Var(Ident),
    /// Binary operation
    BinOp(Box<Expr>, BinOp, Box<Expr>, Span),
    /// Unary operation
    UnaryOp(UnaryOp, Box<Expr>, Span),
    /// Function call: `f(x, y)` or with type args: `f[T](x, y)`
    /// Fields: (callee, type_args, value_args, span)
    /// Supports named arguments: `f(x: 1, y: 2)`
    Call(Box<Expr>, Vec<TypeExpr>, Vec<CallArg>, Span),
    /// Method call: `x.f(y)`
    /// Supports named arguments: `x.f(a: 1, b: 2)`
    MethodCall(Box<Expr>, Ident, Vec<CallArg>, Span),
    /// Field access: `point.x`
    FieldAccess(Box<Expr>, Ident, Span),
    /// Index access: `arr[i]`
    Index(Box<Expr>, Box<Expr>, Span),
    /// Lambda: `x => x * 2`
    Lambda(Vec<Pattern>, Box<Expr>, Span),
    /// If expression: `if cond then a else b`
    If(Box<Expr>, Box<Expr>, Box<Expr>, Span),
    /// Match expression
    Match(Box<Expr>, Vec<MatchArm>, Span),
    /// Tuple: `(a, b, c)`
    Tuple(Vec<Expr>, Span),
    /// List: `[1, 2, 3]`
    List(Vec<Expr>, Option<Box<Expr>>, Span),
    /// Map literal: `%{"key": value}`
    Map(Vec<(Expr, Expr)>, Span),
    /// Set literal: `#{1, 2, 3}`
    Set(Vec<Expr>, Span),
    /// Record construction: `Point(3.0, 4.0)`
    Record(Ident, Vec<RecordField>, Span),
    /// Record update: `Point(p, x: 10.0)`
    RecordUpdate(Ident, Box<Expr>, Vec<RecordField>, Span),
    /// Block: `{ stmt1; stmt2; expr }`
    Block(Vec<Stmt>, Span),
    /// Try/catch/finally
    Try(Box<Expr>, Vec<MatchArm>, Option<Box<Expr>>, Span),
    /// Do block (IO): `do ... end`
    Do(Vec<DoStmt>, Span),
    /// While loop: `while cond { body }`
    While(Box<Expr>, Box<Expr>, Span),
    /// For loop: `for var = start to end { body }`
    For(Ident, Box<Expr>, Box<Expr>, Box<Expr>, Span),
    /// Break from loop with optional value
    Break(Option<Box<Expr>>, Span),
    /// Continue to next iteration
    Continue(Span),
    /// Early return from function with optional value
    Return(Option<Box<Expr>>, Span),
    /// Receive expression
    Receive(Vec<MatchArm>, Option<(Box<Expr>, Box<Expr>)>, Span),
    /// Spawn expression
    Spawn(SpawnKind, Box<Expr>, Vec<Expr>, Span),
    /// Send expression: `pid <- msg`
    Send(Box<Expr>, Box<Expr>, Span),
    /// Error propagation: `expr?`
    Try_(Box<Expr>, Span),
    /// Quote expression
    Quote(Box<Expr>, Span),
    /// Splice in quote: `${expr}`
    Splice(Box<Expr>, Span),
    /// Type ascription: `expr : Type` or `(params) -> RetType => body` desugars to this
    TypeAscription(Box<Expr>, TypeExpr, Span),
}

impl Expr {
    /// Whether `pred` holds for this expression or any expression inside it.
    /// Expressions in patterns (map keys and pins) are not visited.
    pub fn any(&self, pred: &mut dyn FnMut(&Expr) -> bool) -> bool {
        if pred(self) {
            return true;
        }
        fn args_any(args: &[CallArg], pred: &mut dyn FnMut(&Expr) -> bool) -> bool {
            args.iter().any(|arg| match arg {
                CallArg::Positional(e) | CallArg::Named(_, e) => e.any(pred),
            })
        }
        fn arms_any(arms: &[MatchArm], pred: &mut dyn FnMut(&Expr) -> bool) -> bool {
            arms.iter().any(|arm| arm.guard.as_ref().is_some_and(|g| g.any(pred)) || arm.body.any(pred))
        }
        fn fields_any(fields: &[RecordField], pred: &mut dyn FnMut(&Expr) -> bool) -> bool {
            fields.iter().any(|field| match field {
                RecordField::Positional(e) | RecordField::Named(_, e) => e.any(pred),
            })
        }
        fn stmt_any(stmt: &Stmt, pred: &mut dyn FnMut(&Expr) -> bool) -> bool {
            match stmt {
                Stmt::Expr(e) => e.any(pred),
                Stmt::Let(binding) => binding.value.any(pred),
                Stmt::Assign(target, value, _) => {
                    let in_target = match target {
                        AssignTarget::Var(_) => false,
                        AssignTarget::Field(e, _) => e.any(pred),
                        AssignTarget::Index(e, i) => e.any(pred) || i.any(pred),
                    };
                    in_target || value.any(pred)
                }
                Stmt::LocalFnDef(def) => def.clauses.iter().any(|clause| {
                    clause.params.iter().any(|p| p.default.as_ref().is_some_and(|d| d.any(pred)))
                        || clause.guard.as_ref().is_some_and(|g| g.any(pred))
                        || clause.body.any(pred)
                }),
            }
        }
        match self {
            Expr::Int(..) | Expr::Int8(..) | Expr::Int16(..) | Expr::Int32(..)
            | Expr::UInt8(..) | Expr::UInt16(..) | Expr::UInt32(..) | Expr::UInt64(..)
            | Expr::BigInt(..) | Expr::Float(..) | Expr::Float32(..) | Expr::Decimal(..)
            | Expr::Char(..) | Expr::Bool(..) | Expr::Unit(..) | Expr::Wildcard(..)
            | Expr::Continue(..) | Expr::Var(..) => false,
            Expr::String(lit, _) => match lit {
                StringLit::Plain(_) => false,
                StringLit::Interpolated(parts) => parts.iter().any(|part| match part {
                    StringPart::Lit(_) => false,
                    StringPart::Expr(e) => e.any(pred),
                }),
            },
            Expr::BinOp(l, _, r, _) => l.any(pred) || r.any(pred),
            Expr::UnaryOp(_, e, _) => e.any(pred),
            Expr::Call(callee, _, args, _) => callee.any(pred) || args_any(args, pred),
            Expr::MethodCall(receiver, _, args, _) => receiver.any(pred) || args_any(args, pred),
            Expr::FieldAccess(e, _, _) => e.any(pred),
            Expr::Index(e, i, _) => e.any(pred) || i.any(pred),
            Expr::Lambda(_, body, _) => body.any(pred),
            Expr::If(c, t, e, _) => c.any(pred) || t.any(pred) || e.any(pred),
            Expr::Match(scrutinee, arms, _) => scrutinee.any(pred) || arms_any(arms, pred),
            Expr::Tuple(items, _) | Expr::Set(items, _) => items.iter().any(|e| e.any(pred)),
            Expr::List(items, tail, _) => {
                items.iter().any(|e| e.any(pred)) || tail.as_ref().is_some_and(|t| t.any(pred))
            }
            Expr::Map(pairs, _) => pairs.iter().any(|(k, v)| k.any(pred) || v.any(pred)),
            Expr::Record(_, fields, _) => fields_any(fields, pred),
            Expr::RecordUpdate(_, base, fields, _) => base.any(pred) || fields_any(fields, pred),
            Expr::Block(stmts, _) => stmts.iter().any(|s| stmt_any(s, pred)),
            Expr::Try(body, arms, finally, _) => {
                body.any(pred) || arms_any(arms, pred) || finally.as_ref().is_some_and(|f| f.any(pred))
            }
            Expr::Do(stmts, _) => stmts.iter().any(|s| match s {
                DoStmt::Bind(_, e) | DoStmt::Expr(e) => e.any(pred),
            }),
            Expr::While(c, b, _) => c.any(pred) || b.any(pred),
            Expr::For(_, from, to, body, _) => from.any(pred) || to.any(pred) || body.any(pred),
            Expr::Break(e, _) | Expr::Return(e, _) => e.as_ref().is_some_and(|e| e.any(pred)),
            Expr::Receive(arms, after, _) => {
                arms_any(arms, pred)
                    || after.as_ref().is_some_and(|(t, b)| t.any(pred) || b.any(pred))
            }
            Expr::Spawn(_, f, args, _) => f.any(pred) || args.iter().any(|e| e.any(pred)),
            Expr::Send(a, b, _) => a.any(pred) || b.any(pred),
            Expr::Try_(e, _) | Expr::Quote(e, _) | Expr::Splice(e, _)
            | Expr::TypeAscription(e, _, _) => e.any(pred),
        }
    }

    /// Get the span of this expression.
    pub fn span(&self) -> Span {
        match self {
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
            Expr::Var(ident) => ident.span,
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
            Expr::While(_, _, s) => *s,
            Expr::For(_, _, _, _, s) => *s,
            Expr::Break(_, s) => *s,
            Expr::Continue(s) => *s,
            Expr::Return(_, s) => *s,
            Expr::Receive(_, _, s) => *s,
            Expr::Spawn(_, _, _, s) => *s,
            Expr::Send(_, _, s) => *s,
            Expr::Try_(_, s) => *s,
            Expr::Quote(_, s) => *s,
            Expr::Splice(_, s) => *s,
            Expr::TypeAscription(_, _, s) => *s,
        }
    }
}

/// String literal (plain or with interpolations).
#[derive(Debug, Clone, PartialEq)]
pub enum StringLit {
    /// Plain string
    Plain(String),
    /// Interpolated string with parts
    Interpolated(Vec<StringPart>),
}

/// Part of an interpolated string.
#[derive(Debug, Clone, PartialEq)]
pub enum StringPart {
    /// Literal text
    Lit(String),
    /// Interpolated expression: `${expr}`
    Expr(Expr),
}

/// Binary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    // Arithmetic
    Add, Sub, Mul, Div, Mod, Pow,
    // Comparison
    Eq, NotEq, Lt, Gt, LtEq, GtEq,
    // Logical
    And, Or,
    // String/List
    Concat,
    // List cons (prepend)
    Cons,
    // Pipeline
    Pipe,
}

impl fmt::Display for BinOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BinOp::Add => write!(f, "+"),
            BinOp::Sub => write!(f, "-"),
            BinOp::Mul => write!(f, "*"),
            BinOp::Div => write!(f, "/"),
            BinOp::Mod => write!(f, "%"),
            BinOp::Pow => write!(f, "**"),
            BinOp::Eq => write!(f, "=="),
            BinOp::NotEq => write!(f, "!="),
            BinOp::Lt => write!(f, "<"),
            BinOp::Gt => write!(f, ">"),
            BinOp::LtEq => write!(f, "<="),
            BinOp::GtEq => write!(f, ">="),
            BinOp::And => write!(f, "&&"),
            BinOp::Or => write!(f, "||"),
            BinOp::Concat => write!(f, "++"),
            BinOp::Cons => write!(f, "::"),
            BinOp::Pipe => write!(f, "|>"),
        }
    }
}

/// Unary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,  // -
    Not,  // !
}

impl fmt::Display for UnaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnaryOp::Neg => write!(f, "-"),
            UnaryOp::Not => write!(f, "!"),
        }
    }
}

/// A field in a record expression.
#[derive(Debug, Clone, PartialEq)]
pub enum RecordField {
    /// Positional: `Point(3.0, 4.0)`
    Positional(Expr),
    /// Named: `Point(x: 3.0, y: 4.0)`
    Named(Ident, Expr),
}

/// An argument in a function call.
#[derive(Debug, Clone, PartialEq)]
pub enum CallArg {
    /// Positional: `f(1, 2, 3)`
    Positional(Expr),
    /// Named: `f(x: 1, y: 2)`
    Named(Ident, Expr),
}

/// A match arm.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchArm {
    pub pattern: Pattern,
    pub guard: Option<Expr>,
    pub body: Expr,
    pub span: Span,
}

/// Spawn kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpawnKind {
    Normal,
    Linked,
    Monitored,
}

/// Statement in a do block.
#[derive(Debug, Clone, PartialEq)]
pub enum DoStmt {
    /// Bind: `name = expr`
    Bind(Pattern, Expr),
    /// Expression
    Expr(Expr),
}

// =============================================================================
// Statements (inside blocks)
// =============================================================================

/// A statement in a block.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// Expression statement
    Expr(Expr),
    /// Let binding
    Let(Binding),
    /// Assignment: `x = expr`
    Assign(AssignTarget, Expr, Span),
    /// Local function definition with potential default parameters.
    /// Syntax: `f(a, b = default) = body` inside a block.
    /// Used when the local function has default parameter values (which lambdas can't represent).
    LocalFnDef(FnDef),
}

/// A binding.
#[derive(Debug, Clone, PartialEq)]
pub struct Binding {
    pub visibility: Visibility,
    pub mutable: bool,
    pub pattern: Pattern,
    pub ty: Option<TypeExpr>,
    pub value: Expr,
    pub span: Span,
}

/// A module-level mutable variable definition (mvar).
/// These are shared across threads with automatic RwLock synchronization.
/// Syntax: `mvar name: Type = expr` (type annotation required)
#[derive(Debug, Clone, PartialEq)]
pub struct MvarDef {
    pub visibility: Visibility,
    pub name: Ident,
    pub ty: TypeExpr,  // Required for thread-safe shared state
    pub value: Expr,
    pub span: Span,
}

/// Constant definition - compile-time constant with literal value.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstDef {
    pub visibility: Visibility,
    pub name: Ident,
    /// Optional type annotation: `const x: Int = 5`
    pub ty: Option<TypeExpr>,
    pub value: Expr,  // Must be a literal (validated at compile time)
    pub span: Span,
}

/// Target of an assignment.
#[derive(Debug, Clone, PartialEq)]
pub enum AssignTarget {
    Var(Ident),
    Field(Box<Expr>, Ident),
    Index(Box<Expr>, Box<Expr>),
}

// =============================================================================
// Traits
// =============================================================================

/// A trait definition.
#[derive(Debug, Clone, PartialEq)]
pub struct TraitDef {
    pub visibility: Visibility,
    pub doc: Option<String>,
    pub name: Ident,
    pub super_traits: Vec<Ident>,
    pub methods: Vec<TraitMethod>,
    pub span: Span,
}

/// A method in a trait.
#[derive(Debug, Clone, PartialEq)]
pub struct TraitMethod {
    pub name: Ident,
    /// Method-level type parameters, e.g. `mapIt[B](self, f: (Int) -> B)`.
    /// They scope only over this signature; impls may redeclare them.
    pub type_params: Vec<Ident>,
    pub params: Vec<FnParam>,
    pub return_type: Option<TypeExpr>,
    pub default_impl: Option<Expr>,
    pub span: Span,
}

/// A trait implementation.
#[derive(Debug, Clone, PartialEq)]
pub struct TraitImpl {
    pub ty: TypeExpr,
    pub trait_name: Ident,
    pub when_clause: Vec<(Ident, Vec<Ident>)>,
    pub methods: Vec<FnDef>,
    pub span: Span,
}

// =============================================================================
// Modules
// =============================================================================

/// A module definition.
#[derive(Debug, Clone, PartialEq)]
pub struct ModuleDef {
    pub visibility: Visibility,
    pub name: Ident,
    pub items: Vec<Item>,
    pub span: Span,
}

/// A use statement.
#[derive(Debug, Clone, PartialEq)]
pub struct UseStmt {
    pub path: Vec<Ident>,
    pub imports: UseImports,
    pub span: Span,
}

/// What to import.
#[derive(Debug, Clone, PartialEq)]
pub enum UseImports {
    All,
    Named(Vec<UseItem>),
}

/// A single import item.
#[derive(Debug, Clone, PartialEq)]
pub struct UseItem {
    pub name: Ident,
    pub alias: Option<Ident>,
}

// =============================================================================
// Tests
// =============================================================================

/// A test definition.
#[derive(Debug, Clone, PartialEq)]
pub struct TestDef {
    pub name: String,
    pub body: Expr,
    pub span: Span,
}

// =============================================================================
// FFI
// =============================================================================

/// An extern declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct ExternDecl {
    pub kind: ExternKind,
    pub span: Span,
}

/// Kind of extern declaration.
#[derive(Debug, Clone, PartialEq)]
pub enum ExternKind {
    /// Extern function
    Function {
        name: Ident,
        params: Vec<(Ident, TypeExpr)>,
        return_type: TypeExpr,
        from: String,
    },
    /// Extern type
    Type { name: Ident },
}

// =============================================================================
// REPL Introspection Utilities
// =============================================================================

impl TypeExpr {
    /// Call `f` with each type name in the expression.
    pub fn for_each_name<'t>(&'t self, f: &mut dyn FnMut(&'t str)) {
        match self {
            TypeExpr::Name(name) => f(&name.node),
            TypeExpr::Generic(name, args) => {
                f(&name.node);
                args.iter().for_each(|arg| arg.for_each_name(f));
            }
            TypeExpr::Function(params, ret) => {
                params.iter().for_each(|param| param.for_each_name(f));
                ret.for_each_name(f);
            }
            TypeExpr::Record(fields) => fields.iter().for_each(|(_, ty)| ty.for_each_name(f)),
            TypeExpr::Tuple(elems) => elems.iter().for_each(|elem| elem.for_each_name(f)),
            TypeExpr::Unit => {}
        }
    }

    /// Convert a type expression to a displayable string.
    ///
    /// Examples:
    /// - `Int` -> "Int"
    /// - `Option[T]` -> "Option[T]"
    /// - `(Int, Int) -> Bool` -> "(Int, Int) -> Bool"
    pub fn to_string_pretty(&self) -> String {
        match self {
            TypeExpr::Name(ident) => ident.node.clone(),
            TypeExpr::Generic(name, args) => {
                let args_str = args.iter()
                    .map(|t| t.to_string_pretty())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{}[{}]", name.node, args_str)
            }
            TypeExpr::Function(params, ret) => {
                let params_str = if params.len() == 1 {
                    params[0].to_string_pretty()
                } else {
                    let ps = params.iter()
                        .map(|t| t.to_string_pretty())
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("({})", ps)
                };
                // Wrap the entire function type in parentheses so it can be used
                // as a parameter in another function's signature without ambiguity.
                // E.g., (T -> Bool) instead of T -> Bool, so that
                // List[T] -> (T -> Bool) -> List[T] isn't parsed as 3 params.
                format!("({} -> {})", params_str, ret.to_string_pretty())
            }
            TypeExpr::Record(fields) => {
                let fields_str = fields.iter()
                    .map(|(name, ty)| format!("{}: {}", name.node, ty.to_string_pretty()))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{{ {} }}", fields_str)
            }
            TypeExpr::Tuple(elems) => {
                let elems_str = elems.iter()
                    .map(|t| t.to_string_pretty())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("({})", elems_str)
            }
            TypeExpr::Unit => "()".to_string(),
        }
    }
}

impl FnDef {
    /// The names of the type parameters that the types in this function can
    /// mention: its own, and those of the impl or function around it.
    pub fn type_param_names(&self) -> impl Iterator<Item = &String> {
        self.type_params.iter().map(|p| &p.name.node).chain(&self.outer_type_params)
    }

    /// A local function with default parameters (`f(a, b = 2) = body` in a
    /// block) as the lambda it is compiled and type checked as. Default
    /// values are filled in at the call site, so the lambda takes every
    /// parameter. A typed parameter keeps its annotation.
    pub fn local_fn_lambda(&self) -> Option<Expr> {
        let clause = self.clauses.first()?;
        let params = clause.params.iter()
            .map(|p| match &p.ty {
                Some(ty) => Pattern::TypeAnnotated(Box::new(p.pattern.clone()), ty.clone(), p.pattern.span()),
                None => p.pattern.clone(),
            })
            .collect();
        Some(Expr::Lambda(params, Box::new(clause.body.clone()), clause.span))
    }

    /// Generate a type signature string for this function.
    ///
    /// Uses simple constraint analysis to unify type variables for parameters
    /// that must have the same type (e.g., operands of arithmetic operations).
    ///
    /// Examples:
    /// - `add(x: Int, y: Int) -> Int` -> "Int -> Int -> Int"
    ///
    /// Replace declared type param names in a TypeExpr with their assigned letters.
    fn subst_type_params_in_type_expr(ty: &TypeExpr, map: &std::collections::HashMap<String, char>) -> String {
        match ty {
            TypeExpr::Name(ident) => {
                if let Some(&letter) = map.get(&ident.node) {
                    letter.to_string()
                } else {
                    ident.node.clone()
                }
            }
            TypeExpr::Generic(name, args) => {
                let args_str: Vec<String> = args.iter()
                    .map(|a| Self::subst_type_params_in_type_expr(a, map))
                    .collect();
                if let Some(&letter) = map.get(&name.node) {
                    format!("{}[{}]", letter, args_str.join(", "))
                } else {
                    format!("{}[{}]", name.node, args_str.join(", "))
                }
            }
            TypeExpr::Tuple(types) => {
                let types_str: Vec<String> = types.iter()
                    .map(|t| Self::subst_type_params_in_type_expr(t, map))
                    .collect();
                format!("({})", types_str.join(", "))
            }
            TypeExpr::Function(params, ret) => {
                let params_str: Vec<String> = params.iter()
                    .map(|p| Self::subst_type_params_in_type_expr(p, map))
                    .collect();
                let ret_str = Self::subst_type_params_in_type_expr(ret, map);
                // Wrap in parens like to_string_pretty does, so that function types used
                // as parameter types don't get confused with the outer curried signature.
                // E.g., wrap[s](f: (s) -> s) should produce "((a) -> a) -> ..." not "(a) -> a -> ..."
                let param_part = if params_str.len() == 1 {
                    params_str[0].clone()
                } else {
                    format!("({})", params_str.join(", "))
                };
                format!("({} -> {})", param_part, ret_str)
            }
            _ => ty.to_string_pretty(),
        }
    }

    /// - `add(x, y) = x + y` -> "a -> a -> a" (x and y unified by +)
    /// - `identity(x) = x` -> "a -> a"
    /// - `constant() -> Int` -> "Int"
    pub fn signature(&self) -> String {
        use std::collections::{HashMap, HashSet};

        // Use the first clause for signature (multi-clause functions have same signature)
        let clause = &self.clauses[0];

        // Collect parameter names (only simple variable patterns)
        let param_names: Vec<Option<String>> = clause.params.iter()
            .map(|p| p.pattern.simple_name())
            .collect();

        // Build equivalence classes using union-find for parameters that must have same type
        // Key insight: in `x + y`, both x and y must have the same numeric type
        let mut parent: HashMap<String, String> = HashMap::new();

        // Initialize each param as its own parent
        for name in param_names.iter().flatten() {
            parent.insert(name.clone(), name.clone());
        }

        // Find with path compression
        fn find(parent: &mut HashMap<String, String>, x: &str) -> String {
            if !parent.contains_key(x) {
                return x.to_string();
            }
            let p = parent.get(x).unwrap().clone();
            if p != x {
                let root = find(parent, &p);
                parent.insert(x.to_string(), root.clone());
                root
            } else {
                x.to_string()
            }
        }

        // Union two variables (they must have the same type)
        fn union(parent: &mut HashMap<String, String>, x: &str, y: &str) {
            let rx = find(parent, x);
            let ry = find(parent, y);
            if rx != ry {
                parent.insert(rx, ry);
            }
        }

        // Analyze the function body for type constraints
        fn collect_constraints(expr: &Expr, parent: &mut HashMap<String, String>) {
            match expr {
                Expr::BinOp(left, op, right, _) => {
                    // For arithmetic/comparison ops, operands should have same type
                    match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div |
                        BinOp::Mod | BinOp::Pow | BinOp::Eq | BinOp::NotEq |
                        BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq => {
                            // Get variable names from both sides
                            let left_vars = collect_vars(left);
                            let right_vars = collect_vars(right);

                            // Unify all variables used in this operation
                            let all_vars: Vec<_> = left_vars.iter().chain(right_vars.iter()).collect();
                            for i in 1..all_vars.len() {
                                union(parent, all_vars[0], all_vars[i]);
                            }
                        }
                        _ => {}
                    }
                    // Recurse into subexpressions
                    collect_constraints(left, parent);
                    collect_constraints(right, parent);
                }
                Expr::If(cond, then_branch, else_branch, _) => {
                    collect_constraints(cond, parent);
                    collect_constraints(then_branch, parent);
                    collect_constraints(else_branch, parent);
                }
                Expr::Block(stmts, _) => {
                    for stmt in stmts {
                        match stmt {
                            Stmt::Expr(e) => collect_constraints(e, parent),
                            Stmt::Let(binding) => collect_constraints(&binding.value, parent),
                            Stmt::Assign(_, e, _) => collect_constraints(e, parent),
                            Stmt::LocalFnDef(fn_def) => {
                                for clause in &fn_def.clauses {
                                    collect_constraints(&clause.body, parent);
                                }
                            }
                        }
                    }
                }
                Expr::Call(func, _, args, _) => {
                    collect_constraints(func, parent);
                    for arg in args {
                        match arg {
                            CallArg::Positional(e) | CallArg::Named(_, e) => {
                                collect_constraints(e, parent);
                            }
                        }
                    }
                }
                Expr::Lambda(_, body, _) => {
                    collect_constraints(body, parent);
                }
                Expr::Match(scrutinee, arms, _) => {
                    collect_constraints(scrutinee, parent);
                    for arm in arms {
                        collect_constraints(&arm.body, parent);
                    }
                }
                Expr::List(elems, _, _) => {
                    for elem in elems {
                        collect_constraints(elem, parent);
                    }
                }
                Expr::Tuple(elems, _) => {
                    for elem in elems {
                        collect_constraints(elem, parent);
                    }
                }
                Expr::UnaryOp(_, e, _) => collect_constraints(e, parent),
                Expr::FieldAccess(e, _, _) => collect_constraints(e, parent),
                Expr::Index(e, idx, _) => {
                    collect_constraints(e, parent);
                    collect_constraints(idx, parent);
                }
                _ => {}
            }
        }

        // Collect all variable references from an expression
        fn collect_vars(expr: &Expr) -> HashSet<String> {
            let mut vars = HashSet::new();
            collect_vars_inner(expr, &mut vars);
            vars
        }

        fn collect_vars_inner(expr: &Expr, vars: &mut HashSet<String>) {
            match expr {
                Expr::Var(ident) => {
                    vars.insert(ident.node.clone());
                }
                Expr::BinOp(l, _, r, _) => {
                    collect_vars_inner(l, vars);
                    collect_vars_inner(r, vars);
                }
                Expr::UnaryOp(_, e, _) => collect_vars_inner(e, vars),
                Expr::Call(f, _, args, _) => {
                    collect_vars_inner(f, vars);
                    for arg in args {
                        match arg {
                            CallArg::Positional(e) | CallArg::Named(_, e) => {
                                collect_vars_inner(e, vars);
                            }
                        }
                    }
                }
                Expr::FieldAccess(e, _, _) => collect_vars_inner(e, vars),
                Expr::Index(e, idx, _) => {
                    collect_vars_inner(e, vars);
                    collect_vars_inner(idx, vars);
                }
                Expr::If(c, t, e, _) => {
                    collect_vars_inner(c, vars);
                    collect_vars_inner(t, vars);
                    collect_vars_inner(e, vars);
                }
                _ => {}
            }
        }

        // Analyze the function body
        collect_constraints(&clause.body, &mut parent);

        // Also unify return expression variables with parameters used in arithmetic
        // This handles cases like `add(x, y) = x + y` where return type should match params
        let return_vars = collect_vars(&clause.body);

        // Assign type variables based on equivalence classes
        let mut class_to_type_var: HashMap<String, char> = HashMap::new();
        let mut type_var_counter = 0u8;

        // Build a mapping from declared type param names to single-letter type variables.
        // E.g., fn[Option, Element] -> {Option: 'a', Element: 'b'}
        // This prevents collision with known type names in signatures.
        let mut declared_tp_to_letter: HashMap<String, char> = HashMap::new();
        for tp in &self.type_params {
            let letter = (b'a' + type_var_counter) as char;
            declared_tp_to_letter.insert(tp.name.node.clone(), letter);
            type_var_counter += 1;
        }

        // Collect type parameter letters already used in annotations (e.g., 'a' and 'b'
        // from `p: Pair[a, b]`) so we don't assign them to untyped parameters.
        let mut used_letters: HashSet<char> = HashSet::new();
        // Reserve letters already assigned to declared type params
        for &letter in declared_tp_to_letter.values() {
            used_letters.insert(letter);
        }
        fn collect_type_param_letters(ty: &TypeExpr, used: &mut HashSet<char>) {
            match ty {
                TypeExpr::Name(ident) => {
                    let name = &ident.node;
                    if name.len() == 1 {
                        if let Some(c) = name.chars().next() {
                            if c.is_ascii_lowercase() {
                                used.insert(c);
                            }
                        }
                    }
                }
                TypeExpr::Generic(_, args) => {
                    for arg in args {
                        collect_type_param_letters(arg, used);
                    }
                }
                TypeExpr::Function(params, ret) => {
                    for p in params {
                        collect_type_param_letters(p, used);
                    }
                    collect_type_param_letters(ret, used);
                }
                TypeExpr::Tuple(elems) => {
                    for e in elems {
                        collect_type_param_letters(e, used);
                    }
                }
                TypeExpr::Record(fields) => {
                    for (_, ty) in fields {
                        collect_type_param_letters(ty, used);
                    }
                }
                TypeExpr::Unit => {}
            }
        }
        for p in &clause.params {
            if let Some(t) = p.ty.as_ref() {
                collect_type_param_letters(t, &mut used_letters);
            }
        }
        // Also check return type annotation
        if let Some(t) = clause.return_type.as_ref() {
            collect_type_param_letters(t, &mut used_letters);
        }
        // Skip past any letters used in annotations
        while type_var_counter < 26 && used_letters.contains(&((b'a' + type_var_counter) as char)) {
            type_var_counter += 1;
        }

        let param_types: Vec<String> = clause.params.iter()
            .enumerate()
            .map(|(i, p)| {
                if let Some(t) = p.ty.as_ref() {
                    if declared_tp_to_letter.is_empty() {
                        t.to_string_pretty()
                    } else {
                        Self::subst_type_params_in_type_expr(t, &declared_tp_to_letter)
                    }
                } else if let Some(ref name) = param_names[i] {
                    // Find the equivalence class for this parameter
                    let root = find(&mut parent, name);
                    let type_var = *class_to_type_var.entry(root).or_insert_with(|| {
                        let v = (b'a' + type_var_counter) as char;
                        type_var_counter = (type_var_counter + 1) % 26;
                        // Skip letters used in annotations
                        while type_var_counter < 26 && used_letters.contains(&((b'a' + type_var_counter) as char)) {
                            type_var_counter += 1;
                        }
                        v
                    });
                    type_var.to_string()
                } else {
                    // Complex pattern without simple name
                    let v = (b'a' + type_var_counter) as char;
                    type_var_counter = (type_var_counter + 1) % 26;
                    // Skip letters used in annotations
                    while type_var_counter < 26 && used_letters.contains(&((b'a' + type_var_counter) as char)) {
                        type_var_counter += 1;
                    }
                    v.to_string()
                }
            })
            .collect();

        // For return type, check if it's constrained by parameters
        let ret_type = clause.return_type.as_ref()
            .map(|t| {
                if declared_tp_to_letter.is_empty() {
                    t.to_string_pretty()
                } else {
                    Self::subst_type_params_in_type_expr(t, &declared_tp_to_letter)
                }
            })
            .unwrap_or_else(|| {
                // Check if return expression uses parameters from a unified class
                // For simple cases like `x + y`, the result has same type as operands
                for var in &return_vars {
                    if parent.contains_key(var) {
                        let root = find(&mut parent, var);
                        if let Some(&type_var) = class_to_type_var.get(&root) {
                            return type_var.to_string();
                        }
                    }
                }
                // No constraint found, use next type variable
                let v = (b'a' + type_var_counter) as char;
                v.to_string()
            });

        if param_types.is_empty() {
            ret_type
        } else {
            format!("{} -> {}", param_types.join(" -> "), ret_type)
        }
    }

    /// Get parameter types as a list of strings.
    pub fn param_type_strings(&self) -> Vec<String> {
        let clause = &self.clauses[0];
        clause.params.iter()
            .map(|p| p.ty.as_ref()
                .map(|t| t.to_string_pretty())
                .unwrap_or_else(|| "?".to_string()))
            .collect()
    }

    /// Get return type as a string.
    pub fn return_type_string(&self) -> Option<String> {
        let clause = &self.clauses[0];
        clause.return_type.as_ref().map(|t| t.to_string_pretty())
    }
}

impl TypeDef {
    /// Generate a displayable string for this type definition.
    ///
    /// Examples:
    /// - `type Point = Point(Int, Int)` -> "Point(Int, Int)"
    /// - `type Option[T] = Some(T) | None` -> "Some(T) | None"
    /// - `type Config = { port: Int, host: String }` -> "{ port: Int, host: String }"
    pub fn body_string(&self) -> String {
        match &self.body {
            TypeBody::Record(fields) => {
                let fields_str = fields.iter()
                    .map(|f| {
                        let ty_str = f.ty.to_string_pretty();
                        // Mutability is at the type level (self.mutable), not per-field
                        format!("{}: {}", f.name.node, ty_str)
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                if self.mutable {
                    format!("var {{ {} }}", fields_str)
                } else {
                    format!("{{ {} }}", fields_str)
                }
            }
            TypeBody::Variant(variants) => {
                variants.iter()
                    .map(|v| {
                        match &v.fields {
                            VariantFields::Unit => v.name.node.clone(),
                            VariantFields::Positional(types) => {
                                let ts = types.iter()
                                    .map(|t| t.to_string_pretty())
                                    .collect::<Vec<_>>()
                                    .join(", ");
                                format!("{}({})", v.name.node, ts)
                            }
                            VariantFields::Named(fields) => {
                                let fs = fields.iter()
                                    .map(|f| format!("{}: {}", f.name.node, f.ty.to_string_pretty()))
                                    .collect::<Vec<_>>()
                                    .join(", ");
                                format!("{} {{ {} }}", v.name.node, fs)
                            }
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" | ")
            }
            TypeBody::Alias(ty) => ty.to_string_pretty(),
            TypeBody::Empty => "!".to_string(),
        }
    }

    /// Get type parameter names as strings.
    pub fn type_param_names(&self) -> Vec<String> {
        self.type_params.iter().map(|p| p.name.node.clone()).collect()
    }

    /// Get the full type signature including parameters.
    ///
    /// Examples:
    /// - `type Point = ...` -> "Point"
    /// - `type Option[T] = ...` -> "Option[T]"
    /// - `type Result[T, E] = ...` -> "Result[T, E]"
    pub fn full_name(&self) -> String {
        if self.type_params.is_empty() {
            self.name.node.clone()
        } else {
            let params = self.type_params.iter()
                .map(|p| p.name.node.clone())
                .collect::<Vec<_>>()
                .join(", ");
            format!("{}[{}]", self.name.node, params)
        }
    }
}

// =============================================================================
// File ID Transformation
// =============================================================================
// These methods recursively set file_id on all spans in the AST,
// enabling multi-file type inference by making spans unique across files.

impl Module {
    /// Set file_id on all spans in this module.
    pub fn set_file_id(&mut self, file_id: u32) {
        if let Some(ref mut name) = self.name {
            name.span.file_id = file_id;
        }
        for item in &mut self.items {
            item.set_file_id(file_id);
        }
    }
}

impl Item {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            Item::TypeDef(def) => def.set_file_id(file_id),
            Item::FnDef(def) => def.set_file_id(file_id),
            Item::TraitDef(def) => def.set_file_id(file_id),
            Item::TraitImpl(impl_) => impl_.set_file_id(file_id),
            Item::ModuleDef(def) => def.set_file_id(file_id),
            Item::Use(stmt) => stmt.set_file_id(file_id),
            Item::Binding(binding) => binding.set_file_id(file_id),
            Item::MvarDef(def) => def.set_file_id(file_id),
            Item::ConstDef(def) => def.set_file_id(file_id),
            Item::Test(test) => test.set_file_id(file_id),
            Item::Extern(ext) => ext.set_file_id(file_id),
        }
    }
}

impl TypeDef {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.name.span.file_id = file_id;
        for param in &mut self.type_params {
            param.set_file_id(file_id);
        }
        self.body.set_file_id(file_id);
    }
}

impl TypeParam {
    fn set_file_id(&mut self, file_id: u32) {
        self.name.span.file_id = file_id;
        for constraint in &mut self.constraints {
            constraint.span.file_id = file_id;
        }
    }
}

impl TypeBody {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            TypeBody::Record(fields) => {
                for field in fields {
                    field.set_file_id(file_id);
                }
            }
            TypeBody::Variant(variants) => {
                for variant in variants {
                    variant.set_file_id(file_id);
                }
            }
            TypeBody::Alias(ty) => ty.set_file_id(file_id),
            TypeBody::Empty => {}
        }
    }
}

impl Field {
    fn set_file_id(&mut self, file_id: u32) {
        self.name.span.file_id = file_id;
        self.ty.set_file_id(file_id);
    }
}

impl Variant {
    fn set_file_id(&mut self, file_id: u32) {
        self.name.span.file_id = file_id;
        self.fields.set_file_id(file_id);
    }
}

impl VariantFields {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            VariantFields::Unit => {}
            VariantFields::Positional(types) => {
                for ty in types {
                    ty.set_file_id(file_id);
                }
            }
            VariantFields::Named(fields) => {
                for field in fields {
                    field.set_file_id(file_id);
                }
            }
        }
    }
}

impl TypeExpr {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            TypeExpr::Name(ident) => ident.span.file_id = file_id,
            TypeExpr::Generic(name, args) => {
                name.span.file_id = file_id;
                for arg in args {
                    arg.set_file_id(file_id);
                }
            }
            TypeExpr::Function(params, ret) => {
                for param in params {
                    param.set_file_id(file_id);
                }
                ret.set_file_id(file_id);
            }
            TypeExpr::Record(fields) => {
                for (name, ty) in fields {
                    name.span.file_id = file_id;
                    ty.set_file_id(file_id);
                }
            }
            TypeExpr::Tuple(elems) => {
                for elem in elems {
                    elem.set_file_id(file_id);
                }
            }
            TypeExpr::Unit => {}
        }
    }
}

impl FnDef {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.name.span.file_id = file_id;
        for param in &mut self.type_params {
            param.set_file_id(file_id);
        }
        for clause in &mut self.clauses {
            clause.set_file_id(file_id);
        }
    }
}

impl FnClause {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        for param in &mut self.params {
            param.set_file_id(file_id);
        }
        if let Some(ref mut guard) = self.guard {
            guard.set_file_id(file_id);
        }
        if let Some(ref mut ret_type) = self.return_type {
            ret_type.set_file_id(file_id);
        }
        self.body.set_file_id(file_id);
    }
}

impl FnParam {
    fn set_file_id(&mut self, file_id: u32) {
        self.pattern.set_file_id(file_id);
        if let Some(ref mut ty) = self.ty {
            ty.set_file_id(file_id);
        }
        if let Some(ref mut default) = self.default {
            default.set_file_id(file_id);
        }
    }
}

impl Pattern {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            Pattern::Wildcard(s) => s.file_id = file_id,
            Pattern::Var(ident) => ident.span.file_id = file_id,
            Pattern::Int(_, s) => s.file_id = file_id,
            Pattern::Int8(_, s) => s.file_id = file_id,
            Pattern::Int16(_, s) => s.file_id = file_id,
            Pattern::Int32(_, s) => s.file_id = file_id,
            Pattern::UInt8(_, s) => s.file_id = file_id,
            Pattern::UInt16(_, s) => s.file_id = file_id,
            Pattern::UInt32(_, s) => s.file_id = file_id,
            Pattern::UInt64(_, s) => s.file_id = file_id,
            Pattern::BigInt(_, s) => s.file_id = file_id,
            Pattern::Float(_, s) => s.file_id = file_id,
            Pattern::Float32(_, s) => s.file_id = file_id,
            Pattern::Decimal(_, s) => s.file_id = file_id,
            Pattern::String(_, s) => s.file_id = file_id,
            Pattern::Char(_, s) => s.file_id = file_id,
            Pattern::Bool(_, s) => s.file_id = file_id,
            Pattern::Unit(s) => s.file_id = file_id,
            Pattern::Tuple(pats, s) => {
                s.file_id = file_id;
                for pat in pats {
                    pat.set_file_id(file_id);
                }
            }
            Pattern::List(list_pat, s) => {
                s.file_id = file_id;
                list_pat.set_file_id(file_id);
            }
            Pattern::StringCons(str_pat, s) => {
                s.file_id = file_id;
                str_pat.set_file_id(file_id);
            }
            Pattern::Record(fields, s) => {
                s.file_id = file_id;
                for field in fields {
                    field.set_file_id(file_id);
                }
            }
            Pattern::Map(entries, s) => {
                s.file_id = file_id;
                for (key, val) in entries {
                    key.set_file_id(file_id);
                    val.set_file_id(file_id);
                }
            }
            Pattern::Set(pats, s) => {
                s.file_id = file_id;
                for pat in pats {
                    pat.set_file_id(file_id);
                }
            }
            Pattern::Variant(name, fields, s) => {
                s.file_id = file_id;
                name.span.file_id = file_id;
                fields.set_file_id(file_id);
            }
            Pattern::Pin(expr, s) => {
                s.file_id = file_id;
                expr.set_file_id(file_id);
            }
            Pattern::Or(pats, s) => {
                s.file_id = file_id;
                for pat in pats {
                    pat.set_file_id(file_id);
                }
            }
            Pattern::Range(_, _, _, s) => s.file_id = file_id,
            Pattern::TypeAnnotated(pat, _, s) => {
                s.file_id = file_id;
                pat.set_file_id(file_id);
            }
        }
    }
}

impl VariantPatternFields {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            VariantPatternFields::Unit => {}
            VariantPatternFields::Positional(pats) => {
                for pat in pats {
                    pat.set_file_id(file_id);
                }
            }
            VariantPatternFields::Named(fields) => {
                for field in fields {
                    field.set_file_id(file_id);
                }
            }
        }
    }
}

impl ListPattern {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            ListPattern::Empty => {}
            ListPattern::Cons(pats, tail) => {
                for pat in pats {
                    pat.set_file_id(file_id);
                }
                if let Some(t) = tail {
                    t.set_file_id(file_id);
                }
            }
        }
    }
}

impl StringPattern {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            StringPattern::Empty => {}
            StringPattern::Cons(_, tail) => {
                tail.set_file_id(file_id);
            }
        }
    }
}

impl RecordPatternField {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            RecordPatternField::Punned(ident) => ident.span.file_id = file_id,
            RecordPatternField::Named(name, pat) => {
                name.span.file_id = file_id;
                pat.set_file_id(file_id);
            }
            RecordPatternField::Rest(s) => s.file_id = file_id,
        }
    }
}

impl Expr {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            Expr::Int(_, s) => s.file_id = file_id,
            Expr::Int8(_, s) => s.file_id = file_id,
            Expr::Int16(_, s) => s.file_id = file_id,
            Expr::Int32(_, s) => s.file_id = file_id,
            Expr::UInt8(_, s) => s.file_id = file_id,
            Expr::UInt16(_, s) => s.file_id = file_id,
            Expr::UInt32(_, s) => s.file_id = file_id,
            Expr::UInt64(_, s) => s.file_id = file_id,
            Expr::BigInt(_, s) => s.file_id = file_id,
            Expr::Float(_, s) => s.file_id = file_id,
            Expr::Float32(_, s) => s.file_id = file_id,
            Expr::Decimal(_, s) => s.file_id = file_id,
            Expr::String(str_lit, s) => {
                s.file_id = file_id;
                str_lit.set_file_id(file_id);
            }
            Expr::Char(_, s) => s.file_id = file_id,
            Expr::Bool(_, s) => s.file_id = file_id,
            Expr::Unit(s) => s.file_id = file_id,
            Expr::Wildcard(s) => s.file_id = file_id,
            Expr::Var(ident) => ident.span.file_id = file_id,
            Expr::BinOp(lhs, _, rhs, s) => {
                s.file_id = file_id;
                lhs.set_file_id(file_id);
                rhs.set_file_id(file_id);
            }
            Expr::UnaryOp(_, expr, s) => {
                s.file_id = file_id;
                expr.set_file_id(file_id);
            }
            Expr::Call(callee, type_args, args, s) => {
                s.file_id = file_id;
                callee.set_file_id(file_id);
                for ty in type_args {
                    ty.set_file_id(file_id);
                }
                for arg in args {
                    arg.set_file_id(file_id);
                }
            }
            Expr::MethodCall(receiver, method, args, s) => {
                s.file_id = file_id;
                receiver.set_file_id(file_id);
                method.span.file_id = file_id;
                for arg in args {
                    arg.set_file_id(file_id);
                }
            }
            Expr::FieldAccess(expr, field, s) => {
                s.file_id = file_id;
                expr.set_file_id(file_id);
                field.span.file_id = file_id;
            }
            Expr::Index(expr, idx, s) => {
                s.file_id = file_id;
                expr.set_file_id(file_id);
                idx.set_file_id(file_id);
            }
            Expr::Lambda(params, body, s) => {
                s.file_id = file_id;
                for param in params {
                    param.set_file_id(file_id);
                }
                body.set_file_id(file_id);
            }
            Expr::If(cond, then_, else_, s) => {
                s.file_id = file_id;
                cond.set_file_id(file_id);
                then_.set_file_id(file_id);
                else_.set_file_id(file_id);
            }
            Expr::Match(expr, arms, s) => {
                s.file_id = file_id;
                expr.set_file_id(file_id);
                for arm in arms {
                    arm.set_file_id(file_id);
                }
            }
            Expr::Tuple(elems, s) => {
                s.file_id = file_id;
                for elem in elems {
                    elem.set_file_id(file_id);
                }
            }
            Expr::List(elems, tail, s) => {
                s.file_id = file_id;
                for elem in elems {
                    elem.set_file_id(file_id);
                }
                if let Some(t) = tail {
                    t.set_file_id(file_id);
                }
            }
            Expr::Map(entries, s) => {
                s.file_id = file_id;
                for (k, v) in entries {
                    k.set_file_id(file_id);
                    v.set_file_id(file_id);
                }
            }
            Expr::Set(elems, s) => {
                s.file_id = file_id;
                for elem in elems {
                    elem.set_file_id(file_id);
                }
            }
            Expr::Record(name, fields, s) => {
                s.file_id = file_id;
                name.span.file_id = file_id;
                for field in fields {
                    field.set_file_id(file_id);
                }
            }
            Expr::RecordUpdate(name, base, fields, s) => {
                s.file_id = file_id;
                name.span.file_id = file_id;
                base.set_file_id(file_id);
                for field in fields {
                    field.set_file_id(file_id);
                }
            }
            Expr::Block(stmts, s) => {
                s.file_id = file_id;
                for stmt in stmts {
                    stmt.set_file_id(file_id);
                }
            }
            Expr::Try(body, arms, finally, s) => {
                s.file_id = file_id;
                body.set_file_id(file_id);
                for arm in arms {
                    arm.set_file_id(file_id);
                }
                if let Some(f) = finally {
                    f.set_file_id(file_id);
                }
            }
            Expr::Do(stmts, s) => {
                s.file_id = file_id;
                for stmt in stmts {
                    stmt.set_file_id(file_id);
                }
            }
            Expr::While(cond, body, s) => {
                s.file_id = file_id;
                cond.set_file_id(file_id);
                body.set_file_id(file_id);
            }
            Expr::For(var, start, end, body, s) => {
                s.file_id = file_id;
                var.span.file_id = file_id;
                start.set_file_id(file_id);
                end.set_file_id(file_id);
                body.set_file_id(file_id);
            }
            Expr::Break(val, s) => {
                s.file_id = file_id;
                if let Some(v) = val {
                    v.set_file_id(file_id);
                }
            }
            Expr::Continue(s) => s.file_id = file_id,
            Expr::Return(val, s) => {
                s.file_id = file_id;
                if let Some(v) = val {
                    v.set_file_id(file_id);
                }
            }
            Expr::Receive(arms, timeout, s) => {
                s.file_id = file_id;
                for arm in arms {
                    arm.set_file_id(file_id);
                }
                if let Some((dur, handler)) = timeout {
                    dur.set_file_id(file_id);
                    handler.set_file_id(file_id);
                }
            }
            Expr::Spawn(_, expr, args, s) => {
                s.file_id = file_id;
                expr.set_file_id(file_id);
                for arg in args {
                    arg.set_file_id(file_id);
                }
            }
            Expr::Send(pid, msg, s) => {
                s.file_id = file_id;
                pid.set_file_id(file_id);
                msg.set_file_id(file_id);
            }
            Expr::Try_(expr, s) => {
                s.file_id = file_id;
                expr.set_file_id(file_id);
            }
            Expr::Quote(expr, s) => {
                s.file_id = file_id;
                expr.set_file_id(file_id);
            }
            Expr::Splice(expr, s) => {
                s.file_id = file_id;
                expr.set_file_id(file_id);
            }
            Expr::TypeAscription(expr, _ty, s) => {
                s.file_id = file_id;
                expr.set_file_id(file_id);
            }
        }
    }
}

impl StringLit {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            StringLit::Plain(_) => {}
            StringLit::Interpolated(parts) => {
                for part in parts {
                    part.set_file_id(file_id);
                }
            }
        }
    }
}

impl StringPart {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            StringPart::Lit(_) => {}
            StringPart::Expr(expr) => expr.set_file_id(file_id),
        }
    }
}

impl RecordField {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            RecordField::Positional(expr) => expr.set_file_id(file_id),
            RecordField::Named(name, expr) => {
                name.span.file_id = file_id;
                expr.set_file_id(file_id);
            }
        }
    }
}

impl CallArg {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            CallArg::Positional(expr) => expr.set_file_id(file_id),
            CallArg::Named(name, expr) => {
                name.span.file_id = file_id;
                expr.set_file_id(file_id);
            }
        }
    }
}

impl MatchArm {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.pattern.set_file_id(file_id);
        if let Some(ref mut guard) = self.guard {
            guard.set_file_id(file_id);
        }
        self.body.set_file_id(file_id);
    }
}

impl DoStmt {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            DoStmt::Bind(pat, expr) => {
                pat.set_file_id(file_id);
                expr.set_file_id(file_id);
            }
            DoStmt::Expr(expr) => expr.set_file_id(file_id),
        }
    }
}

impl Stmt {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            Stmt::Expr(expr) => expr.set_file_id(file_id),
            Stmt::Let(binding) => binding.set_file_id(file_id),
            Stmt::Assign(target, expr, s) => {
                s.file_id = file_id;
                target.set_file_id(file_id);
                expr.set_file_id(file_id);
            }
            Stmt::LocalFnDef(fn_def) => {
                fn_def.span.file_id = file_id;
                for clause in &mut fn_def.clauses {
                    clause.body.set_file_id(file_id);
                    if let Some(guard) = &mut clause.guard {
                        guard.set_file_id(file_id);
                    }
                    for param in &mut clause.params {
                        if let Some(default) = &mut param.default {
                            default.set_file_id(file_id);
                        }
                    }
                }
            }
        }
    }
}

impl Binding {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.pattern.set_file_id(file_id);
        if let Some(ref mut ty) = self.ty {
            ty.set_file_id(file_id);
        }
        self.value.set_file_id(file_id);
    }
}

impl MvarDef {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.name.span.file_id = file_id;
        self.ty.set_file_id(file_id);
        self.value.set_file_id(file_id);
    }
}

impl ConstDef {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.name.span.file_id = file_id;
        self.value.set_file_id(file_id);
    }
}

impl AssignTarget {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            AssignTarget::Var(ident) => ident.span.file_id = file_id,
            AssignTarget::Field(expr, field) => {
                expr.set_file_id(file_id);
                field.span.file_id = file_id;
            }
            AssignTarget::Index(expr, idx) => {
                expr.set_file_id(file_id);
                idx.set_file_id(file_id);
            }
        }
    }
}

impl TraitDef {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.name.span.file_id = file_id;
        for sup in &mut self.super_traits {
            sup.span.file_id = file_id;
        }
        for method in &mut self.methods {
            method.set_file_id(file_id);
        }
    }
}

impl TraitMethod {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.name.span.file_id = file_id;
        for param in &mut self.params {
            param.set_file_id(file_id);
        }
        if let Some(ref mut ret) = self.return_type {
            ret.set_file_id(file_id);
        }
        if let Some(ref mut default) = self.default_impl {
            default.set_file_id(file_id);
        }
    }
}

impl TraitImpl {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.ty.set_file_id(file_id);
        self.trait_name.span.file_id = file_id;
        for (name, constraints) in &mut self.when_clause {
            name.span.file_id = file_id;
            for c in constraints {
                c.span.file_id = file_id;
            }
        }
        for method in &mut self.methods {
            method.set_file_id(file_id);
        }
    }
}

impl ModuleDef {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.name.span.file_id = file_id;
        for item in &mut self.items {
            item.set_file_id(file_id);
        }
    }
}

impl UseStmt {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        for part in &mut self.path {
            part.span.file_id = file_id;
        }
        self.imports.set_file_id(file_id);
    }
}

impl UseImports {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            UseImports::All => {}
            UseImports::Named(items) => {
                for item in items {
                    item.set_file_id(file_id);
                }
            }
        }
    }
}

impl UseItem {
    fn set_file_id(&mut self, file_id: u32) {
        self.name.span.file_id = file_id;
        if let Some(ref mut alias) = self.alias {
            alias.span.file_id = file_id;
        }
    }
}

impl TestDef {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.body.set_file_id(file_id);
    }
}

impl ExternDecl {
    fn set_file_id(&mut self, file_id: u32) {
        self.span.file_id = file_id;
        self.kind.set_file_id(file_id);
    }
}

impl ExternKind {
    fn set_file_id(&mut self, file_id: u32) {
        match self {
            ExternKind::Function { name, params, return_type, .. } => {
                name.span.file_id = file_id;
                for (pname, pty) in params {
                    pname.span.file_id = file_id;
                    pty.set_file_id(file_id);
                }
                return_type.set_file_id(file_id);
            }
            ExternKind::Type { name } => {
                name.span.file_id = file_id;
            }
        }
    }
}
