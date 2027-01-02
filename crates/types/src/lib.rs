//! Type system for the Nostos programming language.
//!
//! This module provides:
//! - Type representation (Type enum)
//! - Type environment (TypeEnv)
//! - Type inference (infer module)
//! - Type checking (check module)
//! - Type errors (TypeError)

use std::collections::HashMap;
use thiserror::Error;

pub mod infer;
pub mod check;
pub mod mono;

/// Unique identifier for type variables during inference.
pub type TypeVarId = u32;

/// A type in the Nostos type system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    // === Primitives ===
    // Signed integers
    Int8,
    Int16,
    Int32,
    Int64,
    Int, // Alias for Int64
    // Unsigned integers
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    // Floating point
    Float32,
    Float64,
    Float, // Alias for Float64
    // Arbitrary precision
    BigInt,
    Decimal,
    // Other primitives
    Bool,
    Char,
    String,
    Unit,
    Never, // Bottom type (functions that don't return)

    // === Type Variables (for inference and generics) ===
    /// Unification variable (gets resolved during inference)
    Var(TypeVarId),
    /// Named type parameter (e.g., T in List[T])
    TypeParam(String),

    // === Compound Types ===
    /// Tuple: (Int, String, Bool)
    Tuple(Vec<Type>),
    /// List: List[T]
    List(Box<Type>),
    /// Array: Array[T]
    Array(Box<Type>),
    /// Map: Map[K, V]
    Map(Box<Type>, Box<Type>),
    /// Set: Set[T]
    Set(Box<Type>),

    // === Structural Types ===
    /// Record: {x: Int, y: Float}
    Record(RecordType),
    /// Variant/Sum type: None | Some(T)
    Variant(VariantType),

    // === Function Types ===
    /// Function: (Int, Int) -> Int
    Function(FunctionType),

    // === Named Types ===
    /// Reference to a named type: Point, Option[Int], Result[T, E]
    Named {
        name: String,
        args: Vec<Type>,
    },

    // === Special ===
    /// IO monad wrapper: IO[T]
    IO(Box<Type>),
    /// Process ID type
    Pid,
    /// Reference type (for monitors)
    Ref,
}

/// A record type with named fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordType {
    /// Name of the record type (if named, e.g., Point)
    pub name: Option<String>,
    /// Fields with their types
    pub fields: Vec<(String, Type, bool)>, // (name, type, is_mutable)
}

/// A variant (sum) type with multiple constructors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantType {
    /// Name of the variant type (e.g., Option, Result)
    pub name: String,
    /// Type parameters
    pub params: Vec<String>,
    /// Constructors
    pub constructors: Vec<Constructor>,
}

/// A constructor in a variant type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Constructor {
    /// Unit constructor: None, Nil
    Unit(String),
    /// Positional fields: Some(T), Cons(T, List[T])
    Positional(String, Vec<Type>),
    /// Named fields: Circle{radius: Float}
    Named(String, Vec<(String, Type)>),
}

/// A function type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionType {
    /// Type parameters with their constraints
    pub type_params: Vec<TypeParam>,
    /// Parameter types
    pub params: Vec<Type>,
    /// Return type
    pub ret: Box<Type>,
    /// Number of required parameters (without defaults).
    /// If None, all parameters are required.
    pub required_params: Option<usize>,
    /// Trait bounds discovered during inference for type variables in this function.
    /// Each entry is (var_id, trait_name). Used by instantiate_function to propagate
    /// bounds through call chains (e.g., a(x)=x+1; b(x)=a(x) → b requires Num).
    pub var_bounds: Vec<(u32, String)>,
}

impl FunctionType {
    /// The function's shape with every type variable and type parameter
    /// numbered in order of appearance, so two types that differ only in
    /// those names get the same key.
    pub fn shape_key(&self) -> String {
        fn walk(ty: &Type, names: &mut Vec<String>, out: &mut String) {
            let var = |name: String, names: &mut Vec<String>, out: &mut String| {
                let n = match names.iter().position(|x| *x == name) {
                    Some(n) => n,
                    None => {
                        names.push(name);
                        names.len() - 1
                    }
                };
                out.push_str(&format!("'{}", n));
            };
            match ty {
                Type::Var(id) => var(format!("?{}", id), names, out),
                Type::TypeParam(name) => var(name.clone(), names, out),
                Type::Tuple(items) => {
                    out.push('(');
                    for t in items {
                        walk(t, names, out);
                        out.push(',');
                    }
                    out.push(')');
                }
                Type::List(t) => { out.push_str("List["); walk(t, names, out); out.push(']'); }
                Type::IO(t) => { out.push_str("IO["); walk(t, names, out); out.push(']'); }
                Type::Array(t) => { out.push_str("Array["); walk(t, names, out); out.push(']'); }
                Type::Set(t) => { out.push_str("Set["); walk(t, names, out); out.push(']'); }
                Type::Map(k, v) => {
                    out.push_str("Map[");
                    walk(k, names, out);
                    out.push(',');
                    walk(v, names, out);
                    out.push(']');
                }
                Type::Function(ft) => {
                    out.push_str("Fn(");
                    for p in &ft.params {
                        walk(p, names, out);
                        out.push(',');
                    }
                    out.push_str(")->");
                    walk(&ft.ret, names, out);
                }
                Type::Named { name, args } => {
                    out.push_str(name);
                    out.push('[');
                    for a in args {
                        walk(a, names, out);
                        out.push(',');
                    }
                    out.push(']');
                }
                other => out.push_str(&format!("{:?}", other)),
            }
        }
        let mut names = Vec::new();
        let mut out = format!("{:?}:", self.required_params);
        walk(&Type::Function(FunctionType {
            type_params: Vec::new(),
            params: self.params.clone(),
            ret: self.ret.clone(),
            required_params: None,
            var_bounds: Vec::new(),
        }), &mut names, &mut out);
        out
    }

    /// Whether a parameter or the return type contains a type variable
    /// (type parameters do not count).
    pub fn has_type_vars(&self) -> bool {
        fn has_var(ty: &Type) -> bool {
            match ty {
                Type::Var(_) => true,
                Type::Tuple(items) => items.iter().any(has_var),
                Type::List(t) | Type::Array(t) | Type::Set(t) | Type::IO(t) => has_var(t),
                Type::Map(k, v) => has_var(k) || has_var(v),
                Type::Function(f) => f.params.iter().any(has_var) || has_var(&f.ret),
                Type::Named { args, .. } => args.iter().any(has_var),
                _ => false,
            }
        }
        self.params.iter().any(has_var) || has_var(&self.ret)
    }
    /// Find the maximum type variable ID in this function type, or None if no type variables.
    pub fn max_var_id(&self) -> Option<TypeVarId> {
        let param_max = self.params.iter().filter_map(|t| t.max_var_id()).max();
        let ret_max = self.ret.max_var_id();
        match (param_max, ret_max) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }
}

/// A type parameter with optional constraints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeParam {
    pub name: String,
    /// Trait constraints: T: Eq + Show
    pub constraints: Vec<String>,
}

/// A trait definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraitDef {
    pub name: String,
    /// Supertrait requirements: Ord: Eq
    pub supertraits: Vec<String>,
    /// Required methods (no default impl)
    pub required: Vec<TraitMethod>,
    /// Methods with default implementations
    pub defaults: Vec<TraitMethod>,
}

/// A method in a trait.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraitMethod {
    pub name: String,
    pub params: Vec<(String, Type)>,
    pub ret: Type,
}

/// A trait implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraitImpl {
    /// The trait being implemented
    pub trait_name: String,
    /// The type implementing the trait
    pub for_type: Type,
    /// Constraints on type parameters
    pub constraints: Vec<(String, Vec<String>)>,
}

/// Type checking errors.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum TypeError {
    #[error("type mismatch: expected {expected}, found {found}")]
    Mismatch { expected: String, found: String },

    #[error("Unknown identifier: {0}")]
    UnknownIdent(String),

    #[error("Unknown type: {0}")]
    UnknownType(String),

    #[error("Unknown constructor: {0}")]
    UnknownConstructor(String),

    #[error("Wrong number of arguments: expected {expected}, found {found}")]
    ArityMismatch { expected: usize, found: usize },

    /// The same for `x.method(..)`. The receiver `x` is not counted.
    #[error("Wrong number of arguments for `{method}`: expected {expected}, found {found}")]
    MethodArityMismatch { method: String, expected: usize, found: usize },

    #[error("Wrong number of type arguments: expected {expected}, found {found}")]
    TypeArityMismatch { expected: usize, found: usize },

    #[error("Cannot unify types: {} and {}", .0.display(), .1.display())]
    UnificationFailed(Type, Type),

    #[error("Infinite type: {0} contains itself")]
    InfiniteType(String),

    #[error("Missing trait implementation: {ty} does not implement {trait_name}")]
    MissingTraitImpl { ty: String, trait_name: String, resolved_type: Option<Type> },

    #[error("Missing trait method: {method} not implemented for {ty}")]
    MissingTraitMethod { ty: String, method: String },

    #[error("type `{ty}` has a user-defined `{trait_name}` impl, but Map/Set keys are compared and hashed structurally, so the impl would be ignored for key lookups. Use a key type without a custom {trait_name} impl")]
    KeyHasUserImpl { ty: String, trait_name: String },

    #[error("Non-exhaustive patterns: {missing:?} not covered")]
    NonExhaustive { missing: Vec<String> },

    #[error("Duplicate field: {0}")]
    DuplicateField(String),

    #[error("Missing field: {0}")]
    MissingField(String),

    #[error("Extra field: {0}")]
    ExtraField(String),

    #[error("Field {field} is not mutable")]
    ImmutableField { field: String },

    #[error("Cannot modify immutable binding: {0}")]
    ImmutableBinding(String),

    #[error("Type {0} is not callable")]
    NotCallable(String),

    #[error("type `{0}` cannot be indexed with `[]`")]
    NotIndexable(String),

    #[error("Type {ty} has no field {field}")]
    NoSuchField { ty: String, field: String, resolved_type: Option<Type> },

    #[error("Ambiguous type: cannot infer type for {0}")]
    AmbiguousType(String),

    #[error("Type {receiver_type} has no method {method}")]
    UndefinedMethod { method: String, receiver_type: String },

    #[error("no method `{method}` found for type `{receiver_type}`: the `{method}` in scope expects `{candidate}` as its receiver")]
    MethodDispatchMismatch { method: String, receiver_type: String, candidate: String },

    #[error("Recursive type without indirection: {0}")]
    InvalidRecursiveType(String),

    #[error("Private field {field} cannot be accessed outside module {module}")]
    PrivateField { field: String, module: String },

    #[error("Cannot send type {0} between processes (not serializable)")]
    NotSerializable(String),

    #[error("Unreachable pattern: {0}")]
    UnreachablePattern(String),

    #[error("Cannot coerce {from} to {to}")]
    InvalidCoercion { from: String, to: String },

    #[error("Type mismatch: cannot unify a type with a type containing itself ({0} in {1})")]
    OccursCheck(String, String),

    #[error("Wildcard '_' is only valid in pattern contexts, not as a standalone expression")]
    InvalidWildcard(nostos_syntax::Span),

    #[error("Type annotation required: {param} must have the same type, but used as {type1} and {type2}")]
    AnnotationRequired {
        func: String,
        param: String,
        type1: String,
        type2: String,
    },

    #[error("Type mismatch in argument {arg_index} of `{function_name}`: expected `{expected}`, found `{found}`")]
    ArgumentTypeMismatch {
        function_name: String,
        arg_index: usize,
        expected: String,
        found: String,
    },

    /// Structural type mismatch: two types with fundamentally incompatible
    /// top-level constructors (e.g., List vs Function, Named vs Tuple).
    /// Carries the actual Type values for proper pattern matching.
    #[error("type mismatch: expected `{}`, found `{}`", .0.display(), .1.display())]
    StructuralMismatch(Type, Type),
}

/// Returns true when two types have fundamentally incompatible top-level constructors
/// and neither is a type variable. These mismatches are always real errors.
pub fn is_structural_mismatch(t1: &Type, t2: &Type) -> bool {
    if matches!(t1, Type::Var(_) | Type::TypeParam(_)) || matches!(t2, Type::Var(_) | Type::TypeParam(_)) {
        return false;
    }
    fn type_kind(t: &Type) -> u8 {
        match t {
            Type::Int | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64
            | Type::UInt8 | Type::UInt16 | Type::UInt32 | Type::UInt64
            | Type::Float | Type::Float32 | Type::Float64
            | Type::BigInt | Type::Decimal
            | Type::Bool | Type::Char | Type::String | Type::Unit | Type::Never
            | Type::Pid | Type::Ref => 0,
            Type::List(_) | Type::Array(_) => 1,
            Type::Map(_, _) => 2,
            Type::Set(_) => 3,
            Type::Tuple(fields) if fields.is_empty() => 0, // Empty tuple is Unit
            Type::Tuple(_) => 4,
            Type::Function(_) => 5,
            Type::Record(_) => 6,
            Type::Variant(_) => 7,
            // Named types that correspond to builtin containers should have the same kind
            // as those containers. This prevents false StructuralMismatch errors when
            // monomorphized functions use bare "List" (Named) vs Type::List from UFCS resolution.
            Type::Named { name, .. } if name == "List" || name.ends_with(".List") => 1,
            Type::Named { name, .. } if name == "Map" || name.ends_with(".Map") => 2,
            Type::Named { name, .. } if name == "Set" || name.ends_with(".Set") => 3,
            Type::Named { .. } => 8,
            Type::IO(_) => 9,
            Type::Var(_) | Type::TypeParam(_) => 10,
        }
    }
    type_kind(t1) != type_kind(t2)
}

impl TypeError {
    /// Returns true if this error should be suppressed (likely HM inference noise,
    /// not a real type error the user should see). Uses proper Type-based logic
    /// instead of string pattern matching on error messages.
    pub fn should_suppress(&self) -> bool {
        match self {
            // Structural mismatches (different type constructors) are real when
            // both types are fully concrete. When either type contains unresolved
            // type variables or params, it could be a false positive from batch
            // HM inference cross-pollinating unrelated function parameter types
            // (e.g., zipWith(f, xs, ys) where f's Function type gets unified with xs's List type).
            TypeError::StructuralMismatch(t1, t2) => {
                fn has_unresolved(ty: &Type) -> bool {
                    match ty {
                        Type::Var(_) | Type::TypeParam(_) => true,
                        Type::List(inner) | Type::Set(inner) |
                        Type::IO(inner) | Type::Array(inner) => has_unresolved(inner),
                        Type::Map(k, v) => has_unresolved(k) || has_unresolved(v),
                        Type::Tuple(elems) => elems.iter().any(has_unresolved),
                        Type::Named { name, args } => {
                            // A Named type with a name starting with '?' is a stringified
                            // unresolved type variable (e.g., from monomorphized function signatures)
                            name.starts_with('?') || args.iter().any(has_unresolved)
                        },
                        Type::Function(ft) => ft.params.iter().any(has_unresolved) || has_unresolved(&ft.ret),
                        _ => false,
                    }
                }
                has_unresolved(t1) || has_unresolved(t2)
            },

            // Unification failures: check if it's a real error or HM noise
            TypeError::UnificationFailed(t1, t2) => {
                Self::should_suppress_unification(t1, t2)
            }

            // Occurs check errors from recursive generic functions are often false positives
            TypeError::OccursCheck(_, _) => true,

            // Trait bound errors: suppress when type is a bare variable
            TypeError::MissingTraitImpl { ty, trait_name, resolved_type } => {
                // Use resolved Type enum when available (preferred over string checks)
                if let Some(ref rty) = resolved_type {
                    if matches!(rty, Type::Var(_) | Type::TypeParam(_)) {
                        return true;
                    }
                    if rty.has_any_type_var() {
                        // Type still has unresolved vars. For most cases, suppress to
                        // avoid false positives from batch HM inference. BUT: if the
                        // outer type constructor definitely doesn't implement the trait
                        // regardless of its type args (e.g., Result never implements Ord),
                        // then this is a real error - don't suppress.
                        match rty {
                            Type::Named { .. } | Type::Set(_) | Type::Map(_, _) | Type::Tuple(_) => {
                                // Named types (Result, Option, etc.), sets, maps and tuples
                                // never implement Num/Ord/Concat. These traits are not
                                // auto-derived for user-defined types, so unresolved type
                                // args don't change the outcome.
                                if matches!(trait_name.as_str(), "Num" | "Ord" | "Concat") {
                                    return false;
                                }
                                return true;
                            }
                            Type::List(_) | Type::Array(_) => {
                                // Lists and arrays never implement Num/Ord, but lists
                                // support ++ whatever their element type is.
                                if matches!(trait_name.as_str(), "Num" | "Ord") {
                                    return false;
                                }
                                return true;
                            }
                            Type::Function(_) => {
                                // Function types NEVER implement Eq/Ord/Num/Concat,
                                // regardless of their param/return type vars.
                                if ["Eq", "Ord", "Num", "Concat"].contains(&trait_name.as_str()) {
                                    return false;
                                }
                                return true;
                            }
                            _ => return true,
                        }
                    }
                } else {
                    // Fallback string checks when resolved_type not available
                    let is_bare_var = |s: &str| s.starts_with('?') && s[1..].chars().all(|c| c.is_ascii_digit());
                    let is_type_param = |s: &str| s.len() == 1 && s.chars().next().map(|c| c.is_alphabetic()).unwrap_or(false);
                    if is_bare_var(ty) || is_type_param(ty) {
                        return true;
                    }
                    if ty.contains('?') {
                        return true;
                    }
                }
                // HasMethod is an internal HM inference constraint for UFCS dispatch
                if trait_name.starts_with("HasMethod") {
                    return true;
                }
                // Function types: Eq/Ord/Num/Concat are real, other traits are HM noise
                if let Some(ref rty) = resolved_type {
                    if matches!(rty, Type::Function(_)) {
                        if ["Eq", "Ord", "Num", "Concat"].contains(&trait_name.as_str()) {
                            return false;
                        }
                        return true;
                    }
                } else if ty.contains("->") {
                    if ["Eq", "Ord", "Num", "Concat"].contains(&trait_name.as_str()) {
                        return false;
                    }
                    return true;
                }
                // Nested tuple with Num: HM puts Num on whole tuple instead of element
                if let Some(ref rty) = resolved_type {
                    if trait_name == "Num" {
                        if let Type::Tuple(elems) = rty {
                            if elems.iter().any(|e| matches!(e, Type::Tuple(_))) {
                                return true;
                            }
                        }
                    }
                } else if trait_name == "Num" && (ty.starts_with("((") || ty.ends_with("))")) {
                    return true;
                }
                false
            }

            // Mismatch with bare type variable or identical types → suppress
            TypeError::Mismatch { expected, found } => {
                let is_bare_var = |s: &str| s.starts_with('?') && s[1..].chars().all(|c| c.is_ascii_digit());
                if is_bare_var(expected) || is_bare_var(found) {
                    return true;
                }

                // Identical types: spurious unification noise
                if expected == found {
                    return true;
                }
                // Internal HM constraints (HasMethod/HasField/HasIndex) should never surface
                if expected.contains("HasMethod") || expected.contains("HasField") || expected.contains("HasIndex") {
                    return true;
                }
                // Single-letter type parameter names (A, B, T, a, b, etc.) appearing as
                // Mismatch are noise from annotated generic functions like swapPair(p: Pair[A, B]).
                // When cross-module generic types are used in annotations, A and B become
                // Named types that the solver may try to unify, producing false Mismatch errors.
                let is_single_letter_type_param = |s: &str| {
                    s.len() == 1 && s.chars().next().map(|c| c.is_alphabetic()).unwrap_or(false)
                };
                if is_single_letter_type_param(expected) || is_single_letter_type_param(found) {
                    return true;
                }
                false
            }

            // HM doesn't have all identifiers/types in scope - suppress
            TypeError::UnknownIdent(_) => true,
            TypeError::UnknownType(_) => true,

            // AnnotationRequired: shared type variables with conflicting concrete types.
            // This is a REAL error - not suppressed.
            TypeError::AnnotationRequired { .. } => false,

            // "no method X for type unknown" from cross-module inference
            TypeError::UndefinedMethod { receiver_type, .. } => {
                receiver_type == "unknown" || receiver_type.starts_with('?')
            }

            // Field access on unresolved or trait-dispatch types
            TypeError::NoSuchField { ty, field, ref resolved_type } => {
                // Use structural Type when available for more reliable checks
                if let Some(ref resolved) = resolved_type {
                    // Only a bare variable / type param can still BECOME a
                    // field-carrying type. When the OUTER constructor is known
                    // (List, Map, a primitive, ...), inner type vars cannot add
                    // fields, so the error is real: getAge(xs) with xs:
                    // List[Int] must fail at compile time even while the
                    // element type is an open var (List[?a] has no fields
                    // whatever ?a becomes).
                    if matches!(resolved, Type::Var(_) | Type::TypeParam(_)) {
                        return true;
                    }
                    // A Named head with open args keeps the old conservative
                    // suppression: batch HM cross-pollination produces bogus
                    // Named types, and the compiler-level registry check
                    // (should_suppress_field_error) is the reliable judge.
                    if matches!(resolved, Type::Named { .. }) && resolved.has_any_type_var() {
                        return true;
                    }
                } else {
                    // String fallback: Type variable: unresolved type, suppress
                    if ty.starts_with('?') {
                        return true;
                    }
                }
                // Trait dispatch confusion: Type.Trait.method() parsed as field access,
                // where the "field" is actually a Trait name (uppercase)
                if field.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                    return true;
                }
                // Other NoSuchField errors may need compiler context (type_defs lookup)
                // to determine if they're real - return false to let compiler-level check handle
                false
            }

            // All other errors are real
            _ => false,
        }
    }

    /// Check if a unification failure between two types should be suppressed.
    fn should_suppress_unification(t1: &Type, t2: &Type) -> bool {
        // Identical types → suppress (clearly spurious unification failure)
        // Also handle Unit vs Tuple([]) which both represent () but are different variants
        fn normalize_unit(t: &Type) -> &Type {
            match t {
                Type::Tuple(f) if f.is_empty() => &Type::Unit,
                other => other,
            }
        }
        if normalize_unit(t1) == normalize_unit(t2) {
            return true;
        }

        // Bare type vars → suppress (HM couldn't resolve)
        if matches!(t1, Type::Var(_) | Type::TypeParam(_)) || matches!(t2, Type::Var(_) | Type::TypeParam(_)) {
            return true;
        }

        // Exception: Bool vs Result[..., ?var] is ? operator false positive
        let is_qmark_confusion = |a: &Type, b: &Type| -> bool {
            matches!(a, Type::Bool) && matches!(b,
                Type::Named { name, args } if
                    (name == "Result" || name.ends_with(".Result")) &&
                    args.iter().any(|a| a.has_any_type_var())
            )
        };
        if is_qmark_confusion(t1, t2) || is_qmark_confusion(t2, t1) {
            return true;
        }

        // Early return confusion: `return X` in a branch makes HM see () vs X.
        // Suppress Unit vs non-primitive (valid early return pattern).
        // Keep Unit vs primitive (real: f() + 1 where f returns ()).
        // IMPORTANT: Only suppress when the non-unit type has unresolved type variables.
        // If both types are fully concrete (no vars), this is a real type mismatch,
        // not early-return confusion. E.g., fn() -> MyRecord = { x = 3 } should error.
        fn is_unit_type(t: &Type) -> bool {
            matches!(t, Type::Unit) || matches!(t, Type::Tuple(f) if f.is_empty())
        }
        fn is_primitive_type(t: &Type) -> bool {
            matches!(t, Type::Int | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64
                | Type::UInt8 | Type::UInt16 | Type::UInt32 | Type::UInt64
                | Type::Float | Type::Float32 | Type::Float64
                | Type::BigInt | Type::Decimal
                | Type::String | Type::Char | Type::Bool)
        }
        if is_unit_type(t1) && !is_unit_type(t2) && !is_primitive_type(t2) && t2.has_any_type_var() {
            return true;
        }
        if is_unit_type(t2) && !is_unit_type(t1) && !is_primitive_type(t1) && t1.has_any_type_var() {
            return true;
        }

        // Pid vs Unit: spawn returns Pid, block evaluates to ()
        if (matches!(t1, Type::Pid) && is_unit_type(t2))
            || (matches!(t2, Type::Pid) && is_unit_type(t1)) {
            return true;
        }

        // Different type constructors → real structural mismatch
        if is_structural_mismatch(t1, t2) {
            // Exception: when both types are parameterized containers (Set, Map, Named)
            // with ALL type-variable params (e.g., Set[?25] vs Map[?27, ?28]),
            // HM couldn't determine the actual types, so the mismatch is likely
            // from incomplete inference. List/Array/Tuple/Function/primitives
            // are always treated as concrete constructors.
            fn is_unresolved_container(t: &Type) -> bool {
                match t {
                    Type::Set(inner) | Type::IO(inner) =>
                        inner.has_any_type_var(),
                    Type::Map(k, v) =>
                        k.has_any_type_var() && v.has_any_type_var(),
                    Type::Named { args, .. } =>
                        !args.is_empty() && args.iter().all(|a| a.has_any_type_var()),
                    // List, Array, Tuple, Function, primitives → concrete
                    _ => false,
                }
            }
            if is_unresolved_container(t1) && is_unresolved_container(t2) {
                return true; // Both unresolved containers → suppress
            }
            return false;
        }

        // Types with stdlib-qualified names: cross-module name confusion
        // (e.g., "stdlib.list.Option[Int]" vs "Option[Int]")
        fn has_stdlib_name(t: &Type) -> bool {
            matches!(t, Type::Named { name, .. } if name.starts_with("stdlib."))
        }
        if has_stdlib_name(t1) || has_stdlib_name(t2) {
            return true;
        }

        // Same kind: check for named type mismatches
        if let (Type::Named { name: n1, args: a1 }, Type::Named { name: n2, args: a2 }) = (t1, t2) {
            if n1 != n2 {
                // Different named types - suppress only if either has ALL var params
                // (indicating HM couldn't determine the actual type).
                // Empty args means a concrete type with no type params - never suppress.
                let all_vars = |args: &[Type]| !args.is_empty() && args.iter().all(|a| matches!(a, Type::Var(_) | Type::TypeParam(_)));
                let fully_concrete = |args: &[Type]| args.iter().all(|a| !a.has_any_type_var());
                // When the OTHER side is fully concrete (a plain user type, or
                // a generic fully applied), the open args cannot make the two
                // heads equal: `match mk() { Ok(_) -> .. }` with mk() -> MyV
                // unifies MyV against a fresh Result[?a, ?e], and that
                // mismatch is real whatever ?a and ?e become.
                if (all_vars(a1) && !fully_concrete(a2)) || (all_vars(a2) && !fully_concrete(a1)) {
                    return true;
                }
                return false; // Real: different named types with concrete args
            }
        }

        // Same kind: check nested function structural mismatches
        if let (Type::Function(f1), Type::Function(f2)) = (t1, t2) {
            for (p1, p2) in f1.params.iter().zip(f2.params.iter()) {
                if is_structural_mismatch(p1, p2) {
                    return false; // Nested structural mismatch is real
                }
            }
            if is_structural_mismatch(&f1.ret, &f2.ret) {
                return false;
            }
        }

        // If either type has type vars → suppress
        if t1.has_any_type_var() || t2.has_any_type_var() {
            return true;
        }

        // Both fully concrete, same kind, but couldn't unify → real error
        false
    }
}

/// A type error with optional source span for precise error reporting.
#[derive(Debug, Clone)]
pub struct TypeErrorWithSpan {
    pub error: TypeError,
    pub span: Option<nostos_syntax::Span>,
}

impl TypeErrorWithSpan {
    pub fn new(error: TypeError, span: Option<nostos_syntax::Span>) -> Self {
        Self { error, span }
    }

    pub fn without_span(error: TypeError) -> Self {
        Self { error, span: None }
    }
}

impl std::fmt::Display for TypeErrorWithSpan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error)
    }
}

impl std::error::Error for TypeErrorWithSpan {}

/// Type environment for tracking bindings and definitions.
#[derive(Debug, Clone, Default)]
pub struct TypeEnv {
    /// Variable bindings: name -> (type, is_mutable)
    pub bindings: HashMap<String, (Type, bool)>,
    /// Names in `bindings` that are NOT function-local (module-level bindings,
    /// mvars). Pattern-variable pinning only applies to function-local
    /// bindings, mirroring the VM's scoping.
    pub nonlocal_bindings: std::collections::HashSet<String>,
    /// Type definitions: name -> TypeDef
    pub types: HashMap<String, TypeDef>,
    /// Type aliases: short name -> qualified name (e.g., "Option" -> "stdlib.list.Option")
    pub type_aliases: HashMap<String, String>,
    /// Trait definitions: name -> TraitDef
    pub traits: HashMap<String, TraitDef>,
    /// Trait implementations
    pub impls: Vec<TraitImpl>,
    /// Type names (qualified and short) with a HAND-WRITTEN Eq or Hash impl:
    /// such a type must not be a Map key or Set element, because keys are
    /// compared and hashed structurally and the impl would be silently
    /// ignored there. Value: the impl's trait name, for the error message.
    pub user_eq_or_hash_impls: HashMap<String, String>,
    /// Function signatures: name -> FunctionType
    pub functions: HashMap<String, FunctionType>,
    /// Index: base function name -> all function keys with that base (for O(1) lookups)
    pub functions_by_base: HashMap<String, std::collections::HashSet<String>>,
    /// Function aliases: short name -> qualified name (e.g., "query" -> "stdlib.pool.query")
    /// Used to resolve imports during type inference
    pub function_aliases: HashMap<String, String>,
    /// Module prefixes brought into scope by `use` statements (functions, types
    /// and constructors alike), e.g. "red" from `use red.*`. Used to prefer
    /// constructors from imported modules when several modules define a
    /// constructor with the same bare name.
    pub imported_module_prefixes: std::collections::HashSet<String>,
    /// Function parameter names: function name -> list of param names.
    /// Used for matching named arguments in UFCS method calls.
    pub function_param_names: HashMap<String, Vec<String>>,
    /// Function parameter names PER OVERLOAD, keyed by the full function key
    /// including its signature suffix (e.g. "fmt/String,String,Int").
    /// function_param_names holds one arbitrary overload's names per base
    /// name, which is not enough to pick the right overload for a call with
    /// named arguments.
    pub function_param_names_by_key: HashMap<String, Vec<String>>,
    /// Current module name
    pub current_module: Option<String>,
    /// Compile-time constant types, keyed by QUALIFIED name (zc.LIMIT). Filled
    /// once when the base env is built, so every inference phase can resolve
    /// a constant regardless of which short-name bindings that phase set up.
    pub constant_types: HashMap<String, Type>,
    /// Type variable counter for fresh variables
    pub next_var: TypeVarId,
    /// Substitution map for type inference
    pub substitution: HashMap<TypeVarId, Type>,
}

/// A type definition (record, variant, alias).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeDef {
    /// Record type definition
    Record {
        params: Vec<TypeParam>,
        fields: Vec<(String, Type, bool)>,
        is_mutable: bool,
        /// True for `reactive` types: mutable cells with callbacks. They are
        /// a distinct runtime shape that supports no structural comparison.
        is_reactive: bool,
    },
    /// Variant type definition
    Variant {
        params: Vec<TypeParam>,
        constructors: Vec<Constructor>,
        /// True for `reactive` variants: mutable cells, no structural comparison.
        is_reactive: bool,
    },
    /// Type alias
    Alias {
        params: Vec<TypeParam>,
        target: Type,
    },
}

impl TypeEnv {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a fresh type variable.
    pub fn fresh_var(&mut self) -> Type {
        let id = self.next_var;
        self.next_var += 1;
        Type::Var(id)
    }

    /// Look up a binding.
    pub fn lookup(&self, name: &str) -> Option<&(Type, bool)> {
        self.bindings.get(name)
    }

    /// Add a binding.
    pub fn bind(&mut self, name: String, ty: Type, mutable: bool) {
        self.bindings.insert(name, (ty, mutable));
    }

    /// Resolve a (possibly unqualified) name to a registered constant's type:
    /// as written, via the current module, or via an import alias.
    pub fn lookup_constant_type(&self, name: &str) -> Option<&Type> {
        if let Some(ty) = self.constant_types.get(name) {
            return Some(ty);
        }
        if !name.contains('.') {
            if let Some(module) = &self.current_module {
                if let Some(ty) = self.constant_types.get(&format!("{}.{}", module, name)) {
                    return Some(ty);
                }
            }
            if let Some(qualified) = self.function_aliases.get(name) {
                if let Some(ty) = self.constant_types.get(qualified) {
                    return Some(ty);
                }
            }
        }
        None
    }

    /// Look up a type definition.
    /// First checks for type aliases, then looks up the resolved name.
    pub fn lookup_type(&self, name: &str) -> Option<&TypeDef> {
        // First try direct lookup
        if let Some(def) = self.types.get(name) {
            return Some(def);
        }
        // Try resolving through aliases
        if let Some(qualified) = self.type_aliases.get(name) {
            return self.types.get(qualified);
        }
        None
    }

    /// Resolve a type name through aliases.
    /// Returns the qualified name if an alias exists, otherwise returns the original name.
    pub fn resolve_type_name(&self, name: &str) -> String {
        // If we're in a module context and the name is unqualified,
        // prefer the current module's type over alphabetically-first alias.
        // This ensures that `Point` inside module B resolves to `B.Point`, not `A.Point`.
        if !name.contains('.') {
            if let Some(module) = &self.current_module {
                let qualified = format!("{}.{}", module, name);
                if self.types.contains_key(&qualified) {
                    return qualified;
                }
            }
        }
        self.type_aliases.get(name).cloned().unwrap_or_else(|| name.to_string())
    }

    /// Add a type alias (e.g., "Option" -> "stdlib.list.Option").
    pub fn add_type_alias(&mut self, short_name: String, qualified_name: String) {
        self.type_aliases.insert(short_name, qualified_name);
    }

    /// Insert a function and update the index for O(1) base name lookups.
    pub fn insert_function(&mut self, name: String, func_type: FunctionType) {
        // Extract base name (before the /) for indexing
        let base_name = name.split('/').next().unwrap_or(&name).to_string();
        self.functions_by_base
            .entry(base_name)
            .or_default()
            .insert(name.clone());
        self.functions.insert(name, func_type);
    }

    /// Look up a function by name with arity-aware resolution.
    /// First tries arity-qualified name (e.g., `foo/_` for 1 arg), then falls back to exact match.
    /// Also handles optional parameters by trying higher arities.
    /// For typed overloads (e.g., `add/Int,Int`), searches all functions with matching prefix.
    /// This is essential for resolving overloaded functions by call arity.
    pub fn lookup_function_with_arity(&self, name: &str, arity: usize) -> Option<&FunctionType> {
        // Don't apply arity resolution if name already has a slash (already qualified)
        if !name.contains('/') {
            // First try exact arity match with wildcards
            let arity_suffix = if arity == 0 {
                "/".to_string()
            } else {
                format!("/{}", vec!["_"; arity].join(","))
            };
            let qualified_name = format!("{}{}", name, arity_suffix);
            if let Some(ft) = self.functions.get(&qualified_name) {
                return Some(ft);
            }

            // Try higher arities for functions with optional params
            // (provided arity >= required_params)
            for extra in 1..=10 {
                let total_arity = arity + extra;
                let arity_suffix = format!("/{}", vec!["_"; total_arity].join(","));
                let qualified_name = format!("{}{}", name, arity_suffix);
                if let Some(ft) = self.functions.get(&qualified_name) {
                    // Check if this function accepts our arity (has enough defaults)
                    let min_required = ft.required_params.unwrap_or(ft.params.len());
                    if arity >= min_required && arity <= ft.params.len() {
                        return Some(ft);
                    }
                }
            }

            // Try to find ANY typed overload with matching prefix and compatible arity
            // This handles cases like `add/Int,Int` and `add/String,String`
            // Use O(1) index lookup instead of iterating all functions
            let prefix = format!("{}/", name);
            if let Some(keys) = self.functions_by_base.get(name) {
                for fn_name in keys {
                    if let Some(ft) = self.functions.get(fn_name) {
                        if fn_name.starts_with(&prefix) {
                            let min_required = ft.required_params.unwrap_or(ft.params.len());
                            let arity_compatible = arity >= min_required && arity <= ft.params.len();
                            if arity_compatible {
                                // Check that this isn't a wildcard entry (those were checked above)
                                // Wildcard entries have "_" in the suffix
                                let suffix = &fn_name[prefix.len()..];
                                if !suffix.contains('_') || suffix.split(',').any(|p| p != "_") {
                                    return Some(ft);
                                }
                            }
                        }
                    }
                }
            }
        }
        // Fall back to exact match
        self.functions.get(name)
    }

    /// Look up ALL functions matching name and arity (for overload resolution).
    /// Returns all typed overloads like `add/Int,Int` and `add/String,String`.
    /// The caller should try each one to find the best match for argument types.
    pub fn lookup_all_functions_with_arity(&self, name: &str, arity: usize) -> Vec<&FunctionType> {
        let mut results = Vec::new();

        // Try to resolve the name via function_aliases (imports)
        let resolved_name = if !name.contains('.') {
            if let Some(qualified) = self.function_aliases.get(name) {
                qualified.as_str()
            } else {
                name
            }
        } else {
            name
        };

        // Build module-qualified name for same-module function resolution.
        // When current_module is set (e.g., "ops"), bare name "taskScore" should
        // also check "ops.taskScore" to find functions in the same module.
        let module_qualified = if !name.contains('.') {
            self.current_module.as_ref().map(|m| format!("{}.{}", m, name))
        } else {
            None
        };

        // Collect candidates from the resolved (imported) name and optionally the original name.
        // Also include module-qualified name for same-module function resolution.
        // When the name resolves to a non-stdlib user function via import, DON'T include
        // the bare name — it may be a builtin (e.g., "eval: String -> String") that should
        // be shadowed by the user's imported function (e.g., "types.eval: Expr -> Int").
        // Determine which names to look up. When the bare name is explicitly imported
        // (resolved_name != name), we use ONLY the resolved name. This prevents competing
        // overloads from other stdlib modules (e.g., html.div when rhtml.div is imported)
        // from polluting the overload list. For the common case where both resolved and bare
        // name are the same (no import), we look up the bare name directly.
        let mut names_to_check: Vec<&str> = if resolved_name != name {
            // Explicitly imported: use only the resolved module's functions.
            // This prevents e.g. html.div overloads from appearing when rhtml.div is imported.
            vec![resolved_name]
        } else {
            vec![resolved_name]
        };
        if let Some(ref mq) = module_qualified {
            if !names_to_check.contains(&mq.as_str()) {
                names_to_check.push(mq.as_str());
            }
        }
        // Extra-import slots: a bare name glob-imported from more than one
        // module forms one overload umbrella; the compiler stores additional
        // aliases under "name\u{1}1", "name\u{1}2"… in the same alias map.
        if !name.contains('.') {
            for i in 1..16 {
                match self.function_aliases.get(&format!("{}{}{}", name, '\u{1}', i)) {
                    Some(q) => {
                        if !names_to_check.contains(&q.as_str()) {
                            names_to_check.push(q.as_str());
                        }
                    }
                    None => break,
                }
            }
        }

        for check_name in &names_to_check {
            if !check_name.contains('/') {
                // First check wildcard entry (untyped overload)
                let arity_suffix = if arity == 0 {
                    "/".to_string()
                } else {
                    format!("/{}", vec!["_"; arity].join(","))
                };
                let qualified_name = format!("{}{}", check_name, arity_suffix);
                if let Some(ft) = self.functions.get(&qualified_name) {
                    if !results.contains(&ft) {
                        results.push(ft);
                    }
                }

                // Check higher arities for functions with optional params
                for extra in 1..=10 {
                    let total_arity = arity + extra;
                    let arity_suffix = format!("/{}", vec!["_"; total_arity].join(","));
                    let qualified_name = format!("{}{}", check_name, arity_suffix);
                    if let Some(ft) = self.functions.get(&qualified_name) {
                        let min_required = ft.required_params.unwrap_or(ft.params.len());
                        if arity >= min_required && arity <= ft.params.len()
                            && !results.contains(&ft)
                        {
                            results.push(ft);
                        }
                    }
                }

                // Collect ALL overloads with matching prefix and compatible arity
                // Use O(1) index lookup instead of iterating all functions.
                // Include wildcard-suffix entries (e.g., "input/_,...,_" with 19 underscores)
                // because the arity loop above only checks up to arity+10, missing functions
                // with many optional params (like rhtml.input which has 19 optional params).
                let prefix = format!("{}/", check_name);
                if let Some(keys) = self.functions_by_base.get(*check_name) {
                    for fn_name in keys {
                        if let Some(ft) = self.functions.get(fn_name) {
                            if fn_name.starts_with(&prefix) {
                                let min_required = ft.required_params.unwrap_or(ft.params.len());
                                let arity_compatible = arity >= min_required && arity <= ft.params.len();
                                if arity_compatible && !results.contains(&ft) {
                                    results.push(ft);
                                }
                            }
                        }
                    }
                }
            }

            // Check exact match - but only if arity is compatible
            if let Some(ft) = self.functions.get(*check_name) {
                if !results.contains(&ft) {
                    let min_required = ft.required_params.unwrap_or(ft.params.len());
                    if arity >= min_required && arity <= ft.params.len() {
                        results.push(ft);
                    }
                }
            }
        }

        // Fallback: if the alias resolved to a different name but gave 0 results,
        // also check the bare name. This handles the case where a function name is
        // ambiguous between modules (e.g., "span" maps to "stdlib.list.span" in imports
        // but the user imported "use stdlib.rhtml.*" which registered span overloads under
        // the bare name "span" in functions_by_base). In that case, the alias is stale
        // (pointing to the wrong module) but the correct overloads are findable by bare name.
        if results.is_empty() && resolved_name != name {
            let prefix = format!("{}/", name);
            if let Some(keys) = self.functions_by_base.get(name) {
                for fn_name in keys {
                    if let Some(ft) = self.functions.get(fn_name) {
                        if fn_name.starts_with(&prefix) {
                            let min_required = ft.required_params.unwrap_or(ft.params.len());
                            let arity_compatible = arity >= min_required && arity <= ft.params.len();
                            if arity_compatible && !results.contains(&ft) {
                                results.push(ft);
                            }
                        }
                    }
                }
            }
        }

        // Sort results by param signature for deterministic overload resolution order.
        // Without sorting, HashSet iteration order causes non-deterministic tiebreaking.
        results.sort_by(|a, b| {
            let a_sig: Vec<String> = a.params.iter().map(|p| p.display()).collect();
            let b_sig: Vec<String> = b.params.iter().map(|p| p.display()).collect();
            a_sig.cmp(&b_sig)
        });
        // A builtin is registered both under its bare name and under a
        // suffixed key ("println" and "println/_"), with type variables in one
        // and type parameters in the other. That is one function, not two
        // overloads: counted twice, a call with an argument of unknown type
        // was ambiguous and never got its return type. The entry with type
        // parameters is kept, since its constraints are tied to them.
        let mut kept: Vec<&FunctionType> = Vec::new();
        for ft in results {
            let key = ft.shape_key();
            match kept.iter().position(|k| k.shape_key() == key) {
                Some(pos) => {
                    if kept[pos].has_type_vars() && !ft.has_type_vars() {
                        kept[pos] = ft;
                    }
                }
                None => kept.push(ft),
            }
        }
        kept
    }

    /// Look up a function by name, ignoring arity.
    /// Used to check if a function exists even when called with wrong number of args.
    pub fn lookup_function_any_arity(&self, name: &str) -> Option<&FunctionType> {
        // Try to resolve the name via function_aliases (imports)
        let resolved_name = if !name.contains('.') {
            if let Some(qualified) = self.function_aliases.get(name) {
                qualified.as_str()
            } else {
                name
            }
        } else {
            name
        };

        // Build module-qualified name for same-module resolution
        let module_qualified = if !name.contains('.') {
            self.current_module.as_ref().map(|m| format!("{}.{}", m, name))
        } else {
            None
        };

        // Check the resolved (imported) name and optionally the original name.
        // Also include module-qualified name for same-module function calls.
        // When resolved to a non-stdlib user function, DON'T check bare name (may be a builtin).
        let mut names_to_check: Vec<&str> = if resolved_name != name {
            if resolved_name.starts_with("stdlib.") {
                vec![resolved_name, name]
            } else {
                vec![resolved_name]
            }
        } else {
            vec![resolved_name]
        };
        if let Some(ref mq) = module_qualified {
            if !names_to_check.contains(&mq.as_str()) {
                names_to_check.push(mq.as_str());
            }
        }

        for check_name in &names_to_check {
            if !check_name.contains('/') {
                if let Some(keys) = self.functions_by_base.get(*check_name) {
                    for fn_name in keys {
                        if let Some(ft) = self.functions.get(fn_name) {
                            return Some(ft);
                        }
                    }
                }
            }
            // Try exact match
            if let Some(ft) = self.functions.get(*check_name) {
                return Some(ft);
            }
        }
        None
    }

    /// Look up the field types for a variant constructor.
    /// Given a type name (e.g., "Expr") and constructor name (e.g., "Add"),
    /// returns the concrete field types from the type definition.
    pub fn lookup_variant_field_types(&self, type_name: &str, ctor_name: &str) -> Option<Vec<Type>> {
        if let Some(TypeDef::Variant { constructors, .. }) = self.types.get(type_name) {
            for ctor in constructors {
                match ctor {
                    Constructor::Unit(name) if name == ctor_name => {
                        return Some(vec![]);
                    }
                    Constructor::Positional(name, field_types) if name == ctor_name => {
                        return Some(field_types.clone());
                    }
                    Constructor::Named(name, fields) if name == ctor_name => {
                        return Some(fields.iter().map(|(_, ty)| ty.clone()).collect());
                    }
                    _ => {}
                }
            }
        }
        None
    }

    /// Given a type name and constructor name, returns the named field info (name, type) pairs.
    /// Returns None for unit or positional constructors.
    pub fn lookup_variant_named_fields(&self, type_name: &str, ctor_name: &str) -> Option<Vec<(String, Type)>> {
        if let Some(TypeDef::Variant { constructors, .. }) = self.types.get(type_name) {
            for ctor in constructors {
                if let Constructor::Named(name, fields) = ctor {
                    if name == ctor_name {
                        return Some(fields.clone());
                    }
                }
            }
        }
        None
    }

    /// Given a type name, returns its Record field names in order.
    /// Returns None if the type is not a Record or not found.
    /// Used to map named pattern fields to instantiated constructor params.
    pub fn lookup_record_field_names(&self, type_name: &str) -> Option<Vec<String>> {
        if let Some(TypeDef::Record { fields, .. }) = self.types.get(type_name) {
            return Some(fields.iter().map(|(name, _, _)| name.clone()).collect());
        }
        None
    }

    /// Add a type definition.
    pub fn define_type(&mut self, name: String, def: TypeDef) {
        self.types.insert(name, def);
    }

    /// Look up a trait definition.
    pub fn lookup_trait(&self, name: &str) -> Option<&TraitDef> {
        self.traits.get(name)
    }

    /// Check if a type implements a trait.
    /// Substitute a type's TypeParam names by position with `args`,
    /// following `params` order. Used when checking a named type's fields
    /// against a concrete instantiation.
    fn subst_type_params(ty: &Type, params: &[TypeParam], args: &[Type]) -> Type {
        match ty {
            Type::TypeParam(n) => {
                match params.iter().position(|p| &p.name == n) {
                    Some(i) if i < args.len() => args[i].clone(),
                    _ => ty.clone(),
                }
            }
            Type::Named { name, args: inner } => Type::Named {
                name: name.clone(),
                args: inner.iter().map(|t| Self::subst_type_params(t, params, args)).collect(),
            },
            Type::List(e) => Type::List(Box::new(Self::subst_type_params(e, params, args))),
            Type::Array(e) => Type::Array(Box::new(Self::subst_type_params(e, params, args))),
            Type::Set(e) => Type::Set(Box::new(Self::subst_type_params(e, params, args))),
            Type::Map(k, v) => Type::Map(
                Box::new(Self::subst_type_params(k, params, args)),
                Box::new(Self::subst_type_params(v, params, args)),
            ),
            Type::Tuple(es) => Type::Tuple(es.iter().map(|t| Self::subst_type_params(t, params, args)).collect()),
            _ => ty.clone(),
        }
    }

    /// Structural trait check (Ord or Hash) that threads a visiting set
    /// through named types so a recursive type is not refuted by its own
    /// cycle.
    fn structural_with_visiting(&self, ty: &Type, trait_name: &str, visiting: &mut Vec<String>) -> bool {
        match ty {
            Type::Named { name, args } => {
                // An explicit user impl satisfies the trait regardless of shape.
                if self.impls.iter().any(|i| {
                    (i.trait_name == trait_name || self.trait_names_match(&i.trait_name, trait_name))
                        && (self.types_match(&i.for_type, ty) || self.types_match_flexible(&i.for_type, ty))
                }) {
                    return true;
                }
                // Aliases resolve to their target.
                let resolved_name = self.resolve_type_name(name);
                if let Some(TypeDef::Alias { target, .. }) = self.types.get(&resolved_name) {
                    return self.structural_with_visiting(target, trait_name, visiting);
                }
                args.iter().all(|a| self.structural_with_visiting(a, trait_name, visiting))
                    && self.named_fields_implement(name, args, trait_name, visiting)
            }
            // Unresolved: do not refute.
            Type::Var(_) | Type::TypeParam(_) => true,
            Type::Record(rt) => {
                if let Some(name) = &rt.name {
                    if self.types.contains_key(name)
                        || self.types.contains_key(&self.resolve_type_name(name)) {
                        return self.named_fields_implement(name, &[], trait_name, visiting);
                    }
                }
                rt.fields.iter().all(|(_, fty, _)| self.structural_with_visiting(fty, trait_name, visiting))
            }
            Type::Variant(vt) => {
                if self.types.contains_key(&vt.name)
                    || self.types.contains_key(&self.resolve_type_name(&vt.name)) {
                    return self.named_fields_implement(&vt.name, &[], trait_name, visiting);
                }
                vt.constructors.iter().all(|c| {
                    let tys: Vec<&Type> = match c {
                        Constructor::Unit(_) => vec![],
                        Constructor::Positional(_, ts) => ts.iter().collect(),
                        Constructor::Named(_, fs) => fs.iter().map(|(_, t)| t).collect(),
                    };
                    tys.into_iter().all(|t| self.structural_with_visiting(t, trait_name, visiting))
                })
            }
            _ => self.implements(ty, trait_name),
        }
    }

    /// Structural Ord/Hash for a named type's definition: every record field
    /// and every variant constructor payload must itself satisfy the trait,
    /// because that is exactly what the runtime does (field-wise comparison;
    /// map keys built from every field). Reactive records and variants are a
    /// distinct runtime shape that supports neither.
    fn named_fields_implement(&self, name: &str, args: &[Type], trait_name: &str, visiting: &mut Vec<String>) -> bool {
        let resolved = self.resolve_type_name(name);
        if visiting.iter().any(|v| *v == resolved) {
            return true;
        }
        let Some(def) = self.types.get(&resolved).or_else(|| self.types.get(name)) else {
            // Unknown type (e.g. builtin not registered here): do not refute.
            return true;
        };
        visiting.push(resolved);
        let ok = match def {
            TypeDef::Record { is_reactive: true, .. } => false,
            TypeDef::Record { params, fields, .. } => fields.iter().all(|(_, fty, _)| {
                let t = Self::subst_type_params(fty, params, args);
                self.structural_with_visiting(&t, trait_name, visiting)
            }),
            TypeDef::Variant { is_reactive: true, .. } => false,
            TypeDef::Variant { params, constructors, .. } => constructors.iter().all(|c| {
                let field_types: Vec<&Type> = match c {
                    Constructor::Unit(_) => vec![],
                    Constructor::Positional(_, ts) => ts.iter().collect(),
                    Constructor::Named(_, fs) => fs.iter().map(|(_, t)| t).collect(),
                };
                field_types.into_iter().all(|fty| {
                    let t = Self::subst_type_params(fty, params, args);
                    self.structural_with_visiting(&t, trait_name, visiting)
                })
            }),
            TypeDef::Alias { .. } => true,
        };
        visiting.pop();
        ok
    }

    /// True when some CONDITIONAL impl of `trait_name` matches `ty`'s head
    /// (e.g. impl `List[T]: Total when T: Total` for a `List[Int]` receiver),
    /// regardless of whether the when-bounds hold. Together with a false
    /// `implements`, this says the receiver was meant for the impl but its
    /// args break the bounds - a definite error, not a missing method.
    /// For a conditional impl whose head matches `ty` (e.g. `Pack[Elem]:
    /// Desc when Elem: Desc` with a `Pack[Float]` receiver), the first
    /// when-bound the type arguments fail: the (argument type, required
    /// trait) to blame. The receiver-level "Pack[Float] does not implement
    /// Desc" hides the actual mistake, Float's missing impl.
    pub fn unsatisfied_when_bound(&self, ty: &Type, trait_name: &str) -> Option<(Type, String)> {
        let Type::Named { name, args } = ty else { return None; };
        let head = name.split('[').next().unwrap_or(name);
        let params: Vec<String> = match self.lookup_type(head)? {
            TypeDef::Record { params, .. } | TypeDef::Variant { params, .. } => {
                params.iter().map(|p| p.name.clone()).collect()
            }
            TypeDef::Alias { .. } => return None,
        };
        for imp in &self.impls {
            if imp.constraints.is_empty() {
                continue;
            }
            if !(imp.trait_name == trait_name || self.trait_names_match(&imp.trait_name, trait_name)) {
                continue;
            }
            if !(self.types_match(&imp.for_type, ty) || self.types_match_flexible(&imp.for_type, ty)) {
                continue;
            }
            for (pname, bounds) in &imp.constraints {
                let Some(pos) = params.iter().position(|p| p == pname) else { continue; };
                let Some(arg) = args.get(pos) else { continue; };
                for b in bounds {
                    if !self.implements(arg, b) {
                        return Some((arg.clone(), b.rsplit('.').next().unwrap_or(b).to_string()));
                    }
                }
            }
        }
        None
    }

    pub fn conditional_impl_head_matches(&self, ty: &Type, trait_name: &str) -> bool {
        self.impls.iter().any(|i| {
            !i.constraints.is_empty()
                && (i.trait_name == trait_name || self.trait_names_match(&i.trait_name, trait_name))
                && (self.types_match(&i.for_type, ty) || self.types_match_flexible(&i.for_type, ty))
        })
    }

    pub fn implements(&self, ty: &Type, trait_name: &str) -> bool {
        // Expand type aliases before checking trait implementation
        if let Type::Named { name, args: _ } = ty {
            let resolved_name = self.resolve_type_name(name);
            if let Some(TypeDef::Alias { target, .. }) = self.types.get(&resolved_name) {
                return self.implements(target, trait_name);
            }
        }

        // A conditional impl (Pack[T]: Area when T: Area) only applies when
        // the concrete type args satisfy its when-bounds.
        let impl_bounds_satisfied = |i: &TraitImpl| -> bool {
            if i.constraints.is_empty() {
                return true;
            }
            // Builtin containers are their own enum variants with no TypeDef:
            // check their when-bounds against the element args directly.
            // A single-arg container (List/Array/Set) is unambiguous: every
            // when-constraint names its one element. For Map, constraint
            // names map positionally in declaration order (key, value).
            let container_args: Option<Vec<&Type>> = match ty {
                Type::List(t) | Type::Array(t) | Type::Set(t) => Some(vec![t.as_ref()]),
                Type::Map(k, v) => Some(vec![k.as_ref(), v.as_ref()]),
                _ => None,
            };
            if let Some(args) = container_args {
                let mut seen: Vec<&str> = Vec::new();
                return i.constraints.iter().all(|(pname, bounds)| {
                    let idx = if args.len() == 1 {
                        0
                    } else {
                        let pos = seen.iter().position(|n| *n == pname.as_str());
                        match pos {
                            Some(p) => p,
                            None => {
                                seen.push(pname);
                                seen.len() - 1
                            }
                        }
                    };
                    match args.get(idx) {
                        Some(arg) => bounds.iter().all(|b| self.implements(arg, b)),
                        None => true,
                    }
                });
            }
            let Type::Named { name, args } = ty else { return true };
            if args.is_empty() {
                return true;
            }
            let resolved = self.resolve_type_name(name);
            let params: &[TypeParam] = match self.types.get(&resolved).or_else(|| self.types.get(name)) {
                Some(TypeDef::Record { params, .. }) | Some(TypeDef::Variant { params, .. }) => params,
                _ => return true,
            };
            i.constraints.iter().all(|(pname, bounds)| {
                match params.iter().position(|p| p.name.eq_ignore_ascii_case(pname)) {
                    Some(idx) if idx < args.len() => {
                        bounds.iter().all(|b| self.implements(&args[idx], b))
                    }
                    _ => true,
                }
            })
        };

        // First check exact matches from registered implementations
        if self.impls.iter().any(|i| {
            i.trait_name == trait_name && self.types_match(&i.for_type, ty)
                && impl_bounds_satisfied(i)
        }) {
            return true;
        }

        // Try flexible matching for module-qualified types
        // If ty is "Vec" and impl is for "nalgebra.Vec", they should match
        // Also check if trait names match with qualification
        if self.impls.iter().any(|i| {
            self.trait_names_match(&i.trait_name, trait_name) &&
            self.types_match_flexible(&i.for_type, ty)
                && impl_bounds_satisfied(i)
        }) {
            return true;
        }

        // Handle parameterized types (Option, Result, List, Map, Set, etc.)
        // These implement Eq and Show if their element types do
        match ty {
            Type::Named { name, args } => {
                // Eq, Show, and Ord are auto-derived for all user-defined types (variants/records)
                // as long as their type arguments also implement the trait.
                // Ord uses structural field-by-field comparison at runtime.
                match trait_name {
                    "Eq" | "Show" => {
                        // Check if all type arguments implement the trait
                        args.is_empty() || args.iter().all(|arg| self.implements(arg, trait_name))
                    }
                    "Ord" | "Hash" => {
                        // Runtime comparison and map-key construction recurse
                        // into record fields and variant payloads, so the
                        // static answer must too: a function-typed field, a
                        // reactive type or any other unsupported field refutes
                        // the trait for the whole type.
                        args.iter().all(|arg| self.implements(arg, trait_name))
                            && self.named_fields_implement(name, args, trait_name, &mut Vec::new())
                    }
                    _ => {
                        // Other traits (Num, etc.) are NOT auto-derived for container types
                        false
                    }
                }
            }
            Type::List(elem) | Type::Array(elem) | Type::Set(elem) => {
                match trait_name {
                    "Eq" | "Show" => self.implements(elem, trait_name),
                    // Lists and Arrays support Concat (++), Sets do not
                    "Concat" => matches!(ty, Type::List(_) | Type::Array(_)),
                    // Lists/Arrays/Sets are NOT hashable - they can't be Set elements or Map keys
                    _ => false,
                }
            }
            Type::Map(key, val) => {
                match trait_name {
                    "Eq" | "Show" => {
                        self.implements(key, trait_name) && self.implements(val, trait_name)
                    }
                    // Maps are NOT hashable
                    _ => false,
                }
            }
            Type::Tuple(elems) => {
                match trait_name {
                    "Eq" | "Show" | "Hash" | "Ord" => elems.iter().all(|e| self.implements(e, trait_name)),
                    _ => false,
                }
            }
            // Structural variant and record types auto-derive Eq and Show;
            // Ord and Hash hold only when every field does (runtime
            // comparison and map-key construction recurse into fields).
            Type::Record(rt) => {
                match trait_name {
                    "Eq" | "Show" => true,
                    "Ord" | "Hash" => {
                        // A named structural record defers to its registered
                        // definition when there is one (cycle-safe); otherwise
                        // check the inline fields.
                        if let Some(name) = &rt.name {
                            if self.types.contains_key(name)
                                || self.types.contains_key(&self.resolve_type_name(name)) {
                                return self.named_fields_implement(name, &[], trait_name, &mut Vec::new());
                            }
                        }
                        rt.fields.iter().all(|(_, fty, _)| self.structural_with_visiting(fty, trait_name, &mut Vec::new()))
                    }
                    _ => false,
                }
            }
            Type::Variant(vt) => {
                match trait_name {
                    "Eq" | "Show" => true,
                    "Ord" | "Hash" => {
                        if self.types.contains_key(&vt.name)
                            || self.types.contains_key(&self.resolve_type_name(&vt.name)) {
                            return self.named_fields_implement(&vt.name, &[], trait_name, &mut Vec::new());
                        }
                        vt.constructors.iter().all(|c| {
                            let tys: Vec<&Type> = match c {
                                Constructor::Unit(_) => vec![],
                                Constructor::Positional(_, ts) => ts.iter().collect(),
                                Constructor::Named(_, fs) => fs.iter().map(|(_, t)| t).collect(),
                            };
                            tys.into_iter().all(|t| self.structural_with_visiting(t, trait_name, &mut Vec::new()))
                        })
                    }
                    _ => false,
                }
            }
            // Numeric types implement Eq, Show, Num, Ord, and Hash
            // (floats hash and key by normalized bit pattern).
            Type::Int | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 |
            Type::UInt8 | Type::UInt16 | Type::UInt32 | Type::UInt64 |
            Type::Float | Type::Float32 | Type::Float64 |
            Type::BigInt | Type::Decimal => {
                matches!(trait_name, "Eq" | "Show" | "Num" | "Ord" | "Hash")
            }
            // String implements Eq, Show, Ord, Hash, and Concat
            Type::String => {
                matches!(trait_name, "Eq" | "Show" | "Ord" | "Hash" | "Concat")
            }
            // Bool implements Eq, Show, and Hash (not Ord - bools can't be compared with <)
            Type::Bool => {
                matches!(trait_name, "Eq" | "Show" | "Hash")
            }
            // Char implements Eq, Show, Hash, and Ord (chars are compared lexicographically at runtime)
            Type::Char => {
                matches!(trait_name, "Eq" | "Show" | "Hash" | "Ord")
            }
            // Unit implements Eq, Show, and Hash
            Type::Unit => {
                matches!(trait_name, "Eq" | "Show" | "Hash")
            }
            // Pid and Ref implement Eq and Show (not hashable); Refs exist
            // to be compared against the ref in a monitor DOWN message.
            Type::Pid | Type::Ref => {
                matches!(trait_name, "Eq" | "Show")
            }
            _ => false,
        }
    }

    /// Check if a type DEFINITELY does not implement a trait, even with unresolved vars.
    /// Returns true only when we can be certain - treats Vars conservatively (assumes
    /// they might implement the trait). Used during deferred constraint checking where
    /// types may be partially resolved.
    pub fn definitely_not_implements(&self, ty: &Type, trait_name: &str) -> bool {
        // Expand type aliases before checking
        if let Type::Named { name, args: _ } = ty {
            let resolved_name = self.resolve_type_name(name);
            if let Some(TypeDef::Alias { target, .. }) = self.types.get(&resolved_name) {
                return self.definitely_not_implements(target, trait_name);
            }
        }

        // A conditional impl whose head matches a fully concrete type decides
        // the question: its when-bounds are checkable right now, so a false
        // `implements` is definite ([1,2,3].total() with
        // `List[T]: Total when T: Total` and no `Int: Total` impl).
        if !ty.has_any_type_var()
            && self.conditional_impl_head_matches(ty, trait_name)
            && !self.implements(ty, trait_name)
        {
            return true;
        }

        match ty {
            Type::Var(_) | Type::TypeParam(_) => false, // Unknown - might implement
            Type::Function(_) => true, // Functions never implement any trait
            Type::List(elem) | Type::Array(elem) | Type::Set(elem) => {
                match trait_name {
                    "Eq" | "Show" => self.definitely_not_implements(elem, trait_name),
                    "Num" | "Ord" | "Hash" => true, // Containers never implement Num/Ord/Hash
                    _ => false,
                }
            }
            Type::Map(key, val) => {
                match trait_name {
                    "Eq" | "Show" => {
                        self.definitely_not_implements(key, trait_name) ||
                        self.definitely_not_implements(val, trait_name)
                    }
                    "Num" | "Ord" | "Hash" => true, // Maps never implement Num/Ord/Hash
                    _ => false,
                }
            }
            Type::Tuple(elems) => {
                match trait_name {
                    "Eq" | "Show" | "Hash" | "Ord" => {
                        elems.iter().any(|e| self.definitely_not_implements(e, trait_name))
                    }
                    "Num" => true, // Tuples never implement Num
                    _ => false,
                }
            }
            Type::Named { args, .. } => {
                match trait_name {
                    "Eq" | "Show" => {
                        // Named types auto-derive Eq/Show. Fails if any arg definitely fails.
                        args.iter().any(|arg| self.definitely_not_implements(arg, trait_name))
                    }
                    "Ord" | "Hash" => {
                        // Structural: a field no ordering/hashing can reach
                        // refutes the trait. Unresolved vars inside stay
                        // conservative (structural_with_visiting treats them
                        // as satisfying).
                        args.iter().any(|arg| self.definitely_not_implements(arg, trait_name))
                            || !self.structural_with_visiting(ty, trait_name, &mut Vec::new())
                    }
                    "Num" => {
                        // Check if there's an explicit implementation
                        !self.implements(ty, trait_name)
                    }
                    _ => false,
                }
            }
            _ => {
                // For fully concrete types, defer to implements()
                if !ty.has_any_type_var() {
                    !self.implements(ty, trait_name)
                } else {
                    false
                }
            }
        }
    }

    /// Check if two types match (simple equality for now).
    #[allow(clippy::only_used_in_recursion)]
    fn types_match(&self, a: &Type, b: &Type) -> bool {
        if a == b {
            return true;
        }
        // Handle Named { "PrimName", [] } vs Type::PrimName (different enum variants
        // but semantically the same type). This happens when trait impls for primitive
        // types are registered via compile.rs (which always uses Named { name, args: [] }).
        fn type_to_canonical_name(ty: &Type) -> Option<&str> {
            match ty {
                Type::Named { name, args } if args.is_empty() => Some(name.as_str()),
                Type::Int => Some("Int"),
                Type::Float => Some("Float"),
                Type::String => Some("String"),
                Type::Bool => Some("Bool"),
                Type::Char => Some("Char"),
                Type::Unit => Some("Unit"),
                Type::Int8 => Some("Int8"),
                Type::Int16 => Some("Int16"),
                Type::Int32 => Some("Int32"),
                Type::Int64 => Some("Int64"),
                Type::UInt8 => Some("UInt8"),
                Type::UInt16 => Some("UInt16"),
                Type::UInt32 => Some("UInt32"),
                Type::UInt64 => Some("UInt64"),
                Type::Float32 => Some("Float32"),
                Type::Float64 => Some("Float64"),
                Type::BigInt => Some("BigInt"),
                Type::Decimal => Some("Decimal"),
                _ => None,
            }
        }
        if let (Some(a_name), Some(b_name)) = (type_to_canonical_name(a), type_to_canonical_name(b)) {
            if a_name == b_name {
                return true;
            }
        }
        // Builtin CONTAINER types are their own enum variants, but an impl
        // on one (List: Bulk) registers as Named{"List", []}: normalize the
        // container to Named form so the generic-impl coverage below applies
        // (an impl with no args covers every instantiation).
        fn container_to_named(ty: &Type) -> Option<Type> {
            let (name, args) = match ty {
                Type::List(t) => ("List", vec![(**t).clone()]),
                Type::Array(t) => ("Array", vec![(**t).clone()]),
                Type::Set(t) => ("Set", vec![(**t).clone()]),
                Type::Map(k, v) => ("Map", vec![(**k).clone(), (**v).clone()]),
                _ => return None,
            };
            Some(Type::Named { name: name.to_string(), args })
        }
        match (container_to_named(a), container_to_named(b)) {
            (None, None) => {}
            (na, nb) => {
                return self.types_match(na.as_ref().unwrap_or(a), nb.as_ref().unwrap_or(b));
            }
        }
        // A generic impl (with no args or TypeParam args) matches a monomorphized type.
        // E.g., an impl for `Box` (no args) also covers `Box[Int]`, `Box[String]`, etc.
        // Similarly, an impl for `Box[TypeParam("a")]` covers `Box[Int]`, etc.
        match (a, b) {
            (Type::Named { name: a_name, args: a_args }, Type::Named { name: b_name, args: b_args }) => {
                if a_name != b_name {
                    return false;
                }
                // If the impl type has no args, it's a generic impl covering all instantiations
                if a_args.is_empty() && !b_args.is_empty() {
                    return true;
                }
                if b_args.is_empty() && !a_args.is_empty() {
                    return true;
                }
                if a_args.len() != b_args.len() {
                    return false;
                }
                // If all impl args are TypeParams, it's a fully generic impl
                a_args.iter().zip(b_args.iter()).all(|(x, y)| {
                    matches!(x, Type::TypeParam(_)) || matches!(y, Type::TypeParam(_)) || self.types_match(x, y)
                })
            }
            _ => false,
        }
    }

    /// Check if two trait names match, considering module qualification.
    /// "nalgebra.Num" matches "Num" and vice versa.
    fn trait_names_match(&self, a: &str, b: &str) -> bool {
        if a == b {
            return true;
        }
        // Extract unqualified parts and compare
        let a_short = a.rsplit('.').next().unwrap_or(a);
        let b_short = b.rsplit('.').next().unwrap_or(b);
        a_short == b_short
    }

    /// Flexible type matching that handles module-qualified names.
    /// "nalgebra.Vec" matches "Vec" if they're the same underlying type.
    #[allow(clippy::only_used_in_recursion)]
    fn types_match_flexible(&self, a: &Type, b: &Type) -> bool {
        if a == b {
            return true;
        }
        // types_match knows primitive canonical equivalence
        // (Named{"Int"} vs Type::Int) and generic-impl coverage; flexible
        // matching must not lose those when only the TRAIT name needed
        // the flexible (module-qualified) comparison.
        if self.types_match(a, b) {
            return true;
        }
        match (a, b) {
            (Type::Named { name: a_name, args: a_args }, Type::Named { name: b_name, args: b_args }) => {
                // Extract unqualified names and compare
                let a_short = a_name.rsplit('.').next().unwrap_or(a_name);
                let b_short = b_name.rsplit('.').next().unwrap_or(b_name);
                if a_short != b_short {
                    return false;
                }
                // Like types_match: an impl registered with no args (or with
                // TypeParam args) is generic and covers every instantiation.
                // Its when-bounds are checked by impl_bounds_satisfied.
                if a_args.is_empty() != b_args.is_empty() {
                    return true;
                }
                if a_args.len() != b_args.len() {
                    return false;
                }
                // Check args recursively; TypeParams are wildcards
                a_args.iter().zip(b_args.iter()).all(|(x, y)| {
                    matches!(x, Type::TypeParam(_)) || matches!(y, Type::TypeParam(_))
                        || self.types_match_flexible(x, y)
                })
            }
            // For other type variants, use exact matching
            _ => false,
        }
    }

    /// Apply the current substitution to a type.
    pub fn apply_subst(&self, ty: &Type) -> Type {
        match ty {
            Type::Var(id) => {
                if let Some(resolved) = self.substitution.get(id) {
                    self.apply_subst(resolved)
                } else {
                    ty.clone()
                }
            }
            Type::Tuple(elems) => {
                Type::Tuple(elems.iter().map(|t| self.apply_subst(t)).collect())
            }
            Type::List(elem) => Type::List(Box::new(self.apply_subst(elem))),
            Type::Array(elem) => Type::Array(Box::new(self.apply_subst(elem))),
            Type::Map(k, v) => Type::Map(
                Box::new(self.apply_subst(k)),
                Box::new(self.apply_subst(v)),
            ),
            Type::Set(elem) => Type::Set(Box::new(self.apply_subst(elem))),
            Type::Record(rec) => Type::Record(RecordType {
                name: rec.name.clone(),
                fields: rec
                    .fields
                    .iter()
                    .map(|(n, t, m)| (n.clone(), self.apply_subst(t), *m))
                    .collect(),
            }),
            Type::Function(f) => Type::Function(FunctionType { required_params: f.required_params,
                type_params: f.type_params.clone(),
                params: f.params.iter().map(|t| self.apply_subst(t)).collect(),
                ret: Box::new(self.apply_subst(&f.ret)),
                var_bounds: vec![],
            }),
            Type::Named { name, args } => {
                let resolved_args: Vec<Type> = args.iter().map(|t| self.apply_subst(t)).collect();
                // Normalize Named types for built-in primitives back to their proper Type variants.
                // UFCS method resolution and cross-module signatures can produce Named("String")
                // instead of Type::String, which causes trait implementation checks to fail
                // (e.g., "String does not implement Concat" when it should).
                if resolved_args.is_empty() {
                    match name.as_str() {
                        "String" => return Type::String,
                        "Int" | "Int64" => return Type::Int,
                        "Float" | "Float64" => return Type::Float,
                        "Bool" => return Type::Bool,
                        "Char" => return Type::Char,
                        "Int8" => return Type::Int8,
                        "Int16" => return Type::Int16,
                        "Int32" => return Type::Int32,
                        "UInt8" => return Type::UInt8,
                        "UInt16" => return Type::UInt16,
                        "UInt32" => return Type::UInt32,
                        "UInt64" => return Type::UInt64,
                        "Float32" => return Type::Float32,
                        "BigInt" => return Type::BigInt,
                        "Decimal" => return Type::Decimal,
                        "Pid" => return Type::Pid,
                        "Ref" => return Type::Ref,
                        // Only "()" is unconditionally the built-in unit type.
                        // "Unit" is NOT normalized here because it can be a user-defined type name
                        // (e.g., `type Unit = Grams | Ml`). The HM system should preserve
                        // Type::Named{name:"Unit"} as-is so it can be matched against the
                        // user's type. The compiler is responsible for resolving "Unit" to
                        // the appropriate type (built-in or user-defined) when building signatures.
                        "()" => return Type::Unit,
                        _ => {}
                    }
                }
                Type::Named {
                    name: name.clone(),
                    args: resolved_args,
                }
            }
            Type::IO(inner) => Type::IO(Box::new(self.apply_subst(inner))),
            _ => ty.clone(),
        }
    }
}

impl Type {
    /// Check if this type contains the given type variable.
    pub fn contains_var(&self, var_id: TypeVarId) -> bool {
        match self {
            Type::Var(id) => *id == var_id,
            Type::Tuple(elems) => elems.iter().any(|t| t.contains_var(var_id)),
            Type::List(elem) | Type::Array(elem) | Type::Set(elem) | Type::IO(elem) => {
                elem.contains_var(var_id)
            }
            Type::Map(k, v) => k.contains_var(var_id) || v.contains_var(var_id),
            Type::Record(rec) => rec.fields.iter().any(|(_, t, _)| t.contains_var(var_id)),
            Type::Function(f) => {
                f.params.iter().any(|t| t.contains_var(var_id)) || f.ret.contains_var(var_id)
            }
            Type::Named { args, .. } => args.iter().any(|t| t.contains_var(var_id)),
            _ => false,
        }
    }

    /// Check if this type contains any type variable (resolved or not).
    /// Also returns true for TypeParam, since TypeParams are unresolved
    /// type parameters that haven't been substituted yet.
    pub fn has_any_type_var(&self) -> bool {
        match self {
            Type::Var(_) | Type::TypeParam(_) => true,
            Type::Tuple(elems) => elems.iter().any(|t| t.has_any_type_var()),
            Type::List(elem) | Type::Array(elem) | Type::Set(elem) | Type::IO(elem) => {
                elem.has_any_type_var()
            }
            Type::Map(k, v) => k.has_any_type_var() || v.has_any_type_var(),
            Type::Record(rec) => rec.fields.iter().any(|(_, t, _)| t.has_any_type_var()),
            Type::Function(f) => {
                f.params.iter().any(|t| t.has_any_type_var()) || f.ret.has_any_type_var()
            }
            Type::Named { args, .. } => args.iter().any(|t| t.has_any_type_var()),
            _ => false,
        }
    }

    /// Check if this type contains any TypeParam (explicit generic type parameter).
    pub fn has_type_params(&self) -> bool {
        match self {
            Type::TypeParam(_) => true,
            Type::Tuple(elems) => elems.iter().any(|t| t.has_type_params()),
            Type::List(elem) | Type::Array(elem) | Type::Set(elem) | Type::IO(elem) => {
                elem.has_type_params()
            }
            Type::Map(k, v) => k.has_type_params() || v.has_type_params(),
            Type::Record(rec) => rec.fields.iter().any(|(_, t, _)| t.has_type_params()),
            Type::Function(f) => {
                f.params.iter().any(|t| t.has_type_params()) || f.ret.has_type_params()
            }
            Type::Named { args, .. } => args.iter().any(|t| t.has_type_params()),
            _ => false,
        }
    }

    /// Check if this type is fully concrete (no type variables or type parameters).
    /// A concrete type can be used in type annotations.
    pub fn is_concrete(&self) -> bool {
        match self {
            Type::Var(_) | Type::TypeParam(_) => false,
            Type::Tuple(elems) => elems.iter().all(|t| t.is_concrete()),
            Type::List(elem) | Type::Array(elem) | Type::Set(elem) | Type::IO(elem) => {
                elem.is_concrete()
            }
            Type::Map(k, v) => k.is_concrete() && v.is_concrete(),
            Type::Record(rec) => rec.fields.iter().all(|(_, t, _)| t.is_concrete()),
            Type::Function(f) => {
                f.params.iter().all(|t| t.is_concrete()) && f.ret.is_concrete()
            }
            Type::Named { args, .. } => args.iter().all(|t| t.is_concrete()),
            Type::Variant(var) => var.constructors.iter().all(|c| match c {
                Constructor::Unit(_) => true,
                Constructor::Positional(_, types) => types.iter().all(|t| t.is_concrete()),
                Constructor::Named(_, fields) => fields.iter().all(|(_, t)| t.is_concrete()),
            }),
            // All primitives are concrete
            _ => true,
        }
    }

    /// Find the maximum type variable ID in this type, or None if no type variables.
    pub fn max_var_id(&self) -> Option<TypeVarId> {
        match self {
            Type::Var(id) => Some(*id),
            Type::Tuple(elems) => elems.iter().filter_map(|t| t.max_var_id()).max(),
            Type::List(elem) | Type::Array(elem) | Type::Set(elem) | Type::IO(elem) => {
                elem.max_var_id()
            }
            Type::Map(k, v) => {
                let k_max = k.max_var_id();
                let v_max = v.max_var_id();
                match (k_max, v_max) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                }
            }
            Type::Record(rec) => rec.fields.iter().filter_map(|(_, t, _)| t.max_var_id()).max(),
            Type::Function(f) => f.max_var_id(),
            Type::Named { args, .. } => args.iter().filter_map(|t| t.max_var_id()).max(),
            _ => None,
        }
    }

    /// Pretty print a type.
    pub fn display(&self) -> String {
        match self {
            // Signed integers
            Type::Int8 => "Int8".to_string(),
            Type::Int16 => "Int16".to_string(),
            Type::Int32 => "Int32".to_string(),
            Type::Int64 => "Int64".to_string(),
            Type::Int => "Int".to_string(),
            // Unsigned integers
            Type::UInt8 => "UInt8".to_string(),
            Type::UInt16 => "UInt16".to_string(),
            Type::UInt32 => "UInt32".to_string(),
            Type::UInt64 => "UInt64".to_string(),
            // Floating point
            Type::Float32 => "Float32".to_string(),
            Type::Float64 => "Float64".to_string(),
            Type::Float => "Float".to_string(),
            // Arbitrary precision
            Type::BigInt => "BigInt".to_string(),
            Type::Decimal => "Decimal".to_string(),
            // Other primitives
            Type::Bool => "Bool".to_string(),
            Type::Char => "Char".to_string(),
            Type::String => "String".to_string(),
            Type::Unit => "()".to_string(),
            Type::Never => "Never".to_string(),
            Type::Var(id) => format!("?{}", id),
            Type::TypeParam(name) => name.clone(),
            Type::Tuple(elems) => {
                let inner: Vec<_> = elems.iter().map(|t| t.display()).collect();
                format!("({})", inner.join(", "))
            }
            Type::List(elem) => format!("List[{}]", elem.display()),
            Type::Array(elem) => format!("Array[{}]", elem.display()),
            Type::Map(k, v) => format!("Map[{}, {}]", k.display(), v.display()),
            Type::Set(elem) => format!("Set[{}]", elem.display()),
            Type::Record(rec) => {
                if let Some(name) = &rec.name {
                    name.clone()
                } else {
                    let fields: Vec<_> = rec
                        .fields
                        .iter()
                        .map(|(n, t, _)| format!("{}: {}", n, t.display()))
                        .collect();
                    format!("{{{}}}", fields.join(", "))
                }
            }
            Type::Variant(var) => var.name.clone(),
            Type::Function(f) => {
                let params: Vec<_> = f.params.iter().map(|t| t.display()).collect();
                format!("({}) -> {}", params.join(", "), f.ret.display())
            }
            Type::Named { name, args } => {
                // Strip stdlib prefix for readability, but keep user module prefixes
                // so A.Point and B.Point are distinguishable in error messages
                let short_name = if name.starts_with("stdlib.") {
                    name.rsplit('.').next().unwrap_or(name)
                } else {
                    name.as_str()
                };
                if args.is_empty() {
                    short_name.to_string()
                } else {
                    let args_str: Vec<_> = args.iter().map(|t| t.display()).collect();
                    format!("{}[{}]", short_name, args_str.join(", "))
                }
            }
            Type::IO(inner) => format!("IO[{}]", inner.display()),
            Type::Pid => "Pid".to_string(),
            Type::Ref => "Ref".to_string(),
        }
    }
}

impl std::fmt::Display for Type {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.display())
    }
}

/// Initialize a type environment with standard types and traits.
pub fn standard_env() -> TypeEnv {
    let mut env = TypeEnv::new();

    // Standard types
    env.define_type(
        "Option".to_string(),
        TypeDef::Variant {
            params: vec![TypeParam {
                name: "T".to_string(),
                constraints: vec![],
            }],
            constructors: vec![
                Constructor::Unit("None".to_string()),
                Constructor::Positional("Some".to_string(), vec![Type::TypeParam("T".to_string())]),
            ],
            is_reactive: false,
        },
    );

    env.define_type(
        "Result".to_string(),
        TypeDef::Variant {
            params: vec![
                TypeParam {
                    name: "T".to_string(),
                    constraints: vec![],
                },
                TypeParam {
                    name: "E".to_string(),
                    constraints: vec![],
                },
            ],
            constructors: vec![
                Constructor::Positional("Err".to_string(), vec![Type::TypeParam("E".to_string())]),
                Constructor::Positional("Ok".to_string(), vec![Type::TypeParam("T".to_string())]),
            ],
            is_reactive: false,
        },
    );

    env.define_type(
        "List".to_string(),
        TypeDef::Variant {
            params: vec![TypeParam {
                name: "T".to_string(),
                constraints: vec![],
            }],
            constructors: vec![
                Constructor::Unit("Nil".to_string()),
                Constructor::Positional(
                    "Cons".to_string(),
                    vec![
                        Type::TypeParam("T".to_string()),
                        Type::Named {
                            name: "List".to_string(),
                            args: vec![Type::TypeParam("T".to_string())],
                        },
                    ],
                ),
            ],
            is_reactive: false,
        },
    );

    // Standard traits
    env.traits.insert(
        "Eq".to_string(),
        TraitDef {
            name: "Eq".to_string(),
            supertraits: vec![],
            required: vec![TraitMethod {
                name: "==".to_string(),
                params: vec![
                    ("self".to_string(), Type::TypeParam("Self".to_string())),
                    ("other".to_string(), Type::TypeParam("Self".to_string())),
                ],
                ret: Type::Bool,
            }],
            defaults: vec![TraitMethod {
                name: "!=".to_string(),
                params: vec![
                    ("self".to_string(), Type::TypeParam("Self".to_string())),
                    ("other".to_string(), Type::TypeParam("Self".to_string())),
                ],
                ret: Type::Bool,
            },
            // The METHOD spellings of the operators. Anything that asks
            // "is this name a method of a trait?" (e.g. the open-world
            // guard in check_pending_method_calls) must see them: the
            // source-level Eq contract is eq/neq, not the operator glyphs.
            TraitMethod { name: "eq".to_string(), params: vec![("self".to_string(), Type::TypeParam("Self".to_string())), ("other".to_string(), Type::TypeParam("Self".to_string())),], ret: Type::Bool },
            TraitMethod { name: "neq".to_string(), params: vec![("self".to_string(), Type::TypeParam("Self".to_string())), ("other".to_string(), Type::TypeParam("Self".to_string())),], ret: Type::Bool },],
        },
    );

    env.traits.insert(
        "Ord".to_string(),
        TraitDef {
            name: "Ord".to_string(),
            supertraits: vec!["Eq".to_string()],
            required: vec![TraitMethod {
                name: "compare".to_string(),
                params: vec![
                    ("self".to_string(), Type::TypeParam("Self".to_string())),
                    ("other".to_string(), Type::TypeParam("Self".to_string())),
                ],
                ret: Type::Named {
                    name: "Ordering".to_string(),
                    args: vec![],
                },
            }],
            // The source-level Ord contract is lt (+ derived lte/gt/gte):
            // list the method spellings so name-based trait-method checks
            // recognize them (see the Eq defaults note above).
            defaults: vec![
                TraitMethod { name: "lt".to_string(), params: vec![("self".to_string(), Type::TypeParam("Self".to_string())), ("other".to_string(), Type::TypeParam("Self".to_string())),], ret: Type::Bool },
                TraitMethod { name: "lte".to_string(), params: vec![("self".to_string(), Type::TypeParam("Self".to_string())), ("other".to_string(), Type::TypeParam("Self".to_string())),], ret: Type::Bool },
                TraitMethod { name: "gt".to_string(), params: vec![("self".to_string(), Type::TypeParam("Self".to_string())), ("other".to_string(), Type::TypeParam("Self".to_string())),], ret: Type::Bool },
                TraitMethod { name: "gte".to_string(), params: vec![("self".to_string(), Type::TypeParam("Self".to_string())), ("other".to_string(), Type::TypeParam("Self".to_string())),], ret: Type::Bool },
            ],
        },
    );

    env.traits.insert(
        "Show".to_string(),
        TraitDef {
            name: "Show".to_string(),
            supertraits: vec![],
            required: vec![TraitMethod {
                name: "show".to_string(),
                params: vec![("self".to_string(), Type::TypeParam("Self".to_string()))],
                ret: Type::String,
            }],
            defaults: vec![],
        },
    );

    env.traits.insert(
        "Hash".to_string(),
        TraitDef {
            name: "Hash".to_string(),
            supertraits: vec![],
            required: vec![TraitMethod {
                name: "hash".to_string(),
                params: vec![("self".to_string(), Type::TypeParam("Self".to_string()))],
                ret: Type::Int,
            }],
            defaults: vec![],
        },
    );

    // Primitive trait implementations
    for ty in ["Int", "Float", "Bool", "Char", "String"] {
        env.impls.push(TraitImpl {
            trait_name: "Eq".to_string(),
            for_type: match ty {
                "Int" => Type::Int,
                "Float" => Type::Float,
                "Bool" => Type::Bool,
                "Char" => Type::Char,
                "String" => Type::String,
                _ => unreachable!(),
            },
            constraints: vec![],
        });
        env.impls.push(TraitImpl {
            trait_name: "Show".to_string(),
            for_type: match ty {
                "Int" => Type::Int,
                "Float" => Type::Float,
                "Bool" => Type::Bool,
                "Char" => Type::Char,
                "String" => Type::String,
                _ => unreachable!(),
            },
            constraints: vec![],
        });
    }

    // Unit implements Eq and Show
    env.impls.push(TraitImpl {
        trait_name: "Eq".to_string(),
        for_type: Type::Unit,
        constraints: vec![],
    });
    env.impls.push(TraitImpl {
        trait_name: "Show".to_string(),
        for_type: Type::Unit,
        constraints: vec![],
    });

    for ty in ["Int", "Float", "Char", "String"] {
        env.impls.push(TraitImpl {
            trait_name: "Ord".to_string(),
            for_type: match ty {
                "Int" => Type::Int,
                "Float" => Type::Float,
                "Char" => Type::Char,
                "String" => Type::String,
                _ => unreachable!(),
            },
            constraints: vec![],
        });
    }

    for ty in ["Int", "Bool", "Char", "String"] {
        env.impls.push(TraitImpl {
            trait_name: "Hash".to_string(),
            for_type: match ty {
                "Int" => Type::Int,
                "Bool" => Type::Bool,
                "Char" => Type::Char,
                "String" => Type::String,
                _ => unreachable!(),
            },
            constraints: vec![],
        });
    }

    // Num trait for arithmetic operations
    env.traits.insert(
        "Num".to_string(),
        TraitDef {
            name: "Num".to_string(),
            supertraits: vec![],
            required: vec![
                TraitMethod {
                    name: "+".to_string(),
                    params: vec![
                        ("self".to_string(), Type::TypeParam("Self".to_string())),
                        ("other".to_string(), Type::TypeParam("Self".to_string())),
                    ],
                    ret: Type::TypeParam("Self".to_string()),
                },
                TraitMethod {
                    name: "-".to_string(),
                    params: vec![
                        ("self".to_string(), Type::TypeParam("Self".to_string())),
                        ("other".to_string(), Type::TypeParam("Self".to_string())),
                    ],
                    ret: Type::TypeParam("Self".to_string()),
                },
                TraitMethod {
                    name: "*".to_string(),
                    params: vec![
                        ("self".to_string(), Type::TypeParam("Self".to_string())),
                        ("other".to_string(), Type::TypeParam("Self".to_string())),
                    ],
                    ret: Type::TypeParam("Self".to_string()),
                },
                TraitMethod {
                    name: "/".to_string(),
                    params: vec![
                        ("self".to_string(), Type::TypeParam("Self".to_string())),
                        ("other".to_string(), Type::TypeParam("Self".to_string())),
                    ],
                    ret: Type::TypeParam("Self".to_string()),
                },
            ],
            // Method spellings of the operators (see the Eq defaults note).
            defaults: vec![
                TraitMethod { name: "add".to_string(), params: vec![("self".to_string(), Type::TypeParam("Self".to_string())), ("other".to_string(), Type::TypeParam("Self".to_string())),], ret: Type::TypeParam("Self".to_string()) },
                TraitMethod { name: "sub".to_string(), params: vec![("self".to_string(), Type::TypeParam("Self".to_string())), ("other".to_string(), Type::TypeParam("Self".to_string())),], ret: Type::TypeParam("Self".to_string()) },
                TraitMethod { name: "mul".to_string(), params: vec![("self".to_string(), Type::TypeParam("Self".to_string())), ("other".to_string(), Type::TypeParam("Self".to_string())),], ret: Type::TypeParam("Self".to_string()) },
                TraitMethod { name: "div".to_string(), params: vec![("self".to_string(), Type::TypeParam("Self".to_string())), ("other".to_string(), Type::TypeParam("Self".to_string())),], ret: Type::TypeParam("Self".to_string()) },
            ],
        },
    );

    // Num implementations for numeric types
    for ty in [Type::Int, Type::Float, Type::Int8, Type::Int16, Type::Int32,
               Type::UInt8, Type::UInt16, Type::UInt32, Type::UInt64,
               Type::Float32, Type::BigInt, Type::Decimal] {
        env.impls.push(TraitImpl {
            trait_name: "Num".to_string(),
            for_type: ty,
            constraints: vec![],
        });
    }

    // Built-in functions with trait constraints
    // println: Show a => a -> ()
    env.insert_function(
        "println".to_string(),
        FunctionType { required_params: None,
            type_params: vec![TypeParam {
                name: "a".to_string(),
                constraints: vec!["Show".to_string()],
            }],
            params: vec![Type::TypeParam("a".to_string())],
            ret: Box::new(Type::Unit),
            var_bounds: vec![],
        },
    );

    // print: Show a => a -> ()
    env.insert_function(
        "print".to_string(),
        FunctionType { required_params: None,
            type_params: vec![TypeParam {
                name: "a".to_string(),
                constraints: vec!["Show".to_string()],
            }],
            params: vec![Type::TypeParam("a".to_string())],
            ret: Box::new(Type::Unit),
            var_bounds: vec![],
        },
    );

    // show: Show a => a -> String
    env.insert_function(
        "show".to_string(),
        FunctionType { required_params: None,
            type_params: vec![TypeParam {
                name: "a".to_string(),
                constraints: vec!["Show".to_string()],
            }],
            params: vec![Type::TypeParam("a".to_string())],
            ret: Box::new(Type::String),
            var_bounds: vec![],
        },
    );

    // inspect: a -> String -> () (for TUI debugging - sends value to inspector panel)
    env.insert_function(
        "inspect".to_string(),
        FunctionType { required_params: None,
            type_params: vec![TypeParam {
                name: "a".to_string(),
                constraints: vec![],  // No constraints - any value can be inspected
            }],
            params: vec![Type::TypeParam("a".to_string()), Type::String],
            ret: Box::new(Type::Unit),
            var_bounds: vec![],
        },
    );

    env
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_type_display() {
        assert_eq!(Type::Int.display(), "Int");
        assert_eq!(Type::List(Box::new(Type::Int)).display(), "List[Int]");
        assert_eq!(
            Type::Map(Box::new(Type::String), Box::new(Type::Int)).display(),
            "Map[String, Int]"
        );
        assert_eq!(
            Type::Tuple(vec![Type::Int, Type::String]).display(),
            "(Int, String)"
        );
        assert_eq!(
            Type::Function(FunctionType { required_params: None,
                type_params: vec![],
                params: vec![Type::Int, Type::Int],
                ret: Box::new(Type::Int),
                var_bounds: vec![],
            })
            .display(),
            "(Int, Int) -> Int"
        );
    }

    #[test]
    fn test_standard_env() {
        let env = standard_env();

        // Check Option type exists
        let option = env.lookup_type("Option").unwrap();
        match option {
            TypeDef::Variant { constructors, .. } => {
                assert_eq!(constructors.len(), 2);
            }
            _ => panic!("Option should be a variant"),
        }

        // Check traits exist
        assert!(env.lookup_trait("Eq").is_some());
        assert!(env.lookup_trait("Ord").is_some());
        assert!(env.lookup_trait("Show").is_some());

        // Check implementations
        assert!(env.implements(&Type::Int, "Eq"));
        assert!(env.implements(&Type::Int, "Ord"));
        assert!(env.implements(&Type::String, "Show"));
    }

    #[test]
    fn test_fresh_var() {
        let mut env = TypeEnv::new();
        let v1 = env.fresh_var();
        let v2 = env.fresh_var();
        assert_ne!(v1, v2);
    }
}
