//! Builtin UFCS method dispatch table, shared by the compiler (static
//! dispatch on known receiver types) and the VM (runtime dispatch via
//! __dispatch_method:<name> when the receiver type is only known at
//! runtime, e.g. receive-bound values).
use std::collections::HashMap;
use std::sync::LazyLock;

/// Maps (base_type, method_name) -> qualified function/native name.
pub static BUILTIN_METHODS: LazyLock<HashMap<(&'static str, &'static str), &'static str>> = LazyLock::new(|| {
    let entries: &[(&str, &str, &str)] = &[
        // Map methods
        ("Map", "get", "Map.get"),
        ("Map", "lookup", "Map.lookup"),
        ("Map", "getOrThrow", "Map.getOrThrow"),
        ("Map", "insert", "Map.insert"),
        ("Map", "remove", "Map.remove"),
        ("Map", "contains", "Map.contains"),
        ("Map", "keys", "Map.keys"),
        ("Map", "values", "Map.values"),
        ("Map", "size", "Map.size"),
        ("Map", "isEmpty", "Map.isEmpty"),
        ("Map", "union", "Map.union"),
        ("Map", "merge", "Map.union"),
        ("Map", "intersection", "Map.intersection"),
        ("Map", "difference", "Map.difference"),
        ("Map", "toList", "Map.toList"),
        // Set methods
        ("Set", "contains", "Set.contains"),
        ("Set", "insert", "Set.insert"),
        ("Set", "remove", "Set.remove"),
        ("Set", "size", "Set.size"),
        ("Set", "isEmpty", "Set.isEmpty"),
        ("Set", "union", "Set.union"),
        ("Set", "intersection", "Set.intersection"),
        ("Set", "difference", "Set.difference"),
        ("Set", "symmetricDifference", "Set.symmetricDifference"),
        ("Set", "isSubset", "Set.isSubset"),
        ("Set", "isProperSubset", "Set.isProperSubset"),
        ("Set", "toList", "Set.toList"),
        // String methods
        ("String", "length", "String.length"),
        ("String", "chars", "String.chars"),
        ("String", "toInt", "String.toInt"),
        ("String", "parseInt", "String.toInt"),
        ("String", "toFloat", "String.toFloat"),
        ("String", "parseFloat", "String.toFloat"),
        ("String", "toBigInt", "String.toBigInt"),
        ("String", "trim", "String.trim"),
        ("String", "trimStart", "String.trimStart"),
        ("String", "trimEnd", "String.trimEnd"),
        ("String", "toUpper", "String.toUpper"),
        ("String", "toLower", "String.toLower"),
        ("String", "contains", "String.contains"),
        ("String", "startsWith", "String.startsWith"),
        ("String", "endsWith", "String.endsWith"),
        ("String", "replace", "String.replace"),
        ("String", "replaceAll", "String.replaceAll"),
        ("String", "indexOf", "String.indexOf"),
        ("String", "lastIndexOf", "String.lastIndexOf"),
        ("String", "substring", "String.substring"),
        ("String", "repeat", "String.repeat"),
        ("String", "padStart", "String.padStart"),
        ("String", "padEnd", "String.padEnd"),
        ("String", "reverse", "String.reverse"),
        ("String", "lines", "String.lines"),
        ("String", "words", "String.words"),
        ("String", "isEmpty", "String.isEmpty"),
        ("String", "split", "String.split"),
        ("String", "drop", "String.drop"),
        ("String", "take", "String.take"),
        // Int/numeric methods
        ("Int", "toChar", "toChar"),
        ("Int8", "toChar", "toChar"),
        ("Int16", "toChar", "toChar"),
        ("Int32", "toChar", "toChar"),
        ("Int64", "toChar", "toChar"),
        ("UInt8", "toChar", "toChar"),
        ("UInt16", "toChar", "toChar"),
        ("UInt32", "toChar", "toChar"),
        // Numeric conversion methods - these dispatch to the generic natives that handle
        // multiple numeric types (not the String-specific String.toFloat/String.toInt).
        // This ensures n.toFloat() works correctly in local functions where HM inference
        // is skipped but param_types still provides the concrete type.
        ("Int", "toFloat", "toFloat"),
        ("Int", "toFloat64", "toFloat"),
        ("Int", "toInt", "toInt"),
        ("Int8", "toFloat", "toFloat"),
        ("Int16", "toFloat", "toFloat"),
        ("Int32", "toFloat", "toFloat"),
        ("Int64", "toFloat", "toFloat"),
        ("UInt8", "toFloat", "toFloat"),
        ("UInt16", "toFloat", "toFloat"),
        ("UInt32", "toFloat", "toFloat"),
        ("Float", "toInt", "toInt"),
        ("Float", "toFloat", "toFloat"),
        ("Float64", "toInt", "toInt"),
        ("Float64", "toFloat", "toFloat"),
        ("Float32", "toInt", "toInt"),
        ("Float32", "toFloat", "toFloat"),
        // Char methods
        ("Char", "toInt", "toInt"),
        // List methods (join dispatches to String.join)
        ("List", "join", "String.join"),
        // Buffer methods (append and toString have instructions of their own)
        ("Buffer", "length", "Buffer.length"),
        ("Buffer", "slice", "Buffer.slice"),
        // Float64Array methods
        ("Float64Array", "length", "Float64Array.length"),
        ("Float64Array", "get", "Float64Array.get"),
        ("Float64Array", "set", "Float64Array.set"),
        ("Float64Array", "toList", "Float64Array.toList"),
        // Int64Array methods
        ("Int64Array", "length", "Int64Array.length"),
        ("Int64Array", "get", "Int64Array.get"),
        ("Int64Array", "set", "Int64Array.set"),
        ("Int64Array", "toList", "Int64Array.toList"),
        // Float32Array methods
        ("Float32Array", "length", "Float32Array.length"),
        ("Float32Array", "get", "Float32Array.get"),
        ("Float32Array", "set", "Float32Array.set"),
        ("Float32Array", "toList", "Float32Array.toList"),
    ];
    entries.iter().map(|&(ty, meth, func)| ((ty, meth), func)).collect()
});

/// Variant-backed families whose "methods" are stdlib functions: Option and
/// Result. Keyed on the SHORT type name; the targets are fully qualified
/// stdlib functions the VM frame-pushes.
pub static VARIANT_FAMILY_METHODS: LazyLock<HashMap<(&'static str, &'static str), &'static str>> = LazyLock::new(|| {
    let entries: &[(&str, &str, &str)] = &[
        ("Option", "map", "stdlib.list.optMap"),
        ("Option", "flatMap", "stdlib.list.optFlatMap"),
        ("Option", "unwrap", "stdlib.list.optUnwrap"),
        ("Option", "unwrapOr", "stdlib.list.optUnwrapOr"),
        ("Option", "isSome", "stdlib.list.optIsSome"),
        ("Option", "isNone", "stdlib.list.optIsNone"),
        ("Option", "getOrElse", "stdlib.list.optGetOrElse"),
        ("Option", "filter", "stdlib.list.optFilter"),
        ("Option", "toList", "stdlib.list.optToList"),
        ("Option", "okOr", "stdlib.list.optOkOr"),
        ("Result", "map", "stdlib.list.resMap"),
        ("Result", "mapErr", "stdlib.list.resMapErr"),
        ("Result", "flatMap", "stdlib.list.resFlatMap"),
        ("Result", "unwrap", "stdlib.list.resUnwrap"),
        ("Result", "unwrapOr", "stdlib.list.resUnwrapOr"),
        ("Result", "isOk", "stdlib.list.resIsOk"),
        ("Result", "isErr", "stdlib.list.resIsErr"),
        ("Result", "unwrapErr", "stdlib.list.resUnwrapErr"),
        ("Result", "toOption", "stdlib.list.resToOption"),
        ("Result", "ok", "stdlib.list.resOk"),
        ("Result", "err", "stdlib.list.resErr"),
    ];
    entries.iter().map(|&(ty, meth, func)| ((ty, meth), func)).collect()
});
