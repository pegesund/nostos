//! JIT Compiler for Nostos
#![allow(
    unreachable_patterns,
    clippy::collapsible_if,
    clippy::type_complexity,
    clippy::only_used_in_recursion,
    clippy::unnecessary_map_or,
    clippy::if_same_then_else,
    clippy::unnecessary_cast,
    clippy::collapsible_match,
    clippy::needless_range_loop,
    clippy::needless_borrowed_reference,
    clippy::or_fun_call,
    clippy::unused_enumerate_index,
    clippy::map_entry
)]
//!
//! Tiered compilation strategy:
//! - Tier 0: Interpreter (existing Runtime)
//! - Tier 1: Baseline JIT (this crate) - eliminate dispatch overhead
//! - Tier 2: Optimizing JIT (future) - type specialization, inlining
//!
//! Uses Cranelift as the code generation backend.
//!
//! Current implementation: Specializes for pure numeric functions.
//! Supported types: Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cranelift_codegen::ir::{AbiParam, Block, FuncRef, InstBuilder, UserFuncName, Value as CraneliftValue};
use cranelift_codegen::ir::condcodes::{IntCC, FloatCC};
use cranelift_codegen::ir::types::{I8, I16, I32, I64, F32, F64, Type as CraneliftType};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};

#[allow(unused_imports)]
use nostos_vm::value::{ConstIdx, FunctionValue, Instruction, RegList, Value};

/// Array element types supported by JIT
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArrayElementType {
    Int64,
    Float64,
}

impl ArrayElementType {
    fn cranelift_type(&self) -> CraneliftType {
        match self {
            ArrayElementType::Int64 => I64,
            ArrayElementType::Float64 => F64,
        }
    }

    fn is_float(&self) -> bool {
        matches!(self, ArrayElementType::Float64)
    }
}

/// Numeric types supported by the JIT
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumericType {
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float32,
    Float64,
}

impl NumericType {
    /// Get the corresponding Cranelift type
    fn cranelift_type(&self) -> CraneliftType {
        match self {
            NumericType::Int8 | NumericType::UInt8 => I8,
            NumericType::Int16 | NumericType::UInt16 => I16,
            NumericType::Int32 | NumericType::UInt32 => I32,
            NumericType::Int64 | NumericType::UInt64 => I64,
            NumericType::Float32 => F32,
            NumericType::Float64 => F64,
        }
    }

    /// Check if this type is a float
    fn is_float(&self) -> bool {
        matches!(self, NumericType::Float32 | NumericType::Float64)
    }

    /// Check if this type is unsigned
    fn is_unsigned(&self) -> bool {
        matches!(self, NumericType::UInt8 | NumericType::UInt16 | NumericType::UInt32 | NumericType::UInt64)
    }

    /// Name suffix for generated functions
    fn suffix(&self) -> &'static str {
        match self {
            NumericType::Int8 => "i8",
            NumericType::Int16 => "i16",
            NumericType::Int32 => "i32",
            NumericType::Int64 => "i64",
            NumericType::UInt8 => "u8",
            NumericType::UInt16 => "u16",
            NumericType::UInt32 => "u32",
            NumericType::UInt64 => "u64",
            NumericType::Float32 => "f32",
            NumericType::Float64 => "f64",
        }
    }
}

/// JIT compilation threshold - compile after this many calls
pub const JIT_THRESHOLD: u32 = 1000;

/// Errors that can occur during JIT compilation
#[derive(Debug, thiserror::Error)]
pub enum JitError {
    #[error("Cranelift error: {0}")]
    Cranelift(String),

    #[error("Unsupported instruction: {0:?}")]
    UnsupportedInstruction(String),

    #[error("Module error: {0}")]
    Module(String),

    #[error("Function not suitable for JIT: {0}")]
    NotSuitable(String),
}

/// Configuration for the JIT compiler
#[derive(Debug, Clone)]
pub struct JitConfig {
    /// Number of calls before a function is JIT-compiled
    pub hot_threshold: u32,
    /// Whether JIT is enabled at all
    pub enabled: bool,
    /// Optimization level (0 = none, 1 = basic, 2 = full)
    pub opt_level: u8,
}

impl Default for JitConfig {
    fn default() -> Self {
        Self {
            hot_threshold: JIT_THRESHOLD,
            enabled: true,
            opt_level: 2, // Maximum optimization for speed
        }
    }
}

/// A compiled native function for pure numeric functions
pub struct CompiledFunction {
    /// Pointer to the native code
    pub code_ptr: *const u8,
    /// Function ID in the module
    pub func_id: FuncId,
    /// Number of arguments
    pub arity: usize,
    /// The numeric type this function operates on
    pub numeric_type: NumericType,
    /// Whether this function returns Bool (0/1) rather than a numeric value
    pub returns_bool: bool,
}

/// A compiled native function for array processing
/// Signature: fn(arr_ptr: *const T, arr_len: i64, ...args) -> T
pub struct CompiledArrayFunction {
    /// Pointer to the native code
    pub code_ptr: *const u8,
    /// Function ID in the module
    pub func_id: FuncId,
    /// Number of additional arguments (beyond arr_ptr and arr_len)
    pub extra_args: usize,
    /// The array element type
    pub element_type: ArrayElementType,
}

/// A compiled native function for loop-based array processing
/// Signature: fn(arr_ptr: *const T, arr_len: i64) -> T
pub struct CompiledLoopArrayFunction {
    /// Pointer to the native code
    pub code_ptr: *const u8,
    /// Function ID in the module
    pub func_id: FuncId,
    /// The array element type
    pub element_type: ArrayElementType,
}

/// A compiled native function for Int64List sum operations
/// Signature: fn(data_ptr: *const i64, len: i64) -> i64
/// The caller is responsible for copying Int64List data to a contiguous buffer
pub struct CompiledListSumFunction {
    /// Pointer to the native code
    pub code_ptr: *const u8,
    /// Function ID in the module
    pub func_id: FuncId,
}

/// A compiled native function that uses numeric tuples.
/// Functions take i64 args and return multiple i64 values (the tuple elements).
/// Example: fibPair(n: i64) -> (i64, i64)
pub struct CompiledTupleFunction {
    /// Pointer to the native code
    pub code_ptr: *const u8,
    /// Function ID in the module
    pub func_id: FuncId,
    /// Number of arguments to the function
    pub arity: usize,
    /// Number of elements in the returned tuple (2 or 3)
    pub tuple_arity: usize,
}

/// A compiled native function for tail-recursive Int64List sum operations
/// Signature: fn(data_ptr: *const i64, len: i64, initial_acc: i64) -> i64
/// For sumTR([], acc) = acc; sumTR([x|xs], acc) = sumTR(xs, acc+x)
pub struct CompiledListSumTrFunction {
    /// Pointer to the native code
    pub code_ptr: *const u8,
    /// Function ID in the module
    pub func_id: FuncId,
}

/// A compiled native function for string pattern matching.
/// Signature: fn(str_ptr: *const u8, str_len: i64) -> i64
/// Takes a raw string pointer and length, pattern-matches against string constants,
/// and returns an Int64 result.
pub struct CompiledStringMatchFunction {
    /// Pointer to the native code
    pub code_ptr: *const u8,
    /// Function ID in the module
    pub func_id: FuncId,
    /// Leaked string constant data (kept alive for JIT to reference)
    #[allow(dead_code)]
    pub string_constants: Vec<&'static [u8]>,
}

/// External helper for string equality comparison, called from JIT code.
/// Returns 1 if strings are equal, 0 otherwise.
///
/// # Safety
/// Caller must ensure a_ptr and b_ptr are valid pointers to at least a_len/b_len bytes.
pub unsafe extern "C" fn nos_str_eq(a_ptr: *const u8, a_len: i64, b_ptr: *const u8, b_len: i64) -> i64 {
    if a_len != b_len {
        return 0;
    }
    let len = a_len as usize;
    unsafe {
        let a_slice = std::slice::from_raw_parts(a_ptr, len);
        let b_slice = std::slice::from_raw_parts(b_ptr, len);
        if a_slice == b_slice { 1 } else { 0 }
    }
}

/// The JIT compiler
pub struct JitCompiler {
    /// Cranelift JIT module
    module: JITModule,
    /// Cranelift codegen context (reusable)
    ctx: Context,
    /// Cache of compiled functions: (function_index, numeric_type) → compiled function
    cache: HashMap<(u16, NumericType), CompiledFunction>,
    /// Cache of compiled array functions: (function_index, element_type) → compiled function
    array_cache: HashMap<(u16, ArrayElementType), CompiledArrayFunction>,
    /// Cache of compiled loop-based array functions
    loop_array_cache: HashMap<(u16, ArrayElementType), CompiledLoopArrayFunction>,
    /// Cache of compiled arity-2 array fill functions: (arr, idx) -> unit
    array_fill_cache: HashMap<(u16, ArrayElementType), CompiledArrayFunction>,
    /// Cache of compiled list sum functions: func_index → compiled function
    list_sum_cache: HashMap<u16, CompiledListSumFunction>,
    /// Cache of compiled tail-recursive list sum functions: func_index → compiled function
    list_sum_tr_cache: HashMap<u16, CompiledListSumTrFunction>,
    /// Cache of compiled numeric tuple functions: func_index → compiled function
    tuple_cache: HashMap<u16, CompiledTupleFunction>,
    /// Cache of compiled string match functions: func_index → compiled function
    string_match_cache: HashMap<u16, CompiledStringMatchFunction>,
    /// Configuration
    #[allow(dead_code)]
    config: JitConfig,
    /// Functions queued for compilation
    compile_queue: Vec<u16>,
    /// Declared function IDs for self-recursion: (func_index, type) → FuncId
    declared_funcs: HashMap<(u16, NumericType), FuncId>,
    /// Declared function IDs for array function self-recursion
    declared_array_funcs: HashMap<(u16, ArrayElementType), FuncId>,
    /// Declared function IDs for list sum function self-recursion
    declared_list_sum_funcs: HashMap<u16, FuncId>,
    /// Declared function IDs for tuple function self-recursion
    declared_tuple_funcs: HashMap<u16, FuncId>,
    /// FuncId for the nos_str_eq external helper (declared once in the module)
    nos_str_eq_func_id: Option<FuncId>,
}

impl JitCompiler {
    /// Create a new JIT compiler
    pub fn new(config: JitConfig) -> Result<Self, JitError> {
        // Set up Cranelift with native target
        let mut flag_builder = settings::builder();
        flag_builder.set("opt_level", match config.opt_level {
            0 => "none",
            1 => "speed",
            _ => "speed",  // Use pure speed optimization, not speed_and_size
        }).map_err(|e| JitError::Cranelift(e.to_string()))?;

        // Enable frame pointers (required for tail calls)
        flag_builder.set("preserve_frame_pointers", "true")
            .map_err(|e| JitError::Cranelift(e.to_string()))?;

        let isa_builder = cranelift_native::builder()
            .map_err(|e| JitError::Cranelift(e.to_string()))?;

        let isa = isa_builder
            .finish(settings::Flags::new(flag_builder))
            .map_err(|e| JitError::Cranelift(e.to_string()))?;

        // Create JIT module with external symbols for string operations
        let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        // Register external string comparison helper
        builder.symbol("nos_str_eq", nos_str_eq as *const u8);
        let module = JITModule::new(builder);

        Ok(Self {
            module,
            ctx: Context::new(),
            cache: HashMap::new(),
            array_cache: HashMap::new(),
            loop_array_cache: HashMap::new(),
            array_fill_cache: HashMap::new(),
            list_sum_cache: HashMap::new(),
            list_sum_tr_cache: HashMap::new(),
            tuple_cache: HashMap::new(),
            string_match_cache: HashMap::new(),
            config,
            compile_queue: Vec::new(),
            declared_funcs: HashMap::new(),
            declared_array_funcs: HashMap::new(),
            declared_list_sum_funcs: HashMap::new(),
            declared_tuple_funcs: HashMap::new(),
            nos_str_eq_func_id: None,
        })
    }

    /// Check if a function is already JIT-compiled for the default Int64 type
    pub fn is_compiled(&self, func_index: u16) -> bool {
        self.cache.contains_key(&(func_index, NumericType::Int64))
    }

    /// Check if a function is compiled for a specific numeric type
    pub fn is_compiled_for(&self, func_index: u16, num_type: NumericType) -> bool {
        self.cache.contains_key(&(func_index, num_type))
    }

    /// Get the native code pointer for a compiled Int64 function with 1 argument
    pub fn get_int_function(&self, func_index: u16) -> Option<fn(i64) -> i64> {
        self.cache.get(&(func_index, NumericType::Int64)).and_then(|f| {
            if f.arity == 1 {
                Some(unsafe { std::mem::transmute::<*const u8, fn(i64) -> i64>(f.code_ptr) })
            } else {
                None
            }
        })
    }

    /// Get the native code pointer for a compiled Int64 function with 0 arguments
    pub fn get_int_function_0(&self, func_index: u16) -> Option<fn() -> i64> {
        self.cache.get(&(func_index, NumericType::Int64)).and_then(|f| {
            if f.arity == 0 {
                Some(unsafe { std::mem::transmute::<*const u8, fn() -> i64>(f.code_ptr) })
            } else {
                None
            }
        })
    }

    /// Get the native code pointer for a compiled Int64 function with 2 arguments
    pub fn get_int_function_2(&self, func_index: u16) -> Option<fn(i64, i64) -> i64> {
        self.cache.get(&(func_index, NumericType::Int64)).and_then(|f| {
            if f.arity == 2 {
                Some(unsafe { std::mem::transmute::<*const u8, fn(i64, i64) -> i64>(f.code_ptr) })
            } else {
                None
            }
        })
    }

    /// Get the native code pointer for a compiled Int64 function with 3 arguments
    pub fn get_int_function_3(&self, func_index: u16) -> Option<fn(i64, i64, i64) -> i64> {
        self.cache.get(&(func_index, NumericType::Int64)).and_then(|f| {
            if f.arity == 3 {
                Some(unsafe { std::mem::transmute::<*const u8, fn(i64, i64, i64) -> i64>(f.code_ptr) })
            } else {
                None
            }
        })
    }

    /// Get the native code pointer for a compiled Int64 function with 4 arguments
    pub fn get_int_function_4(&self, func_index: u16) -> Option<fn(i64, i64, i64, i64) -> i64> {
        self.cache.get(&(func_index, NumericType::Int64)).and_then(|f| {
            if f.arity == 4 {
                Some(unsafe { std::mem::transmute::<*const u8, fn(i64, i64, i64, i64) -> i64>(f.code_ptr) })
            } else {
                None
            }
        })
    }

    /// Get the native code pointer for a compiled Int32 function
    pub fn get_int32_function(&self, func_index: u16) -> Option<fn(i32) -> i32> {
        self.cache.get(&(func_index, NumericType::Int32)).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(i32) -> i32>(f.code_ptr) }
        })
    }

    /// Get the native code pointer for a compiled Float64 function
    pub fn get_float64_function(&self, func_index: u16) -> Option<fn(f64) -> f64> {
        self.cache.get(&(func_index, NumericType::Float64)).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(f64) -> f64>(f.code_ptr) }
        })
    }

    /// Get the native code pointer for a compiled Float32 function
    pub fn get_float32_function(&self, func_index: u16) -> Option<fn(f32) -> f32> {
        self.cache.get(&(func_index, NumericType::Float32)).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(f32) -> f32>(f.code_ptr) }
        })
    }

    /// Get the compiled function info for a specific type
    pub fn get_compiled(&self, func_index: u16, num_type: NumericType) -> Option<&CompiledFunction> {
        self.cache.get(&(func_index, num_type))
    }

    /// Check if a function is compiled for array operations
    pub fn is_array_compiled(&self, func_index: u16, elem_type: ArrayElementType) -> bool {
        self.array_cache.contains_key(&(func_index, elem_type))
    }

    /// Get compiled Int64Array function: fn(arr_ptr, len, idx, acc) -> i64
    /// For sumArray-style functions with signature (arr, i, acc)
    pub fn get_int64_array_function(&self, func_index: u16) -> Option<fn(*const i64, i64, i64, i64) -> i64> {
        self.array_cache.get(&(func_index, ArrayElementType::Int64)).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(*const i64, i64, i64, i64) -> i64>(f.code_ptr) }
        })
    }

    /// Get compiled Float64Array function: fn(arr_ptr, len, idx, acc) -> f64
    pub fn get_float64_array_function(&self, func_index: u16) -> Option<fn(*const f64, i64, i64, f64) -> f64> {
        self.array_cache.get(&(func_index, ArrayElementType::Float64)).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(*const f64, i64, i64, f64) -> f64>(f.code_ptr) }
        })
    }

    /// Get compiled array function info
    pub fn get_array_compiled(&self, func_index: u16, elem_type: ArrayElementType) -> Option<&CompiledArrayFunction> {
        self.array_cache.get(&(func_index, elem_type))
    }

    /// Check if a function is compiled as a loop-based array function
    pub fn is_loop_array_compiled(&self, func_index: u16, elem_type: ArrayElementType) -> bool {
        self.loop_array_cache.contains_key(&(func_index, elem_type))
    }

    /// Get compiled loop-based Int64Array function with safepoint: fn(arr_ptr, len, yield_flag_ptr) -> i64
    /// Returns i64::MIN (JIT_YIELD_SENTINEL) if yielded at safepoint
    pub fn get_loop_int64_array_function(&self, func_index: u16) -> Option<fn(*const i64, i64, *const AtomicBool) -> i64> {
        self.loop_array_cache.get(&(func_index, ArrayElementType::Int64)).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(*const i64, i64, *const AtomicBool) -> i64>(f.code_ptr) }
        })
    }

    /// Get compiled loop-based Float64Array function: fn(arr_ptr, len) -> f64
    pub fn get_loop_float64_array_function(&self, func_index: u16) -> Option<fn(*const f64, i64) -> f64> {
        self.loop_array_cache.get(&(func_index, ArrayElementType::Float64)).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(*const f64, i64) -> f64>(f.code_ptr) }
        })
    }

    /// Check if a function is compiled as a recursive array fill function (arity 2)
    pub fn is_array_fill_compiled(&self, func_index: u16, elem_type: ArrayElementType) -> bool {
        self.array_fill_cache.contains_key(&(func_index, elem_type))
    }

    /// Get compiled recursive array fill function: fn(arr_ptr, len, idx) -> i64
    /// For fillArray(arr, i) style functions that write to arrays
    pub fn get_recursive_array_fill_function(&self, func_index: u16) -> Option<fn(*const i64, i64, i64) -> i64> {
        self.array_fill_cache.get(&(func_index, ArrayElementType::Int64)).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(*const i64, i64, i64) -> i64>(f.code_ptr) }
        })
    }

    /// Get compiled recursive array sum function: fn(arr_ptr, len, idx, acc) -> i64
    /// For sumArray(arr, i, acc) style functions that read arrays with accumulator
    pub fn get_recursive_array_sum_function(&self, func_index: u16) -> Option<fn(*const i64, i64, i64, i64) -> i64> {
        self.array_cache.get(&(func_index, ArrayElementType::Int64)).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(*const i64, i64, i64, i64) -> i64>(f.code_ptr) }
        })
    }

    /// Check if a function is compiled as a list sum function
    pub fn is_list_sum_compiled(&self, func_index: u16) -> bool {
        self.list_sum_cache.contains_key(&func_index)
    }

    /// Get compiled list sum function with safepoint: fn(data_ptr, len, yield_flag_ptr) -> i64
    /// For pattern-matching list sum functions like sumPat([]) = 0; sumPat([x|xs]) = x + sumPat(xs)
    /// Returns i64::MIN (JIT_YIELD_SENTINEL) if yielded at safepoint
    pub fn get_list_sum_function(&self, func_index: u16) -> Option<fn(*const i64, i64, *const AtomicBool) -> i64> {
        self.list_sum_cache.get(&func_index).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(*const i64, i64, *const AtomicBool) -> i64>(f.code_ptr) }
        })
    }

    /// Check if a function is compiled as a tail-recursive list sum function
    pub fn is_list_sum_tr_compiled(&self, func_index: u16) -> bool {
        self.list_sum_tr_cache.contains_key(&func_index)
    }

    /// Get compiled tail-recursive list sum function with safepoint: fn(data_ptr, len, acc, yield_flag_ptr) -> i64
    /// For sumTR([], acc) = acc; sumTR([x|xs], acc) = sumTR(xs, acc+x)
    /// Returns i64::MIN (JIT_YIELD_SENTINEL) if yielded at safepoint
    pub fn get_list_sum_tr_function(&self, func_index: u16) -> Option<fn(*const i64, i64, i64, *const AtomicBool) -> i64> {
        self.list_sum_tr_cache.get(&func_index).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(*const i64, i64, i64, *const AtomicBool) -> i64>(f.code_ptr) }
        })
    }

    /// Check if a function is compiled as a tuple function
    pub fn is_tuple_compiled(&self, func_index: u16) -> bool {
        self.tuple_cache.contains_key(&func_index)
    }

    /// Get compiled tuple function info
    pub fn get_tuple_compiled(&self, func_index: u16) -> Option<&CompiledTupleFunction> {
        self.tuple_cache.get(&func_index)
    }

    /// Get compiled tuple function returning pair: fn(i64) -> (i64, i64) [arity 1]
    pub fn get_tuple_pair_function_1(&self, func_index: u16) -> Option<fn(i64) -> (i64, i64)> {
        self.tuple_cache.get(&func_index).and_then(|f| {
            if f.arity == 1 && f.tuple_arity == 2 {
                Some(unsafe { std::mem::transmute::<*const u8, fn(i64) -> (i64, i64)>(f.code_ptr) })
            } else {
                None
            }
        })
    }

    /// Get compiled tuple function returning pair: fn(i64, i64) -> (i64, i64) [arity 2]
    pub fn get_tuple_pair_function_2(&self, func_index: u16) -> Option<fn(i64, i64) -> (i64, i64)> {
        self.tuple_cache.get(&func_index).and_then(|f| {
            if f.arity == 2 && f.tuple_arity == 2 {
                Some(unsafe { std::mem::transmute::<*const u8, fn(i64, i64) -> (i64, i64)>(f.code_ptr) })
            } else {
                None
            }
        })
    }

    /// Get compiled tuple function returning triple: fn(i64) -> (i64, i64, i64) [arity 1]
    pub fn get_tuple_triple_function_1(&self, func_index: u16) -> Option<fn(i64) -> (i64, i64, i64)> {
        self.tuple_cache.get(&func_index).and_then(|f| {
            if f.arity == 1 && f.tuple_arity == 3 {
                Some(unsafe { std::mem::transmute::<*const u8, fn(i64) -> (i64, i64, i64)>(f.code_ptr) })
            } else {
                None
            }
        })
    }

    /// Check if a compiled Int64 function returns Bool (for VM dispatch)
    pub fn returns_bool(&self, func_index: u16) -> bool {
        self.cache.get(&(func_index, NumericType::Int64))
            .map_or(false, |f| f.returns_bool)
    }

    /// Get compiled string match function: fn(*const u8, i64) -> i64
    pub fn get_string_match_function(&self, func_index: u16) -> Option<fn(*const u8, i64) -> i64> {
        self.string_match_cache.get(&func_index).map(|f| {
            unsafe { std::mem::transmute::<*const u8, fn(*const u8, i64) -> i64>(f.code_ptr) }
        })
    }

    /// Queue a function for compilation
    pub fn queue_compilation(&mut self, func_index: u16) {
        if !self.is_compiled(func_index) && !self.compile_queue.contains(&func_index) {
            self.compile_queue.push(func_index);
        }
    }

    /// Process the compilation queue
    /// Uses an iterative approach to handle dependencies: functions calling other JIT functions
    /// are retried after their callees are compiled.
    pub fn process_queue(&mut self, functions: &[Arc<FunctionValue>]) -> Result<usize, JitError> {
        let mut compiled = 0;
        let mut pending: Vec<u16> = std::mem::take(&mut self.compile_queue);

        // Keep iterating until no more progress is made
        loop {
            let mut retry_later: Vec<u16> = Vec::new();
            let mut made_progress = false;

            for func_index in pending.drain(..) {
                if let Some(func) = functions.get(func_index as usize) {
                    // Try numeric JIT first
                    match self.compile_int_function(func_index, func) {
                        Ok(_) => {
                            compiled += 1;
                            made_progress = true;
                            continue;
                        }
                        Err(JitError::NotSuitable(reason)) => {
                            // Check if it's because of CallDirect to non-compiled function
                            if reason.contains("CallDirect to non-compiled") {
                                // Retry later after callees are compiled
                                retry_later.push(func_index);
                                continue;
                            }
                            // Function not suitable for numeric JIT - try loop array JIT
                        }
                        Err(_) => {
                            // Compilation error - try loop array JIT
                        }
                    }

                    // Try loop-based array JIT
                    match self.compile_loop_array_function(func_index, func) {
                        Ok(_) => {
                            compiled += 1;
                            made_progress = true;
                            continue;
                        }
                        Err(JitError::NotSuitable(_)) => {}
                        Err(_) => {}
                    }

                    // Try recursive array fill JIT (arity 2: fillArray pattern)
                    match self.compile_array_fill_function(func_index, func) {
                        Ok(_) => {
                            compiled += 1;
                            made_progress = true;
                            continue;
                        }
                        Err(JitError::NotSuitable(_)) => {}
                        Err(_) => {}
                    }

                    // Try recursive array sum JIT (arity 3: sumArray pattern)
                    match self.compile_array_function(func_index, func) {
                        Ok(_) => {
                            compiled += 1;
                            made_progress = true;
                            continue;
                        }
                        Err(JitError::NotSuitable(_)) => {}
                        Err(_) => {}
                    }

                    // Try list sum JIT (pattern matching on Int64List)
                    match self.compile_list_sum_function(func_index, func) {
                        Ok(_) => {
                            compiled += 1;
                            made_progress = true;
                            continue;
                        }
                        Err(JitError::NotSuitable(_)) => {}
                        Err(_) => {}
                    }

                    // Try tail-recursive list sum JIT: sumTR(list, acc)
                    match self.compile_list_sum_tr_function(func_index, func) {
                        Ok(_) => {
                            compiled += 1;
                            made_progress = true;
                            continue;
                        }
                        Err(JitError::NotSuitable(_)) => {}
                        Err(_) => {}
                    }

                    // Try numeric tuple JIT: functions using MakeTuple/GetTupleField with Int64 arithmetic
                    match self.compile_tuple_function(func_index, func) {
                        Ok(_) => {
                            compiled += 1;
                            made_progress = true;
                            continue;
                        }
                        Err(JitError::NotSuitable(_)) => {}
                        Err(_) => {}
                    }

                    // Try string match JIT: functions that pattern-match strings and return Int64
                    match self.compile_string_match_function(func_index, func) {
                        Ok(_) => {
                            compiled += 1;
                            made_progress = true;
                        }
                        Err(JitError::NotSuitable(_)) => {}
                        Err(_) => {}
                    }
                }
            }

            // If we made progress and have pending functions, retry them
            if made_progress && !retry_later.is_empty() {
                pending = retry_later;
            } else {
                break;
            }
        }

        Ok(compiled)
    }

    /// Detect the numeric type of a pure numeric function.
    /// Returns the detected type if the function is suitable for JIT, or an error otherwise.
    fn detect_numeric_type(&self, func: &FunctionValue) -> Result<NumericType, JitError> {
        // Support functions with 0-4 arguments
        if func.arity > 4 {
            return Err(JitError::NotSuitable(format!("arity {} > 4 (max supported)", func.arity)));
        }

        // Reject empty functions (e.g., placeholders that weren't properly compiled)
        if func.code.code.is_empty() {
            return Err(JitError::NotSuitable("empty function (no instructions)".to_string()));
        }

        // Ensure enough registers for parameters
        if func.code.register_count < func.arity {
            return Err(JitError::NotSuitable(
                format!("insufficient registers: {} < arity {}", func.code.register_count, func.arity)
            ));
        }

        let mut detected_type: Option<NumericType> = None;
        let mut bool_regs: std::collections::HashSet<u8> = std::collections::HashSet::new(); // Registers holding Bool values
        let mut has_float_comparison = false; // True if function contains EqFloat/LtFloat/LeFloat
        let code = &func.code.code;

        // Check all instructions and constants to determine the type
        for (i, instr) in code.iter().enumerate() {
            match instr {
                // Check constant types
                Instruction::LoadConst(_, idx) => {
                    // Skip if this LoadConst is followed by Throw/Panic (error path in multi-clause functions)
                    let next_instr = code.get(i + 1);
                    let next_is_error = next_instr.map(|next| {
                        matches!(next, Instruction::Panic(_) | Instruction::Throw(_))
                    }).unwrap_or(false);
                    if next_is_error {
                        continue; // Skip error path constants
                    }

                    if let Some(val) = func.code.constants.get(*idx as usize) {
                        let new_type = match val {
                            Value::Int64(_) => Some(NumericType::Int64),
                            Value::Int32(_) => Some(NumericType::Int32),
                            Value::Int16(_) => Some(NumericType::Int16),
                            Value::Int8(_) => Some(NumericType::Int8),
                            Value::UInt64(_) => Some(NumericType::UInt64),
                            Value::UInt32(_) => Some(NumericType::UInt32),
                            Value::UInt16(_) => Some(NumericType::UInt16),
                            Value::UInt8(_) => Some(NumericType::UInt8),
                            Value::Float64(_) => Some(NumericType::Float64),
                            Value::Float32(_) => Some(NumericType::Float32),
                            Value::Bool(_) => None, // Bools are allowed in any numeric function
                            _ => return Err(JitError::NotSuitable(
                                format!("non-numeric constant: {:?}", val)
                            )),
                        };
                        if let Some(new_type) = new_type {
                            if let Some(existing) = detected_type {
                                if existing != new_type {
                                    return Err(JitError::NotSuitable(
                                        format!("mixed types: {:?} and {:?}", existing, new_type)
                                    ));
                                }
                            } else {
                                detected_type = Some(new_type);
                            }
                        }
                    }
                }
                // Allowed for any type
                Instruction::Move(dst, src) => {
                    // Propagate bool register tracking
                    if bool_regs.contains(src) {
                        bool_regs.insert(*dst);
                    }
                }
                Instruction::LoadTrue(dst) | Instruction::LoadFalse(dst) => {
                    bool_regs.insert(*dst); // Track that this register holds a Bool
                }
                Instruction::LoadUnit(_) => {} // Loops emit this for their result
                Instruction::Jump(_) => {}
                Instruction::JumpIfTrue(_, _) => {}
                Instruction::JumpIfFalse(_, _) => {}
                Instruction::Return(_) => {}
                Instruction::CallSelf(_, _) => {
                    // Non-tail self-recursion: reject from JIT compilation.
                    // JIT-compiled recursive calls bypass the VM's stack overflow check,
                    // causing a native Rust stack overflow crash instead of a clean error.
                    // TailCallSelf is fine because return_call reuses the stack frame (TCO).
                    return Err(JitError::NotSuitable(
                        "non-tail self-recursion (CallSelf) not supported - would bypass stack overflow check".to_string()
                    ));
                }
                Instruction::TailCallSelf(_) => {}
                // Pattern matching - TestConst compares value against integer constant
                Instruction::TestConst(_, _, idx) => {
                    // Only allow if the constant is an integer
                    if let Some(val) = func.code.constants.get(*idx as usize) {
                        match val {
                            Value::Int64(_) | Value::Int32(_) | Value::Int16(_) | Value::Int8(_) |
                            Value::UInt64(_) | Value::UInt32(_) | Value::UInt16(_) | Value::UInt8(_) => {}
                            _ => return Err(JitError::NotSuitable(
                                format!("TestConst with non-integer constant: {:?}", val)
                            )),
                        }
                    }
                }
                // Error handling - Panic is allowed (should never be reached), but Throw must be
                // rejected because JIT-compiled functions can't unwind to interpreted catch blocks
                Instruction::Panic(_) => {}
                Instruction::Throw(_) => {
                    return Err(JitError::NotSuitable(
                        "contains Throw instruction - cannot unwind to catch block".to_string()
                    ));
                }

                // CallDirect to other compiled functions - allowed if callee is already JIT-compiled
                Instruction::CallDirect(_, func_idx, args) => {
                    // Check if callee is already compiled (for Int64 - we only support same-type calls for now)
                    if !self.is_compiled(*func_idx) {
                        return Err(JitError::NotSuitable(
                            format!("CallDirect to non-compiled function {}", func_idx)
                        ));
                    }
                    // Verify arity matches
                    if let Some(compiled) = self.cache.get(&(*func_idx, NumericType::Int64)) {
                        if compiled.arity != args.len() {
                            return Err(JitError::NotSuitable(
                                format!("CallDirect arity mismatch: expected {}, got {}", compiled.arity, args.len())
                            ));
                        }
                    }
                }

                // Integer arithmetic (produces Int)
                Instruction::AddInt(_, _, _) |
                Instruction::SubInt(_, _, _) |
                Instruction::MulInt(_, _, _) |
                Instruction::NegInt(_, _) => {
                    // Integer instructions - if no type detected yet, default to Int64
                    if detected_type.is_none() {
                        detected_type = Some(NumericType::Int64);
                    }
                }
                // Integer division and modulo are implicit throw paths: a zero
                // divisor must raise the catchable DivisionByZero exception,
                // but Cranelift sdiv/srem TRAP the whole process (SIGILL)
                // instead. Same invariant as the Throw rejection above: code
                // that can raise cannot be JIT-compiled until the JIT learns
                // to unwind. (i64::MIN / -1 also traps natively.)
                Instruction::DivInt(_, _, _) |
                Instruction::ModInt(_, _, _) => {
                    return Err(JitError::NotSuitable(
                        "contains integer division/modulo - zero divisor must unwind to catch block".to_string()
                    ));
                }

                // Integer comparison (produces Bool, not Int!)
                Instruction::EqInt(dst, _, _) |
                Instruction::NeInt(dst, _, _) |
                Instruction::LtInt(dst, _, _) |
                Instruction::LeInt(dst, _, _) |
                Instruction::GtInt(dst, _, _) |
                Instruction::GeInt(dst, _, _) |
                // Generic comparisons - when in a numeric function, these are the same as typed comparisons
                Instruction::Eq(dst, _, _) |
                Instruction::Lt(dst, _, _) |
                Instruction::Le(dst, _, _) |
                Instruction::Gt(dst, _, _) |
                Instruction::Ge(dst, _, _) => {
                    // Comparison instructions produce Bool values
                    bool_regs.insert(*dst);
                }

                // Logical operations (produce Bool)
                Instruction::Not(dst, _) |
                Instruction::And(dst, _, _) |
                Instruction::Or(dst, _, _) => {
                    bool_regs.insert(*dst);
                }

                // Float arithmetic (produces Float)
                Instruction::AddFloat(_, _, _) |
                Instruction::SubFloat(_, _, _) |
                Instruction::MulFloat(_, _, _) |
                Instruction::DivFloat(_, _, _) |
                Instruction::PowFloat(_, _, _) |
                Instruction::NegFloat(_, _) => {
                    // Float instructions - if no type detected yet, default to Float64
                    if detected_type.is_none() {
                        detected_type = Some(NumericType::Float64);
                    }
                }

                Instruction::PowInt(_, _, _) => {
                    // Int/BigInt power - not JIT compiled, falls through to interpreter
                }

                // Float comparison (produces Bool, not Float!)
                Instruction::LtFloat(dst, _, _) |
                Instruction::LeFloat(dst, _, _) |
                Instruction::EqFloat(dst, _, _) => {
                    // Comparison instructions produce Bool values
                    bool_regs.insert(*dst);
                    // Mark that this function has float comparisons; if it also has
                    // float arithmetic (making cl_type=F64), we'll return NotSuitable below.
                    has_float_comparison = true;
                }

                // Math functions - integer
                Instruction::AbsInt(_, _) |
                Instruction::MinInt(_, _, _) |
                Instruction::MaxInt(_, _, _) => {}

                // Math functions - float
                Instruction::AbsFloat(_, _) |
                Instruction::SqrtFloat(_, _) |
                Instruction::MinFloat(_, _, _) |
                Instruction::MaxFloat(_, _, _) => {}

                // IntTableJump - integer switch table (used in match on ints)
                Instruction::IntTableJump(_, _) => {}

                // Not supported
                other => {
                    return Err(JitError::NotSuitable(
                        format!("unsupported instruction: {:?}", other)
                    ));
                }
            }
        }

        // If the function has both float arithmetic AND float comparisons, the simple
        // float JIT cannot handle it: all registers would be typed as F64, but comparison
        // results are I64 (0/1), causing cranelift verifier panics on type mismatches.
        // Fall back to the interpreter for these mixed float/bool functions.
        if has_float_comparison && detected_type.map(|t| t.is_float()).unwrap_or(false) {
            return Err(JitError::NotSuitable(
                "float function with float comparisons - mixed float/bool register types not supported in simple JIT".to_string()
            ));
        }

        // Track if function returns Bool (for VM to convert 0/1 → GcValue::Bool)
        // We still compile it - just mark it for different dispatch
        // (The returns_bool flag is stored separately, not in NumericType)

        // Default to Int64 if no type-specific hints were found
        Ok(detected_type.unwrap_or(NumericType::Int64))
    }

    /// Check if a function returns a Bool value (rather than a numeric value).
    /// Used by the VM to decide whether to wrap the JIT result as Bool or Int64.
    fn function_returns_bool(&self, func: &FunctionValue) -> bool {
        let mut bool_regs: std::collections::HashSet<u8> = std::collections::HashSet::new();
        let mut all_return_regs: Vec<u8> = Vec::new();
        for instr in func.code.code.iter() {
            match instr {
                Instruction::LoadTrue(dst) | Instruction::LoadFalse(dst) => {
                    bool_regs.insert(*dst);
                }
                Instruction::EqInt(dst, _, _) | Instruction::NeInt(dst, _, _) |
                Instruction::LtInt(dst, _, _) | Instruction::LeInt(dst, _, _) |
                Instruction::GtInt(dst, _, _) | Instruction::GeInt(dst, _, _) |
                Instruction::Eq(dst, _, _) | Instruction::Lt(dst, _, _) |
                Instruction::Le(dst, _, _) | Instruction::Gt(dst, _, _) | Instruction::Ge(dst, _, _) |
                Instruction::EqFloat(dst, _, _) | Instruction::LtFloat(dst, _, _) |
                Instruction::LeFloat(dst, _, _) |
                Instruction::Not(dst, _) | Instruction::And(dst, _, _) | Instruction::Or(dst, _, _) |
                Instruction::TestConst(dst, _, _) => {
                    bool_regs.insert(*dst);
                }
                Instruction::Move(dst, src) => {
                    if bool_regs.contains(src) {
                        bool_regs.insert(*dst);
                    }
                }
                Instruction::Return(src) => {
                    all_return_regs.push(*src);
                }
                _ => {}
            }
        }
        // Function returns bool if ANY Return instruction returns a bool register.
        // Dead-code Returns (e.g., from compile_fn_def after compile_if in tail position)
        // may return from a non-bool register, but the reachable Returns will be from
        // bool registers. If at least one Return is bool-returning, mark the function
        // as bool-returning.
        !all_return_regs.is_empty() && all_return_regs.iter().any(|r| bool_regs.contains(r))
    }

    /// Compile a pure numeric function to native code (backward compatible - compiles for Int64)
    pub fn compile_int_function(
        &mut self,
        func_index: u16,
        func: &FunctionValue,
    ) -> Result<(), JitError> {
        self.compile_numeric_function(func_index, func)
    }

    /// Compile a pure numeric function to native code
    pub fn compile_numeric_function(
        &mut self,
        func_index: u16,
        func: &FunctionValue,
    ) -> Result<(), JitError> {
        // Detect the numeric type from the function's constants and instructions
        let num_type = self.detect_numeric_type(func)?;

        // Skip if already compiled for this type
        if self.is_compiled_for(func_index, num_type) {
            return Ok(());
        }

        let cl_type = num_type.cranelift_type();

        // Create signature: fn(T, T, ...) -> T where T is the detected numeric type
        // Number of parameters matches function arity
        // Use Tail calling convention if the function has tail recursion
        let has_tail_call = func.code.code.iter().any(|i| matches!(i, Instruction::TailCallSelf(_)));
        let mut sig = self.module.make_signature();
        if has_tail_call {
            sig.call_conv = cranelift_codegen::isa::CallConv::Tail;
        }
        for _ in 0..func.arity {
            sig.params.push(AbiParam::new(cl_type));
        }
        sig.returns.push(AbiParam::new(cl_type));

        // Declare function in module (needed for self-recursion)
        let func_name = format!("nos_{}_{}", num_type.suffix(), func_index);
        let func_id = self.module
            .declare_function(&func_name, Linkage::Local, &sig)
            .map_err(|e| JitError::Module(e.to_string()))?;

        self.declared_funcs.insert((func_index, num_type), func_id);

        // Build function body
        self.ctx.func.signature = sig.clone();
        self.ctx.func.name = UserFuncName::user(0, func_index as u32);

        {
            // Use a fresh builder context for each compilation to avoid stale variable declarations
            // from failed compilations (if we return Err before finalize(), the context is dirty)
            let mut builder_ctx = FunctionBuilderContext::new();
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut builder_ctx);

            // Create entry block
            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);

            // Allocate virtual registers (Cranelift Variables) for bytecode registers
            let reg_count = func.code.register_count;
            let mut regs: Vec<Variable> = Vec::with_capacity(reg_count);
            for i in 0..reg_count {
                let var = Variable::from_u32(i as u32);
                builder.declare_var(var, cl_type);
                regs.push(var);
            }

            // Initialize registers with function arguments
            // Copy block params first to avoid borrow conflict
            let block_params: Vec<_> = builder.block_params(entry_block).to_vec();
            for i in 0..func.arity {
                builder.def_var(regs[i], block_params[i]);
            }

            // Create blocks for jump targets
            let mut jump_targets: HashMap<usize, Block> = HashMap::new();
            for (ip, instr) in func.code.code.iter().enumerate() {
                match instr {
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        if !jump_targets.contains_key(&target) {
                            jump_targets.insert(target, builder.create_block());
                        }
                    }
                    Instruction::JumpIfTrue(_, offset) | Instruction::JumpIfFalse(_, offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        if !jump_targets.contains_key(&target) {
                            jump_targets.insert(target, builder.create_block());
                        }
                        let next = ip + 1;
                        if !jump_targets.contains_key(&next) {
                            jump_targets.insert(next, builder.create_block());
                        }
                    }
                    Instruction::IntTableJump(_, table_idx) => {
                        if let Some(Value::List(offsets)) = func.code.constants.get(*table_idx as usize) {
                            for offset_val in offsets.iter() {
                                if let Value::Int64(off) = offset_val {
                                    let target = (ip as i32 + *off as i32 + 1) as usize;
                                    if !jump_targets.contains_key(&target) {
                                        jump_targets.insert(target, builder.create_block());
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            // Import our own function for recursive calls
            let self_func_ref = self.module.declare_func_in_func(func_id, builder.func);

            // Import callee functions for CallDirect instructions
            let mut callee_func_refs: HashMap<u16, FuncRef> = HashMap::new();
            for instr in func.code.code.iter() {
                if let Instruction::CallDirect(_, callee_idx, _) = instr {
                    if !callee_func_refs.contains_key(callee_idx) {
                        // Get the callee's FuncId from declared_funcs
                        if let Some(&callee_func_id) = self.declared_funcs.get(&(*callee_idx, num_type)) {
                            // Non-colocated: cross-function calls must not use direct
                            // `bl` relocations (±128MB range, panics when exceeded).
                            let callee_ref = Self::declare_func_in_func_far(&self.module, callee_func_id, builder.func);
                            callee_func_refs.insert(*callee_idx, callee_ref);
                        }
                    }
                }
            }

            // Compile each instruction
            // Track which blocks have incoming branches (to detect orphan blocks from dead code)
            let mut blocks_with_incoming: std::collections::HashSet<Block> = std::collections::HashSet::new();
            let mut ip = 0;
            let mut block_terminated = false;
            while ip < func.code.code.len() {
                if let Some(&block) = jump_targets.get(&ip) {
                    if !block_terminated {
                        builder.ins().jump(block, &[]);
                        blocks_with_incoming.insert(block);
                    } else if !blocks_with_incoming.contains(&block) {
                        // Orphan block: no branches lead here, skip dead code
                        ip += 1;
                        continue;
                    }
                    builder.switch_to_block(block);
                    block_terminated = false;
                }

                // Skip dead code (code after a terminator that's not a jump target)
                if block_terminated {
                    ip += 1;
                    continue;
                }

                let instr = &func.code.code[ip];

                match instr {
                    Instruction::LoadConst(dst, idx) => {
                        // Skip if this LoadConst is followed by Throw/Panic (error path)
                        let next_is_error = func.code.code.get(ip + 1).map(|next| {
                            matches!(next, Instruction::Panic(_) | Instruction::Throw(_))
                        }).unwrap_or(false);
                        if next_is_error {
                            // Skip - will be followed by trap instruction
                            ip += 1;
                            continue;
                        }
                        let v = Self::load_const(&mut builder, &func.code.constants, *idx, num_type, cl_type)?;
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::Move(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::LoadTrue(dst) => {
                        // Bools are represented as 0/1 in the numeric type
                        let v = if num_type.is_float() {
                            if cl_type == F32 { builder.ins().f32const(1.0) } else { builder.ins().f64const(1.0) }
                        } else {
                            builder.ins().iconst(cl_type, 1)
                        };
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::LoadFalse(dst) => {
                        let v = if num_type.is_float() {
                            if cl_type == F32 { builder.ins().f32const(0.0) } else { builder.ins().f64const(0.0) }
                        } else {
                            builder.ins().iconst(cl_type, 0)
                        };
                        builder.def_var(regs[*dst as usize], v);
                    }

                    // LoadUnit - used by loops, treat as 0
                    Instruction::LoadUnit(dst) => {
                        let v = if num_type.is_float() {
                            if cl_type == F32 { builder.ins().f32const(0.0) } else { builder.ins().f64const(0.0) }
                        } else {
                            builder.ins().iconst(cl_type, 0)
                        };
                        builder.def_var(regs[*dst as usize], v);
                    }

                    // Integer arithmetic (also handles small int types)
                    Instruction::AddInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().iadd(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::SubInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().isub(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::MulInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().imul(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::DivInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = if num_type.is_unsigned() {
                            builder.ins().udiv(va, vb)
                        } else {
                            builder.ins().sdiv(va, vb)
                        };
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::ModInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = if num_type.is_unsigned() {
                            builder.ins().urem(va, vb)
                        } else {
                            builder.ins().srem(va, vb)
                        };
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NegInt(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let result = builder.ins().ineg(v);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Integer comparisons (use signed or unsigned based on type)
                    Instruction::EqInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::Equal, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::NotEqual, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cc = if num_type.is_unsigned() { IntCC::UnsignedLessThan } else { IntCC::SignedLessThan };
                        let cmp = builder.ins().icmp(cc, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cc = if num_type.is_unsigned() { IntCC::UnsignedLessThanOrEqual } else { IntCC::SignedLessThanOrEqual };
                        let cmp = builder.ins().icmp(cc, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::GtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cc = if num_type.is_unsigned() { IntCC::UnsignedGreaterThan } else { IntCC::SignedGreaterThan };
                        let cmp = builder.ins().icmp(cc, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::GeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cc = if num_type.is_unsigned() { IntCC::UnsignedGreaterThanOrEqual } else { IntCC::SignedGreaterThanOrEqual };
                        let cmp = builder.ins().icmp(cc, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Generic comparisons - in numeric functions, these are the same as typed comparisons
                    Instruction::Eq(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::Equal, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::Lt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cc = if num_type.is_unsigned() { IntCC::UnsignedLessThan } else { IntCC::SignedLessThan };
                        let cmp = builder.ins().icmp(cc, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::Le(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cc = if num_type.is_unsigned() { IntCC::UnsignedLessThanOrEqual } else { IntCC::SignedLessThanOrEqual };
                        let cmp = builder.ins().icmp(cc, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::Gt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cc = if num_type.is_unsigned() { IntCC::UnsignedGreaterThan } else { IntCC::SignedGreaterThan };
                        let cmp = builder.ins().icmp(cc, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::Ge(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cc = if num_type.is_unsigned() { IntCC::UnsignedGreaterThanOrEqual } else { IntCC::SignedGreaterThanOrEqual };
                        let cmp = builder.ins().icmp(cc, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Logical operations
                    Instruction::Not(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let zero = builder.ins().iconst(cl_type, 0);
                        let cmp = builder.ins().icmp(IntCC::Equal, v, zero);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::And(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().band(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::Or(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().bor(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Pattern matching - TestConst compares value against integer constant
                    Instruction::TestConst(dst, value, idx) => {
                        let val = builder.use_var(regs[*value as usize]);
                        let const_val = Self::load_const(&mut builder, &func.code.constants, *idx, num_type, cl_type)?;
                        let cmp = builder.ins().icmp(IntCC::Equal, val, const_val);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Float arithmetic
                    Instruction::AddFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fadd(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::SubFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fsub(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::MulFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fmul(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::DivFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fdiv(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NegFloat(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let result = builder.ins().fneg(v);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Float comparisons
                    // Note: These should NOT be reached for float-typed functions (detect_numeric_type
                    // returns NotSuitable for float functions with float comparisons). These handlers
                    // only run when the function is integer-typed but happens to contain float comparisons.
                    Instruction::EqFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::Equal, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LtFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::LessThan, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LeFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::LessThanOrEqual, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Math functions - integer
                    Instruction::AbsInt(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        if num_type.is_unsigned() {
                            // Unsigned values are always non-negative
                            builder.def_var(regs[*dst as usize], v);
                        } else {
                            // abs(x) = x >= 0 ? x : -x
                            let zero = builder.ins().iconst(cl_type, 0);
                            let neg = builder.ins().ineg(v);
                            let is_neg = builder.ins().icmp(IntCC::SignedLessThan, v, zero);
                            let result = builder.ins().select(is_neg, neg, v);
                            builder.def_var(regs[*dst as usize], result);
                        }
                    }

                    Instruction::MinInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cc = if num_type.is_unsigned() { IntCC::UnsignedLessThan } else { IntCC::SignedLessThan };
                        let cmp = builder.ins().icmp(cc, va, vb);
                        let result = builder.ins().select(cmp, va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::MaxInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cc = if num_type.is_unsigned() { IntCC::UnsignedGreaterThan } else { IntCC::SignedGreaterThan };
                        let cmp = builder.ins().icmp(cc, va, vb);
                        let result = builder.ins().select(cmp, va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Math functions - float
                    Instruction::AbsFloat(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let result = builder.ins().fabs(v);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::SqrtFloat(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let result = builder.ins().sqrt(v);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::MinFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fmin(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::MaxFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fmax(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Control flow
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        blocks_with_incoming.insert(target_block);
                        builder.ins().jump(target_block, &[]);
                        block_terminated = true;
                    }

                    Instruction::JumpIfTrue(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        blocks_with_incoming.insert(target_block);
                        blocks_with_incoming.insert(next_block);
                        // For floats, compare against zero; for ints, brif works directly
                        if num_type.is_float() {
                            let zero = if cl_type == F32 { builder.ins().f32const(0.0) } else { builder.ins().f64const(0.0) };
                            let cmp = builder.ins().fcmp(FloatCC::NotEqual, cond_val, zero);
                            builder.ins().brif(cmp, target_block, &[], next_block, &[]);
                        } else {
                            builder.ins().brif(cond_val, target_block, &[], next_block, &[]);
                        }
                        block_terminated = true;
                    }

                    Instruction::JumpIfFalse(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        blocks_with_incoming.insert(target_block);
                        blocks_with_incoming.insert(next_block);
                        if num_type.is_float() {
                            let zero = if cl_type == F32 { builder.ins().f32const(0.0) } else { builder.ins().f64const(0.0) };
                            let cmp = builder.ins().fcmp(FloatCC::NotEqual, cond_val, zero);
                            builder.ins().brif(cmp, next_block, &[], target_block, &[]);
                        } else {
                            builder.ins().brif(cond_val, next_block, &[], target_block, &[]);
                        }
                        block_terminated = true;
                    }

                    // Integer table jump (switch on consecutive values 0..n-1)
                    Instruction::IntTableJump(value_reg, table_idx) => {
                        if let Some(Value::List(offsets)) = func.code.constants.get(*table_idx as usize) {
                            let val = builder.use_var(regs[*value_reg as usize]);
                            // offsets[0] = default, offsets[1..] = case 0, 1, 2, ...
                            let default_offset = if let Value::Int64(off) = &offsets[0] { *off } else { 0 };
                            let default_target = (ip as i32 + default_offset as i32 + 1) as usize;
                            let default_block = jump_targets[&default_target];
                            blocks_with_incoming.insert(default_block);

                            let num_cases = offsets.len() - 1;
                            if num_cases == 0 {
                                // No cases, just jump to default
                                builder.ins().jump(default_block, &[]);
                            } else {
                                // Generate cascade of comparisons
                                for case_idx in 0..num_cases {
                                    if let Value::Int64(off) = &offsets[case_idx + 1] {
                                        let target = (ip as i32 + *off as i32 + 1) as usize;
                                        let target_block = jump_targets[&target];
                                        blocks_with_incoming.insert(target_block);
                                        let case_val = builder.ins().iconst(cl_type, case_idx as i64);
                                        let cmp = builder.ins().icmp(IntCC::Equal, val, case_val);
                                        if case_idx < num_cases - 1 {
                                            let next_cmp_block = builder.create_block();
                                            builder.ins().brif(cmp, target_block, &[], next_cmp_block, &[]);
                                            builder.switch_to_block(next_cmp_block);
                                        } else {
                                            // Last case: if not equal, go to default
                                            builder.ins().brif(cmp, target_block, &[], default_block, &[]);
                                        }
                                    }
                                }
                            }
                            block_terminated = true;
                        } else {
                            return Err(JitError::UnsupportedInstruction(
                                "IntTableJump with invalid constant table".to_string()
                            ));
                        }
                    }

                    Instruction::Return(src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        builder.ins().return_(&[v]);
                        block_terminated = true;
                    }

                    // Self-recursion
                    Instruction::CallSelf(dst, arg_regs) => {
                        let args: Vec<CraneliftValue> = arg_regs.iter()
                            .map(|&r| builder.use_var(regs[r as usize]))
                            .collect();
                        let call = builder.ins().call(self_func_ref, &args);
                        let result = builder.inst_results(call)[0];
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::TailCallSelf(arg_regs) => {
                        let args: Vec<CraneliftValue> = arg_regs.iter()
                            .map(|&r| builder.use_var(regs[r as usize]))
                            .collect();
                        builder.ins().return_call(self_func_ref, &args);
                        block_terminated = true;
                    }

                    // Error handling - generate trap (should never be reached in correct execution)
                    // Note: Throw is rejected in detect_numeric_type, so only Panic can reach here
                    Instruction::Panic(_) => {
                        // Use user trap code 1 (0 is reserved/invalid)
                        builder.ins().trap(cranelift_codegen::ir::TrapCode::user(1).unwrap());
                        block_terminated = true;
                    }
                    // This shouldn't happen - Throw is rejected during eligibility check
                    Instruction::Throw(_) => unreachable!("Throw should be rejected in detect_numeric_type"),

                    // Call to another JIT-compiled function
                    Instruction::CallDirect(dst, callee_idx, arg_regs) => {
                        if let Some(&callee_ref) = callee_func_refs.get(callee_idx) {
                            let args: Vec<CraneliftValue> = arg_regs.iter()
                                .map(|&r| builder.use_var(regs[r as usize]))
                                .collect();
                            let call = builder.ins().call(callee_ref, &args);
                            let result = builder.inst_results(call)[0];
                            builder.def_var(regs[*dst as usize], result);
                        } else {
                            return Err(JitError::UnsupportedInstruction(
                                format!("CallDirect to non-imported function {}", callee_idx)
                            ));
                        }
                    }

                    other => {
                        return Err(JitError::UnsupportedInstruction(format!("{:?}", other)));
                    }
                }

                ip += 1;
            }

            builder.seal_all_blocks();
            builder.finalize();
        }

        // Compile to native code
        self.module
            .define_function(func_id, &mut self.ctx)
            .map_err(|e| {
                self.module.clear_context(&mut self.ctx);
                JitError::Module(format!("Compilation error: {}", e))
            })?;
        self.module.clear_context(&mut self.ctx);

        // A function compiled with the Tail calling convention must not be called
        // through a plain host-ABI fn pointer: the Tail CC's register assignment
        // differs from the platform default on some targets (observed on
        // aarch64/Apple, where such a call returned its first argument untouched).
        // Export a host-CC wrapper that forwards to the tail-CC function with an
        // ordinary call, which Cranelift supports across calling conventions.
        let exported_func_id = if has_tail_call {
            let wrapper_name = format!("nos_{}_{}_entry", num_type.suffix(), func_index);
            let params: Vec<CraneliftType> = vec![cl_type; func.arity];
            self.define_host_entry_wrapper(func_id, &wrapper_name, &params, &[cl_type])?
        } else {
            func_id
        };

        self.module.finalize_definitions()
            .map_err(|e| JitError::Module(e.to_string()))?;

        let code_ptr = self.module.get_finalized_function(exported_func_id);

        // Cache the compiled function
        let returns_bool = self.function_returns_bool(func);
        self.cache.insert((func_index, num_type), CompiledFunction {
            code_ptr,
            func_id: exported_func_id,
            arity: func.arity,
            numeric_type: num_type,
            returns_bool,
        });

        Ok(())
    }

    /// Wrap a function compiled with the Tail calling convention in a host-CC
    /// entry point, and return the wrapper's id. A tail-CC function must not be
    /// called through a plain host-ABI fn pointer: the Tail CC's register
    /// assignment differs from the platform default on some targets (observed
    /// on aarch64/Apple, where such a call returned its first argument
    /// untouched). An ordinary call from a host-CC function to a tail-CC one is
    /// supported by Cranelift across calling conventions, so the wrapper just
    /// forwards its arguments and returns the result.
    /// Import a module function into `func` as a NON-colocated reference.
    /// A colocated reference emits a direct `bl` (Arm64Call relocation) limited
    /// to ±128MB; in long-lived processes JIT code segments can end up farther
    /// apart than that, making relocation panic. Non-colocated references go
    /// through the GOT and have no range limit. Self-references (a function
    /// calling itself) stay colocated since the target is in the same blob.
    fn declare_func_in_func_far(
        module: &JITModule,
        func_id: FuncId,
        func: &mut cranelift_codegen::ir::Function,
    ) -> FuncRef {
        use cranelift_codegen::ir::{ExtFuncData, ExternalName, UserExternalName};
        let sig = module.declarations().get_function_decl(func_id).signature.clone();
        let sigref = func.import_signature(sig);
        let name_ref = func.declare_imported_user_function(
            UserExternalName::new(0, func_id.as_u32()),
        );
        func.import_function(ExtFuncData {
            name: ExternalName::user(name_ref),
            signature: sigref,
            colocated: false,
        })
    }

    fn define_host_entry_wrapper(
        &mut self,
        inner_id: FuncId,
        wrapper_name: &str,
        params: &[CraneliftType],
        returns: &[CraneliftType],
    ) -> Result<FuncId, JitError> {
        let mut wrapper_sig = self.module.make_signature();
        for &p in params {
            wrapper_sig.params.push(AbiParam::new(p));
        }
        for &r in returns {
            wrapper_sig.returns.push(AbiParam::new(r));
        }
        let wrapper_id = self.module
            .declare_function(wrapper_name, Linkage::Local, &wrapper_sig)
            .map_err(|e| JitError::Module(e.to_string()))?;

        self.ctx.func.signature = wrapper_sig;
        self.ctx.func.name = UserFuncName::user(9, wrapper_id.as_u32());
        {
            let mut builder_ctx = FunctionBuilderContext::new();
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut builder_ctx);
            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);
            // Non-colocated reference: cross-function calls must not use direct
            // `bl` relocations (±128MB range, panics when exceeded).
            let callee_ref = Self::declare_func_in_func_far(&self.module, inner_id, builder.func);
            let args: Vec<CraneliftValue> = builder.block_params(entry_block).to_vec();
            let call = builder.ins().call(callee_ref, &args);
            let results: Vec<CraneliftValue> = builder.inst_results(call).to_vec();
            builder.ins().return_(&results);
            builder.seal_all_blocks();
            builder.finalize();
        }
        self.module
            .define_function(wrapper_id, &mut self.ctx)
            .map_err(|e| {
                self.module.clear_context(&mut self.ctx);
                JitError::Module(format!("Compilation error (tail wrapper): {}", e))
            })?;
        self.module.clear_context(&mut self.ctx);
        Ok(wrapper_id)
    }

    /// Load a constant value, returning the appropriate Cranelift value
    fn load_const(
        builder: &mut FunctionBuilder,
        constants: &[Value],
        idx: ConstIdx,
        num_type: NumericType,
        cl_type: CraneliftType,
    ) -> Result<CraneliftValue, JitError> {
        match constants.get(idx as usize) {
            Some(Value::Int64(i)) => Ok(builder.ins().iconst(cl_type, *i)),
            Some(Value::Int32(i)) => Ok(builder.ins().iconst(cl_type, *i as i64)),
            Some(Value::Int16(i)) => Ok(builder.ins().iconst(cl_type, *i as i64)),
            Some(Value::Int8(i)) => Ok(builder.ins().iconst(cl_type, *i as i64)),
            Some(Value::UInt64(u)) => Ok(builder.ins().iconst(cl_type, *u as i64)),
            Some(Value::UInt32(u)) => Ok(builder.ins().iconst(cl_type, *u as i64)),
            Some(Value::UInt16(u)) => Ok(builder.ins().iconst(cl_type, *u as i64)),
            Some(Value::UInt8(u)) => Ok(builder.ins().iconst(cl_type, *u as i64)),
            Some(Value::Float64(f)) => {
                if num_type == NumericType::Float32 {
                    Ok(builder.ins().f32const(*f as f32))
                } else {
                    Ok(builder.ins().f64const(*f))
                }
            }
            Some(Value::Float32(f)) => {
                if num_type == NumericType::Float64 {
                    Ok(builder.ins().f64const(*f as f64))
                } else {
                    Ok(builder.ins().f32const(*f))
                }
            }
            Some(Value::Bool(b)) => {
                if num_type.is_float() {
                    if cl_type == F32 {
                        Ok(builder.ins().f32const(if *b { 1.0 } else { 0.0 }))
                    } else {
                        Ok(builder.ins().f64const(if *b { 1.0 } else { 0.0 }))
                    }
                } else {
                    Ok(builder.ins().iconst(cl_type, if *b { 1 } else { 0 }))
                }
            }
            Some(other) => Err(JitError::NotSuitable(format!("non-numeric constant: {:?}", other))),
            None => Err(JitError::NotSuitable(format!("constant {} not found", idx))),
        }
    }

    /// Detect if a function is an array processing function.
    /// Array functions have the pattern: (arr, index, acc) where arr is used with Index/Length.
    /// Returns the array element type if suitable.
    fn detect_array_function(&self, func: &FunctionValue) -> Result<ArrayElementType, JitError> {
        // Must have 3 arguments: (arr, index, accumulator)
        if func.arity != 3 {
            return Err(JitError::NotSuitable(format!(
                "array function must have 3 args (arr, idx, acc), got {}", func.arity
            )));
        }

        let mut has_index = false;
        let mut has_length = false;
        let mut array_type: Option<ArrayElementType> = None;

        for instr in func.code.code.iter() {
            match instr {
                // Index instruction: dst = arr[idx]
                // First arg (reg 0) should be the array
                Instruction::Index(_, arr_reg, _) if *arr_reg == 0 => {
                    has_index = true;
                }
                // Length instruction: dst = length(arr)
                Instruction::Length(_, arr_reg) if *arr_reg == 0 => {
                    has_length = true;
                }
                // Check constants for type hints
                Instruction::LoadConst(_, idx) => {
                    if let Some(val) = func.code.constants.get(*idx as usize) {
                        match val {
                            Value::Int64(_) => {
                                if array_type.is_none() {
                                    array_type = Some(ArrayElementType::Int64);
                                }
                            }
                            Value::Float64(_) => {
                                if array_type.is_none() {
                                    array_type = Some(ArrayElementType::Float64);
                                }
                            }
                            Value::Bool(_) => {} // OK
                            _ => return Err(JitError::NotSuitable(
                                format!("non-numeric constant in array function: {:?}", val)
                            )),
                        }
                    }
                }
                // Allow these instructions
                Instruction::Move(_, _) |
                Instruction::LoadTrue(_) | Instruction::LoadFalse(_) |
                Instruction::Jump(_) |
                Instruction::JumpIfTrue(_, _) | Instruction::JumpIfFalse(_, _) |
                Instruction::Return(_) |
                Instruction::CallSelf(_, _) | Instruction::TailCallSelf(_) |
                Instruction::AddInt(_, _, _) | Instruction::SubInt(_, _, _) |
                Instruction::MulInt(_, _, _) | Instruction::NegInt(_, _) |
                Instruction::EqInt(_, _, _) | Instruction::NeInt(_, _, _) |
                Instruction::LtInt(_, _, _) | Instruction::LeInt(_, _, _) |
                Instruction::GtInt(_, _, _) | Instruction::GeInt(_, _, _) |
                Instruction::AddFloat(_, _, _) | Instruction::SubFloat(_, _, _) |
                Instruction::MulFloat(_, _, _) | Instruction::DivFloat(_, _, _) |
                Instruction::NegFloat(_, _) |
                Instruction::LtFloat(_, _, _) | Instruction::LeFloat(_, _, _) |
                Instruction::EqFloat(_, _, _) |
                Instruction::Index(_, _, _) | Instruction::Length(_, _) => {}

                other => return Err(JitError::NotSuitable(
                    format!("unsupported instruction in array function: {:?}", other)
                )),
            }
        }

        if !has_index {
            return Err(JitError::NotSuitable("no array indexing found".to_string()));
        }
        if !has_length {
            return Err(JitError::NotSuitable("no length check found".to_string()));
        }

        // Default to Int64 if no type hints
        Ok(array_type.unwrap_or(ArrayElementType::Int64))
    }

    /// Detect if a function is an array fill function (arity 2).
    /// Pattern: fillArray(arr, i) - uses IndexSet to write to arrays, with tail recursion.
    /// Returns the array element type if suitable.
    fn detect_array_fill_function(&self, func: &FunctionValue) -> Result<ArrayElementType, JitError> {
        // Must have 2 arguments: (arr, index)
        if func.arity != 2 {
            return Err(JitError::NotSuitable(format!(
                "array fill function must have 2 args (arr, idx), got {}", func.arity
            )));
        }

        let mut has_index_set = false;
        let mut has_length = false;
        let mut has_tail_call = false;
        let mut array_type: Option<ArrayElementType> = None;

        for instr in func.code.code.iter() {
            match instr {
                // IndexSet instruction: arr[idx] = val
                // First arg (reg 0) should be the array
                Instruction::IndexSet(arr_reg, _, _) if *arr_reg == 0 => {
                    has_index_set = true;
                }
                // Length instruction: dst = length(arr)
                Instruction::Length(_, arr_reg) if *arr_reg == 0 => {
                    has_length = true;
                }
                // Check for tail recursion
                Instruction::TailCallSelf(_) => {
                    has_tail_call = true;
                }
                // Check constants for type hints
                Instruction::LoadConst(_, idx) => {
                    if let Some(val) = func.code.constants.get(*idx as usize) {
                        match val {
                            Value::Int64(_) => {
                                if array_type.is_none() {
                                    array_type = Some(ArrayElementType::Int64);
                                }
                            }
                            Value::Float64(_) => {
                                if array_type.is_none() {
                                    array_type = Some(ArrayElementType::Float64);
                                }
                            }
                            Value::Bool(_) => {} // OK
                            _ => return Err(JitError::NotSuitable(
                                format!("non-numeric constant in array fill function: {:?}", val)
                            )),
                        }
                    }
                }
                // Allow these instructions
                Instruction::Move(_, _) |
                Instruction::LoadTrue(_) | Instruction::LoadFalse(_) |
                Instruction::LoadUnit(_) |
                Instruction::Jump(_) |
                Instruction::JumpIfTrue(_, _) | Instruction::JumpIfFalse(_, _) |
                Instruction::Return(_) |
                Instruction::CallSelf(_, _) | Instruction::TailCallSelf(_) |
                Instruction::AddInt(_, _, _) | Instruction::SubInt(_, _, _) |
                Instruction::MulInt(_, _, _) | Instruction::NegInt(_, _) |
                Instruction::EqInt(_, _, _) | Instruction::NeInt(_, _, _) |
                Instruction::LtInt(_, _, _) | Instruction::LeInt(_, _, _) |
                Instruction::GtInt(_, _, _) | Instruction::GeInt(_, _, _) |
                Instruction::AddFloat(_, _, _) | Instruction::SubFloat(_, _, _) |
                Instruction::MulFloat(_, _, _) | Instruction::DivFloat(_, _, _) |
                Instruction::NegFloat(_, _) |
                Instruction::LtFloat(_, _, _) | Instruction::LeFloat(_, _, _) |
                Instruction::EqFloat(_, _, _) |
                Instruction::Index(_, _, _) | Instruction::IndexSet(_, _, _) | Instruction::Length(_, _) => {}

                other => return Err(JitError::NotSuitable(
                    format!("unsupported instruction in array fill function: {:?}", other)
                )),
            }
        }

        if !has_index_set {
            return Err(JitError::NotSuitable("no array IndexSet found".to_string()));
        }
        if !has_length {
            return Err(JitError::NotSuitable("no length check found".to_string()));
        }
        if !has_tail_call {
            return Err(JitError::NotSuitable("no tail recursion found".to_string()));
        }

        // Default to Int64 if no type hints
        Ok(array_type.unwrap_or(ArrayElementType::Int64))
    }

    /// Compile an array fill function (arity 2).
    /// Transforms (arr, idx) → native fn(arr_ptr, arr_len, idx)
    pub fn compile_array_fill_function(
        &mut self,
        func_index: u16,
        func: &FunctionValue,
    ) -> Result<(), JitError> {
        let elem_type = self.detect_array_fill_function(func)?;

        if self.is_array_fill_compiled(func_index, elem_type) {
            return Ok(());
        }

        let elem_cl_type = elem_type.cranelift_type();

        // Signature: fn(arr_ptr: i64, arr_len: i64, idx: i64) -> i64 (returns unit as 0)
        // Use tail calling convention to support tail recursion
        let mut sig = self.module.make_signature();
        sig.call_conv = cranelift_codegen::isa::CallConv::Tail;
        sig.params.push(AbiParam::new(I64)); // arr_ptr
        sig.params.push(AbiParam::new(I64)); // arr_len
        sig.params.push(AbiParam::new(I64)); // idx
        sig.returns.push(AbiParam::new(I64)); // return type (unit = 0)

        let func_name = format!("nos_arr_fill_{}_{}",
            if elem_type.is_float() { "f64" } else { "i64" },
            func_index);
        let func_id = self.module
            .declare_function(&func_name, Linkage::Local, &sig)
            .map_err(|e| JitError::Module(e.to_string()))?;

        self.declared_array_funcs.insert((func_index, elem_type), func_id);

        self.ctx.func.signature = sig.clone();
        self.ctx.func.name = UserFuncName::user(2, func_index as u32);

        {
            // Use a fresh builder context for each compilation
            let mut builder_ctx = FunctionBuilderContext::new();
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut builder_ctx);

            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);

            // Get function parameters
            let params = builder.block_params(entry_block).to_vec();
            let arr_ptr_val = params[0]; // i64 pointer
            let arr_len_val = params[1]; // i64 length
            // params[2] is idx

            // Map bytecode registers to Cranelift variables
            let reg_count = func.code.register_count;
            let mut regs: Vec<Variable> = Vec::with_capacity(reg_count);

            for i in 0..reg_count {
                let var = Variable::from_u32(i as u32);
                // For Int64Array, use I64 for all registers
                let var_type = if elem_type == ArrayElementType::Int64 {
                    I64
                } else if i <= 1 {
                    I64  // ptr and idx are always i64
                } else {
                    F64
                };
                builder.declare_var(var, var_type);
                regs.push(var);
            }

            // Initialize registers from parameters
            builder.def_var(regs[0], arr_ptr_val);  // arr -> arr_ptr
            builder.def_var(regs[1], params[2]);    // idx

            // Special variable for arr_len (used by Length instruction)
            let arr_len_var = Variable::from_u32(reg_count as u32);
            builder.declare_var(arr_len_var, I64);
            builder.def_var(arr_len_var, arr_len_val);

            // Create blocks for jump targets
            let mut jump_targets: HashMap<usize, Block> = HashMap::new();
            for (ip, instr) in func.code.code.iter().enumerate() {
                match instr {
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        jump_targets.entry(target).or_insert_with(|| builder.create_block());
                    }
                    Instruction::JumpIfTrue(_, offset) | Instruction::JumpIfFalse(_, offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        jump_targets.entry(target).or_insert_with(|| builder.create_block());
                        jump_targets.entry(ip + 1).or_insert_with(|| builder.create_block());
                    }
                    _ => {}
                }
            }

            let self_func_ref = self.module.declare_func_in_func(func_id, builder.func);

            let mut ip = 0;
            let mut block_terminated = false;

            while ip < func.code.code.len() {
                if let Some(&block) = jump_targets.get(&ip) {
                    if !block_terminated {
                        builder.ins().jump(block, &[]);
                    }
                    builder.switch_to_block(block);
                    block_terminated = false;
                }

                // Skip dead code (instructions after a terminator but before a new block)
                if block_terminated {
                    ip += 1;
                    continue;
                }

                let instr = &func.code.code[ip];

                match instr {
                    Instruction::LoadConst(dst, idx) => {
                        let v = Self::load_array_const(&mut builder, &func.code.constants, *idx, elem_type, elem_cl_type)?;
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::Move(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::LoadTrue(dst) => {
                        let v = builder.ins().iconst(I64, 1);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::LoadFalse(dst) => {
                        let v = builder.ins().iconst(I64, 0);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::LoadUnit(dst) => {
                        let v = builder.ins().iconst(I64, 0);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    // Length(dst, arr_reg) - return the stored length
                    Instruction::Length(dst, _arr_reg) => {
                        let len = builder.use_var(arr_len_var);
                        builder.def_var(regs[*dst as usize], len);
                    }

                    // Index(dst, arr_reg, idx_reg) - load from memory
                    Instruction::Index(dst, _arr_reg, idx_reg) => {
                        let ptr = builder.use_var(regs[0]); // arr_ptr is in reg 0
                        let idx = builder.use_var(regs[*idx_reg as usize]);

                        // Calculate offset: ptr + idx * 8 (using immediate multiply)
                        let offset = builder.ins().imul_imm(idx, 8);
                        let addr = builder.ins().iadd(ptr, offset);

                        // Load from memory (trusted heap access)
                        let loaded = builder.ins().load(elem_cl_type, cranelift_codegen::ir::MemFlags::trusted(), addr, 0);
                        builder.def_var(regs[*dst as usize], loaded);
                    }

                    // IndexSet(arr_reg, idx_reg, val_reg) - store to memory
                    Instruction::IndexSet(_arr_reg, idx_reg, val_reg) => {
                        let ptr = builder.use_var(regs[0]); // arr_ptr is in reg 0
                        let idx = builder.use_var(regs[*idx_reg as usize]);
                        let val = builder.use_var(regs[*val_reg as usize]);

                        // Calculate offset: ptr + idx * 8 (using immediate multiply)
                        let offset = builder.ins().imul_imm(idx, 8);
                        let addr = builder.ins().iadd(ptr, offset);

                        // Store to memory (trusted heap access)
                        builder.ins().store(cranelift_codegen::ir::MemFlags::trusted(), val, addr, 0);
                    }

                    // Integer arithmetic
                    Instruction::AddInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().iadd(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::SubInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().isub(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::MulInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().imul(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NegInt(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let result = builder.ins().ineg(v);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Integer comparisons
                    Instruction::EqInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::Equal, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::NotEqual, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedLessThan, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedLessThanOrEqual, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::GtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedGreaterThan, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::GeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedGreaterThanOrEqual, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Float arithmetic
                    Instruction::AddFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fadd(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::SubFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fsub(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::MulFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fmul(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::DivFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fdiv(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NegFloat(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let result = builder.ins().fneg(v);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LtFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::LessThan, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LeFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::LessThanOrEqual, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::EqFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::Equal, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Control flow
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        builder.ins().jump(target_block, &[]);
                        block_terminated = true;
                    }

                    Instruction::JumpIfTrue(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        builder.ins().brif(cond_val, target_block, &[], next_block, &[]);
                        block_terminated = true;
                    }

                    Instruction::JumpIfFalse(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        builder.ins().brif(cond_val, next_block, &[], target_block, &[]);
                        block_terminated = true;
                    }

                    Instruction::Return(src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        builder.ins().return_(&[v]);
                        block_terminated = true;
                    }

                    // Self-recursion: pass (arr_ptr, arr_len, new_idx)
                    Instruction::CallSelf(dst, arg_regs) => {
                        // arg_regs contains [arr, idx] in bytecode
                        // We need to pass [arr_ptr, arr_len, idx] to native
                        let arr_ptr = builder.use_var(regs[0]); // arr_ptr is in reg 0
                        let arr_len = builder.use_var(arr_len_var);
                        let idx = builder.use_var(regs[arg_regs[1] as usize]);

                        let call = builder.ins().call(self_func_ref, &[arr_ptr, arr_len, idx]);
                        let result = builder.inst_results(call)[0];
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::TailCallSelf(arg_regs) => {
                        let arr_ptr = builder.use_var(regs[0]);
                        let arr_len = builder.use_var(arr_len_var);
                        let idx = builder.use_var(regs[arg_regs[1] as usize]);

                        builder.ins().return_call(self_func_ref, &[arr_ptr, arr_len, idx]);
                        block_terminated = true;
                    }

                    other => {
                        return Err(JitError::UnsupportedInstruction(format!("{:?}", other)));
                    }
                }

                ip += 1;
            }

            builder.seal_all_blocks();
            builder.finalize();
        }

        self.module
            .define_function(func_id, &mut self.ctx)
            .map_err(|e| {
                self.module.clear_context(&mut self.ctx);
                JitError::Module(format!("define_function error: {}", e))
            })?;

        self.module.clear_context(&mut self.ctx);

        // The function has the Tail calling convention (for return_call): export
        // a host-CC wrapper instead of the tail-CC function itself.
        let wrapper_name = format!("nos_arr_fill_{}_{}_entry",
            if elem_type.is_float() { "f64" } else { "i64" },
            func_index);
        let exported_func_id =
            self.define_host_entry_wrapper(func_id, &wrapper_name, &[I64, I64, I64], &[I64])?;

        self.module.finalize_definitions()
            .map_err(|e| JitError::Module(e.to_string()))?;

        let code_ptr = self.module.get_finalized_function(exported_func_id);

        self.array_fill_cache.insert((func_index, elem_type), CompiledArrayFunction {
            code_ptr,
            func_id: exported_func_id,
            extra_args: 1, // just idx (arr_ptr and arr_len are implicit)
            element_type: elem_type,
        });

        Ok(())
    }

    /// Compile an array processing function.
    /// Transforms (arr, idx, acc) → native fn(arr_ptr, arr_len, idx, acc)
    pub fn compile_array_function(
        &mut self,
        func_index: u16,
        func: &FunctionValue,
    ) -> Result<(), JitError> {
        let elem_type = self.detect_array_function(func)?;

        if self.is_array_compiled(func_index, elem_type) {
            return Ok(());
        }

        let elem_cl_type = elem_type.cranelift_type();

        // Signature: fn(arr_ptr: i64, arr_len: i64, idx: i64, acc: T) -> T
        // arr_ptr is passed as i64 (pointer), arr_len and idx are i64
        // Use tail calling convention to support tail recursion
        let mut sig = self.module.make_signature();
        sig.call_conv = cranelift_codegen::isa::CallConv::Tail;
        sig.params.push(AbiParam::new(I64)); // arr_ptr
        sig.params.push(AbiParam::new(I64)); // arr_len
        sig.params.push(AbiParam::new(I64)); // idx
        sig.params.push(AbiParam::new(elem_cl_type)); // acc
        sig.returns.push(AbiParam::new(elem_cl_type)); // return type

        let func_name = format!("nos_arr_{}_{}",
            if elem_type.is_float() { "f64" } else { "i64" },
            func_index);
        let func_id = self.module
            .declare_function(&func_name, Linkage::Local, &sig)
            .map_err(|e| JitError::Module(e.to_string()))?;

        self.declared_array_funcs.insert((func_index, elem_type), func_id);

        self.ctx.func.signature = sig.clone();
        self.ctx.func.name = UserFuncName::user(1, func_index as u32);

        {
            // Use a fresh builder context for each compilation
            let mut builder_ctx = FunctionBuilderContext::new();
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut builder_ctx);

            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);

            // Get function parameters
            let params = builder.block_params(entry_block).to_vec();
            let arr_ptr_val = params[0]; // i64 pointer
            let arr_len_val = params[1]; // i64 length
            // params[2] is idx, params[3] is acc

            // Map bytecode registers to Cranelift variables
            // For Int64Array: ALL registers are I64 (ptr, idx, values, temps)
            // This simplifies everything since all array elements are i64
            let reg_count = func.code.register_count;
            let mut regs: Vec<Variable> = Vec::with_capacity(reg_count);

            for i in 0..reg_count {
                let var = Variable::from_u32(i as u32);
                // For Int64Array, use I64 for all registers
                // For Float64Array, use I64 for ptr/idx (0, 1) and F64 for rest
                let var_type = if elem_type == ArrayElementType::Int64 {
                    I64
                } else if i <= 1 {
                    I64  // ptr and idx are always i64
                } else {
                    F64
                };
                builder.declare_var(var, var_type);
                regs.push(var);
            }

            // Initialize registers from parameters
            builder.def_var(regs[0], arr_ptr_val);  // arr -> arr_ptr
            builder.def_var(regs[1], params[2]);    // idx
            builder.def_var(regs[2], params[3]);    // acc

            // Special variable for arr_len (used by Length instruction)
            let arr_len_var = Variable::from_u32(reg_count as u32);
            builder.declare_var(arr_len_var, I64);
            builder.def_var(arr_len_var, arr_len_val);

            // Create blocks for jump targets
            let mut jump_targets: HashMap<usize, Block> = HashMap::new();
            for (ip, instr) in func.code.code.iter().enumerate() {
                match instr {
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        jump_targets.entry(target).or_insert_with(|| builder.create_block());
                    }
                    Instruction::JumpIfTrue(_, offset) | Instruction::JumpIfFalse(_, offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        jump_targets.entry(target).or_insert_with(|| builder.create_block());
                        jump_targets.entry(ip + 1).or_insert_with(|| builder.create_block());
                    }
                    _ => {}
                }
            }

            let self_func_ref = self.module.declare_func_in_func(func_id, builder.func);

            let mut ip = 0;
            let mut block_terminated = false;

            while ip < func.code.code.len() {
                if let Some(&block) = jump_targets.get(&ip) {
                    if !block_terminated {
                        builder.ins().jump(block, &[]);
                    }
                    builder.switch_to_block(block);
                    block_terminated = false;
                }

                // Skip dead code (instructions after a terminator but before a new block)
                if block_terminated {
                    ip += 1;
                    continue;
                }

                let instr = &func.code.code[ip];

                match instr {
                    Instruction::LoadConst(dst, idx) => {
                        let v = Self::load_array_const(&mut builder, &func.code.constants, *idx, elem_type, elem_cl_type)?;
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::Move(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::LoadTrue(dst) => {
                        let v = builder.ins().iconst(elem_cl_type, 1);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::LoadFalse(dst) => {
                        let v = builder.ins().iconst(elem_cl_type, 0);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    // Length(dst, arr_reg) - return the stored length
                    Instruction::Length(dst, _arr_reg) => {
                        let len = builder.use_var(arr_len_var);
                        builder.def_var(regs[*dst as usize], len);
                    }

                    // Index(dst, arr_reg, idx_reg) - load from memory
                    Instruction::Index(dst, _arr_reg, idx_reg) => {
                        let ptr = builder.use_var(regs[0]); // arr_ptr is in reg 0
                        let idx = builder.use_var(regs[*idx_reg as usize]);

                        // Calculate offset: ptr + idx * sizeof(element)
                        let elem_size = if elem_type.is_float() { 8i64 } else { 8i64 };
                        let size_val = builder.ins().iconst(I64, elem_size);
                        let offset = builder.ins().imul(idx, size_val);
                        let addr = builder.ins().iadd(ptr, offset);

                        // Load from memory (trusted heap access)
                        let mut flags = cranelift_codegen::ir::MemFlags::new();
                        flags.set_notrap();
                        flags.set_aligned();
                        let loaded = builder.ins().load(elem_cl_type, flags, addr, 0);
                        builder.def_var(regs[*dst as usize], loaded);
                    }

                    // Integer arithmetic
                    Instruction::AddInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().iadd(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::SubInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().isub(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::MulInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().imul(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NegInt(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let result = builder.ins().ineg(v);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Integer comparisons
                    Instruction::EqInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::Equal, va, vb);
                        let result = builder.ins().uextend(elem_cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::NotEqual, va, vb);
                        let result = builder.ins().uextend(elem_cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedLessThan, va, vb);
                        let result = builder.ins().uextend(elem_cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedLessThanOrEqual, va, vb);
                        let result = builder.ins().uextend(elem_cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::GtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedGreaterThan, va, vb);
                        let result = builder.ins().uextend(elem_cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::GeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedGreaterThanOrEqual, va, vb);
                        let result = builder.ins().uextend(elem_cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Float arithmetic
                    Instruction::AddFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fadd(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::SubFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fsub(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::MulFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fmul(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::DivFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fdiv(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NegFloat(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let result = builder.ins().fneg(v);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LtFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::LessThan, va, vb);
                        let result = builder.ins().uextend(elem_cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LeFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::LessThanOrEqual, va, vb);
                        let result = builder.ins().uextend(elem_cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::EqFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::Equal, va, vb);
                        let result = builder.ins().uextend(elem_cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Control flow
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        builder.ins().jump(target_block, &[]);
                        block_terminated = true;
                    }

                    Instruction::JumpIfTrue(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        builder.ins().brif(cond_val, target_block, &[], next_block, &[]);
                        block_terminated = true;
                    }

                    Instruction::JumpIfFalse(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        builder.ins().brif(cond_val, next_block, &[], target_block, &[]);
                        block_terminated = true;
                    }

                    Instruction::Return(src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        builder.ins().return_(&[v]);
                        block_terminated = true;
                    }

                    // Self-recursion: pass (arr_ptr, arr_len, new_idx, new_acc)
                    Instruction::CallSelf(dst, arg_regs) => {
                        // arg_regs contains [arr, idx, acc] in bytecode
                        // We need to pass [arr_ptr, arr_len, idx, acc] to native
                        let arr_ptr = builder.use_var(regs[0]); // arr_ptr is in reg 0
                        let arr_len = builder.use_var(arr_len_var);
                        let idx = builder.use_var(regs[arg_regs[1] as usize]);
                        let acc = builder.use_var(regs[arg_regs[2] as usize]);

                        let call = builder.ins().call(self_func_ref, &[arr_ptr, arr_len, idx, acc]);
                        let result = builder.inst_results(call)[0];
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::TailCallSelf(arg_regs) => {
                        let arr_ptr = builder.use_var(regs[0]);
                        let arr_len = builder.use_var(arr_len_var);
                        let idx = builder.use_var(regs[arg_regs[1] as usize]);
                        let acc = builder.use_var(regs[arg_regs[2] as usize]);

                        builder.ins().return_call(self_func_ref, &[arr_ptr, arr_len, idx, acc]);
                        block_terminated = true;
                    }

                    other => {
                        return Err(JitError::UnsupportedInstruction(format!("{:?}", other)));
                    }
                }

                ip += 1;
            }

            builder.seal_all_blocks();
            builder.finalize();
        }

        self.module
            .define_function(func_id, &mut self.ctx)
            .map_err(|e| JitError::Module(format!("define_function error: {}", e)))?;
        self.module.clear_context(&mut self.ctx);

        // The function has the Tail calling convention (for return_call): export
        // a host-CC wrapper instead of the tail-CC function itself.
        let wrapper_name = format!("nos_arr_{}_{}_entry",
            if elem_type.is_float() { "f64" } else { "i64" },
            func_index);
        let exported_func_id = self.define_host_entry_wrapper(
            func_id,
            &wrapper_name,
            &[I64, I64, I64, elem_cl_type],
            &[elem_cl_type],
        )?;

        self.module.finalize_definitions()
            .map_err(|e| JitError::Module(e.to_string()))?;

        let code_ptr = self.module.get_finalized_function(exported_func_id);

        self.array_cache.insert((func_index, elem_type), CompiledArrayFunction {
            code_ptr,
            func_id: exported_func_id,
            extra_args: 2, // idx and acc
            element_type: elem_type,
        });

        Ok(())
    }

    /// Load a constant for array functions
    fn load_array_const(
        builder: &mut FunctionBuilder,
        constants: &[Value],
        idx: ConstIdx,
        _elem_type: ArrayElementType,
        cl_type: CraneliftType,
    ) -> Result<CraneliftValue, JitError> {
        match constants.get(idx as usize) {
            Some(Value::Int64(i)) => Ok(builder.ins().iconst(cl_type, *i)),
            Some(Value::Float64(f)) => Ok(builder.ins().f64const(*f)),
            Some(Value::Bool(b)) => Ok(builder.ins().iconst(cl_type, if *b { 1 } else { 0 })),
            Some(other) => Err(JitError::NotSuitable(format!("non-numeric constant: {:?}", other))),
            None => Err(JitError::NotSuitable(format!("constant {} not found", idx))),
        }
    }

    /// Detect if a function is a loop-based array function.
    /// These functions have arity == 1, take an array, use loops (Jump with negative offset),
    /// and use Index/Length operations.
    fn detect_loop_array_function(&self, func: &FunctionValue) -> Result<ArrayElementType, JitError> {
        // Must have exactly 1 argument (the array)
        if func.arity != 1 {
            return Err(JitError::NotSuitable(format!(
                "loop array function must have 1 arg, got {}", func.arity
            )));
        }

        let mut has_array_access = false; // Index or IndexSet
        let mut has_length = false;
        let mut has_loop = false;
        let mut array_type: Option<ArrayElementType> = None;

        for (_ip, instr) in func.code.code.iter().enumerate() {
            match instr {
                // Index instruction: dst = arr[idx]
                // First arg (reg 0) should be the array
                Instruction::Index(_, arr_reg, _) if *arr_reg == 0 => {
                    has_array_access = true;
                }
                // IndexSet instruction: arr[idx] = val
                Instruction::IndexSet(arr_reg, _, _) if *arr_reg == 0 => {
                    has_array_access = true;
                }
                // Length instruction: dst = length(arr)
                Instruction::Length(_, arr_reg) if *arr_reg == 0 => {
                    has_length = true;
                }
                // Check for backward jumps (loops)
                Instruction::Jump(offset) if *offset < 0 => {
                    has_loop = true;
                }
                // Check constants for type hints
                Instruction::LoadConst(_, idx) => {
                    if let Some(val) = func.code.constants.get(*idx as usize) {
                        match val {
                            Value::Int64(_) => {
                                if array_type.is_none() {
                                    array_type = Some(ArrayElementType::Int64);
                                }
                            }
                            Value::Float64(_) => {
                                if array_type.is_none() {
                                    array_type = Some(ArrayElementType::Float64);
                                }
                            }
                            Value::Bool(_) => {} // OK
                            _ => return Err(JitError::NotSuitable(
                                format!("non-numeric constant in loop array function: {:?}", val)
                            )),
                        }
                    }
                }
                // Allow these instructions
                Instruction::Move(_, _) |
                Instruction::LoadTrue(_) | Instruction::LoadFalse(_) |
                Instruction::LoadUnit(_) |
                Instruction::Jump(_) |
                Instruction::JumpIfTrue(_, _) | Instruction::JumpIfFalse(_, _) |
                Instruction::Return(_) |
                Instruction::AddInt(_, _, _) | Instruction::SubInt(_, _, _) |
                Instruction::MulInt(_, _, _) | Instruction::NegInt(_, _) |
                Instruction::EqInt(_, _, _) | Instruction::NeInt(_, _, _) |
                Instruction::LtInt(_, _, _) | Instruction::LeInt(_, _, _) |
                Instruction::GtInt(_, _, _) | Instruction::GeInt(_, _, _) |
                Instruction::AddFloat(_, _, _) | Instruction::SubFloat(_, _, _) |
                Instruction::MulFloat(_, _, _) | Instruction::DivFloat(_, _, _) |
                Instruction::NegFloat(_, _) |
                Instruction::LtFloat(_, _, _) | Instruction::LeFloat(_, _, _) |
                Instruction::EqFloat(_, _, _) |
                Instruction::Index(_, _, _) | Instruction::IndexSet(_, _, _) |
                Instruction::Length(_, _) => {}

                other => return Err(JitError::NotSuitable(
                    format!("unsupported instruction in loop array function: {:?}", other)
                )),
            }
        }

        if !has_array_access {
            return Err(JitError::NotSuitable("no array access found".to_string()));
        }
        if !has_length {
            return Err(JitError::NotSuitable("no length check found".to_string()));
        }
        if !has_loop {
            return Err(JitError::NotSuitable("no loop found".to_string()));
        }

        // Default to Int64 if no type hints
        Ok(array_type.unwrap_or(ArrayElementType::Int64))
    }

    /// Detect if a function is a list sum pattern:
    /// sumPat([]) = 0
    /// sumPat([x | xs]) = x + sumPat(xs)
    ///
    /// The bytecode pattern we're looking for:
    /// - TestNilInt64: check if list is empty
    /// - LoadConst (0): return 0 for empty case
    /// - DeconsInt64: get head and tail
    /// - TailCallSelf: recursive call on tail
    /// - AddInt: add head to result
    fn detect_list_sum_function(&self, func: &FunctionValue) -> Result<(), JitError> {
        // Must have exactly 1 argument (the list)
        if func.arity != 1 {
            return Err(JitError::NotSuitable(format!(
                "list sum function must have 1 arg, got {}", func.arity
            )));
        }

        let mut has_test_nil = false;
        let mut head_regs: std::collections::HashSet<u8> = std::collections::HashSet::new();
        let mut has_recursion = false;  // Either tail or non-tail (sum is associative)
        let mut adds_head = false;  // Verify AddInt uses the head element, not a constant
        let mut has_zero_const = false;

        // First pass: collect head registers and their aliases
        for instr in func.code.code.iter() {
            match instr {
                // Track the head register from Decons or ListSwitch
                Instruction::DeconsInt64(head, _, _) | Instruction::Decons(head, _, _) => {
                    head_regs.insert(*head);
                }
                // ListSwitch also extracts head (second param is head_dst)
                Instruction::ListSwitch(_, head, _, _) => {
                    head_regs.insert(*head);
                }
                // Track register copies/aliases
                Instruction::Move(dst, src) => {
                    if head_regs.contains(src) {
                        head_regs.insert(*dst);
                    }
                }
                _ => {}
            }
        }

        // Second pass: check the pattern
        for instr in func.code.code.iter() {
            match instr {
                // Accept both generic (TestNil/Decons) and specialized (TestNilInt64/DeconsInt64)
                // Compiler emits generic, runtime specializes to Int64List if all elements are i64
                Instruction::TestNilInt64(_, _) | Instruction::TestNil(_, _) => {
                    has_test_nil = true;
                }
                // ListSwitch combines TestNil + Decons into one instruction
                Instruction::ListSwitch(_, _, _, _) => {
                    has_test_nil = true;
                    // head_regs already collected in first pass
                }
                // Already processed Decons in first pass
                Instruction::DeconsInt64(_, _, _) | Instruction::Decons(_, _, _) => {}
                // Accept both tail-recursive and non-tail-recursive sum
                // Since sum is associative, x + sum(xs) == sum(xs) + x
                Instruction::TailCallSelf(_) | Instruction::CallSelf(_, _) => {
                    has_recursion = true;
                }
                // Verify that AddInt uses the head element (or an alias), not just any constant
                // This distinguishes sum([x|xs]) = x + sum(xs) from count([_|xs]) = 1 + count(xs)
                Instruction::AddInt(_, a, b) => {
                    if head_regs.contains(a) || head_regs.contains(b) {
                        adds_head = true;
                    }
                }
                Instruction::LoadConst(_, idx) => {
                    if let Some(Value::Int64(0)) = func.code.constants.get(*idx as usize) {
                        has_zero_const = true;
                    }
                }
                // Allow these instructions
                Instruction::Move(_, _) |
                Instruction::LoadTrue(_) | Instruction::LoadFalse(_) |
                Instruction::LoadUnit(_) |
                Instruction::Jump(_) |
                Instruction::JumpIfTrue(_, _) | Instruction::JumpIfFalse(_, _) |
                Instruction::Return(_) |
                Instruction::SubInt(_, _, _) | Instruction::MulInt(_, _, _) |
                Instruction::NegInt(_, _) |
                Instruction::EqInt(_, _, _) | Instruction::NeInt(_, _, _) |
                Instruction::LtInt(_, _, _) | Instruction::LeInt(_, _, _) |
                Instruction::GtInt(_, _, _) | Instruction::GeInt(_, _, _) |
                Instruction::Length(_, _) |
                Instruction::And(_, _, _) | Instruction::Or(_, _, _) | Instruction::Not(_, _) |
                Instruction::Throw(_) => {}

                other => return Err(JitError::NotSuitable(
                    format!("unsupported instruction in list sum function: {:?}", other)
                )),
            }
        }

        if !has_test_nil {
            return Err(JitError::NotSuitable("no TestNil/TestNilInt64 found".to_string()));
        }
        if head_regs.is_empty() {
            return Err(JitError::NotSuitable("no Decons/DeconsInt64 found".to_string()));
        }
        if !has_recursion {
            return Err(JitError::NotSuitable("no recursion found".to_string()));
        }
        // Must add the HEAD element (not a constant like 1)
        // This distinguishes sum([x|xs]) = x + sum(xs) from count([_|xs]) = 1 + count(xs)
        if !adds_head {
            return Err(JitError::NotSuitable("AddInt does not use head element".to_string()));
        }
        if !has_zero_const {
            return Err(JitError::NotSuitable("no zero constant found for base case".to_string()));
        }

        Ok(())
    }

    /// Compile a list sum function.
    /// Takes (list) in bytecode → native fn(data_ptr, len) -> i64
    /// The caller is responsible for copying Int64List data to a contiguous buffer.
    pub fn compile_list_sum_function(
        &mut self,
        func_index: u16,
        func: &FunctionValue,
    ) -> Result<(), JitError> {
        self.detect_list_sum_function(func)?;

        if self.is_list_sum_compiled(func_index) {
            return Ok(());
        }

        // Signature: fn(data_ptr: i64, len: i64, yield_flag_ptr: i64) -> i64
        let mut sig = self.module.make_signature();
        sig.params.push(AbiParam::new(I64)); // data_ptr
        sig.params.push(AbiParam::new(I64)); // len
        sig.params.push(AbiParam::new(I64)); // yield_flag_ptr (pointer to AtomicBool)
        sig.returns.push(AbiParam::new(I64)); // sum result (or i64::MIN if yielded)

        let func_name = format!("nos_list_sum_{}", func_index);
        let func_id = self.module
            .declare_function(&func_name, Linkage::Local, &sig)
            .map_err(|e| JitError::Module(e.to_string()))?;

        self.declared_list_sum_funcs.insert(func_index, func_id);

        self.ctx.func.signature = sig.clone();
        self.ctx.func.name = UserFuncName::user(4, func_index as u32);

        {
            // Use a fresh builder context for each compilation
            let mut builder_ctx = FunctionBuilderContext::new();
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut builder_ctx);

            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);

            // Get function parameters
            let params = builder.block_params(entry_block).to_vec();
            let data_ptr = params[0]; // pointer to i64 array
            let len = params[1];      // number of elements
            let yield_flag_ptr = params[2]; // pointer to yield flag

            // Create variables for loop
            let idx_var = Variable::from_u32(0);
            let sum_var = Variable::from_u32(1);
            builder.declare_var(idx_var, I64);
            builder.declare_var(sum_var, I64);

            // Initialize: idx = 0, sum = 0
            let zero = builder.ins().iconst(I64, 0);
            builder.def_var(idx_var, zero);
            builder.def_var(sum_var, zero);

            // Create blocks for loop
            let loop_header = builder.create_block();
            let loop_body = builder.create_block();
            let loop_exit = builder.create_block();
            let yield_exit = builder.create_block(); // Safepoint exit block

            builder.ins().jump(loop_header, &[]);

            // Loop header: check if idx < len
            builder.switch_to_block(loop_header);
            let idx = builder.use_var(idx_var);
            let cmp = builder.ins().icmp(IntCC::SignedLessThan, idx, len);
            builder.ins().brif(cmp, loop_body, &[], loop_exit, &[]);

            // Loop body: sum += data[idx]; idx++
            builder.switch_to_block(loop_body);
            let idx = builder.use_var(idx_var);
            let sum = builder.use_var(sum_var);

            // Load data[idx] - compute offset: data_ptr + idx * 8
            let offset = builder.ins().imul_imm(idx, 8); // 8 bytes per i64
            let elem_ptr = builder.ins().iadd(data_ptr, offset);
            let elem = builder.ins().load(I64, cranelift_codegen::ir::MemFlags::trusted(), elem_ptr, 0);

            // sum += elem
            let new_sum = builder.ins().iadd(sum, elem);
            builder.def_var(sum_var, new_sum);

            // idx++ (using immediate add for efficiency)
            let new_idx = builder.ins().iadd_imm(idx, 1);
            builder.def_var(idx_var, new_idx);

            // Safepoint check: load yield flag and check if set
            // The yield flag is an AtomicBool (1 byte) - load it and check
            let yield_flag = builder.ins().load(
                cranelift_codegen::ir::types::I8,
                cranelift_codegen::ir::MemFlags::trusted(),
                yield_flag_ptr,
                0
            );
            let yield_flag_i64 = builder.ins().uextend(I64, yield_flag);
            let should_yield = builder.ins().icmp_imm(IntCC::NotEqual, yield_flag_i64, 0);
            builder.ins().brif(should_yield, yield_exit, &[], loop_header, &[]);

            // Loop exit: return sum
            builder.switch_to_block(loop_exit);
            let final_sum = builder.use_var(sum_var);
            builder.ins().return_(&[final_sum]);

            // Yield exit: return sentinel value (i64::MIN)
            builder.switch_to_block(yield_exit);
            let sentinel = builder.ins().iconst(I64, i64::MIN);
            builder.ins().return_(&[sentinel]);

            builder.seal_all_blocks();
            builder.finalize();
        }

        // Compile and get code pointer
        self.module.define_function(func_id, &mut self.ctx)
            .map_err(|e| JitError::Module(e.to_string()))?;
        self.module.clear_context(&mut self.ctx);
        self.module.finalize_definitions()
            .map_err(|e| JitError::Module(e.to_string()))?;

        let code_ptr = self.module.get_finalized_function(func_id);

        // Cache the compiled function
        self.list_sum_cache.insert(func_index, CompiledListSumFunction {
            code_ptr,
            func_id,
        });

        Ok(())
    }

    /// Detect a tail-recursive list sum function pattern:
    /// sumTR([], acc) = acc
    /// sumTR([x | xs], acc) = sumTR(xs, acc + x)
    fn detect_list_sum_tr_function(&self, func: &FunctionValue) -> Result<(), JitError> {
        // Must have exactly 2 arguments: list and accumulator
        if func.arity != 2 {
            return Err(JitError::NotSuitable(format!(
                "tail-recursive list sum function must have 2 args (list, acc), got {}", func.arity
            )));
        }

        let mut has_test_nil = false;
        let mut head_regs: std::collections::HashSet<u8> = std::collections::HashSet::new();
        let mut has_tail_call = false;
        let mut adds_head = false;

        // First pass: collect head registers from Decons or ListSwitch
        for instr in func.code.code.iter() {
            match instr {
                Instruction::DeconsInt64(head, _, _) | Instruction::Decons(head, _, _) => {
                    head_regs.insert(*head);
                }
                // ListSwitch also extracts head (second param is head_dst)
                Instruction::ListSwitch(_, head, _, _) => {
                    head_regs.insert(*head);
                }
                Instruction::Move(dst, src) => {
                    if head_regs.contains(src) {
                        head_regs.insert(*dst);
                    }
                }
                _ => {}
            }
        }

        // Second pass: check the pattern
        for instr in func.code.code.iter() {
            match instr {
                Instruction::TestNilInt64(_, _) | Instruction::TestNil(_, _) => {
                    has_test_nil = true;
                }
                // ListSwitch combines TestNil + Decons into one instruction
                Instruction::ListSwitch(_, _, _, _) => {
                    has_test_nil = true;
                }
                Instruction::DeconsInt64(_, _, _) | Instruction::Decons(_, _, _) => {}
                // Must be tail-recursive
                Instruction::TailCallSelf(_) => {
                    has_tail_call = true;
                }
                // Verify that AddInt uses the head element
                Instruction::AddInt(_, a, b) => {
                    if head_regs.contains(a) || head_regs.contains(b) {
                        adds_head = true;
                    }
                }
                // Allow these instructions
                Instruction::Move(_, _) |
                Instruction::LoadConst(_, _) |
                Instruction::LoadTrue(_) | Instruction::LoadFalse(_) |
                Instruction::LoadUnit(_) |
                Instruction::Jump(_) |
                Instruction::JumpIfTrue(_, _) | Instruction::JumpIfFalse(_, _) |
                Instruction::Return(_) |
                Instruction::SubInt(_, _, _) | Instruction::MulInt(_, _, _) |
                Instruction::NegInt(_, _) |
                Instruction::EqInt(_, _, _) | Instruction::NeInt(_, _, _) |
                Instruction::LtInt(_, _, _) | Instruction::LeInt(_, _, _) |
                Instruction::GtInt(_, _, _) | Instruction::GeInt(_, _, _) |
                Instruction::And(_, _, _) | Instruction::Or(_, _, _) | Instruction::Not(_, _) |
                Instruction::Length(_, _) |
                Instruction::Throw(_) => {}

                other => return Err(JitError::NotSuitable(
                    format!("unsupported instruction in tail-recursive list sum: {:?}", other)
                )),
            }
        }

        if !has_test_nil {
            return Err(JitError::NotSuitable("no TestNil/TestNilInt64 found".to_string()));
        }
        if head_regs.is_empty() {
            return Err(JitError::NotSuitable("no Decons/DeconsInt64 found".to_string()));
        }
        if !has_tail_call {
            return Err(JitError::NotSuitable("no TailCallSelf found (must be tail-recursive)".to_string()));
        }
        if !adds_head {
            return Err(JitError::NotSuitable("AddInt does not use head element".to_string()));
        }

        Ok(())
    }

    /// Compile a tail-recursive list sum function.
    /// sumTR(list, acc) → native fn(data_ptr, len, acc) -> i64
    pub fn compile_list_sum_tr_function(
        &mut self,
        func_index: u16,
        func: &FunctionValue,
    ) -> Result<(), JitError> {
        self.detect_list_sum_tr_function(func)?;

        if self.is_list_sum_tr_compiled(func_index) {
            return Ok(());
        }

        // Signature: fn(data_ptr: i64, len: i64, acc: i64, yield_flag_ptr: i64) -> i64
        let mut sig = self.module.make_signature();
        sig.params.push(AbiParam::new(I64)); // data_ptr
        sig.params.push(AbiParam::new(I64)); // len
        sig.params.push(AbiParam::new(I64)); // initial accumulator
        sig.params.push(AbiParam::new(I64)); // yield_flag_ptr
        sig.returns.push(AbiParam::new(I64)); // sum result (or i64::MIN if yielded)

        let func_name = format!("nos_list_sum_tr_{}", func_index);
        let func_id = self.module
            .declare_function(&func_name, Linkage::Local, &sig)
            .map_err(|e| JitError::Module(e.to_string()))?;

        self.ctx.func.signature = sig.clone();
        self.ctx.func.name = UserFuncName::user(5, func_index as u32);

        {
            // Use a fresh builder context for each compilation
            let mut builder_ctx = FunctionBuilderContext::new();
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut builder_ctx);

            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);

            // Get function parameters
            let params = builder.block_params(entry_block).to_vec();
            let data_ptr = params[0]; // pointer to i64 array
            let len = params[1];      // number of elements
            let initial_acc = params[2]; // initial accumulator
            let yield_flag_ptr = params[3]; // pointer to yield flag

            // Create variables for loop
            let idx_var = Variable::from_u32(0);
            let sum_var = Variable::from_u32(1);
            builder.declare_var(idx_var, I64);
            builder.declare_var(sum_var, I64);

            // Initialize: idx = 0, sum = initial_acc
            let zero = builder.ins().iconst(I64, 0);
            builder.def_var(idx_var, zero);
            builder.def_var(sum_var, initial_acc);

            // Create blocks for loop
            let loop_header = builder.create_block();
            let loop_body = builder.create_block();
            let loop_exit = builder.create_block();
            let yield_exit = builder.create_block(); // Safepoint exit block

            builder.ins().jump(loop_header, &[]);

            // Loop header: check if idx < len
            builder.switch_to_block(loop_header);
            let idx = builder.use_var(idx_var);
            let cmp = builder.ins().icmp(IntCC::SignedLessThan, idx, len);
            builder.ins().brif(cmp, loop_body, &[], loop_exit, &[]);

            // Loop body: sum += data[idx]; idx++
            builder.switch_to_block(loop_body);
            let idx = builder.use_var(idx_var);
            let sum = builder.use_var(sum_var);

            // Load data[idx] - compute offset: data_ptr + idx * 8
            let offset = builder.ins().imul_imm(idx, 8); // 8 bytes per i64
            let elem_ptr = builder.ins().iadd(data_ptr, offset);
            let elem = builder.ins().load(I64, cranelift_codegen::ir::MemFlags::trusted(), elem_ptr, 0);

            // sum += elem
            let new_sum = builder.ins().iadd(sum, elem);
            builder.def_var(sum_var, new_sum);

            // idx++ (using immediate add for efficiency)
            let new_idx = builder.ins().iadd_imm(idx, 1);
            builder.def_var(idx_var, new_idx);

            // Safepoint check: load yield flag and check if set
            let yield_flag = builder.ins().load(
                cranelift_codegen::ir::types::I8,
                cranelift_codegen::ir::MemFlags::trusted(),
                yield_flag_ptr,
                0
            );
            let yield_flag_i64 = builder.ins().uextend(I64, yield_flag);
            let should_yield = builder.ins().icmp_imm(IntCC::NotEqual, yield_flag_i64, 0);
            builder.ins().brif(should_yield, yield_exit, &[], loop_header, &[]);

            // Loop exit: return sum
            builder.switch_to_block(loop_exit);
            let final_sum = builder.use_var(sum_var);
            builder.ins().return_(&[final_sum]);

            // Yield exit: return sentinel value (i64::MIN)
            builder.switch_to_block(yield_exit);
            let sentinel = builder.ins().iconst(I64, i64::MIN);
            builder.ins().return_(&[sentinel]);

            builder.seal_all_blocks();
            builder.finalize();
        }

        // Compile and get code pointer
        self.module.define_function(func_id, &mut self.ctx)
            .map_err(|e| JitError::Module(e.to_string()))?;
        self.module.clear_context(&mut self.ctx);
        self.module.finalize_definitions()
            .map_err(|e| JitError::Module(e.to_string()))?;

        let code_ptr = self.module.get_finalized_function(func_id);

        // Cache the compiled function
        self.list_sum_tr_cache.insert(func_index, CompiledListSumTrFunction {
            code_ptr,
            func_id,
        });

        Ok(())
    }

    /// Compile a loop-based array processing function.
    /// Takes (arr) in bytecode → native fn(arr_ptr, arr_len, yield_flag_ptr) -> result
    pub fn compile_loop_array_function(
        &mut self,
        func_index: u16,
        func: &FunctionValue,
    ) -> Result<(), JitError> {
        let elem_type = self.detect_loop_array_function(func)?;

        if self.is_loop_array_compiled(func_index, elem_type) {
            return Ok(());
        }

        let elem_cl_type = elem_type.cranelift_type();

        // Signature: fn(arr_ptr: i64, arr_len: i64, yield_flag_ptr: i64) -> T
        let mut sig = self.module.make_signature();
        sig.params.push(AbiParam::new(I64)); // arr_ptr
        sig.params.push(AbiParam::new(I64)); // arr_len
        sig.params.push(AbiParam::new(I64)); // yield_flag_ptr
        sig.returns.push(AbiParam::new(elem_cl_type)); // return type (or i64::MIN if yielded)

        let func_name = format!("nos_loop_arr_{}_{}",
            if elem_type.is_float() { "f64" } else { "i64" },
            func_index);
        let func_id = self.module
            .declare_function(&func_name, Linkage::Local, &sig)
            .map_err(|e| JitError::Module(e.to_string()))?;

        self.ctx.func.signature = sig.clone();
        self.ctx.func.name = UserFuncName::user(2, func_index as u32);

        {
            // Use a fresh builder context for each compilation
            let mut builder_ctx = FunctionBuilderContext::new();
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut builder_ctx);

            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);

            // Get function parameters
            let params = builder.block_params(entry_block).to_vec();
            let arr_ptr_val = params[0]; // i64 pointer
            let arr_len_val = params[1]; // i64 length
            let yield_flag_ptr = params[2]; // pointer to yield flag

            // Map bytecode registers to Cranelift variables
            // reg 0 = arr (will hold arr_ptr)
            // Other registers are local variables (all i64 for Int64Array)
            let reg_count = func.code.register_count;
            let mut regs: Vec<Variable> = Vec::with_capacity(reg_count);

            for i in 0..reg_count {
                let var = Variable::from_u32(i as u32);
                // Use I64 for all registers (array ptr, indices, values)
                let var_type = if elem_type == ArrayElementType::Int64 {
                    I64
                } else if i == 0 {
                    I64  // arr_ptr is always i64
                } else {
                    elem_cl_type
                };
                builder.declare_var(var, var_type);
                regs.push(var);
            }

            // Initialize reg 0 with arr_ptr
            builder.def_var(regs[0], arr_ptr_val);

            // Special variable for arr_len (used by Length instruction)
            let arr_len_var = Variable::from_u32(reg_count as u32);
            builder.declare_var(arr_len_var, I64);
            builder.def_var(arr_len_var, arr_len_val);

            // Create blocks for jump targets
            let mut jump_targets: HashMap<usize, Block> = HashMap::new();
            for (ip, instr) in func.code.code.iter().enumerate() {
                match instr {
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        jump_targets.entry(target).or_insert_with(|| builder.create_block());
                    }
                    Instruction::JumpIfTrue(_, offset) | Instruction::JumpIfFalse(_, offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        jump_targets.entry(target).or_insert_with(|| builder.create_block());
                        jump_targets.entry(ip + 1).or_insert_with(|| builder.create_block());
                    }
                    _ => {}
                }
            }

            // Create yield exit block for safepoint early returns
            let yield_exit_block = builder.create_block();

            let mut ip = 0;
            let mut block_terminated = false;

            while ip < func.code.code.len() {
                if let Some(&block) = jump_targets.get(&ip) {
                    if !block_terminated {
                        builder.ins().jump(block, &[]);
                    }
                    builder.switch_to_block(block);
                    block_terminated = false;
                }

                let instr = &func.code.code[ip];

                match instr {
                    Instruction::LoadConst(dst, idx) => {
                        let v = Self::load_array_const(&mut builder, &func.code.constants, *idx, elem_type, I64)?;
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::Move(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::LoadTrue(dst) => {
                        let v = builder.ins().iconst(I64, 1);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::LoadFalse(dst) => {
                        let v = builder.ins().iconst(I64, 0);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::LoadUnit(dst) => {
                        let v = builder.ins().iconst(I64, 0);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    // Length(dst, arr_reg) - return the stored length
                    Instruction::Length(dst, _arr_reg) => {
                        let len = builder.use_var(arr_len_var);
                        builder.def_var(regs[*dst as usize], len);
                    }

                    // Index(dst, arr_reg, idx_reg) - load from memory
                    Instruction::Index(dst, _arr_reg, idx_reg) => {
                        let ptr = builder.use_var(regs[0]); // arr_ptr is in reg 0
                        let idx = builder.use_var(regs[*idx_reg as usize]);

                        // Calculate offset: ptr + idx * 8 (using shift for efficiency)
                        // ishl by 3 = multiply by 8
                        let shift_amt = builder.ins().iconst(I64, 3);
                        let offset = builder.ins().ishl(idx, shift_amt);
                        let addr = builder.ins().iadd(ptr, offset);

                        // Load from memory
                        let mut flags = cranelift_codegen::ir::MemFlags::new();
                        flags.set_notrap();
                        flags.set_aligned();
                        let loaded = builder.ins().load(elem_cl_type, flags, addr, 0);
                        builder.def_var(regs[*dst as usize], loaded);
                    }

                    // IndexSet(arr_reg, idx_reg, val_reg) - store to memory
                    Instruction::IndexSet(_arr_reg, idx_reg, val_reg) => {
                        let ptr = builder.use_var(regs[0]); // arr_ptr is in reg 0
                        let idx = builder.use_var(regs[*idx_reg as usize]);
                        let val = builder.use_var(regs[*val_reg as usize]);

                        // Calculate offset: ptr + idx * 8 (using shift for efficiency)
                        let shift_amt = builder.ins().iconst(I64, 3);
                        let offset = builder.ins().ishl(idx, shift_amt);
                        let addr = builder.ins().iadd(ptr, offset);

                        // Store to memory
                        let mut flags = cranelift_codegen::ir::MemFlags::new();
                        flags.set_notrap();
                        flags.set_aligned();
                        builder.ins().store(flags, val, addr, 0);
                    }

                    // Integer arithmetic
                    Instruction::AddInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().iadd(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::SubInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().isub(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::MulInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().imul(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NegInt(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let result = builder.ins().ineg(v);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Integer comparisons
                    Instruction::EqInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::Equal, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::NotEqual, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedLessThan, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedLessThanOrEqual, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::GtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedGreaterThan, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::GeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedGreaterThanOrEqual, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Float arithmetic
                    Instruction::AddFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fadd(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::SubFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fsub(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::MulFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fmul(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::DivFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().fdiv(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::NegFloat(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let result = builder.ins().fneg(v);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LtFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::LessThan, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LeFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::LessThanOrEqual, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::EqFloat(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().fcmp(FloatCC::Equal, va, vb);
                        let result = builder.ins().uextend(I64, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Control flow
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];

                        // Check for backward jump (loop back-edge) - insert safepoint
                        if *offset < 0 {
                            // Safepoint check: load yield flag and check if set
                            let yield_flag = builder.ins().load(
                                cranelift_codegen::ir::types::I8,
                                cranelift_codegen::ir::MemFlags::trusted(),
                                yield_flag_ptr,
                                0
                            );
                            let yield_flag_i64 = builder.ins().uextend(I64, yield_flag);
                            let should_yield = builder.ins().icmp_imm(IntCC::NotEqual, yield_flag_i64, 0);
                            builder.ins().brif(should_yield, yield_exit_block, &[], target_block, &[]);
                        } else {
                            builder.ins().jump(target_block, &[]);
                        }
                        block_terminated = true;
                    }

                    Instruction::JumpIfTrue(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        builder.ins().brif(cond_val, target_block, &[], next_block, &[]);
                        block_terminated = true;
                    }

                    Instruction::JumpIfFalse(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        builder.ins().brif(cond_val, next_block, &[], target_block, &[]);
                        block_terminated = true;
                    }

                    Instruction::Return(src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        builder.ins().return_(&[v]);
                        block_terminated = true;
                    }

                    other => {
                        return Err(JitError::UnsupportedInstruction(format!("{:?}", other)));
                    }
                }

                ip += 1;
            }

            // Define yield exit block: return sentinel value (i64::MIN)
            builder.switch_to_block(yield_exit_block);
            let sentinel = builder.ins().iconst(I64, i64::MIN);
            builder.ins().return_(&[sentinel]);

            builder.seal_all_blocks();
            builder.finalize();
        }

        self.module
            .define_function(func_id, &mut self.ctx)
            .map_err(|e| JitError::Module(format!("define_function error: {}", e)))?;

        self.module.finalize_definitions()
            .map_err(|e| JitError::Module(e.to_string()))?;

        let code_ptr = self.module.get_finalized_function(func_id);

        self.loop_array_cache.insert((func_index, elem_type), CompiledLoopArrayFunction {
            code_ptr,
            func_id,
            element_type: elem_type,
        });

        self.module.clear_context(&mut self.ctx);

        Ok(())
    }

    /// Get JIT statistics
    /// Detect if a function is a numeric tuple function.
    /// These are functions that use MakeTuple, GetTupleField, or DestructurePair
    /// alongside integer arithmetic. Returns the tuple arity (2 or 3).
    fn detect_tuple_function(&self, func: &FunctionValue) -> Result<usize, JitError> {
        if func.arity > 4 {
            return Err(JitError::NotSuitable("arity > 4".to_string()));
        }
        if func.code.code.is_empty() {
            return Err(JitError::NotSuitable("empty function".to_string()));
        }

        let mut has_tuple_op = false;
        let mut max_tuple_arity: usize = 0;
        let code = &func.code.code;

        for (i, instr) in code.iter().enumerate() {
            match instr {
                // Tuple operations
                Instruction::MakeTuple(_, regs) => {
                    has_tuple_op = true;
                    max_tuple_arity = max_tuple_arity.max(regs.len());
                }
                Instruction::GetTupleField(_, _, _) => {
                    has_tuple_op = true;
                }
                // GetField with numeric field name (e.g., ".0", ".1") on tuples
                Instruction::GetField(_, _, idx) => {
                    if let Some(val) = func.code.constants.get(*idx as usize) {
                        if let Value::String(s) = val {
                            if let Ok(field_idx) = s.parse::<usize>() {
                                has_tuple_op = true;
                                max_tuple_arity = max_tuple_arity.max(field_idx + 1);
                            } else {
                                return Err(JitError::NotSuitable(
                                    format!("GetField with non-numeric field: {}", s)
                                ));
                            }
                        } else {
                            return Err(JitError::NotSuitable(
                                format!("GetField with non-string constant: {:?}", val)
                            ));
                        }
                    }
                }
                // GetFieldByIdx on tuples (compile-time resolved index)
                Instruction::GetFieldByIdx(_, _, field_idx) => {
                    has_tuple_op = true;
                    max_tuple_arity = max_tuple_arity.max(*field_idx as usize + 1);
                }
                Instruction::DestructurePair(_, _, _) => {
                    has_tuple_op = true;
                    max_tuple_arity = max_tuple_arity.max(2);
                }
                Instruction::DestructureTriple(_, _, _, _) => {
                    has_tuple_op = true;
                    max_tuple_arity = max_tuple_arity.max(3);
                }
                Instruction::CheckTupleArity(_, _, _) => {
                    // CheckTupleArity is used in pattern matching - not JIT-able
                    return Err(JitError::NotSuitable("CheckTupleArity not JIT-able".to_string()));
                }
                // Numeric operations - all allowed
                Instruction::LoadConst(_, idx) => {
                    // Skip error path constants (string loaded then Panic/Throw)
                    let next_is_error = code.get(i + 1).map(|next| {
                        matches!(next, Instruction::Panic(_) | Instruction::Throw(_))
                    }).unwrap_or(false);
                    if next_is_error { continue; }

                    if let Some(val) = func.code.constants.get(*idx as usize) {
                        match val {
                            Value::Int64(_) | Value::Bool(_) => {}
                            // String constants: allow numeric field names (used by GetField for tuple access)
                            Value::String(s) => {
                                if s.parse::<usize>().is_err() {
                                    return Err(JitError::NotSuitable(
                                        format!("string constant in non-error path: {:?}", s)
                                    ));
                                }
                                // Numeric string like "0", "1" - tuple field name, allowed
                            }
                            _ => return Err(JitError::NotSuitable(
                                format!("non-int64 constant: {:?}", val)
                            )),
                        }
                    }
                }
                Instruction::Move(_, _) |
                Instruction::LoadTrue(_) | Instruction::LoadFalse(_) |
                Instruction::LoadUnit(_) |
                Instruction::AddInt(_, _, _) | Instruction::SubInt(_, _, _) |
                Instruction::MulInt(_, _, _) | Instruction::NegInt(_, _) |
                Instruction::EqInt(_, _, _) | Instruction::NeInt(_, _, _) |
                Instruction::LtInt(_, _, _) | Instruction::LeInt(_, _, _) |
                Instruction::GtInt(_, _, _) | Instruction::GeInt(_, _, _) |
                Instruction::TestConst(_, _, _) |
                Instruction::Jump(_) |
                Instruction::JumpIfTrue(_, _) | Instruction::JumpIfFalse(_, _) |
                Instruction::Return(_) |
                Instruction::CallSelf(_, _) | Instruction::TailCallSelf(_) |
                Instruction::Panic(_) => {}
                Instruction::Throw(_) => {
                    return Err(JitError::NotSuitable("contains Throw".to_string()));
                }
                other => {
                    return Err(JitError::NotSuitable(
                        format!("unsupported instruction for tuple JIT: {:?}", other)
                    ));
                }
            }
        }

        if !has_tuple_op {
            return Err(JitError::NotSuitable("no tuple operations found".to_string()));
        }
        if max_tuple_arity < 2 {
            // If we only have GetTupleField but no MakeTuple, infer arity from field indices
            let mut max_field_idx: u8 = 0;
            for instr in code.iter() {
                if let Instruction::GetTupleField(_, _, idx) = instr {
                    max_field_idx = max_field_idx.max(*idx);
                }
            }
            max_tuple_arity = (max_field_idx as usize + 1).max(2);
        }
        if max_tuple_arity > 3 {
            return Err(JitError::NotSuitable(
                format!("tuple arity {} > 3 (max supported)", max_tuple_arity)
            ));
        }

        Ok(max_tuple_arity)
    }

    /// Compile a numeric tuple function to native code.
    /// The function uses multiple Cranelift return values for tuple results.
    /// Internally, each bytecode register is mapped to `tuple_arity` Cranelift variables
    /// to track individual tuple elements.
    pub fn compile_tuple_function(
        &mut self,
        func_index: u16,
        func: &FunctionValue,
    ) -> Result<(), JitError> {
        let tuple_arity = self.detect_tuple_function(func)?;

        if self.tuple_cache.contains_key(&func_index) {
            return Ok(());
        }

        let cl_type = I64;

        // Create signature: all params are i64, returns tuple_arity i64 values
        let mut sig = self.module.make_signature();
        for _ in 0..func.arity {
            sig.params.push(AbiParam::new(cl_type));
        }
        for _ in 0..tuple_arity {
            sig.returns.push(AbiParam::new(cl_type));
        }

        let func_name = format!("nos_tuple{}_{}", tuple_arity, func_index);
        let func_id = self.module
            .declare_function(&func_name, Linkage::Local, &sig)
            .map_err(|e| JitError::Module(e.to_string()))?;

        self.declared_tuple_funcs.insert(func_index, func_id);

        // Build function body
        self.ctx.func.signature = sig.clone();
        self.ctx.func.name = UserFuncName::user(0, func_index as u32);

        {
            let mut builder_ctx = FunctionBuilderContext::new();
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut builder_ctx);

            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);

            // Each bytecode register maps to `tuple_arity` Cranelift variables.
            // For scalar values, only slot 0 is used (others are unused/zero).
            // For tuples, slots 0..tuple_arity hold the tuple elements.
            let reg_count = func.code.register_count;
            let vars_per_reg = tuple_arity;
            let mut regs: Vec<Vec<Variable>> = Vec::with_capacity(reg_count);
            let mut var_idx = 0u32;
            for _ in 0..reg_count {
                let mut slots = Vec::with_capacity(vars_per_reg);
                for _ in 0..vars_per_reg {
                    let var = Variable::from_u32(var_idx);
                    builder.declare_var(var, cl_type);
                    slots.push(var);
                    var_idx += 1;
                }
                regs.push(slots);
            }

            // Initialize parameter registers (scalar params, slot 0 only)
            let block_params: Vec<_> = builder.block_params(entry_block).to_vec();
            for i in 0..func.arity {
                builder.def_var(regs[i][0], block_params[i]);
                // Zero out other slots
                let zero = builder.ins().iconst(cl_type, 0);
                for s in 1..vars_per_reg {
                    builder.def_var(regs[i][s], zero);
                }
            }

            // Initialize non-parameter registers to zero
            for r in func.arity..reg_count {
                let zero = builder.ins().iconst(cl_type, 0);
                for s in 0..vars_per_reg {
                    builder.def_var(regs[r][s], zero);
                }
            }

            // Create blocks for jump targets
            let mut jump_targets: HashMap<usize, Block> = HashMap::new();
            for (ip, instr) in func.code.code.iter().enumerate() {
                match instr {
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        jump_targets.entry(target).or_insert_with(|| builder.create_block());
                    }
                    Instruction::JumpIfTrue(_, offset) | Instruction::JumpIfFalse(_, offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        jump_targets.entry(target).or_insert_with(|| builder.create_block());
                        jump_targets.entry(ip + 1).or_insert_with(|| builder.create_block());
                    }
                    _ => {}
                }
            }

            // Import self for recursive calls
            let self_func_ref = self.module.declare_func_in_func(func_id, builder.func);

            // Compile instructions
            let mut ip = 0;
            let mut block_terminated = false;
            while ip < func.code.code.len() {
                if let Some(&block) = jump_targets.get(&ip) {
                    if !block_terminated {
                        builder.ins().jump(block, &[]);
                    }
                    builder.switch_to_block(block);
                    block_terminated = false;
                }

                if block_terminated {
                    ip += 1;
                    continue;
                }

                let instr = &func.code.code[ip];

                match instr {
                    Instruction::LoadConst(dst, idx) => {
                        let next_is_error = func.code.code.get(ip + 1).map(|next| {
                            matches!(next, Instruction::Panic(_) | Instruction::Throw(_))
                        }).unwrap_or(false);
                        if next_is_error { ip += 1; continue; }
                        let v = Self::load_const(&mut builder, &func.code.constants, *idx, NumericType::Int64, cl_type)?;
                        builder.def_var(regs[*dst as usize][0], v);
                    }

                    Instruction::Move(dst, src) => {
                        // Copy all tuple slots
                        for s in 0..vars_per_reg {
                            let v = builder.use_var(regs[*src as usize][s]);
                            builder.def_var(regs[*dst as usize][s], v);
                        }
                    }

                    Instruction::LoadTrue(dst) => {
                        let v = builder.ins().iconst(cl_type, 1);
                        builder.def_var(regs[*dst as usize][0], v);
                    }
                    Instruction::LoadFalse(dst) => {
                        let v = builder.ins().iconst(cl_type, 0);
                        builder.def_var(regs[*dst as usize][0], v);
                    }
                    Instruction::LoadUnit(dst) => {
                        let v = builder.ins().iconst(cl_type, 0);
                        builder.def_var(regs[*dst as usize][0], v);
                    }

                    // Integer arithmetic (operates on slot 0 - scalar)
                    Instruction::AddInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize][0]);
                        let vb = builder.use_var(regs[*b as usize][0]);
                        let result = builder.ins().iadd(va, vb);
                        builder.def_var(regs[*dst as usize][0], result);
                    }
                    Instruction::SubInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize][0]);
                        let vb = builder.use_var(regs[*b as usize][0]);
                        let result = builder.ins().isub(va, vb);
                        builder.def_var(regs[*dst as usize][0], result);
                    }
                    Instruction::MulInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize][0]);
                        let vb = builder.use_var(regs[*b as usize][0]);
                        let result = builder.ins().imul(va, vb);
                        builder.def_var(regs[*dst as usize][0], result);
                    }
                    Instruction::NegInt(dst, src) => {
                        let v = builder.use_var(regs[*src as usize][0]);
                        let result = builder.ins().ineg(v);
                        builder.def_var(regs[*dst as usize][0], result);
                    }

                    // Integer comparisons
                    Instruction::EqInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize][0]);
                        let vb = builder.use_var(regs[*b as usize][0]);
                        let cmp = builder.ins().icmp(IntCC::Equal, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize][0], result);
                    }
                    Instruction::NeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize][0]);
                        let vb = builder.use_var(regs[*b as usize][0]);
                        let cmp = builder.ins().icmp(IntCC::NotEqual, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize][0], result);
                    }
                    Instruction::LtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize][0]);
                        let vb = builder.use_var(regs[*b as usize][0]);
                        let cmp = builder.ins().icmp(IntCC::SignedLessThan, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize][0], result);
                    }
                    Instruction::LeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize][0]);
                        let vb = builder.use_var(regs[*b as usize][0]);
                        let cmp = builder.ins().icmp(IntCC::SignedLessThanOrEqual, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize][0], result);
                    }
                    Instruction::GtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize][0]);
                        let vb = builder.use_var(regs[*b as usize][0]);
                        let cmp = builder.ins().icmp(IntCC::SignedGreaterThan, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize][0], result);
                    }
                    Instruction::GeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize][0]);
                        let vb = builder.use_var(regs[*b as usize][0]);
                        let cmp = builder.ins().icmp(IntCC::SignedGreaterThanOrEqual, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize][0], result);
                    }

                    Instruction::TestConst(dst, value, idx) => {
                        let val = builder.use_var(regs[*value as usize][0]);
                        let const_val = Self::load_const(&mut builder, &func.code.constants, *idx, NumericType::Int64, cl_type)?;
                        let cmp = builder.ins().icmp(IntCC::Equal, val, const_val);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize][0], result);
                    }

                    // Tuple operations
                    Instruction::MakeTuple(dst, elem_regs) => {
                        for (s, &r) in elem_regs.iter().enumerate() {
                            if s < vars_per_reg {
                                let v = builder.use_var(regs[r as usize][0]);
                                builder.def_var(regs[*dst as usize][s], v);
                            }
                        }
                    }

                    Instruction::GetTupleField(dst, tuple, idx) => {
                        let field_idx = *idx as usize;
                        if field_idx < vars_per_reg {
                            let v = builder.use_var(regs[*tuple as usize][field_idx]);
                            builder.def_var(regs[*dst as usize][0], v);
                        }
                    }

                    // GetField with numeric field name (e.g., ".0", ".1") - same as GetTupleField
                    Instruction::GetField(dst, src, const_idx) => {
                        if let Some(Value::String(s)) = func.code.constants.get(*const_idx as usize) {
                            if let Ok(field_idx) = s.parse::<usize>() {
                                if field_idx < vars_per_reg {
                                    let v = builder.use_var(regs[*src as usize][field_idx]);
                                    builder.def_var(regs[*dst as usize][0], v);
                                }
                            }
                        }
                    }

                    // GetFieldByIdx - compile-time resolved field index
                    Instruction::GetFieldByIdx(dst, src, field_idx) => {
                        let idx = *field_idx as usize;
                        if idx < vars_per_reg {
                            let v = builder.use_var(regs[*src as usize][idx]);
                            builder.def_var(regs[*dst as usize][0], v);
                        }
                    }

                    Instruction::DestructurePair(dst0, dst1, tuple) => {
                        let v0 = builder.use_var(regs[*tuple as usize][0]);
                        let v1 = builder.use_var(regs[*tuple as usize][1]);
                        builder.def_var(regs[*dst0 as usize][0], v0);
                        builder.def_var(regs[*dst1 as usize][0], v1);
                    }

                    Instruction::DestructureTriple(dst0, dst1, dst2, tuple) => {
                        let v0 = builder.use_var(regs[*tuple as usize][0]);
                        let v1 = builder.use_var(regs[*tuple as usize][1]);
                        let v2 = builder.use_var(regs[*tuple as usize][2]);
                        builder.def_var(regs[*dst0 as usize][0], v0);
                        builder.def_var(regs[*dst1 as usize][0], v1);
                        builder.def_var(regs[*dst2 as usize][0], v2);
                    }

                    // Control flow
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        builder.ins().jump(target_block, &[]);
                        block_terminated = true;
                    }
                    Instruction::JumpIfTrue(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize][0]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        builder.ins().brif(cond_val, target_block, &[], next_block, &[]);
                        block_terminated = true;
                    }
                    Instruction::JumpIfFalse(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize][0]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        builder.ins().brif(cond_val, next_block, &[], target_block, &[]);
                        block_terminated = true;
                    }

                    Instruction::Return(src) => {
                        let mut ret_vals = Vec::with_capacity(tuple_arity);
                        for s in 0..tuple_arity {
                            ret_vals.push(builder.use_var(regs[*src as usize][s]));
                        }
                        builder.ins().return_(&ret_vals);
                        block_terminated = true;
                    }

                    // Self-recursion: call returns tuple_arity values
                    Instruction::CallSelf(dst, arg_regs) => {
                        // Args are scalar (slot 0 only)
                        let args: Vec<CraneliftValue> = arg_regs.iter()
                            .map(|&r| builder.use_var(regs[r as usize][0]))
                            .collect();
                        let call = builder.ins().call(self_func_ref, &args);
                        let results = builder.inst_results(call).to_vec();
                        for (s, &v) in results.iter().enumerate() {
                            if s < vars_per_reg {
                                builder.def_var(regs[*dst as usize][s], v);
                            }
                        }
                    }

                    Instruction::TailCallSelf(arg_regs) => {
                        let args: Vec<CraneliftValue> = arg_regs.iter()
                            .map(|&r| builder.use_var(regs[r as usize][0]))
                            .collect();
                        builder.ins().return_call(self_func_ref, &args);
                        block_terminated = true;
                    }

                    Instruction::Panic(_) => {
                        builder.ins().trap(cranelift_codegen::ir::TrapCode::user(1).unwrap());
                        block_terminated = true;
                    }

                    other => {
                        return Err(JitError::UnsupportedInstruction(format!("{:?}", other)));
                    }
                }

                ip += 1;
            }

            builder.seal_all_blocks();
            builder.finalize();
        }

        // Compile to native code
        self.module
            .define_function(func_id, &mut self.ctx)
            .map_err(|e| JitError::Module(e.to_string()))?;

        self.module.finalize_definitions()
            .map_err(|e| JitError::Module(e.to_string()))?;

        let code_ptr = self.module.get_finalized_function(func_id);

        self.tuple_cache.insert(func_index, CompiledTupleFunction {
            code_ptr,
            func_id,
            arity: func.arity,
            tuple_arity,
        });

        self.module.clear_context(&mut self.ctx);

        Ok(())
    }

    /// Detect if a function is suitable for string match JIT.
    /// The function must:
    /// - Take exactly 1 argument (the string to match)
    /// - Use TestConst with string constants for pattern matching
    /// - Return Int64 values
    /// - Not use string-producing operations (StringDecons, TestStringPrefix, etc.)
    fn detect_string_match_function(&self, func: &FunctionValue) -> Result<(), JitError> {
        if func.arity != 1 {
            return Err(JitError::NotSuitable(format!("arity {} != 1", func.arity)));
        }
        if func.code.code.is_empty() {
            return Err(JitError::NotSuitable("empty function".to_string()));
        }

        let mut has_string_test = false;
        let mut has_int_return = false;
        let code = &func.code.code;

        for (i, instr) in code.iter().enumerate() {
            match instr {
                Instruction::TestConst(_, _, idx) => {
                    if let Some(val) = func.code.constants.get(*idx as usize) {
                        match val {
                            Value::String(_) => { has_string_test = true; }
                            Value::Int64(_) | Value::Bool(_) => {}
                            _ => return Err(JitError::NotSuitable(
                                format!("TestConst with unsupported type: {:?}", val)
                            )),
                        }
                    }
                }
                Instruction::TestEmptyString(_, _) => {
                    has_string_test = true;
                }
                Instruction::LoadConst(_, idx) => {
                    // Skip error path constants
                    let next_is_error = code.get(i + 1).map(|next| {
                        matches!(next, Instruction::Panic(_) | Instruction::Throw(_))
                    }).unwrap_or(false);
                    if next_is_error { continue; }

                    if let Some(val) = func.code.constants.get(*idx as usize) {
                        match val {
                            Value::Int64(_) => { has_int_return = true; }
                            Value::Bool(_) => {}
                            Value::String(_) => {
                                // String constants are used by TestConst - allowed as LoadConst targets
                                // but also check if they're used as return values (not supported)
                            }
                            _ => return Err(JitError::NotSuitable(
                                format!("non-int64 constant: {:?}", val)
                            )),
                        }
                    }
                }
                Instruction::Move(_, _) |
                Instruction::LoadTrue(_) | Instruction::LoadFalse(_) |
                Instruction::LoadUnit(_) |
                Instruction::Jump(_) |
                Instruction::JumpIfTrue(_, _) | Instruction::JumpIfFalse(_, _) |
                Instruction::Return(_) => {}
                Instruction::Panic(_) => {}
                Instruction::Throw(_) => {
                    return Err(JitError::NotSuitable("contains Throw".to_string()));
                }
                // Integer operations are allowed (e.g., adding results)
                Instruction::AddInt(_, _, _) | Instruction::SubInt(_, _, _) |
                Instruction::MulInt(_, _, _) | Instruction::NegInt(_, _) |
                Instruction::EqInt(_, _, _) | Instruction::NeInt(_, _, _) |
                Instruction::LtInt(_, _, _) | Instruction::LeInt(_, _, _) |
                Instruction::GtInt(_, _, _) | Instruction::GeInt(_, _, _) => {}
                other => {
                    return Err(JitError::NotSuitable(
                        format!("unsupported instruction for string match JIT: {:?}", other)
                    ));
                }
            }
        }

        if !has_string_test {
            return Err(JitError::NotSuitable("no string test operations found".to_string()));
        }
        if !has_int_return {
            return Err(JitError::NotSuitable("no int64 return values found".to_string()));
        }

        Ok(())
    }

    /// Ensure the nos_str_eq external function is declared in the module.
    /// Returns the FuncId for nos_str_eq.
    fn ensure_str_eq_declared(&mut self) -> Result<FuncId, JitError> {
        if let Some(id) = self.nos_str_eq_func_id {
            return Ok(id);
        }
        // Signature: fn(a_ptr: i64, a_len: i64, b_ptr: i64, b_len: i64) -> i64
        // (pointers are passed as i64 on 64-bit platforms)
        let mut sig = self.module.make_signature();
        sig.params.push(AbiParam::new(I64)); // a_ptr
        sig.params.push(AbiParam::new(I64)); // a_len
        sig.params.push(AbiParam::new(I64)); // b_ptr
        sig.params.push(AbiParam::new(I64)); // b_len
        sig.returns.push(AbiParam::new(I64)); // result (0 or 1)

        let func_id = self.module
            .declare_function("nos_str_eq", Linkage::Import, &sig)
            .map_err(|e| JitError::Module(e.to_string()))?;

        self.nos_str_eq_func_id = Some(func_id);
        Ok(func_id)
    }

    /// Compile a string match function to native code.
    /// The function takes (str_ptr: *const u8, str_len: i64) and returns i64.
    /// String constants are leaked to get stable pointers for the JIT code to reference.
    pub fn compile_string_match_function(
        &mut self,
        func_index: u16,
        func: &FunctionValue,
    ) -> Result<(), JitError> {
        self.detect_string_match_function(func)?;

        if self.string_match_cache.contains_key(&func_index) {
            return Ok(());
        }

        // Ensure nos_str_eq is declared
        let str_eq_func_id = self.ensure_str_eq_declared()?;

        let cl_type = I64;

        // Create signature: fn(str_ptr: i64, str_len: i64) -> i64
        let mut sig = self.module.make_signature();
        sig.params.push(AbiParam::new(cl_type)); // str_ptr
        sig.params.push(AbiParam::new(cl_type)); // str_len
        sig.returns.push(AbiParam::new(cl_type)); // result

        let func_name = format!("nos_strmatch_{}", func_index);
        let func_id = self.module
            .declare_function(&func_name, Linkage::Local, &sig)
            .map_err(|e| JitError::Module(e.to_string()))?;

        // Leak string constants to get stable pointers
        let mut leaked_strings: Vec<&'static [u8]> = Vec::new();
        let mut const_string_ptrs: HashMap<u16, (*const u8, i64)> = HashMap::new();

        for (idx, val) in func.code.constants.iter().enumerate() {
            if let Value::String(s) = val {
                let bytes: Box<[u8]> = s.as_bytes().to_vec().into_boxed_slice();
                let len = bytes.len() as i64;
                let leaked: &'static [u8] = Box::leak(bytes);
                let ptr = leaked.as_ptr();
                leaked_strings.push(leaked);
                const_string_ptrs.insert(idx as u16, (ptr, len));
            }
        }

        // Build function body
        self.ctx.func.signature = sig.clone();
        self.ctx.func.name = UserFuncName::user(0, func_index as u32);

        {
            let mut builder_ctx = FunctionBuilderContext::new();
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut builder_ctx);

            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);

            // Allocate Cranelift variables for bytecode registers
            let reg_count = func.code.register_count;
            let mut regs: Vec<Variable> = Vec::with_capacity(reg_count);
            for i in 0..reg_count {
                let var = Variable::from_u32(i as u32);
                builder.declare_var(var, cl_type);
                regs.push(var);
            }

            // Also allocate two extra variables for the string ptr and len
            let str_ptr_var = Variable::from_u32(reg_count as u32);
            let str_len_var = Variable::from_u32(reg_count as u32 + 1);
            builder.declare_var(str_ptr_var, cl_type);
            builder.declare_var(str_len_var, cl_type);

            // Initialize string ptr/len from function parameters
            let block_params: Vec<_> = builder.block_params(entry_block).to_vec();
            builder.def_var(str_ptr_var, block_params[0]);
            builder.def_var(str_len_var, block_params[1]);

            // Initialize all bytecode registers to zero
            for r in 0..reg_count {
                let zero = builder.ins().iconst(cl_type, 0);
                builder.def_var(regs[r], zero);
            }

            // Create blocks for jump targets
            let mut jump_targets: HashMap<usize, Block> = HashMap::new();
            for (ip, instr) in func.code.code.iter().enumerate() {
                match instr {
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        jump_targets.entry(target).or_insert_with(|| builder.create_block());
                    }
                    Instruction::JumpIfTrue(_, offset) | Instruction::JumpIfFalse(_, offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        jump_targets.entry(target).or_insert_with(|| builder.create_block());
                        jump_targets.entry(ip + 1).or_insert_with(|| builder.create_block());
                    }
                    _ => {}
                }
            }

            // Import nos_str_eq for calling from this function (non-colocated:
            // cross-function calls must not use range-limited direct relocations)
            let str_eq_ref = Self::declare_func_in_func_far(&self.module, str_eq_func_id, builder.func);

            // Compile instructions
            let mut ip = 0;
            let mut block_terminated = false;
            while ip < func.code.code.len() {
                if let Some(&block) = jump_targets.get(&ip) {
                    if !block_terminated {
                        builder.ins().jump(block, &[]);
                    }
                    builder.switch_to_block(block);
                    block_terminated = false;
                }

                if block_terminated {
                    ip += 1;
                    continue;
                }

                let instr = &func.code.code[ip];

                match instr {
                    Instruction::TestConst(dst, value_reg, idx) => {
                        if let Some(&(const_ptr, const_len)) = const_string_ptrs.get(idx) {
                            // String comparison: call nos_str_eq(str_ptr, str_len, const_ptr, const_len)
                            let a_ptr = builder.use_var(str_ptr_var);
                            let a_len = builder.use_var(str_len_var);
                            let b_ptr = builder.ins().iconst(cl_type, const_ptr as i64);
                            let b_len = builder.ins().iconst(cl_type, const_len);
                            let call = builder.ins().call(str_eq_ref, &[a_ptr, a_len, b_ptr, b_len]);
                            let result = builder.inst_results(call)[0];
                            builder.def_var(regs[*dst as usize], result);
                            // Suppress unused variable warning - value_reg is the string being tested
                            let _ = value_reg;
                        } else if let Some(val) = func.code.constants.get(*idx as usize) {
                            // Integer constant comparison
                            let val_v = builder.use_var(regs[*value_reg as usize]);
                            let const_val = Self::load_const(&mut builder, &func.code.constants, *idx, NumericType::Int64, cl_type)?;
                            let cmp = builder.ins().icmp(IntCC::Equal, val_v, const_val);
                            let result = builder.ins().uextend(cl_type, cmp);
                            builder.def_var(regs[*dst as usize], result);
                            let _ = val;
                        }
                    }

                    Instruction::TestEmptyString(dst, _str_reg) => {
                        // Test if string length == 0
                        let len = builder.use_var(str_len_var);
                        let zero = builder.ins().iconst(cl_type, 0);
                        let cmp = builder.ins().icmp(IntCC::Equal, len, zero);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    Instruction::LoadConst(dst, idx) => {
                        let next_is_error = func.code.code.get(ip + 1).map(|next| {
                            matches!(next, Instruction::Panic(_) | Instruction::Throw(_))
                        }).unwrap_or(false);
                        if next_is_error { ip += 1; continue; }

                        if let Some(val) = func.code.constants.get(*idx as usize) {
                            match val {
                                Value::Int64(n) => {
                                    let v = builder.ins().iconst(cl_type, *n);
                                    builder.def_var(regs[*dst as usize], v);
                                }
                                Value::Bool(b) => {
                                    let v = builder.ins().iconst(cl_type, if *b { 1 } else { 0 });
                                    builder.def_var(regs[*dst as usize], v);
                                }
                                Value::String(_) => {
                                    // String constants are loaded for TestConst - store ptr as i64
                                    // This is used when the LoadConst feeds into TestConst
                                    if let Some(&(const_ptr, _)) = const_string_ptrs.get(idx) {
                                        let v = builder.ins().iconst(cl_type, const_ptr as i64);
                                        builder.def_var(regs[*dst as usize], v);
                                    }
                                }
                                _ => {
                                    return Err(JitError::UnsupportedInstruction(
                                        format!("LoadConst with {:?}", val)
                                    ));
                                }
                            }
                        }
                    }

                    Instruction::Move(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    Instruction::LoadTrue(dst) => {
                        let v = builder.ins().iconst(cl_type, 1);
                        builder.def_var(regs[*dst as usize], v);
                    }
                    Instruction::LoadFalse(dst) => {
                        let v = builder.ins().iconst(cl_type, 0);
                        builder.def_var(regs[*dst as usize], v);
                    }
                    Instruction::LoadUnit(dst) => {
                        let v = builder.ins().iconst(cl_type, 0);
                        builder.def_var(regs[*dst as usize], v);
                    }

                    // Integer arithmetic (for combining results)
                    Instruction::AddInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().iadd(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }
                    Instruction::SubInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().isub(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }
                    Instruction::MulInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let result = builder.ins().imul(va, vb);
                        builder.def_var(regs[*dst as usize], result);
                    }
                    Instruction::NegInt(dst, src) => {
                        let v = builder.use_var(regs[*src as usize]);
                        let result = builder.ins().ineg(v);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Integer comparisons
                    Instruction::EqInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::Equal, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }
                    Instruction::NeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::NotEqual, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }
                    Instruction::LtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedLessThan, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }
                    Instruction::LeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedLessThanOrEqual, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }
                    Instruction::GtInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedGreaterThan, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }
                    Instruction::GeInt(dst, a, b) => {
                        let va = builder.use_var(regs[*a as usize]);
                        let vb = builder.use_var(regs[*b as usize]);
                        let cmp = builder.ins().icmp(IntCC::SignedGreaterThanOrEqual, va, vb);
                        let result = builder.ins().uextend(cl_type, cmp);
                        builder.def_var(regs[*dst as usize], result);
                    }

                    // Control flow
                    Instruction::Jump(offset) => {
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        builder.ins().jump(target_block, &[]);
                        block_terminated = true;
                    }
                    Instruction::JumpIfTrue(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        builder.ins().brif(cond_val, target_block, &[], next_block, &[]);
                        block_terminated = true;
                    }
                    Instruction::JumpIfFalse(cond, offset) => {
                        let cond_val = builder.use_var(regs[*cond as usize]);
                        let target = (ip as i32 + *offset as i32 + 1) as usize;
                        let target_block = jump_targets[&target];
                        let next_block = jump_targets[&(ip + 1)];
                        builder.ins().brif(cond_val, next_block, &[], target_block, &[]);
                        block_terminated = true;
                    }

                    Instruction::Return(src) => {
                        let ret_val = builder.use_var(regs[*src as usize]);
                        builder.ins().return_(&[ret_val]);
                        block_terminated = true;
                    }

                    Instruction::Panic(_) => {
                        builder.ins().trap(cranelift_codegen::ir::TrapCode::user(1).unwrap());
                        block_terminated = true;
                    }

                    other => {
                        return Err(JitError::UnsupportedInstruction(format!("{:?}", other)));
                    }
                }

                ip += 1;
            }

            builder.seal_all_blocks();
            builder.finalize();
        }

        // Compile to native code
        self.module
            .define_function(func_id, &mut self.ctx)
            .map_err(|e| JitError::Module(e.to_string()))?;

        self.module.finalize_definitions()
            .map_err(|e| JitError::Module(e.to_string()))?;

        let code_ptr = self.module.get_finalized_function(func_id);

        self.string_match_cache.insert(func_index, CompiledStringMatchFunction {
            code_ptr,
            func_id,
            string_constants: leaked_strings,
        });

        self.module.clear_context(&mut self.ctx);

        Ok(())
    }

    pub fn stats(&self) -> JitStats {
        JitStats {
            compiled_functions: self.cache.len(),
            array_functions: self.array_cache.len(),
            loop_array_functions: self.loop_array_cache.len(),
            tuple_functions: self.tuple_cache.len(),
            string_match_functions: self.string_match_cache.len(),
            queued_functions: self.compile_queue.len(),
        }
    }
}

/// JIT compilation statistics
#[derive(Debug, Clone)]
pub struct JitStats {
    pub compiled_functions: usize,
    pub array_functions: usize,
    pub loop_array_functions: usize,
    pub tuple_functions: usize,
    pub string_match_functions: usize,
    pub queued_functions: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use nostos_vm::value::Chunk;

    #[test]
    fn test_jit_compiler_creation() {
        let config = JitConfig::default();
        let jit = JitCompiler::new(config);
        assert!(jit.is_ok(), "Failed to create JIT compiler: {:?}", jit.err());
    }

    /// Create a simple identity function: fn(n) -> n
    fn make_identity_function() -> FunctionValue {
        let mut chunk = Chunk::new();
        // Just return register 0 (the argument)
        chunk.code.push(Instruction::Return(0));
        chunk.register_count = 1;

        FunctionValue {
            name: "identity".to_string(),
            arity: 1,
            param_names: vec!["n".to_string()],
            code: Arc::new(chunk),
            module: None,
            source_span: None,
            jit_code: None,
            call_count: AtomicU32::new(0),
            debug_symbols: vec![],
            source_code: None,
            source_file: None,
            doc: None,
            signature: None,
            param_types: vec![],
            return_type: None, required_params: None,
        }
    }

    /// Create an add1 function: fn(n) -> n + 1
    fn make_add1_function() -> FunctionValue {
        let mut chunk = Chunk::new();
        // Load constant 1 into r1
        chunk.constants.push(Value::Int64(1));
        chunk.code.push(Instruction::LoadConst(1, 0)); // r1 = 1
        // r2 = r0 + r1
        chunk.code.push(Instruction::AddInt(2, 0, 1));
        // Return r2
        chunk.code.push(Instruction::Return(2));
        chunk.register_count = 3;

        FunctionValue {
            name: "add1".to_string(),
            arity: 1,
            param_names: vec!["n".to_string()],
            code: Arc::new(chunk),
            module: None,
            source_span: None,
            jit_code: None,
            call_count: AtomicU32::new(0),
            debug_symbols: vec![],
            source_code: None,
            source_file: None,
            doc: None,
            signature: None,
            param_types: vec![],
            return_type: None, required_params: None,
        }
    }

    #[test]
    fn test_jit_identity_function() {
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_identity_function();
        jit.compile_int_function(0, &func).expect("JIT compilation failed");

        // Get the compiled function and call it
        let native_fn = jit.get_int_function(0).expect("Function not compiled");
        assert_eq!(native_fn(42), 42);
        assert_eq!(native_fn(0), 0);
        assert_eq!(native_fn(-100), -100);
    }

    #[test]
    fn test_jit_add1_function() {
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_add1_function();
        jit.compile_int_function(0, &func).expect("JIT compilation failed");

        // Get the compiled function and call it
        let native_fn = jit.get_int_function(0).expect("Function not compiled");
        assert_eq!(native_fn(5), 6);
        assert_eq!(native_fn(0), 1);
        assert_eq!(native_fn(-1), 0);
    }

    /// Create a simple recursive function: fib(n) = if n <= 1 then n else fib(n-1) + fib(n-2)
    fn make_fib_function() -> FunctionValue {
        let mut chunk = Chunk::new();

        // Constants
        chunk.constants.push(Value::Int64(1)); // idx 0: constant 1
        chunk.constants.push(Value::Int64(2)); // idx 1: constant 2

        // r0 = n (argument)
        // r1 = 1 (constant)
        // r2 = n <= 1 (condition)
        // r3 = n - 1
        // r4 = fib(n-1)
        // r5 = n - 2
        // r6 = fib(n-2)
        // r7 = result

        // LoadConst r1, 0    ; r1 = 1
        chunk.code.push(Instruction::LoadConst(1, 0));
        // LeInt r2, r0, r1   ; r2 = n <= 1
        chunk.code.push(Instruction::LeInt(2, 0, 1));
        // JumpIfFalse r2, 1  ; if !(n <= 1) jump to else branch (IP=2+1+1=4)
        chunk.code.push(Instruction::JumpIfFalse(2, 1));
        // Return r0          ; return n (base case)
        chunk.code.push(Instruction::Return(0));
        // SubInt r3, r0, r1  ; r3 = n - 1 (else branch starts here, IP=4)
        chunk.code.push(Instruction::SubInt(3, 0, 1));
        // CallSelf r4, [r3]  ; r4 = fib(n-1)
        chunk.code.push(Instruction::CallSelf(4, RegList(Arc::new([3]))));
        // LoadConst r5, 1    ; r5 = 2
        chunk.code.push(Instruction::LoadConst(5, 1));
        // SubInt r6, r0, r5  ; r6 = n - 2
        chunk.code.push(Instruction::SubInt(6, 0, 5));
        // CallSelf r7, [r6]  ; r7 = fib(n-2)
        chunk.code.push(Instruction::CallSelf(7, RegList(Arc::new([6]))));
        // AddInt r8, r4, r7  ; r8 = fib(n-1) + fib(n-2)
        chunk.code.push(Instruction::AddInt(8, 4, 7));
        // Return r8
        chunk.code.push(Instruction::Return(8));

        chunk.register_count = 9;

        FunctionValue {
            name: "fib".to_string(),
            arity: 1,
            param_names: vec!["n".to_string()],
            code: Arc::new(chunk),
            module: None,
            source_span: None,
            jit_code: None,
            call_count: AtomicU32::new(0),
            debug_symbols: vec![],
            source_code: None,
            source_file: None,
            doc: None,
            signature: None,
            param_types: vec![],
            return_type: None, required_params: None,
        }
    }

    #[test]
    fn test_jit_rejects_non_tail_fib() {
        // fib uses non-tail self-recursion (CallSelf). The JIT must refuse to
        // compile it, because JIT-compiled recursive calls bypass the VM's
        // stack overflow check and would crash with a native Rust stack
        // overflow instead of a clean error.
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_fib_function();
        match jit.compile_int_function(0, &func) {
            Err(JitError::NotSuitable(msg)) => {
                assert!(
                    msg.contains("non-tail self-recursion"),
                    "unexpected NotSuitable reason: {}",
                    msg
                );
            }
            other => panic!("expected NotSuitable for non-tail recursion, got {:?}", other),
        }
    }

    /// Create fib function matching what the compiler generates
    fn make_fib_function_compiler_style() -> FunctionValue {
        let mut chunk = Chunk::new();

        // Constants (matching compiler output)
        chunk.constants.push(Value::Int64(1)); // idx 0: constant 1
        chunk.constants.push(Value::Int64(1)); // idx 1: constant 1 (for subtraction)
        chunk.constants.push(Value::Int64(2)); // idx 2: constant 2

        // Bytecode from compiled fib:
        // 0: LoadConst(1, 0)   ; r1 = 1
        // 1: LeInt(2, 0, 1)    ; r2 = n <= 1
        // 2: JumpIfFalse(2, 3) ; if false, skip 3
        // 3: Move(4, 0)        ; r4 = n
        // 4: Move(3, 4)        ; r3 = r4
        // 5: Jump(8)           ; jump to Return
        // 6: LoadConst(5, 1)   ; r5 = 1
        // 7: SubInt(6, 0, 5)   ; r6 = n - 1
        // 8: CallSelf(7, [6])  ; r7 = fib(n-1)
        // 9: LoadConst(8, 2)   ; r8 = 2
        // 10: SubInt(9, 0, 8)  ; r9 = n - 2
        // 11: CallSelf(10, [9]); r10 = fib(n-2)
        // 12: AddInt(11, 7, 10); r11 = result
        // 13: Move(3, 11)      ; r3 = r11
        // 14: Return(3)

        chunk.code.push(Instruction::LoadConst(1, 0));     // 0
        chunk.code.push(Instruction::LeInt(2, 0, 1));      // 1
        chunk.code.push(Instruction::JumpIfFalse(2, 3));   // 2
        chunk.code.push(Instruction::Move(4, 0));          // 3
        chunk.code.push(Instruction::Move(3, 4));          // 4
        chunk.code.push(Instruction::Jump(8));             // 5
        chunk.code.push(Instruction::LoadConst(5, 1));     // 6
        chunk.code.push(Instruction::SubInt(6, 0, 5));     // 7
        chunk.code.push(Instruction::CallSelf(7, RegList(Arc::new([6])))); // 8
        chunk.code.push(Instruction::LoadConst(8, 2));     // 9
        chunk.code.push(Instruction::SubInt(9, 0, 8));     // 10
        chunk.code.push(Instruction::CallSelf(10, RegList(Arc::new([9])))); // 11
        chunk.code.push(Instruction::AddInt(11, 7, 10));   // 12
        chunk.code.push(Instruction::Move(3, 11));         // 13
        chunk.code.push(Instruction::Return(3));           // 14

        chunk.register_count = 12;

        FunctionValue {
            name: "fib_compiler".to_string(),
            arity: 1,
            param_names: vec!["n".to_string()],
            code: Arc::new(chunk),
            module: None,
            source_span: None,
            jit_code: None,
            call_count: AtomicU32::new(0),
            debug_symbols: vec![],
            source_code: None,
            source_file: None,
            doc: None,
            signature: None,
            param_types: vec![],
            return_type: None, required_params: None,
        }
    }

    #[test]
    fn test_jit_rejects_non_tail_fib_compiler_style() {
        // Same as test_jit_rejects_non_tail_fib, but using the bytecode shape
        // the compiler actually emits for fib. Still non-tail recursion, so
        // the JIT must reject it.
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_fib_function_compiler_style();
        assert!(
            matches!(
                jit.compile_int_function(0, &func),
                Err(JitError::NotSuitable(_))
            ),
            "expected NotSuitable for non-tail recursion"
        );
    }

    /// Create a sumArray function: sumArray(arr, i, acc) =
    ///     if i >= length(arr) then acc
    ///     else sumArray(arr, i + 1, acc + arr[i])
    fn make_sum_array_function() -> FunctionValue {
        let mut chunk = Chunk::new();

        // Constants
        chunk.constants.push(Value::Int64(1)); // idx 0: constant 1

        // Registers:
        // r0 = arr (array)
        // r1 = i (index)
        // r2 = acc (accumulator)
        // r3 = length(arr)
        // r4 = i >= length(arr) (condition)
        // r5 = arr[i]
        // r6 = acc + arr[i]
        // r7 = i + 1
        // r8 = 1 (constant)

        // IP=0: r3 = length(arr)
        chunk.code.push(Instruction::Length(3, 0));
        // IP=1: r4 = i >= length(arr)
        chunk.code.push(Instruction::GeInt(4, 1, 3));
        // IP=2: if r4 jump to return acc (target IP=8, offset = 8-2-1 = 5)
        chunk.code.push(Instruction::JumpIfTrue(4, 5));
        // IP=3: r5 = arr[i]
        chunk.code.push(Instruction::Index(5, 0, 1));
        // IP=4: r6 = acc + arr[i]
        chunk.code.push(Instruction::AddInt(6, 2, 5));
        // IP=5: r8 = 1
        chunk.code.push(Instruction::LoadConst(8, 0));
        // IP=6: r7 = i + 1
        chunk.code.push(Instruction::AddInt(7, 1, 8));
        // IP=7: tail call: sumArray(arr, i+1, acc+arr[i])
        chunk.code.push(Instruction::TailCallSelf(RegList(Arc::new([0, 7, 6]))));
        // IP=8: return acc (base case)
        chunk.code.push(Instruction::Return(2));

        chunk.register_count = 9;

        FunctionValue {
            name: "sumArray".to_string(),
            arity: 3,
            param_names: vec!["arr".to_string(), "i".to_string(), "acc".to_string()],
            code: Arc::new(chunk),
            module: None,
            source_span: None,
            jit_code: None,
            call_count: AtomicU32::new(0),
            debug_symbols: vec![],
            source_code: None,
            source_file: None,
            doc: None,
            signature: None,
            param_types: vec![],
            return_type: None, required_params: None,
        }
    }

    #[test]
    fn test_jit_array_sum() {
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_sum_array_function();
        jit.compile_array_function(0, &func).expect("Array JIT compilation failed");

        // Get the compiled function
        let native_fn = jit.get_int64_array_function(0).expect("Array function not compiled");

        // Create a test array [1, 2, 3, 4, 5]
        let arr: Vec<i64> = vec![1, 2, 3, 4, 5];
        let arr_ptr = arr.as_ptr();
        let arr_len = arr.len() as i64;

        // Call: sumArray(arr, 0, 0) should return 15
        let result = native_fn(arr_ptr, arr_len, 0, 0);
        assert_eq!(result, 15);

        // Test with different arrays
        let arr2: Vec<i64> = vec![10, 20, 30];
        let result2 = native_fn(arr2.as_ptr(), arr2.len() as i64, 0, 0);
        assert_eq!(result2, 60);

        // Test with empty array
        let arr3: Vec<i64> = vec![];
        let result3 = native_fn(arr3.as_ptr(), arr3.len() as i64, 0, 0);
        assert_eq!(result3, 0);
    }

    #[test]
    fn test_jit_array_sum_performance() {
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_sum_array_function();
        jit.compile_array_function(0, &func).expect("Array JIT compilation failed");

        let native_fn = jit.get_int64_array_function(0).expect("Array function not compiled");

        // Create a large array
        let arr: Vec<i64> = (1..=1000).collect();
        let expected: i64 = (1..=1000).sum();

        let start = std::time::Instant::now();
        let result = native_fn(arr.as_ptr(), arr.len() as i64, 0, 0);
        let elapsed = start.elapsed();

        assert_eq!(result, expected);
        eprintln!("[JIT] sum(1..1000) = {} in {:?}", result, elapsed);
    }

    /// Create a countdown function using a while loop:
    /// countdown(n) = { count = n; while count > 0 { count = count - 1 }; count }
    fn make_countdown_loop_function() -> FunctionValue {
        let mut chunk = Chunk::new();

        // Constants
        chunk.constants.push(Value::Int64(0)); // idx 0: constant 0
        chunk.constants.push(Value::Int64(1)); // idx 1: constant 1

        // Registers:
        // r0 = n (argument)
        // r1 = count
        // r2 = loop result (unit)
        // r3 = 0 constant
        // r4 = 1 constant
        // r5 = comparison result
        // r6 = temp for subtraction

        // IP=0: count = n
        chunk.code.push(Instruction::Move(1, 0));
        // IP=1: LoadUnit for loop result
        chunk.code.push(Instruction::LoadUnit(2));
        // IP=2: r3 = 0
        chunk.code.push(Instruction::LoadConst(3, 0));
        // IP=3: r4 = 1
        chunk.code.push(Instruction::LoadConst(4, 1));
        // IP=4: r5 = count > 0 (loop condition)
        chunk.code.push(Instruction::GtInt(5, 1, 3));
        // IP=5: if !(count > 0), jump to IP=9 (offset = 9-5-1 = 3)
        chunk.code.push(Instruction::JumpIfFalse(5, 3));
        // IP=6: r6 = count - 1
        chunk.code.push(Instruction::SubInt(6, 1, 4));
        // IP=7: count = r6
        chunk.code.push(Instruction::Move(1, 6));
        // IP=8: jump back to IP=4 (offset = 4-8-1 = -5)
        chunk.code.push(Instruction::Jump(-5));
        // IP=9: return count
        chunk.code.push(Instruction::Return(1));

        chunk.register_count = 7;

        FunctionValue {
            name: "countdown".to_string(),
            arity: 1,
            param_names: vec!["n".to_string()],
            code: Arc::new(chunk),
            module: None,
            source_span: None,
            jit_code: None,
            call_count: AtomicU32::new(0),
            debug_symbols: vec![],
            source_code: None,
            source_file: None,
            doc: None,
            signature: None,
            param_types: vec![],
            return_type: None, required_params: None,
        }
    }

    #[test]
    fn test_jit_loop_countdown() {
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_countdown_loop_function();
        jit.compile_int_function(0, &func).expect("JIT compilation with loop failed");

        let native_fn = jit.get_int_function(0).expect("Loop function not compiled");

        // Test countdown
        assert_eq!(native_fn(0), 0);   // Already at 0
        assert_eq!(native_fn(1), 0);   // 1 -> 0
        assert_eq!(native_fn(5), 0);   // 5 -> 4 -> 3 -> 2 -> 1 -> 0
        assert_eq!(native_fn(100), 0); // Should loop 100 times

        eprintln!("[JIT] Loop countdown test passed!");
    }

    /// Create a sum function using a for-loop pattern:
    /// sumTo(n) = { total = 0; i = 1; while i <= n { total = total + i; i = i + 1 }; total }
    fn make_sum_loop_function() -> FunctionValue {
        let mut chunk = Chunk::new();

        // Constants
        chunk.constants.push(Value::Int64(0)); // idx 0: constant 0
        chunk.constants.push(Value::Int64(1)); // idx 1: constant 1

        // Registers:
        // r0 = n (argument)
        // r1 = total
        // r2 = i
        // r3 = loop result (unit)
        // r4 = 0 constant
        // r5 = 1 constant
        // r6 = comparison result (i <= n)
        // r7 = temp for addition (total + i)
        // r8 = temp for increment (i + 1)

        // IP=0: total = 0
        chunk.code.push(Instruction::LoadConst(1, 0));
        // IP=1: i = 1
        chunk.code.push(Instruction::LoadConst(2, 1));
        // IP=2: LoadUnit for loop result
        chunk.code.push(Instruction::LoadUnit(3));
        // IP=3: r5 = 1 (for increment)
        chunk.code.push(Instruction::LoadConst(5, 1));
        // IP=4: r6 = i <= n
        chunk.code.push(Instruction::LeInt(6, 2, 0));
        // IP=5: if !(i <= n), jump to IP=11 (offset = 11-5-1 = 5)
        chunk.code.push(Instruction::JumpIfFalse(6, 5));
        // IP=6: r7 = total + i
        chunk.code.push(Instruction::AddInt(7, 1, 2));
        // IP=7: total = r7
        chunk.code.push(Instruction::Move(1, 7));
        // IP=8: r8 = i + 1
        chunk.code.push(Instruction::AddInt(8, 2, 5));
        // IP=9: i = r8
        chunk.code.push(Instruction::Move(2, 8));
        // IP=10: jump back to IP=4 (offset = 4-10-1 = -7)
        chunk.code.push(Instruction::Jump(-7));
        // IP=11: return total
        chunk.code.push(Instruction::Return(1));

        chunk.register_count = 9;

        FunctionValue {
            name: "sumTo".to_string(),
            arity: 1,
            param_names: vec!["n".to_string()],
            code: Arc::new(chunk),
            module: None,
            source_span: None,
            jit_code: None,
            call_count: AtomicU32::new(0),
            debug_symbols: vec![],
            source_code: None,
            source_file: None,
            doc: None,
            signature: None,
            param_types: vec![],
            return_type: None, required_params: None,
        }
    }

    #[test]
    fn test_jit_loop_sum() {
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_sum_loop_function();
        jit.compile_int_function(0, &func).expect("JIT compilation with loop failed");

        let native_fn = jit.get_int_function(0).expect("Loop function not compiled");

        // Test sum from 1 to n
        assert_eq!(native_fn(0), 0);    // sum of nothing
        assert_eq!(native_fn(1), 1);    // 1
        assert_eq!(native_fn(5), 15);   // 1+2+3+4+5 = 15
        assert_eq!(native_fn(10), 55);  // 1+2+...+10 = 55
        assert_eq!(native_fn(100), 5050); // 1+2+...+100 = 5050

        eprintln!("[JIT] Loop sum test passed!");
    }

    #[test]
    fn test_jit_loop_performance() {
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_sum_loop_function();
        jit.compile_int_function(0, &func).expect("JIT compilation with loop failed");

        let native_fn = jit.get_int_function(0).expect("Loop function not compiled");

        // Time sumTo(10000)
        let start = std::time::Instant::now();
        let result = native_fn(10000);
        let elapsed = start.elapsed();

        assert_eq!(result, 50005000); // n*(n+1)/2 = 10000*10001/2
        eprintln!("[JIT] sumTo(10000) = {} in {:?}", result, elapsed);
    }

    /// Create a loop-based array sum function:
    /// sumArray(arr) = { total = 0; i = 0; n = length(arr); while i < n { total = total + arr[i]; i = i + 1 }; total }
    fn make_loop_sum_array_function() -> FunctionValue {
        let mut chunk = Chunk::new();

        // Constants
        chunk.constants.push(Value::Int64(0)); // idx 0: constant 0
        chunk.constants.push(Value::Int64(1)); // idx 1: constant 1

        // Registers:
        // r0 = arr (argument)
        // r1 = total
        // r2 = i
        // r3 = n (length)
        // r4 = loop result (unit)
        // r5 = 0 constant
        // r6 = 1 constant
        // r7 = comparison result (i < n)
        // r8 = arr[i] value
        // r9 = temp for addition (total + arr[i])
        // r10 = temp for increment (i + 1)

        // IP=0: total = 0
        chunk.code.push(Instruction::LoadConst(1, 0));
        // IP=1: i = 0
        chunk.code.push(Instruction::LoadConst(2, 0));
        // IP=2: n = length(arr)
        chunk.code.push(Instruction::Length(3, 0));
        // IP=3: LoadUnit for loop result
        chunk.code.push(Instruction::LoadUnit(4));
        // IP=4: r6 = 1 (for increment)
        chunk.code.push(Instruction::LoadConst(6, 1));
        // IP=5: r7 = i < n
        chunk.code.push(Instruction::LtInt(7, 2, 3));
        // IP=6: if !(i < n), jump to IP=13 (offset = 13-6-1 = 6)
        chunk.code.push(Instruction::JumpIfFalse(7, 6));
        // IP=7: r8 = arr[i]
        chunk.code.push(Instruction::Index(8, 0, 2));
        // IP=8: r9 = total + arr[i]
        chunk.code.push(Instruction::AddInt(9, 1, 8));
        // IP=9: total = r9
        chunk.code.push(Instruction::Move(1, 9));
        // IP=10: r10 = i + 1
        chunk.code.push(Instruction::AddInt(10, 2, 6));
        // IP=11: i = r10
        chunk.code.push(Instruction::Move(2, 10));
        // IP=12: jump back to IP=5 (offset = 5-12-1 = -8)
        chunk.code.push(Instruction::Jump(-8));
        // IP=13: return total
        chunk.code.push(Instruction::Return(1));

        chunk.register_count = 11;

        FunctionValue {
            name: "sumArray".to_string(),
            arity: 1,
            param_names: vec!["arr".to_string()],
            code: Arc::new(chunk),
            module: None,
            source_span: None,
            jit_code: None,
            call_count: AtomicU32::new(0),
            debug_symbols: vec![],
            source_code: None,
            source_file: None,
            doc: None,
            signature: None,
            param_types: vec![],
            return_type: None, required_params: None,
        }
    }

    #[test]
    fn test_jit_loop_array_sum() {
        #[allow(unused_imports)]
        use std::sync::atomic::Ordering;

        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_loop_sum_array_function();
        jit.compile_loop_array_function(0, &func).expect("Loop array JIT compilation failed");

        let native_fn = jit.get_loop_int64_array_function(0).expect("Loop array function not compiled");

        // Create a yield flag that is never set (tests run to completion)
        let yield_flag = AtomicBool::new(false);
        let yield_flag_ptr = &yield_flag as *const AtomicBool;

        // Test with various arrays
        let arr1: Vec<i64> = vec![1, 2, 3, 4, 5];
        assert_eq!(native_fn(arr1.as_ptr(), arr1.len() as i64, yield_flag_ptr), 15);

        let arr2: Vec<i64> = vec![10, 20, 30];
        assert_eq!(native_fn(arr2.as_ptr(), arr2.len() as i64, yield_flag_ptr), 60);

        let arr3: Vec<i64> = vec![];
        assert_eq!(native_fn(arr3.as_ptr(), arr3.len() as i64, yield_flag_ptr), 0);

        let arr4: Vec<i64> = (1..=100).collect();
        assert_eq!(native_fn(arr4.as_ptr(), arr4.len() as i64, yield_flag_ptr), 5050);

        eprintln!("[JIT] Loop array sum test passed!");
    }

    #[test]
    fn test_jit_loop_array_performance() {
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_loop_sum_array_function();
        jit.compile_loop_array_function(0, &func).expect("Loop array JIT compilation failed");

        let native_fn = jit.get_loop_int64_array_function(0).expect("Loop array function not compiled");

        // Create a yield flag that is never set (tests run to completion)
        let yield_flag = AtomicBool::new(false);
        let yield_flag_ptr = &yield_flag as *const AtomicBool;

        // Create a large array
        let arr: Vec<i64> = (1..=10000).collect();
        let expected: i64 = (1..=10000).sum();

        let start = std::time::Instant::now();
        let result = native_fn(arr.as_ptr(), arr.len() as i64, yield_flag_ptr);
        let elapsed = start.elapsed();

        assert_eq!(result, expected);
        eprintln!("[JIT] Loop array sum(1..10000) = {} in {:?}", result, elapsed);
    }

    /// Create a fibPair function that returns a tuple:
    /// fibPair(n) = if n <= 1 then (1, 0) else { prev = fibPair(n-1); (prev.0+prev.1, prev.0) }
    fn make_fib_pair_function() -> FunctionValue {
        let mut chunk = Chunk::new();

        // Constants
        chunk.constants.push(Value::Int64(1)); // idx 0: constant 1
        chunk.constants.push(Value::Int64(0)); // idx 1: constant 0

        // Registers:
        // r0 = n (argument)
        // r1 = 1 (constant)
        // r2 = n <= 1 (condition)
        // r3 = 1 (for tuple)
        // r4 = 0 (for tuple)
        // r5 = n - 1
        // r6 = prev (tuple result from recursive call)
        // r7 = prev.0
        // r8 = prev.1
        // r9 = prev.0 + prev.1

        // IP=0: r1 = 1
        chunk.code.push(Instruction::LoadConst(1, 0));
        // IP=1: r2 = n <= 1
        chunk.code.push(Instruction::LeInt(2, 0, 1));
        // IP=2: if !(n <= 1) jump to else at IP=7 (offset = 7-2-1 = 4)
        chunk.code.push(Instruction::JumpIfFalse(2, 4));
        // IP=3: r3 = 1
        chunk.code.push(Instruction::LoadConst(3, 0));
        // IP=4: r4 = 0
        chunk.code.push(Instruction::LoadConst(4, 1));
        // IP=5: r0 = (r3, r4) = (1, 0)
        chunk.code.push(Instruction::MakeTuple(0, vec![3, 4].into()));
        // IP=6: return r0
        chunk.code.push(Instruction::Return(0));
        // IP=7: r5 = n - 1
        chunk.code.push(Instruction::SubInt(5, 0, 1));
        // IP=8: r6 = fibPair(r5)
        chunk.code.push(Instruction::CallSelf(6, vec![5].into()));
        // IP=9: r7 = r6.0 (prev.0)
        chunk.code.push(Instruction::GetTupleField(7, 6, 0));
        // IP=10: r8 = r6.1 (prev.1)
        chunk.code.push(Instruction::GetTupleField(8, 6, 1));
        // IP=11: r9 = r7 + r8 (prev.0 + prev.1)
        chunk.code.push(Instruction::AddInt(9, 7, 8));
        // IP=12: r0 = (r9, r7) = (prev.0+prev.1, prev.0)
        chunk.code.push(Instruction::MakeTuple(0, vec![9, 7].into()));
        // IP=13: return r0
        chunk.code.push(Instruction::Return(0));

        chunk.register_count = 10;

        FunctionValue {
            name: "fibPair".to_string(),
            arity: 1,
            param_names: vec!["n".to_string()],
            code: Arc::new(chunk),
            module: None,
            source_span: None,
            jit_code: None,
            call_count: AtomicU32::new(0),
            debug_symbols: vec![],
            source_code: None,
            source_file: None,
            doc: None,
            signature: None,
            param_types: vec![],
            return_type: None, required_params: None,
        }
    }

    #[test]
    fn test_jit_tuple_pair() {
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_fib_pair_function();

        // Detect should succeed
        let tuple_arity = jit.detect_tuple_function(&func);
        eprintln!("[JIT] detect_tuple_function result: {:?}", tuple_arity);
        assert!(tuple_arity.is_ok(), "Should detect as tuple function");
        assert_eq!(tuple_arity.unwrap(), 2);

        // Compile
        jit.compile_tuple_function(0, &func).expect("Tuple JIT compilation failed");

        // Get compiled function
        let native_fn = jit.get_tuple_pair_function_1(0).expect("Tuple pair function not compiled");

        // Test: fibPair(0) = (1, 0)
        assert_eq!(native_fn(0), (1, 0));
        // Test: fibPair(1) = (1, 0)
        assert_eq!(native_fn(1), (1, 0));
        // Test: fibPair(2) = (1+0, 1) = (1, 1)
        assert_eq!(native_fn(2), (1, 1));
        // Test: fibPair(3) = (1+1, 1) = (2, 1)
        assert_eq!(native_fn(3), (2, 1));
        // Test: fibPair(10) = (55, ?)
        let result = native_fn(10);
        assert_eq!(result.0, 55);
        // Test: fibPair(20) = (6765, ?)
        let result = native_fn(20);
        assert_eq!(result.0, 6765);

        eprintln!("[JIT] Tuple pair test passed! fibPair(20) = {:?}", result);
    }

    /// Create a string match function for testing:
    /// parseCommand(cmd) = match cmd {
    ///     "start" -> 1
    ///     "stop" -> 2
    ///     "restart" -> 3
    ///     _ -> 0
    /// }
    fn make_string_match_function() -> FunctionValue {
        let mut chunk = Chunk::new();

        // Constants:
        // 0: "start"
        // 1: Int64(1)
        // 2: "stop"
        // 3: Int64(2)
        // 4: "restart"
        // 5: Int64(3)
        // 6: Int64(0)
        chunk.constants.push(Value::String(Arc::new("start".to_string())));
        chunk.constants.push(Value::Int64(1));
        chunk.constants.push(Value::String(Arc::new("stop".to_string())));
        chunk.constants.push(Value::Int64(2));
        chunk.constants.push(Value::String(Arc::new("restart".to_string())));
        chunk.constants.push(Value::Int64(3));
        chunk.constants.push(Value::Int64(0));

        // Registers: r0 = cmd (arg), r1 = test result, r2 = return value
        // Bytecode:
        // 0: TestConst(r1, r0, c0)       # r1 = cmd == "start"
        // 1: JumpIfFalse(r1, +2)         # if not, skip to ip 4
        // 2: LoadConst(r2, c1)           # r2 = 1
        // 3: Return(r2)
        // 4: TestConst(r1, r0, c2)       # r1 = cmd == "stop"
        // 5: JumpIfFalse(r1, +2)         # if not, skip to ip 8
        // 6: LoadConst(r2, c3)           # r2 = 2
        // 7: Return(r2)
        // 8: TestConst(r1, r0, c4)       # r1 = cmd == "restart"
        // 9: JumpIfFalse(r1, +2)         # if not, skip to ip 12
        // 10: LoadConst(r2, c5)          # r2 = 3
        // 11: Return(r2)
        // 12: LoadConst(r2, c6)          # r2 = 0 (default)
        // 13: Return(r2)
        chunk.code.push(Instruction::TestConst(1, 0, 0));     // ip 0
        chunk.code.push(Instruction::JumpIfFalse(1, 2));       // ip 1 → ip 4
        chunk.code.push(Instruction::LoadConst(2, 1));         // ip 2
        chunk.code.push(Instruction::Return(2));               // ip 3
        chunk.code.push(Instruction::TestConst(1, 0, 2));     // ip 4
        chunk.code.push(Instruction::JumpIfFalse(1, 2));       // ip 5 → ip 8
        chunk.code.push(Instruction::LoadConst(2, 3));         // ip 6
        chunk.code.push(Instruction::Return(2));               // ip 7
        chunk.code.push(Instruction::TestConst(1, 0, 4));     // ip 8
        chunk.code.push(Instruction::JumpIfFalse(1, 2));       // ip 9 → ip 12
        chunk.code.push(Instruction::LoadConst(2, 5));         // ip 10
        chunk.code.push(Instruction::Return(2));               // ip 11
        chunk.code.push(Instruction::LoadConst(2, 6));         // ip 12
        chunk.code.push(Instruction::Return(2));               // ip 13

        chunk.register_count = 3;

        FunctionValue {
            name: "parseCommand".to_string(),
            arity: 1,
            param_names: vec!["cmd".to_string()],
            code: Arc::new(chunk),
            module: None,
            source_span: None,
            jit_code: None,
            call_count: AtomicU32::new(0),
            debug_symbols: vec![],
            source_code: None,
            source_file: None,
            doc: None,
            signature: None,
            param_types: vec![],
            return_type: None,
            required_params: None,
        }
    }

    #[test]
    fn test_jit_string_match() {
        let config = JitConfig::default();
        let mut jit = JitCompiler::new(config).unwrap();

        let func = make_string_match_function();

        // Detect should succeed
        let detect = jit.detect_string_match_function(&func);
        eprintln!("[JIT] detect_string_match_function result: {:?}", detect);
        assert!(detect.is_ok(), "Should detect as string match function");

        // Compile
        jit.compile_string_match_function(0, &func).expect("String match JIT compilation failed");

        // Get compiled function
        let native_fn = jit.get_string_match_function(0).expect("String match function not compiled");

        // Test with various strings
        let test = |s: &str| -> i64 {
            native_fn(s.as_ptr(), s.len() as i64)
        };

        assert_eq!(test("start"), 1);
        assert_eq!(test("stop"), 2);
        assert_eq!(test("restart"), 3);
        assert_eq!(test("unknown"), 0);
        assert_eq!(test(""), 0);
        assert_eq!(test("star"), 0);    // prefix of "start" but not equal
        assert_eq!(test("starts"), 0);  // "start" is prefix but not equal

        eprintln!("[JIT] String match test passed!");
    }
}
