//! Error reporting with source locations and beautiful formatting.
//!
//! Uses ariadne for rich error output with source code snippets.

use ariadne::{Color, ColorGenerator, Config, IndexType, Label, Report, ReportKind, Source};
use std::fmt;
use std::io::Write;

use crate::ast::Span;

/// The kind of error that occurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Syntax/parsing error
    Parse,
    /// Compilation error (semantic)
    Compile,
    /// Runtime error
    Runtime,
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ErrorKind::Parse => write!(f, "parse error"),
            ErrorKind::Compile => write!(f, "compile error"),
            ErrorKind::Runtime => write!(f, "runtime error"),
        }
    }
}

/// A source-located error with optional hints and notes.
#[derive(Debug, Clone)]
pub struct SourceError {
    /// The main error message
    pub message: String,
    /// The source location of the error
    pub span: Span,
    /// The kind of error
    pub kind: ErrorKind,
    /// An optional hint for fixing the error
    pub hint: Option<String>,
    /// Additional notes providing context
    pub notes: Vec<String>,
    /// Secondary labels pointing to related code
    pub labels: Vec<(Span, String)>,
}

impl SourceError {
    /// Create a new error at the given span.
    pub fn new(kind: ErrorKind, message: impl Into<String>, span: Span) -> Self {
        Self {
            message: message.into(),
            span,
            kind,
            hint: None,
            notes: Vec::new(),
            labels: Vec::new(),
        }
    }

    /// Create a parse error.
    pub fn parse(message: impl Into<String>, span: Span) -> Self {
        Self::new(ErrorKind::Parse, message, span)
    }

    /// Create a compile error.
    pub fn compile(message: impl Into<String>, span: Span) -> Self {
        Self::new(ErrorKind::Compile, message, span)
    }

    /// Create a runtime error.
    pub fn runtime(message: impl Into<String>, span: Span) -> Self {
        Self::new(ErrorKind::Runtime, message, span)
    }

    /// Add a hint for how to fix the error.
    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    /// Add a note providing additional context.
    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    /// Add a secondary label pointing to related code.
    pub fn with_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push((span, message.into()));
        self
    }

    /// Format the error using ariadne for beautiful output.
    pub fn format(&self, filename: &str, source: &str) -> String {
        let mut output = Vec::new();
        self.write_formatted(&mut output, filename, source)
            .expect("writing to Vec should not fail");
        String::from_utf8(output).expect("ariadne output should be valid UTF-8")
    }

    /// Write the formatted error to a writer.
    pub fn write_formatted<W: Write>(
        &self,
        writer: &mut W,
        filename: &str,
        source: &str,
    ) -> std::io::Result<()> {
        let report_kind = match self.kind {
            ErrorKind::Parse => ReportKind::Error,
            ErrorKind::Compile => ReportKind::Error,
            ErrorKind::Runtime => ReportKind::Error,
        };

        let primary_color = match self.kind {
            ErrorKind::Parse => Color::Red,
            ErrorKind::Compile => Color::Magenta,
            ErrorKind::Runtime => Color::Yellow,
        };

        let mut colors = ColorGenerator::new();

        // Spans are byte offsets into the source. ariadne counts chars by default,
        // which shifts or drops the location after any multibyte character.
        let mut builder = Report::build(report_kind, filename, self.span.start)
            .with_config(Config::default().with_index_type(IndexType::Byte))
            .with_message(&self.message)
            .with_label(
                Label::new((filename, self.span.start..self.span.end))
                    .with_message(&self.message)
                    .with_color(primary_color),
            );

        // Add secondary labels
        for (span, msg) in &self.labels {
            let color = colors.next();
            builder = builder.with_label(
                Label::new((filename, span.start..span.end))
                    .with_message(msg)
                    .with_color(color),
            );
        }

        // Add hint if present
        if let Some(hint) = &self.hint {
            builder = builder.with_help(hint);
        }

        // Add notes
        for note in &self.notes {
            builder = builder.with_note(note);
        }

        let report = builder.finish();
        report.write((filename, Source::from(source)), writer)
    }

    /// Print the error to stderr.
    pub fn eprint(&self, filename: &str, source: &str) {
        self.write_formatted(&mut std::io::stderr(), filename, source)
            .expect("writing to stderr should not fail");
    }

    /// Format the error as a JSON object for IDE integration.
    pub fn to_json(&self, filename: &str, source: &str) -> String {
        let (line, column) = offset_to_line_col(source, self.span.start);
        let (end_line, end_column) = offset_to_line_col(source, self.span.end);
        let severity = match self.kind {
            ErrorKind::Parse => "error",
            ErrorKind::Compile => "error",
            ErrorKind::Runtime => "warning",
        };
        let kind = match self.kind {
            ErrorKind::Parse => "parse",
            ErrorKind::Compile => "compile",
            ErrorKind::Runtime => "runtime",
        };

        let mut json = format!(
            "{{\"file\":{},\"line\":{},\"column\":{},\"endLine\":{},\"endColumn\":{},\"severity\":{},\"kind\":{},\"message\":{}",
            json_escape(filename), line, column, end_line, end_column,
            json_escape(severity), json_escape(kind), json_escape(&self.message)
        );

        if let Some(hint) = &self.hint {
            json.push_str(&format!(",\"hint\":{}", json_escape(hint)));
        }

        if !self.notes.is_empty() {
            json.push_str(",\"notes\":[");
            for (i, note) in self.notes.iter().enumerate() {
                if i > 0 { json.push(','); }
                json.push_str(&json_escape(note));
            }
            json.push(']');
        }

        if !self.labels.is_empty() {
            json.push_str(",\"labels\":[");
            for (i, (span, msg)) in self.labels.iter().enumerate() {
                if i > 0 { json.push(','); }
                let (l, c) = offset_to_line_col(source, span.start);
                let (el, ec) = offset_to_line_col(source, span.end);
                json.push_str(&format!(
                    "{{\"line\":{},\"column\":{},\"endLine\":{},\"endColumn\":{},\"message\":{}}}",
                    l, c, el, ec, json_escape(msg)
                ));
            }
            json.push(']');
        }

        json.push('}');
        json
    }
}

/// Escape a string for JSON output.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Helper to convert byte offset to line and column.
pub fn offset_to_line_col(source: &str, offset: usize) -> (usize, usize) {
    let mut line = 1;
    let mut col = 1;
    for (i, c) in source.char_indices() {
        if i >= offset {
            break;
        }
        if c == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

/// Format multiple errors.
pub fn format_errors(errors: &[SourceError], filename: &str, source: &str) -> String {
    let mut output = String::new();
    for error in errors {
        output.push_str(&error.format(filename, source));
        output.push('\n');
    }
    output
}

/// Print multiple errors to stderr.
pub fn eprint_errors(errors: &[SourceError], filename: &str, source: &str) {
    for error in errors {
        error.eprint(filename, source);
    }
}

// Common error constructors for compile-time errors

impl SourceError {
    /// Unknown variable error.
    pub fn unknown_variable(name: &str, span: Span) -> Self {
        Self::compile(format!("unknown variable `{}`", name), span)
            .with_hint(format!("did you mean to define `{}` first?", name))
    }

    /// Unknown function error.
    pub fn unknown_function(name: &str, span: Span) -> Self {
        Self::compile(format!("unknown function `{}`", name), span)
            .with_hint("make sure the function is defined before it's called")
    }

    /// Unknown type error.
    pub fn unknown_type(name: &str, span: Span) -> Self {
        Self::compile(format!("unknown type `{}`", name), span)
            .with_hint("types must be defined with 'type Name = ...'")
    }

    /// Duplicate definition error.
    pub fn duplicate_definition(name: &str, span: Span, original_span: Option<Span>) -> Self {
        let mut err = Self::compile(format!("`{}` is defined multiple times", name), span);
        if let Some(orig) = original_span {
            err = err.with_label(orig, "first defined here");
        }
        err
    }

    /// Arity mismatch error.
    pub fn arity_mismatch(name: &str, expected: usize, found: usize, span: Span) -> Self {
        Self::compile(
            format!(
                "function `{}` expects {} argument{}, but {} {} provided",
                name,
                expected,
                if expected == 1 { "" } else { "s" },
                found,
                if found == 1 { "was" } else { "were" }
            ),
            span,
        )
    }

    /// Type mismatch error.
    pub fn type_mismatch(expected: &str, found: &str, span: Span) -> Self {
        Self::compile(
            format!("type mismatch: expected `{}`, found `{}`", expected, found),
            span,
        )
        .with_hint(format!("try converting the value to `{}`", expected))
    }

    /// Invalid pattern error.
    pub fn invalid_pattern(span: Span, context: &str) -> Self {
        Self::compile(format!("invalid pattern in {}", context), span)
    }

    /// Private access error.
    pub fn private_access(name: &str, module: &str, span: Span) -> Self {
        Self::compile(
            format!(
                "cannot access private function `{}` from outside module `{}`",
                name, module
            ),
            span,
        )
        .with_hint(format!(
            "consider making `{}` public with 'pub' keyword",
            name
        ))
    }

    /// Unknown trait error.
    pub fn unknown_trait(name: &str, span: Span) -> Self {
        Self::compile(format!("unknown trait `{}`", name), span)
            .with_hint("traits must be defined with 'trait Name ... end'")
    }

    /// Missing trait method error.
    pub fn missing_trait_method(method: &str, ty: &str, trait_name: &str, span: Span) -> Self {
        Self::compile(
            format!(
                "type `{}` does not implement method `{}` required by trait `{}`",
                ty, method, trait_name
            ),
            span,
        )
        .with_hint(format!("add the method: `{}(self) = ...`", method))
    }

    /// Not implemented error (for features under development).
    pub fn not_implemented(feature: &str, span: Span) -> Self {
        Self::compile(format!("{} is not yet implemented", feature), span)
            .with_note("this feature is planned for a future version")
    }

    /// Method not found error (for UFCS method calls like `x.foo()`).
    pub fn method_not_found(method: &str, receiver_type: &str, span: Span) -> Self {
        Self::compile(
            format!("no method `{}` found for type `{}`", method, receiver_type),
            span,
        )
        .with_hint(format!(
            "the type `{}` does not have a method named `{}`",
            receiver_type, method
        ))
    }

    /// Missing else branch in if expression used as value.
    pub fn missing_else_branch(then_type: &str, span: Span) -> Self {
        Self::compile(
            format!(
                "`if` without `else` cannot return a value of type `{}`",
                then_type
            ),
            span,
        )
        .with_hint("add an `else` branch, or change the `then` branch to return `()`")
        .with_note("an `if` expression without `else` returns `()` (unit) when the condition is false")
    }

    /// If branch type mismatch.
    pub fn if_branch_type_mismatch(then_type: &str, else_type: &str, span: Span) -> Self {
        Self::compile(
            format!(
                "`if` and `else` branches have incompatible types: `{}` vs `{}`",
                then_type, else_type
            ),
            span,
        )
        .with_hint("both branches must return the same type")
    }

    /// Unknown variable with similar name suggestions.
    pub fn unknown_variable_with_suggestions(name: &str, suggestions: &[String], span: Span) -> Self {
        let err = Self::compile(format!("cannot find value `{}` in this scope", name), span);
        if suggestions.is_empty() {
            err.with_hint(format!("did you mean to define `{}` first?", name))
        } else if suggestions.len() == 1 {
            err.with_hint(format!("did you mean `{}`?", suggestions[0]))
        } else {
            err.with_hint(format!("did you mean one of: {}?", suggestions.join(", ")))
        }
    }

    /// Match pattern type mismatch.
    pub fn match_pattern_type_mismatch(scrutinee_type: &str, pattern_type: &str, span: Span) -> Self {
        Self::compile(
            format!(
                "pattern type `{}` does not match the matched value type `{}`",
                pattern_type, scrutinee_type
            ),
            span,
        )
        .with_hint(format!(
            "the value being matched has type `{}`, but the pattern expects `{}`",
            scrutinee_type, pattern_type
        ))
    }

    /// Condition type error (non-boolean condition).
    pub fn condition_not_bool(found_type: &str, span: Span) -> Self {
        Self::compile(
            format!(
                "expected `Bool` condition, found `{}`",
                found_type
            ),
            span,
        )
        .with_hint("the condition in `if` must be a boolean expression")
    }

    /// Wrong argument type.
    pub fn argument_type_mismatch(param_name: &str, expected: &str, found: &str, span: Span) -> Self {
        Self::compile(
            format!(
                "mismatched types for argument `{}`: expected `{}`, found `{}`",
                param_name, expected, found
            ),
            span,
        )
    }

    /// Binary operator type mismatch.
    pub fn binary_op_type_mismatch(op: &str, left_type: &str, right_type: &str, span: Span) -> Self {
        Self::compile(
            format!(
                "cannot apply operator `{}` to types `{}` and `{}`",
                op, left_type, right_type
            ),
            span,
        )
        .with_hint(format!(
            "operator `{}` requires both operands to be the same numeric type",
            op
        ))
    }

    /// String concatenation type error.
    pub fn concat_type_mismatch(found_type: &str, span: Span) -> Self {
        Self::compile(
            format!(
                "cannot concatenate `String` with `{}`",
                found_type
            ),
            span,
        )
        .with_hint("use `show()` to convert to string, e.g., `\"text\" ++ show(value)`")
    }
}

// Runtime error constructors

impl SourceError {
    /// Division by zero error.
    pub fn division_by_zero(span: Span) -> Self {
        Self::runtime("division by zero", span)
            .with_hint("check that the divisor is not zero before dividing")
    }

    /// Index out of bounds error.
    pub fn index_out_of_bounds(index: i64, length: usize, span: Span) -> Self {
        Self::runtime(
            format!(
                "index {} is out of bounds for collection of length {}",
                index, length
            ),
            span,
        )
        .with_hint("indices start at 0 and must be less than the length")
    }

    /// Pattern match failed error.
    pub fn match_failed(span: Span) -> Self {
        Self::runtime("no pattern matched the value", span)
            .with_hint("add a catch-all pattern like `_` or `other`")
    }

    /// Assertion failed error.
    pub fn assertion_failed(message: &str, span: Span) -> Self {
        Self::runtime(format!("assertion failed: {}", message), span)
    }
}

/// Convert a chumsky parse error to a SourceError.
pub fn parse_error_to_source_error<T: std::fmt::Display + std::hash::Hash + Eq>(
    error: &chumsky::error::Simple<T>,
) -> SourceError {
    let span = Span::new(error.span().start, error.span().end);

    // Handle custom errors (from try_map with explicit messages) first
    // Use the custom message as the primary error message
    if let chumsky::error::SimpleReason::Custom(custom_msg) = error.reason() {
        // Split on first newline: first line is the main message, rest are notes
        let mut lines = custom_msg.splitn(2, '\n');
        let main_msg = lines.next().unwrap_or(custom_msg.as_str());
        let mut err = SourceError::parse(main_msg, span);
        if let Some(rest) = lines.next() {
            err = err.with_note(rest.to_string());
        }
        return err;
    }

    // An unclosed delimiter (see `unclosed_delimiter_error` in the parser) is
    // reported where the closing delimiter is missing, with the opener as a
    // secondary label.
    if let chumsky::error::SimpleReason::Unclosed { span: unclosed_span, delimiter } = error.reason() {
        let close = error
            .expected()
            .filter_map(|e| e.as_ref().map(|t| format!("`{}`", t)))
            .next()
            .unwrap_or_else(|| "closing delimiter".to_string());
        // `found` is only set when a closing delimiter of the wrong kind is the
        // mistake itself. Otherwise the span marks where the closer is missing.
        let message = match error.found() {
            Some(found) => format!("expected {}, found `{}`", close, found),
            None => format!("missing {}", close),
        };
        return SourceError::parse(message, span)
            .with_label(
                Span::new(unclosed_span.start, unclosed_span.end),
                format!("unclosed `{}`", delimiter),
            )
            .with_hint(format!("add {} to close the `{}`", close, delimiter));
    }

    let message = if let Some(label) = error.label() {
        format!("expected {}", label)
    } else {
        let expected: Vec<String> = error
            .expected()
            .filter_map(|e| e.as_ref().map(|t| format!("`{}`", t)))
            .collect();

        let found = error.found().map(|t| format!("`{}`", t)).unwrap_or_else(|| "end of input".to_string());

        if expected.is_empty() {
            format!("unexpected {}", found)
        } else if expected.len() == 1 {
            format!("expected {}, found {}", expected[0], found)
        } else if expected.len() <= 4 {
            format!("expected one of {}, found {}", expected.join(", "), found)
        } else {
            // For very long lists, just show a helpful message
            format!("unexpected {} (expected expression or statement)", found)
        }
    };

    SourceError::parse(message, span)
}

/// Convert multiple chumsky parse errors to SourceErrors.
pub fn parse_errors_to_source_errors<T: std::fmt::Display + std::hash::Hash + Eq>(
    errors: &[chumsky::error::Simple<T>],
) -> Vec<SourceError> {
    errors.iter().map(parse_error_to_source_error).collect()
}

/// Convert multiple chumsky parse errors to SourceErrors, with source context for better diagnostics.
/// When source is provided, the function can add context-aware hints based on surrounding code.
pub fn parse_errors_to_source_errors_with_source<T: std::fmt::Display + std::hash::Hash + Eq>(
    errors: &[chumsky::error::Simple<T>],
    source: &str,
) -> Vec<SourceError> {
    errors.iter().map(|error| {
        let mut err = parse_error_to_source_error(error);
        // Check if we have an "unexpected `=>`" error - might be a lambda with receive(pid) inside
        // Look at the source after the `=>` position to check for receive(...)
        if err.message.contains("unexpected `=>`") || err.message.contains("found `=>`") {
            let after_pos = error.span().end;
            let rest_of_source = &source[after_pos.min(source.len())..];
            let trimmed = rest_of_source.trim_start();
            if trimmed.starts_with("receive(") || trimmed.contains(" receive(") {
                err = err.with_note(
                    "`receive` cannot be called as a function with parentheses.\n\
                     Use block syntax: `receive { pattern -> expr }`\n\
                     Example: `receive { msg -> msg }` receives any message.\n\
                     If you need to receive from a specific pid, use a pattern guard or separate helper."
                        .to_string(),
                );
            }
        }
        err
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_formatting() {
        let source = "main() = x + 1";
        let span = Span::new(9, 10); // 'x'
        let err = SourceError::unknown_variable("x", span);
        let output = err.format("test.nos", source);

        assert!(output.contains("unknown variable"));
        assert!(output.contains("x"));
    }

    #[test]
    fn test_error_formatting_after_multibyte_chars() {
        // Spans are byte offsets. Multibyte characters before the error must not
        // shift the reported location (‾ is 3 bytes in UTF-8).
        let source = "# ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾\nmain() = {\n    g = f(\"x\")\n    g\n}\n";
        let start = source.find("f(\"x\")").unwrap();
        let span = Span::new(start, start + "f(\"x\")".len());
        let err = SourceError::unknown_variable("f", span);
        let output = err.format("test.nos", source);
        let plain = String::from_utf8(strip_ansi(output.as_bytes())).unwrap();

        assert!(plain.contains("test.nos:3:9"), "wrong location in:\n{}", plain);
        assert!(plain.contains("g = f(\"x\")"), "source line missing in:\n{}", plain);
    }

    fn strip_ansi(bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == 0x1b {
                while i < bytes.len() && bytes[i] != b'm' {
                    i += 1;
                }
                i += 1;
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        out
    }

    #[test]
    fn test_offset_to_line_col() {
        let source = "line1\nline2\nline3";
        assert_eq!(offset_to_line_col(source, 0), (1, 1));
        assert_eq!(offset_to_line_col(source, 5), (1, 6));
        assert_eq!(offset_to_line_col(source, 6), (2, 1));
        assert_eq!(offset_to_line_col(source, 12), (3, 1));
    }

    #[test]
    fn test_error_with_hint_and_note() {
        let source = "fn test() = undefined";
        let span = Span::new(12, 21);
        let err = SourceError::unknown_variable("undefined", span)
            .with_note("variables must be in scope to be used");

        let output = err.format("test.nos", source);
        assert!(output.contains("undefined"));
    }

    #[test]
    fn test_json_escape() {
        assert_eq!(json_escape("hello"), "\"hello\"");
        assert_eq!(json_escape("say \"hi\""), "\"say \\\"hi\\\"\"");
        assert_eq!(json_escape("back\\slash"), "\"back\\\\slash\"");
        assert_eq!(json_escape("line\nbreak"), "\"line\\nbreak\"");
        assert_eq!(json_escape("tab\there"), "\"tab\\there\"");
        assert_eq!(json_escape("cr\rhere"), "\"cr\\rhere\"");
        // Control character below U+0020
        let s = String::from("\x01");
        assert_eq!(json_escape(&s), "\"\\u0001\"");
    }

    #[test]
    fn test_to_json_basic() {
        let source = "main() = x + 1";
        let span = Span::new(9, 10);
        let err = SourceError::compile("unknown variable `x`", span);
        let json_str = err.to_json("test.nos", source);

        // Parse as JSON to validate structure
        assert!(json_str.starts_with('{'));
        assert!(json_str.ends_with('}'));
        assert!(json_str.contains("\"file\":\"test.nos\""));
        assert!(json_str.contains("\"severity\":\"error\""));
        assert!(json_str.contains("\"kind\":\"compile\""));
        assert!(json_str.contains("\"message\":\"unknown variable `x`\""));
        assert!(json_str.contains("\"line\":1"));
        assert!(json_str.contains("\"column\":10"));
    }

    #[test]
    fn test_to_json_with_hint_notes_labels() {
        let source = "x = 1\nx = 2";
        let err = SourceError::compile("duplicate definition", Span::new(6, 11))
            .with_hint("rename one of them")
            .with_note("first defined on line 1")
            .with_label(Span::new(0, 5), "first defined here");
        let json_str = err.to_json("test.nos", source);

        assert!(json_str.contains("\"hint\":\"rename one of them\""));
        assert!(json_str.contains("\"notes\":[\"first defined on line 1\"]"));
        assert!(json_str.contains("\"labels\":[{"));
        assert!(json_str.contains("\"message\":\"first defined here\""));
    }

    #[test]
    fn test_to_json_kind_field() {
        let source = "bad";
        let parse_err = SourceError::parse("unexpected token", Span::new(0, 3));
        let compile_err = SourceError::compile("type error", Span::new(0, 3));
        let runtime_err = SourceError::runtime("division by zero", Span::new(0, 3));

        assert!(parse_err.to_json("f.nos", source).contains("\"kind\":\"parse\""));
        assert!(compile_err.to_json("f.nos", source).contains("\"kind\":\"compile\""));
        assert!(runtime_err.to_json("f.nos", source).contains("\"kind\":\"runtime\""));
        assert!(runtime_err.to_json("f.nos", source).contains("\"severity\":\"warning\""));
    }

    #[test]
    fn test_to_json_message_with_special_chars() {
        let source = "test";
        let err = SourceError::compile("expected `Int`, found \"String\"", Span::new(0, 4));
        let json_str = err.to_json("test.nos", source);
        // Verify quotes in message are escaped
        assert!(json_str.contains("\\\"String\\\""));
    }
}
