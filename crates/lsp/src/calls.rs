//! Finds the call that surrounds the cursor.
//!
//! A program is almost never complete while it is written, and an open string
//! or bracket is the normal case. That is why this scans the text itself
//! instead of using the lexer, which gives up on an open string.

/// Keywords that can stand before a parenthesis without being called.
const NOT_CALLABLE: &[&str] = &[
    "if", "then", "else", "match", "when", "do", "not", "while", "for", "to", "return", "try",
    "catch", "finally", "end",
];

#[derive(PartialEq)]
enum Open {
    /// `(`, `[` or `{`
    Bracket(char),
    /// A string with this quote
    Text(char),
    /// `${` in a string
    Interpolation,
}

struct Frame {
    open: Open,
    /// Offset of the opening character
    at: usize,
    /// Commas directly inside
    commas: usize,
}

/// The name of the innermost call that is open at `cursor`, and the index of
/// the argument that the cursor is in.
///
/// A parenthesis without a function name in front is a tuple or a grouping, so
/// `f((1, ` is in the first argument of `f`. A call of something that is not a
/// name, such as `f(1).g(2, `, has no name to give, and the result is None.
///
/// A string can go on over several lines. When a definition has one that is
/// never closed, it is more likely that the quote at the end of the line is
/// missing, so all the strings of that definition end with their line.
pub fn enclosing_call(content: &str, cursor: usize) -> Option<(&str, usize)> {
    let mut start = 0;
    let mut is_never_closed = None;
    let rest = scan(content, false, |at, stack| {
        if at <= cursor {
            start = at;
        } else if is_never_closed.is_none() {
            is_never_closed = Some(has_open_string(stack));
        }
    });
    let is_never_closed = is_never_closed.unwrap_or_else(|| has_open_string(&rest));
    let text = &content[start..cursor];
    let stack = scan(text, is_never_closed, |_, _| {});

    let parentheses = stack.iter().rev().filter(|frame| frame.open == Open::Bracket('('));
    for frame in parentheses {
        match callee(&text[..frame.at]) {
            Callee::Name(name) => return Some((name, frame.commas)),
            Callee::Expression => return None,
            Callee::Nothing => {}
        }
    }
    None
}

fn has_open_string(stack: &[Frame]) -> bool {
    stack.iter().any(|frame| frame.open == Open::Text('"'))
}

/// The brackets and strings that are open at the end of `text`. Those that are
/// open where a definition starts are given to `at_definition`, with the offset,
/// and end there.
fn scan(text: &str, strings_end_with_line: bool, mut at_definition: impl FnMut(usize, &[Frame])) -> Vec<Frame> {
    let mut stack: Vec<Frame> = Vec::new();
    let mut chars = text.char_indices().peekable();
    let mut at_line_start = true;

    while let Some((at, ch)) = chars.next() {
        let line_start = std::mem::replace(&mut at_line_start, ch == '\n');
        let rest = &text[at + ch.len_utf8()..];

        // A bracket or string that is never closed ends with its definition
        let in_text = matches!(stack.last(), Some(Frame { open: Open::Text(_), .. }));
        if line_start && starts_definition(&text[at..], in_text) {
            at_definition(at, &stack);
            stack.clear();
        }
        if ch == '\n' && strings_end_with_line {
            if let Some(first) = stack.iter().position(|frame| frame.open == Open::Text('"')) {
                stack.truncate(first);
            }
        }

        if let Some(Frame { open: Open::Text(quote), .. }) = stack.last() {
            if ch == *quote {
                stack.pop();
            } else if ch == '\\' {
                // The end of the line is not skipped where it ends the string
                chars.next_if(|(_, c)| !(strings_end_with_line && *c == '\n'));
            } else if ch == '$' && *quote == '"' && rest.starts_with('{') {
                chars.next();
                stack.push(Frame { open: Open::Interpolation, at, commas: 0 });
            }
            continue;
        }

        match ch {
            '"' => stack.push(Frame { open: Open::Text(ch), at, commas: 0 }),
            // An apostrophe opens a string only when another one closes it
            '\'' if rest.split('\n').next().is_some_and(|line| line.contains('\'')) => {
                stack.push(Frame { open: Open::Text(ch), at, commas: 0 });
            }
            '#' if rest.starts_with('*') => {
                let end = rest[1..].find("*#").map_or(text.len(), |i| at + 2 + i + 2);
                while chars.next_if(|(i, _)| *i < end).is_some() {}
            }
            '#' if !rest.starts_with('{') => {
                while chars.next_if(|(_, c)| *c != '\n').is_some() {}
            }
            '(' | '[' | '{' => stack.push(Frame { open: Open::Bracket(ch), at, commas: 0 }),
            ')' => close(&mut stack, '('),
            ']' => close(&mut stack, '['),
            '}' => close(&mut stack, '{'),
            ',' => {
                if let Some(frame) = stack.last_mut() {
                    frame.commas += 1;
                }
            }
            _ => {}
        }
    }
    stack
}

/// Closes the innermost `bracket`, and with it brackets inside it that were
/// left open. A bracket outside the current interpolation is out of reach.
fn close(stack: &mut Vec<Frame>, bracket: char) {
    for i in (0..stack.len()).rev() {
        match stack[i].open {
            Open::Bracket(open) if open == bracket => return stack.truncate(i),
            Open::Bracket(_) => {}
            Open::Interpolation if bracket == '{' => return stack.truncate(i),
            Open::Interpolation | Open::Text(_) => return,
        }
    }
}

/// What is called by a parenthesis.
enum Callee<'a> {
    /// A possibly qualified name
    Name(&'a str),
    /// A method of an expression, or the value of one
    Expression,
    /// Nothing: the parenthesis is a tuple or a grouping
    Nothing,
}

/// What a parenthesis after `before` calls.
fn callee(before: &str) -> Callee<'_> {
    if before.ends_with([')', ']']) {
        return Callee::Expression;
    }
    let before = before.trim_end_matches([' ', '\t']);
    let start = before
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_alphanumeric() || *c == '_' || *c == '.')
        .last()
        .map_or(before.len(), |(start, _)| start);
    let name = &before[start..];
    if name.starts_with('.') && !name.ends_with('.') {
        Callee::Expression
    } else if name.starts_with(|c: char| c.is_alphabetic() || c == '_')
        && !name.ends_with('.')
        && !NOT_CALLABLE.contains(&name)
    {
        Callee::Name(name)
    } else {
        Callee::Nothing
    }
}

/// Whether `text` starts with a line that begins a top-level definition: a
/// name in the first column, and a `=` that is not part of another operator,
/// or inside brackets or quotes. Text in a string that is still open can look
/// like a binding, so only a function counts there.
fn starts_definition(text: &str, in_text: bool) -> bool {
    let line = text.split('\n').next().unwrap_or("");
    if !line.starts_with(|c: char| c.is_alphabetic() || c == '_') {
        return false;
    }
    if in_text && !line.starts_with("pub ") {
        let after_name = line.trim_start_matches(|c: char| c.is_alphanumeric() || c == '_');
        if !after_name.starts_with('(') {
            return false;
        }
    }
    let bytes = line.as_bytes();
    let mut depth = 0;
    let mut quoted = false;
    bytes.iter().enumerate().any(|(i, b)| {
        match b {
            b'"' => quoted = !quoted,
            b'(' | b'[' | b'{' if !quoted => depth += 1,
            b')' | b']' | b'}' if !quoted => depth -= 1,
            _ => {}
        }
        *b == b'='
            && !quoted
            && depth == 0
            && !matches!(bytes.get(i + 1), Some(b'=' | b'>'))
            && !matches!(bytes[i - 1], b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/')
    })
}

#[cfg(test)]
mod tests {
    /// The call around the end of `text`.
    fn enclosing_call(text: &str) -> Option<(&str, usize)> {
        super::enclosing_call(text, text.len())
    }

    #[test]
    fn test_open_string_ends_with_its_line() {
        for (text, expected) in [
            ("main() = {\n  s = \"abc\n  add(1, §\n}\n", Some(("add", 1))),
            ("main() = {\n  s = \"abc\n  add(1, §\n}\n\nother() = \"x\"\n", Some(("add", 1))),
            ("main() = {\n  add(1, §\n  s = \"abc\n}\n", Some(("add", 1))),
            ("main() = {\n  s = f(\"abc ${g(1\n  add(1, §\n}\n", Some(("add", 1))),
            ("main() = {\n  s = f(1, \"abc§\n}\n", Some(("f", 1))),
            ("main() = {\n  s = \"abc\n  add(\"x\", §\n}\n", Some(("add", 1))),
            // Closed on another line, before and after the cursor
            ("main() = {\n  s = \"abc\n  add(1, \"\n  f(1, 2, §\n}\n", Some(("f", 2))),
            ("main() = {\n  s = f(1, \"abc\n  add(1, §\n  \")\n}\n", Some(("f", 1))),
            // In another definition
            ("a() = \"abc\n\nmain() = f(\"b\n  g(1, §\")\n", Some(("f", 0))),
        ] {
            let cursor = text.find('§').unwrap();
            assert_eq!(super::enclosing_call(&text.replace('§', ""), cursor), expected, "{text}");
        }
    }

    #[test]
    fn test_innermost_open_call() {
        for (text, expected) in [
            ("f(", Some(("f", 0))),
            ("f(g(1, ", Some(("g", 1))),
            ("f(g(1, 2), ", Some(("f", 1))),
            ("f([1, 2], ", Some(("f", 1))),
            ("f([1, ", Some(("f", 0))),
            ("f(x => { g(x), ", Some(("f", 0))),
            ("f(1, 2)", None),
            ("x = 1", None),
            ("geo.area(1, ", Some(("geo.area", 1))),
            ("f (1, ", Some(("f", 1))),
        ] {
            assert_eq!(enclosing_call(text), expected, "{text}");
        }
    }

    #[test]
    fn test_parenthesis_without_a_function_is_skipped() {
        for (text, expected) in [
            ("f((1, ", Some(("f", 0))),
            ("f(1, (2, 3), ", Some(("f", 2))),
            ("f(1 + (2", Some(("f", 0))),
            ("f(if (a, ", Some(("f", 0))),
            ("(1, ", None),
        ] {
            assert_eq!(enclosing_call(text), expected, "{text}");
        }
    }

    #[test]
    fn test_call_of_an_expression_has_no_name() {
        for text in [
            "f(P(1).move(2, ",
            "f(xs[0].get(1, ",
            "println(\"a,b\".replace(\"a\", ",
            "f(g(1)(2, ",
            "f(fs[0](1, ",
        ] {
            assert_eq!(enclosing_call(text), None, "{text}");
        }
        assert_eq!(enclosing_call("f(p.move(1, "), Some(("p.move", 1)));
        assert_eq!(enclosing_call("f(with(1, "), Some(("with", 1)), "not a keyword");
    }

    #[test]
    fn test_unclosed_string_ends_with_its_definition() {
        for (text, expected) in [
            ("a() = \"abc\nmain() = f(1, ", Some(("f", 1))),
            ("a() = \"abc\npub main() = f(1, ", Some(("f", 1))),
            ("f(\"\nname = x, \", ", Some(("f", 1))),
            ("main() = f(\ng(\"k = v\"), ", Some(("f", 1))),
            ("main() = f(\ng(k = 1), ", Some(("f", 1))),
        ] {
            assert_eq!(enclosing_call(text), expected, "{text}");
        }
    }

    #[test]
    fn test_strings_and_comments_do_not_count() {
        for (text, expected) in [
            (r#"f(")", "#, Some(("f", 1))),
            (r#"f("a, b", "#, Some(("f", 1))),
            (r#"f("a, "#, Some(("f", 0))),
            (r#"f("\"(, ", "#, Some(("f", 1))),
            ("f('(', ", Some(("f", 1))),
            ("f('a, (', ", Some(("f", 1))),
            ("f(1, # g(2, 3,\n  ", Some(("f", 1))),
            ("f(1, #* g(2,\n 3, *# 2, ", Some(("f", 2))),
            ("f(#{1, 2}, ", Some(("f", 1))),
            ("# don't\nf(1, ", Some(("f", 1))),
        ] {
            assert_eq!(enclosing_call(text), expected, "{text}");
        }
    }

    #[test]
    fn test_calls_in_interpolations() {
        for (text, expected) in [
            (r#"f("a, ${g(1, "#, Some(("g", 1))),
            (r#"f("a, ${g(1, 2)}, b", "#, Some(("f", 1))),
            (r#"f("${g("x, ${h(1, "#, Some(("h", 1))),
            (r#"f('${g(1', "#, Some(("f", 1))),
        ] {
            assert_eq!(enclosing_call(text), expected, "{text}");
        }
    }

    #[test]
    fn test_calls_over_several_lines() {
        for (text, expected) in [
            ("main() = f(1,\n  ", Some(("f", 1))),
            ("main() = {\n  f(\n    g(1, 2),\n    3,\n    ", Some(("f", 2))),
            ("main() = f(\nx, ", Some(("f", 1))),
            ("a() = f(1\n\nb() = { c, ", None),
        ] {
            assert_eq!(enclosing_call(text), expected, "{text}");
        }
    }

    #[test]
    fn test_text_outside_ascii() {
        assert_eq!(enclosing_call("f(\"blåbær 😀\", "), Some(("f", 1)));
    }
}
