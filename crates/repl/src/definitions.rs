//! The definitions in a source text that can have syntax errors.

use std::ops::Range;

use nostos_syntax::ast::{Ident, Span, Visibility};
use nostos_syntax::Token;

/// Splits a part of a file where a line has the indentation of the first one.
pub fn split_definitions(text: &str, range: Range<usize>) -> Vec<Range<usize>> {
    let indentation = |line: &str| line.len() - line.trim_start().len();
    let is_code = |line: &str| !line.trim().is_empty() && !line.trim_start().starts_with('#');
    let mut lines = Vec::new();
    let mut at = range.start;
    for line in text[range.clone()].split_inclusive('\n') {
        lines.push((at, line));
        at += line.len();
    }
    let outer = lines.iter().find(|(_, line)| is_code(line)).map_or(0, |(_, line)| indentation(line));
    let mut starts = Vec::new();
    // The blocks that are open when the body of a `module` is not indented
    let mut open = 0;
    for (i, &(start, line)) in lines.iter().enumerate() {
        let code = line.trim();
        if !is_code(line) || indentation(line) != outer {
            continue;
        }
        if code == "end" {
            open = usize::max(open, 1) - 1;
            continue;
        }
        if open == 0 && code.starts_with(|c: char| c.is_alphabetic() || c == '_' || c == '@') {
            starts.push(start);
        }
        let is_module = code.starts_with("module ") || code.starts_with("pub module ");
        let next = lines[i + 1..].iter().find(|(_, line)| is_code(line));
        let is_flat = next.is_some_and(|(_, line)| indentation(line) == outer && line.trim() != "end");
        let is_impl = code.starts_with("trait ") || (code.contains(": ") && !code.contains(['(', '=']));
        if (is_module && is_flat) || (open > 0 && (is_module || is_impl)) {
            open += 1;
        }
    }
    let ends = starts.iter().skip(1).copied().chain([range.end]);
    starts.iter().zip(ends).map(|(&start, end)| start..end).collect()
}

/// The name and the body of a `module` block.
pub fn module_block(text: &str, range: &Range<usize>) -> Option<(Ident, Visibility, Range<usize>)> {
    let mut tokens = nostos_syntax::lex(&text[range.clone()]);
    let (mut token, _) = tokens.next()?;
    let mut visibility = Visibility::Private;
    if token == Token::Pub {
        visibility = Visibility::Public;
        token = tokens.next()?.0;
    }
    let (Token::Module, (Token::UpperIdent(name), span)) = (token, tokens.next()?) else { return None };
    let start = range.start + span.start;
    let body = range.start + span.end;
    let end = body + text[body..range.end].trim_end().strip_suffix("end").map_or(range.end - body, str::len);
    Some((Ident::new(name.clone(), Span::new(start, start + name.len())), visibility, body..end))
}

/// The function, type or trait that a definition starts to define.
pub fn defined_name(text: &str, range: &Range<usize>) -> Option<(Ident, Visibility)> {
    let mut tokens = nostos_syntax::lex(&text[range.clone()]).peekable();
    let is_public = tokens.next_if(|(token, _)| *token == Token::Pub).is_some();
    let is_type = tokens.next_if(|(token, _)| matches!(token, Token::Type | Token::Trait)).is_some();
    let (name, span) = match tokens.next()? {
        (Token::UpperIdent(name), span) if is_type => (name, span),
        (Token::LowerIdent(name), span) => {
            let (next, _) = tokens.next()?;
            matches!(next, Token::LParen | Token::LBracket | Token::Eq).then_some((name, span))?
        }
        _ => return None,
    };
    let start = range.start + span.start;
    let visibility = if is_public { Visibility::Public } else { Visibility::Private };
    Some((Ident::new(name.clone(), Span::new(start, start + name.len())), visibility))
}
