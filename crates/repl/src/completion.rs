//! What the editors and the REPL need to know about the text around the cursor
//! to complete a name.

use nostos_syntax::lexer::{interpolation_end, lex};
use nostos_syntax::Token;

/// The name that is being written at a cursor. All offsets are in the text.
#[derive(Debug, PartialEq, Eq)]
pub struct NameAtCursor {
    /// Where the code around the name starts, which is inside the string when
    /// the name is part of an interpolation
    pub code_start: usize,
    pub start: usize,
    /// The dot that the name follows, when it is a member of something
    pub dot: Option<usize>,
}

impl NameAtCursor {
    /// The name at the end of `text`, which is the text before the cursor.
    /// None in a comment, a string or a number, where there is no name.
    pub fn at_end_of(text: &str) -> Option<Self> {
        let code_start = innermost_code(text)?;
        let code = &text[code_start..];
        let is_name_char = |c: char| c.is_alphanumeric() || c == '_';
        let before = code.trim_end_matches(is_name_char);
        if code[before.len()..].starts_with(|c: char| c.is_ascii_digit()) {
            return None;
        }
        let last = lex(before)
            .filter(|(token, _)| !matches!(token, Token::Comment | Token::MultiLineComment | Token::Newline))
            .last();
        Some(Self {
            code_start,
            start: code_start + before.len(),
            dot: last.filter(|(token, _)| *token == Token::Dot).map(|(_, span)| code_start + span.start),
        })
    }
}

/// Where the code that the text ends in starts. That is the whole text, or the
/// last interpolation when it is not closed. None when the text ends in a
/// comment or a string.
fn innermost_code(text: &str) -> Option<usize> {
    let mut end = 0;
    for (token, span) in lex(text) {
        end = span.end;
        match token {
            Token::Comment if end == text.len() => return None,
            Token::LexError(error) if error == "\"" => {
                return open_interpolation(text, end).or_else(|| innermost_code_on_line(text));
            }
            Token::LexError(error) if error.starts_with('\'') => return innermost_code_on_line(text),
            Token::LexError(error) if error.starts_with('#') => return None,
            _ => {}
        }
    }
    // The lexer skips a comment that is only a `#`
    (!text[end..].contains('#')).then_some(0)
}

/// The same for the last line alone. A quote that is missing on a line before
/// turns code into strings and strings into code.
fn innermost_code_on_line(text: &str) -> Option<usize> {
    let start = text.rfind('\n')? + 1;
    innermost_code(&text[start..]).map(|code| start + code)
}

/// Where the code in the last interpolation starts, for a text that ends in a
/// string with its content from `start`.
fn open_interpolation(text: &str, start: usize) -> Option<usize> {
    let mut at = start;
    loop {
        at += text[at..].find(['\\', '$'])?;
        if text[at..].starts_with("${") {
            let code = at + 2;
            match interpolation_end(text, code) {
                Some(end) => at = end + 1,
                None => return innermost_code(&text[code..]).map(|inner| code + inner),
            }
        } else if text[at..].starts_with('\\') {
            at += 1 + text[at + 1..].chars().next()?.len_utf8();
        } else {
            at += 1;
        }
    }
}
