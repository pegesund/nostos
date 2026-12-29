//! What the editors and the REPL need to know about the text around the cursor
//! to complete a name.

use nostos_syntax::lexer::{interpolation_end, lex};
use nostos_syntax::Token;

/// The keywords to suggest, each with a description.
pub const KEYWORDS: &[(&str, &str)] = &[
    ("if", "Conditional expression"),
    ("then", "Then branch of conditional"),
    ("else", "Else branch of conditional"),
    ("match", "Pattern matching expression"),
    ("when", "Condition of a match arm or an implementation"),
    ("end", "End of block"),
    ("type", "Type definition"),
    ("trait", "Trait definition"),
    ("reactive", "Reactive type definition"),
    ("module", "Module definition"),
    ("use", "Import module"),
    ("pub", "Public definition"),
    ("const", "Compile-time constant"),
    ("var", "Mutable variable"),
    ("mvar", "Module-level mutable variable"),
    ("while", "While loop"),
    ("for", "For loop"),
    ("to", "End of the range of a for loop"),
    ("break", "Break from loop"),
    ("continue", "Continue to next iteration"),
    ("return", "Return from function"),
    ("do", "Do expression"),
    ("try", "Handle exceptions"),
    ("catch", "Handlers of a try expression"),
    ("finally", "Code that runs after a try expression"),
    ("spawn", "Start a process"),
    ("receive", "Wait for a message"),
    ("after", "Timeout of a receive expression"),
    ("true", "Boolean true"),
    ("false", "Boolean false"),
    ("not", "Logical not"),
];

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

#[cfg(test)]
mod tests {
    use super::*;

    /// The part of a text before a dot, and the name after it.
    fn member(text: &str) -> Option<(&str, &str)> {
        let name = NameAtCursor::at_end_of(text)?;
        Some((text[name.code_start..name.dot?].trim_end(), &text[name.start..]))
    }

    /// The name at the end of a text, when it does not follow a dot.
    fn plain(text: &str) -> Option<&str> {
        let name = NameAtCursor::at_end_of(text)?;
        name.dot.is_none().then(|| &text[name.start..])
    }

    #[test]
    fn only_the_dot_before_the_name_counts() {
        assert_eq!(member("xs.le"), Some(("xs", "le")));
        assert_eq!(member("\"a,b\".split(\",\")."), Some(("\"a,b\".split(\",\")", "")));
        assert_eq!(member("words\n    .fil"), Some(("words", "fil")));
        assert_eq!(member("words.\n    fil"), Some(("words", "fil")));
        assert_eq!(member("words. # Of the line\n    fil"), Some(("words", "fil")));
        assert_eq!(plain("xs.map(x => pri"), Some("pri"));
        assert_eq!(plain("println(name.length()) pri"), Some("pri"));
        assert_eq!(plain("y = 1.5 + pri"), Some("pri"));
        assert_eq!(plain("[xs.length(), "), Some(""));
        assert_eq!(plain(""), Some(""));
    }

    #[test]
    fn a_range_is_not_a_member() {
        assert_eq!(plain("[1..le"), Some("le"));
        assert_eq!(plain("[low.."), Some(""));
        assert_eq!(plain("[low..=hi"), Some("hi"));
    }

    #[test]
    fn a_number_is_not_a_name() {
        assert_eq!(NameAtCursor::at_end_of("x = 42"), None);
        assert_eq!(NameAtCursor::at_end_of("x = 1.5"), None);
        assert_eq!(NameAtCursor::at_end_of("x = 0xff"), None);
        // A method can be called on a number
        assert_eq!(member("1.sh"), Some(("1", "sh")));
        assert_eq!(member("1.5."), Some(("1.5", "")));
        assert_eq!(plain("x1"), Some("x1"));
    }

    #[test]
    fn there_are_no_names_in_strings_and_comments() {
        for text in [
            "\"foo.pri", "\"", "\"a \\\" b.pri", "\"${xs.length()} foo.pri", "\"costs $5.pri", "'foo.pri",
            "# foo.pri", "x = 1 # foo.pri", "#", "#*", "#* foo.pri", "#* a\n b.pri", "\"${xs.map(x => \"foo.pri",
        ] {
            assert_eq!(NameAtCursor::at_end_of(text), None, "{}", text);
        }
        // A quote is missing on the line before
        for text in ["f() = \"abc\nmain() = pri", "f() = 'abc\nmain() = pri", "f() = g(\"a)\ng() = \"b\"\nh() = pri"] {
            assert_eq!(plain(text), Some("pri"), "{}", text);
        }
        assert_eq!(member("f() = \"abc\nmain() = \"x\".le"), Some(("main() = \"x\"", "le")));
        for text in ["\"foo\" pri", "# foo.\npri", "#* foo. *# pri", "\"a # b\" ++ pri", "x = #{pri"] {
            assert_eq!(plain(text), Some("pri"), "{}", text);
        }
    }

    #[test]
    fn an_interpolation_is_code() {
        assert_eq!(member("println(\"a. ${xs.le"), Some(("xs", "le")));
        assert_eq!(plain("println(\"a. ${le"), Some("le"));
        assert_eq!(member("\"${a} ${\"${ys.le"), Some(("ys", "le")));
        assert_eq!(member("\"å ${\"b\".le"), Some(("\"b\"", "le")));
    }

    #[test]
    fn every_keyword_is_one_to_the_lexer() {
        for (keyword, _) in KEYWORDS {
            let tokens: Vec<Token> = lex(keyword).map(|(token, _)| token).collect();
            assert_eq!(tokens.len(), 1, "{}", keyword);
            assert!(!matches!(tokens[0], Token::LowerIdent(_) | Token::UpperIdent(_)), "{}", keyword);
        }
    }
}
