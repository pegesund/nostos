//! What the editors and the REPL need to know about the text around the cursor
//! to complete a name.

use std::collections::{BTreeSet, HashSet};
use std::ops::Range;

use nostos_syntax::ast::{Item, UseImports, UseItem, UseStmt};
use nostos_syntax::lexer::{interpolation_end, lex};
use nostos_syntax::Token;

use crate::definitions::{defined_name, module_block, split_definitions};
use crate::ReplEngine;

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

/// How a function can be used in a source text.
#[derive(Debug, PartialEq, Eq)]
pub struct Usage {
    /// The name to write
    pub name: String,
    /// The changes to the text that make the name known
    pub edits: Vec<(Range<usize>, String)>,
}

impl Usage {
    fn as_is(name: impl Into<String>) -> Self {
        Self { name: name.into(), edits: Vec::new() }
    }
}

/// The statement `use` that a name is written in.
#[derive(Debug, PartialEq, Eq)]
pub struct ImportAtCursor {
    /// The path before the name, or before the braces around it
    pub path: String,
    pub is_in_braces: bool,
}

impl ImportAtCursor {
    /// The import that is not complete at the end of `text`, which is the text
    /// before the name.
    pub fn at_end_of(text: &str) -> Option<Self> {
        let mut import: Option<Self> = None;
        let mut is_first_on_line = true;
        for (token, span) in lex(text) {
            let is_first = std::mem::replace(&mut is_first_on_line, token == Token::Newline);
            import = match (token, import) {
                (Token::Use, _) if is_first => Some(Self { path: String::new(), is_in_braces: false }),
                (Token::Newline, Some(import)) if !import.is_in_braces => None,
                (Token::LBrace, Some(import)) if !import.is_in_braces => Some(Self { is_in_braces: true, ..import }),
                // Neither is part of an import, so a brace is missing
                (Token::RBrace | Token::Eq | Token::LParen, _) => None,
                (_, Some(mut import)) => {
                    if !import.is_in_braces {
                        import.path.push_str(&text[span]);
                    }
                    Some(import)
                }
                (_, None) => None,
            };
        }
        import.map(|import| Self { path: import.path.trim_end_matches('.').to_string(), ..import })
    }
}

/// What a source text says about the names that can be used at a place in it.
pub struct Imports<'a> {
    text: &'a str,
    /// The module of the text, or the `module` block that the place is in
    pub module: String,
    /// The imports that count at the place, with those of the file first
    statements: Vec<UseStmt>,
    /// Where the imports of the module itself start among them
    own_statements: usize,
    /// The functions, types and traits that the text defines in the module
    pub definitions: BTreeSet<String>,
    /// The names around the place that stand for a value
    values: HashSet<String>,
    new_statement: NewStatement,
}

/// Where a new import goes, and what separates it from the text around it.
struct NewStatement {
    at: usize,
    before: String,
    after: String,
}

impl<'a> Imports<'a> {
    /// The names outside of the `module` blocks in `text`, which is the source of
    /// `module` and can have syntax errors.
    pub fn of(text: &'a str, module: &str) -> Self {
        Self::around(text, module, None)
    }

    /// The names at a byte offset in `text`.
    pub fn at(text: &'a str, module: &str, offset: usize) -> Self {
        Self::around(text, module, Some(offset))
    }

    fn around(text: &'a str, module: &str, offset: Option<usize>) -> Self {
        let newline = if text.contains("\r\n") { "\r\n" } else { "\n" };
        let mut imports = Self {
            text,
            module: module.to_string(),
            statements: Vec::new(),
            own_statements: 0,
            definitions: BTreeSet::new(),
            values: HashSet::new(),
            new_statement: NewStatement { at: after_first_comments(text), before: String::new(), after: newline.repeat(2) },
        };
        let mut block = imports.add_definitions(0..text.len(), offset, newline);
        while let Some((name, body)) = block {
            // A block has the imports of the file, but not its definitions
            imports.module = qualified(&imports.module, &name);
            imports.own_statements = imports.statements.len();
            imports.definitions.clear();
            let first = split_definitions(text, body.clone()).first().map_or("", |first| &text[first.clone()]);
            let indentation = &first[..first.len() - first.trim_start().len()];
            imports.new_statement = NewStatement {
                at: line_end(text, body.start),
                before: format!("{}{}", newline, indentation),
                after: String::new(),
            };
            block = imports.add_definitions(body, offset, newline);
        }
        imports
    }

    /// Adds what a module defines and imports. Returns the name and the body of
    /// the block in it that the place is in.
    fn add_definitions(&mut self, range: Range<usize>, offset: Option<usize>, newline: &str) -> Option<(String, Range<usize>)> {
        let mut block = None;
        for part in split_definitions(self.text, range) {
            let is_around = |range: &Range<usize>| offset.is_some_and(|offset| range.start <= offset && offset <= range.end);
            if let Some((name, _, body)) = module_block(self.text, &part) {
                if is_around(&body) {
                    block = Some((name.node, body));
                }
            } else if let Some(statement) = use_statement(self.text, part.start) {
                let line = self.text[..statement.span.start].rfind('\n').map_or(0, |newline| newline + 1);
                self.new_statement = NewStatement {
                    at: line_end(self.text, statement.span.end),
                    before: format!("{}{}", newline, &self.text[line..statement.span.start]),
                    after: String::new(),
                };
                self.statements.push(statement);
            } else {
                self.definitions.extend(defined_name(self.text, &part).map(|(name, _)| name.node));
                if is_around(&part) {
                    self.values.extend(values(self.text, &part, offset));
                }
            }
        }
        block
    }

    /// What the function with this qualified name is called here, if it can be
    /// used without its module.
    pub fn local_name(&self, engine: &ReplEngine, function: &str) -> Option<String> {
        let Some((owner, name)) = function.rsplit_once('.') else {
            return Some(function.to_string());
        };
        if owner == self.module || engine.get_prelude_name(name) == Some(function) {
            return Some(name.to_string());
        }
        self.statements.iter().filter(|statement| path_of(statement) == owner).find_map(|statement| {
            match &statement.imports {
                UseImports::All => engine.is_function_public(function).then(|| name.to_string()),
                UseImports::Named(items) => items.iter().find(|item| item.name.node == name).map(|item| local(item).to_string()),
            }
        })
    }

    /// Whether the visibility of a function allows a use of it here, by its
    /// qualified name.
    pub fn is_accessible(&self, engine: &ReplEngine, function: &str) -> bool {
        let owner = function.rsplit_once('.').map_or("", |(owner, _)| owner);
        owner == self.module || !engine.has_function(function) || engine.is_function_public(function)
    }

    /// All functions that are not private to another module.
    pub fn accessible_functions(&self, engine: &ReplEngine) -> Vec<String> {
        let mut functions = engine.get_functions();
        // Overloads differ in what follows the slash
        functions.retain(|function| self.is_accessible(engine, function.split('/').next().unwrap_or(function)));
        functions
    }

    /// The imported names, each with its module.
    pub fn names(&self) -> Vec<String> {
        self.statements.iter().flat_map(|statement| {
            let names = match &statement.imports {
                UseImports::All => vec!["*"],
                UseImports::Named(items) => items.iter().map(|item| item.name.node.as_str()).collect(),
            };
            names.into_iter().map(|name| qualified(&path_of(statement), name)).collect::<Vec<_>>()
        }).collect()
    }

    /// How to use a function here, by its qualified name. None when it cannot
    /// be used.
    pub fn usage(&self, engine: &ReplEngine, function: &str) -> Option<Usage> {
        if let Some(name) = self.local_name(engine, function) {
            return Some(Usage::as_is(name));
        }
        // Builtins such as `File.read` belong to no module
        if !engine.has_function(function) {
            return Some(Usage::as_is(function));
        }
        let (owner, name) = function.rsplit_once('.')?;
        // Methods of traits need a receiver
        let is_in_module = owner.starts_with("stdlib.") || engine.is_known_module(owner);
        if !is_in_module || !self.is_accessible(engine, function) {
            return None;
        }
        // A module inside this one
        if let Some(name) = function.strip_prefix(&self.module).and_then(|rest| rest.strip_prefix('.')) {
            return Some(Usage::as_is(name));
        }
        if self.is_around_block(owner) || self.is_taken(engine, name) {
            return Some(Usage { name: function.to_string(), edits: self.make_known(owner) });
        }
        Some(Usage { name: name.to_string(), edits: self.import(owner, name) })
    }

    /// Whether the place is in a block in this module.
    fn is_around_block(&self, module: &str) -> bool {
        self.module.strip_prefix(module).is_some_and(|rest| rest.starts_with('.'))
    }

    /// The edits that let the qualified names of a module be used.
    pub fn make_known(&self, module: &str) -> Vec<(Range<usize>, String)> {
        // Any import from a module is enough, but not one outside of the block
        let is_known = module.starts_with("stdlib.")
            || module == self.module
            || self.is_around_block(module)
            || self.statements[self.own_statements..].iter().any(|statement| path_of(statement) == module);
        if is_known { Vec::new() } else { vec![self.new_statement(&format!("use {}.{{}}", module))] }
    }

    /// Whether an import of `name` would be in conflict with another name.
    fn is_taken(&self, engine: &ReplEngine, name: &str) -> bool {
        engine.get_prelude_name(name).is_some()
            || nostos_compiler::Compiler::get_builtin_signature(name).is_some()
            || engine.has_function(&qualified(&self.module, name))
            || self.definitions.contains(name)
            || self.values.contains(name)
            || self.statements.iter().any(|statement| match &statement.imports {
                UseImports::All => engine.has_function(&qualified(&path_of(statement), name)),
                UseImports::Named(items) => items.iter().any(|item| local(item) == name),
            })
    }

    /// The edits that import `name` from `module`, into a statement that
    /// already imports from it when there is one.
    fn import(&self, module: &str, name: &str) -> Vec<(Range<usize>, String)> {
        let known = self.statements.iter().find_map(|statement| match &statement.imports {
            UseImports::Named(items) if path_of(statement) == module => Some((statement.span.end, items)),
            _ => None,
        });
        let Some((end, items)) = known else {
            return vec![self.new_statement(&format!("use {}.{{{}}}", module, name))];
        };
        let last = items.last().map(|item| item.alias.as_ref().unwrap_or(&item.name).span.end);
        match (last, self.text[..end].strip_suffix('}')) {
            (Some(last), Some(_)) => vec![(last..last, format!(", {}", name))],
            (None, Some(inside)) => vec![(inside.len()..inside.len(), name.to_string())],
            (_, None) => {
                let start = items[0].name.span.start;
                vec![(start..start, "{".to_string()), (end..end, format!(", {}}}", name))]
            }
        }
    }

    fn new_statement(&self, statement: &str) -> (Range<usize>, String) {
        let NewStatement { at, before, after } = &self.new_statement;
        (*at..*at, format!("{}{}{}", before, statement, after))
    }
}

/// The import that starts at an offset, if the source has one without errors
/// there.
fn use_statement(text: &str, start: usize) -> Option<UseStmt> {
    let mut is_in_braces = false;
    let mut tokens = lex(&text[start..]).peekable();
    tokens.next_if(|(token, _)| *token == Token::Use)?;
    let end = tokens.find(|(token, _)| {
        match token {
            Token::LBrace => is_in_braces = true,
            Token::RBrace => is_in_braces = false,
            _ => {}
        }
        *token == Token::Newline && !is_in_braces
    });
    let end = end.map_or(text.len(), |(_, span)| start + span.start);
    // Spaces in place of the text before keep the offsets
    let statement = " ".repeat(start) + &text[start..end];
    let (module, errors) = nostos_syntax::parse(&statement);
    match module?.items.into_iter().next()? {
        Item::Use(statement) if errors.is_empty() => Some(statement),
        _ => None,
    }
}

/// The names in a definition that stand for a value, except the one that ends
/// at `cursor`.
fn values(text: &str, part: &Range<usize>, cursor: Option<usize>) -> HashSet<String> {
    let tokens: Vec<_> = lex(&text[part.clone()]).collect();
    let is = |i: Option<usize>, token: Token| i.and_then(|i| tokens.get(i)).is_some_and(|(t, _)| *t == token);
    tokens.iter().enumerate()
        .filter(|(i, (_, span))| {
            let is_member = is(i.checked_sub(1), Token::Dot);
            let is_call = is(Some(i + 1), Token::LParen);
            !is_member && !is_call && cursor != Some(part.start + span.end)
        })
        .filter_map(|(_, (token, _))| match token {
            Token::LowerIdent(name) => Some(name.clone()),
            _ => None,
        })
        .collect()
}

/// The end of the line that an offset is on.
fn line_end(text: &str, offset: usize) -> usize {
    let rest = text[offset..].lines().next().unwrap_or("");
    offset + rest.len()
}

/// The start of a text, but after the comments there that do not belong to a
/// definition.
fn after_first_comments(text: &str) -> usize {
    let mut at = 0;
    let mut is_after_comment = false;
    for (token, span) in lex(text) {
        match token {
            Token::Comment | Token::MultiLineComment => is_after_comment = true,
            Token::Newline => {
                if text[span.clone()].matches('\n').count() > 1 || !is_after_comment {
                    at = span.end;
                }
                is_after_comment = false;
            }
            _ => break,
        }
    }
    at
}

fn path_of(statement: &UseStmt) -> String {
    statement.path.iter().map(|part| part.node.as_str()).collect::<Vec<_>>().join(".")
}

fn qualified(module: &str, name: &str) -> String {
    if module.is_empty() { name.to_string() } else { format!("{}.{}", module, name) }
}

fn local(item: &UseItem) -> &str {
    &item.alias.as_ref().unwrap_or(&item.name).node
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ReplConfig;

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

    #[test]
    fn an_import_can_have_several_lines() {
        let import = |text| ImportAtCursor::at_end_of(text).map(|import| (import.path, import.is_in_braces));
        let some = |path: &str, is_in_braces| Some((path.to_string(), is_in_braces));
        assert_eq!(import("use "), some("", false));
        assert_eq!(import("main() = 1\nuse a.b."), some("a.b", false));
        assert_eq!(import("use a.b.{"), some("a.b", true));
        assert_eq!(import("use a.b.{ # Why\n    c,\n    d as e,\n"), some("a.b", true));
        for text in ["", "use a.{b}\n", "use a.*\n", "use a.{b} ", "use a.{\n    b\nmain() = ", "reuse ", "xs.use "] {
            assert_eq!(import(text), None, "{}", text);
        }
    }

    fn engine_with(files: &[(&str, &str)]) -> ReplEngine {
        let dir = tempfile::tempdir().unwrap();
        for (name, source) in files {
            std::fs::write(dir.path().join(name), source).unwrap();
        }
        let mut engine = ReplEngine::new(ReplConfig::default());
        engine.load_directory(dir.path().to_str().unwrap()).unwrap();
        engine
    }

    /// The name to write for a function in `main`, and the text with its edits.
    /// The place is where `|` is, or else on the top level.
    fn used(engine: &ReplEngine, text: &str, function: &str) -> Option<(String, String)> {
        let mut edited = text.replace('|', "");
        let imports = match text.find('|') {
            Some(cursor) => Imports::at(&edited, "main", cursor),
            None => Imports::of(&edited, "main"),
        };
        let usage = imports.usage(engine, function)?;
        for (range, new) in usage.edits.iter().rev() {
            edited.replace_range(range.clone(), new);
        }
        Some((usage.name, edited))
    }

    #[test]
    fn a_function_is_imported_where_it_fits() {
        let engine = engine_with(&[
            ("helpers.nos", "pub shout(s: String) -> String = s\npub trim2(s: String) -> String = s\nhidden() = 1\n"),
            ("other.nos", "pub shout(n: Int) -> Int = n\n"),
            ("main.nos", "own() = 1\nmain() = 1\n"),
        ]);
        let shout = |text| used(&engine, text, "helpers.shout").unwrap();
        for (text, expected) in [
            // Without an import
            ("main() = 1\n", "use helpers.{shout}\n\nmain() = 1\n"),
            ("# License\n\n# Starts\nmain() = 1\n", "# License\n\nuse helpers.{shout}\n\n# Starts\nmain() = 1\n"),
            // After the imports from other modules, also when the rest cannot be parsed
            ("use stdlib.json.{jsonParse}\n\nmain() = (\n", "use stdlib.json.{jsonParse}\nuse helpers.{shout}\n\nmain() = (\n"),
            // Into an import from the same module
            ("use helpers.{trim2}\nmain() = 1\n", "use helpers.{trim2, shout}\nmain() = 1\n"),
            ("use helpers.{trim2 as t}\nmain() = 1\n", "use helpers.{trim2 as t, shout}\nmain() = 1\n"),
            ("use helpers.{\n    trim2,\n}\nmain() = 1\n", "use helpers.{\n    trim2, shout,\n}\nmain() = 1\n"),
            ("use helpers.{}\nmain() = 1\n", "use helpers.{shout}\nmain() = 1\n"),
            ("use helpers.trim2\nmain() = 1\n", "use helpers.{trim2, shout}\nmain() = 1\n"),
            ("use helpers.trim2 as t\nmain() = 1\n", "use helpers.{trim2 as t, shout}\nmain() = 1\n"),
            // The comment and the line endings are kept
            ("use other.{} # Why\nmain() = 1\n", "use other.{} # Why\nuse helpers.{shout}\nmain() = 1\n"),
            ("use other.{}\r\nmain() = 1\r\n", "use other.{}\r\nuse helpers.{shout}\r\nmain() = 1\r\n"),
            ("# License\r\n\r\nmain() = 1\r\n", "# License\r\n\r\nuse helpers.{shout}\r\n\r\nmain() = 1\r\n"),
            // Not into a block
            ("module Q\nuse other.{}\nf() = 1\nend\nmain() = 1\n", "use helpers.{shout}\n\nmodule Q\nuse other.{}\nf() = 1\nend\nmain() = 1\n"),
        ] {
            assert_eq!(shout(text), ("shout".to_string(), expected.to_string()));
        }
        for (text, name) in [
            ("use helpers.{shout}\n", "shout"),
            ("use helpers.{shout as loud}\n", "loud"),
            ("use helpers.*\n", "shout"),
            ("use helpers.shout\n", "shout"),
        ] {
            assert_eq!(shout(text), (name.to_string(), text.to_string()));
        }
    }

    #[test]
    fn a_function_with_a_name_in_use_is_qualified() {
        let engine = engine_with(&[
            ("helpers.nos", "pub shout(s: String) -> String = s\npub own() = 2\n"),
            ("other.nos", "pub shout(n: Int) -> Int = n\n"),
            ("main.nos", "own() = 1\nmain() = 1\n"),
        ]);
        let expect = |text, function, name: &str, edited: &str| {
            assert_eq!(used(&engine, text, function), Some((name.to_string(), edited.to_string())));
        };
        expect("use other.{shout}\n", "helpers.shout", "helpers.shout", "use other.{shout}\nuse helpers.{}\n");
        expect("use other.*\n", "helpers.shout", "helpers.shout", "use other.*\nuse helpers.{}\n");
        expect("use helpers.{shout}\n", "helpers.own", "helpers.own", "use helpers.{shout}\n");
        // The names in the text count also before they are compiled
        expect("shout() = 1\n", "helpers.shout", "helpers.shout", "use helpers.{}\n\nshout() = 1\n");
        expect("f(shout) = |\n", "helpers.shout", "helpers.shout", "use helpers.{}\n\nf(shout) = \n");
        expect("f() = { shout = 1; sho| }\n", "helpers.shout", "helpers.shout", "use helpers.{}\n\nf() = { shout = 1; sho }\n");
        expect("f() = shout|\ng(shout) = 1\n", "helpers.shout", "shout", "use helpers.{shout}\n\nf() = shout\ng(shout) = 1\n");
    }

    #[test]
    fn a_block_is_a_module() {
        let text = "module M\n  priv() = 1\n  pub gee() = 1\nend\npub top() = 1\nlow() = 1\nmain() = 1\n";
        let engine = engine_with(&[
            ("helpers.nos", "pub shout(s: String) -> String = s\npub priv() = 1\nmodule Inner\n  pub deep() = 1\nend\n"),
            ("main.nos", text),
        ]);
        let inside = text.replace("priv() = 1", "priv() = |1");
        let name = |text: &str, function| used(&engine, text, function).map(|(name, _)| name);
        for (function, from_file, from_block) in [
            ("main.M.priv", None, Some("priv")),
            ("main.M.gee", Some("M.gee"), Some("gee")),
            ("main.top", Some("top"), Some("main.top")),
            ("main.low", Some("low"), None),
            ("helpers.Inner.deep", Some("deep"), Some("deep")),
        ] {
            assert_eq!(name(text, function).as_deref(), from_file, "{}", function);
            assert_eq!(name(&inside, function).as_deref(), from_block, "{}", function);
        }
        let imported = |text: &str, function| used(&engine, text, function).unwrap().1;
        assert!(imported(&inside, "helpers.shout").starts_with("module M\n  use helpers.{shout}\n  priv()"));
        assert!(imported(&inside, "helpers.priv").starts_with("module M\n  use helpers.{}\n  priv()"));
        // An import of the file makes its names known in the block, but not the module
        let with_import = format!("use helpers.{{shout}}\n{}", inside);
        assert_eq!(imported(&with_import, "helpers.shout"), with_import.replace('|', ""));
        assert!(imported(&with_import, "helpers.priv").contains("module M\n  use helpers.{}\n  priv()"));
    }

    #[test]
    fn a_private_function_belongs_to_its_module() {
        let engine = engine_with(&[
            ("helpers.nos", "hidden() = 1\npub shown() = hidden()\n"),
            ("main.nos", "own() = 1\nmain() = own()\n"),
        ]);
        let imports = Imports::of("", "main");
        assert_eq!(imports.usage(&engine, "helpers.hidden"), None);
        assert_eq!(imports.usage(&engine, "main.own"), Some(Usage::as_is("own")));
        assert_eq!(imports.usage(&engine, "File.read"), Some(Usage::as_is("File.read")));
        assert!(!imports.accessible_functions(&engine).iter().any(|name| name.starts_with("helpers.hidden")));
    }

    #[test]
    fn the_repl_has_its_own_private_functions() {
        let mut engine = engine_with(&[("helpers.nos", "hidden() = 1\npub shown() = hidden()\n")]);
        engine.eval("mine(x: Int) = x + 1").unwrap();
        let functions = Imports::of("", "").accessible_functions(&engine);
        for (name, is_accessible) in [("mine/", true), ("helpers.shown/", true), ("helpers.hidden/", false)] {
            assert_eq!(functions.iter().any(|function| function.starts_with(name)), is_accessible, "{}", name);
        }
    }

    #[test]
    fn no_function_has_an_internal_name() {
        let mut engine = engine_with(&[
            ("main.nos", "twice(x) = [x, x]\nmain() = { a = twice(\"a\"); b = twice(1); a.length() + b.length() }\n"),
        ]);
        engine.load_stdlib().unwrap();
        assert!(engine.get_functions().iter().any(|name| name.starts_with("stdlib.html.div")));
        assert!(!engine.get_functions().iter().any(|name| name.contains('$')));
        for ty in ["String", "Int", "List"] {
            let imports = Imports::of("use stdlib.html.*\n", "main");
            let methods = engine.get_ufcs_methods_in_scope(ty, &imports);
            assert!(!methods.iter().any(|(name, ..)| name.contains('$')), "{}: {:?}", ty, methods);
        }
        let plain = engine.get_ufcs_methods_in_scope("String", &Imports::of("", "main"));
        assert!(!plain.iter().any(|(name, ..)| name == "div" || name == "h1"), "{:?}", plain);
    }
}
