//! Renaming a symbol everywhere it is used, or not at all.

use std::ops::Range;

use crate::symbols::{is_builtin, occurrence_at, FileSymbols, Follows, Library, Occurrence, Project, Pun, Symbol};
use nostos_syntax::Token;

const BUILTIN_TRAITS: [&str; 7] = ["Show", "Eq", "Ord", "Hash", "Copy", "Num", "Concat"];

/// A piece of text to replace in one of the files of the project.
#[derive(Debug, Clone, PartialEq)]
pub struct Edit {
    pub file: usize,
    pub span: Range<usize>,
    pub text: String,
}

/// The name at an offset, when it is one that can be renamed.
pub fn renameable(project: &Project, file: usize, offset: usize) -> Result<Range<usize>, String> {
    let symbols = project.symbols(file);
    let occurrence = find(project, file, symbols, offset)?;
    Ok(occurrence.span.clone())
}

/// The edits that rename the symbol at an offset. Fails when a use of it could
/// be missed, or when the new name would mean something else somewhere.
pub fn rename(project: &Project, library: &Library, file: usize, offset: usize, new: &str) -> Result<Vec<Edit>, String> {
    let source = &project.files[file];
    let symbols = project.symbols(file);
    let occurrence = find(project, file, symbols, offset)?;
    let old = &source.text[occurrence.span.clone()];
    check_new_name(old, new)?;
    if old == new {
        return Ok(Vec::new());
    }

    let mut renaming = Renaming { project, library, old, new, edits: Vec::new() };
    if let Some(alias) = occurrence.alias {
        if !source.complete {
            return Err(renaming.incomplete(file));
        }
        renaming.check_builtin()?;
        renaming.add(file, symbols, &|o| o.alias == Some(alias))?;
        renaming.check_scope(file, symbols)?;
        return Ok(renaming.edits);
    }
    let symbol = &occurrence.symbols[0];
    let parameter = match symbol {
        Symbol::Local(start) => symbols.parameters.get(start),
        Symbol::Parameter { .. } => Some(symbol),
        _ => None,
    };
    match (symbol, parameter) {
        (_, Some(parameter)) => renaming.parameter(file, symbols, symbol, parameter)?,
        (Symbol::Local(_), None) => renaming.local(file, symbols, symbol)?,
        _ => renaming.shared(symbol)?,
    }
    Ok(renaming.edits)
}

fn find<'a>(project: &Project, file: usize, symbols: &'a FileSymbols, offset: usize) -> Result<&'a Occurrence, String> {
    let source = &project.files[file];
    let Some(occurrence) = occurrence_at(symbols, offset) else {
        return Err(match source.complete {
            true => "There is no name to rename here".to_string(),
            false => "The file has a syntax error, so the name cannot be looked up".to_string(),
        });
    };
    if source.is_broken_at(occurrence.span.start) {
        return Err("The definition has a syntax error. Correct the error first".to_string());
    }
    let name = &source.text[occurrence.span.clone()];
    if identifier(name).is_none() {
        return Err(format!("`{}` cannot be renamed", name));
    }
    if occurrence.alias.is_some() {
        return Ok(occurrence);
    }
    match occurrence.symbols.as_slice() {
        [Symbol::Unknown(_)] => Err(format!("`{}` is not defined in this project", name)),
        [Symbol::Global { .. }] if name == "main" => {
            Err("`main` is where a program starts, and cannot be renamed".to_string())
        }
        // Operators, `show` and the like find these by name
        [Symbol::Global { .. }] if BUILTIN_TRAITS.contains(&name) => {
            Err(format!("`{}` replaces the builtin trait of that name, and cannot be renamed", name))
        }
        [Symbol::Member(_)] if occurrence.declaration && project.is_trait_method(name) && is_builtin(name) => {
            Err(format!("`{}` replaces the builtin of that name, and cannot be renamed", name))
        }
        [Symbol::Member(_)] if project.owners(name).iter().any(|owner| {
            owner.strip_prefix("trait ").is_some_and(|name| BUILTIN_TRAITS.contains(&name))
        }) => Err(format!("`{}` is what an operator or builtin function calls, and cannot be renamed", name)),
        [Symbol::Local(start)] if symbols.fixed.contains(start) => {
            Err(format!("The compiler looks for `{}` in a template, so it cannot be renamed", name))
        }
        [Symbol::Module(module)] if !project.is_inline_module(module) => Err(format!(
            "`{}` has the name of its file or directory. Rename that instead", name
        )),
        [_] => Ok(occurrence),
        _ => Err(format!("`{}` can refer to several definitions here", name)),
    }
}

/// Whether `name` is an identifier, and if so whether it is an uppercase one.
fn identifier(name: &str) -> Option<bool> {
    let mut tokens = nostos_syntax::lex(name);
    match (tokens.next(), tokens.next()) {
        (Some((Token::LowerIdent(text), _)), None) if text == name => Some(false),
        (Some((Token::UpperIdent(text), _)), None) if text == name => Some(true),
        _ => None,
    }
}

fn check_new_name(old: &str, new: &str) -> Result<(), String> {
    match (identifier(new), identifier(old)) {
        (None, _) => Err(format!("`{}` is not a valid name", new)),
        (Some(false), Some(true)) => Err(format!("`{}` must start with an uppercase letter", new)),
        (Some(true), Some(false)) => Err(format!("`{}` must start with a lowercase letter", new)),
        _ => Ok(()),
    }
}

struct Renaming<'a> {
    project: &'a Project,
    library: &'a Library,
    old: &'a str,
    new: &'a str,
    edits: Vec<Edit>,
}

impl Renaming<'_> {
    fn text(&self, file: usize, occurrence: &Occurrence) -> &str {
        &self.project.files[file].text[occurrence.span.clone()]
    }

    /// `module:line`, for error messages.
    fn place(&self, file: usize, offset: usize) -> String {
        let source = &self.project.files[file];
        let line = source.text[..offset].matches('\n').count() + 1;
        format!("line {} of module `{}`", line, source.module)
    }

    /// Adds an edit for each occurrence that `is_target` picks, except where
    /// the symbol has another name from an import.
    fn add(&mut self, file: usize, symbols: &FileSymbols, is_target: &dyn Fn(&Occurrence) -> bool) -> Result<(), String> {
        for occurrence in symbols.occurrences.iter().filter(|o| is_target(o)) {
            if self.text(file, occurrence) != self.old {
                continue;
            }
            if occurrence.alias.is_none() && occurrence.symbols.len() > 1 {
                return Err(format!(
                    "`{}` on {} can refer to something else with the same name",
                    self.old, self.place(file, occurrence.span.start)
                ));
            }
            let text = match occurrence.pun {
                None => self.new.to_string(),
                Some(Pun::Variable) => format!("{}: {}", self.old, self.new),
                Some(Pun::Field) => format!("{}: {}", self.new, self.old),
            };
            self.edits.push(Edit { file, span: occurrence.span.clone(), text });
        }
        Ok(())
    }

    /// Fails when a name in `range` was not resolved, since it could be a use
    /// of the symbol.
    fn check_resolved(&self, file: usize, symbols: &FileSymbols, range: Range<usize>) -> Result<(), String> {
        let missed = self.project.files[file].tokens(self.old).into_iter()
            .filter(|token| range.contains(&token.start))
            .find(|token| !symbols.occurrences.iter().any(|o| o.span == *token));
        match missed {
            Some(token) => Err(format!(
                "It is not clear what `{}` on {} refers to", self.old, self.place(file, token.start)
            )),
            None => Ok(()),
        }
    }

    /// Fails when the new name is already used for something in `range`, or
    /// anywhere a qualifier does not tell the two apart.
    fn check_unused(&self, file: usize, symbols: &FileSymbols, range: Range<usize>) -> Result<(), String> {
        let used = symbols.occurrences.iter()
            .filter(|o| (!o.qualified || o.follows == Follows::Receiver) && range.contains(&o.span.start))
            .find(|o| self.text(file, o) == self.new);
        match used {
            Some(o) => Err(format!(
                "`{}` is already used on {}", self.new, self.place(file, o.span.start)
            )),
            None => Ok(()),
        }
    }

    /// Fails when the new name already means something at the top of the file.
    fn check_scope(&self, file: usize, symbols: &FileSymbols) -> Result<(), String> {
        self.check_unused(file, symbols, 0..self.project.files[file].text.len())?;
        if self.project.is_visible(file, self.new) {
            let module = &self.project.files[file].module;
            return Err(format!("`{}` already has a meaning in module `{}`", self.new, module));
        }
        Ok(())
    }

    fn local(&mut self, file: usize, symbols: &FileSymbols, symbol: &Symbol) -> Result<(), String> {
        let is_target = |o: &Occurrence| o.symbols.contains(symbol);
        self.add(file, symbols, &is_target)?;
        // Without a declaration in `[]`, a letter alone makes a type parameter
        if symbols.implicit_types.iter().any(|start| *symbol == Symbol::Local(*start)) && self.new.chars().count() != 1 {
            return Err(format!("`{}` must be a single letter, as it is not declared", self.new));
        }
        if let Symbol::Local(start) = symbol {
            self.check_type_parameter(symbols.types_of_parameters.get(start))?;
            // A longer name changes which of the definitions is called
            if symbols.overloaded.contains(start) && self.new.chars().count() != 1 {
                return Err(format!(
                    "`{}` must be a single letter, as the function has several definitions", self.new
                ));
            }
        }
        if self.project.is_visible_mvar(file, self.new) {
            return Err(format!("`{}` is an mvar, and assigning to it would change that", self.new));
        }
        // A type parameter belongs to all clauses of a function
        let mut ranges: Vec<Range<usize>> = Vec::new();
        for occurrence in symbols.occurrences.iter().filter(|o| is_target(o)) {
            if !ranges.iter().any(|range| range.contains(&occurrence.span.start)) {
                ranges.push(self.project.files[file].definition_around(occurrence.span.start));
            }
        }
        for range in ranges {
            self.check_resolved(file, symbols, range.clone())?;
            self.check_unused(file, symbols, range)?;
        }
        Ok(())
    }

    /// The compiler takes a longer name for a type when a trait implementation
    /// for the type has a `when` clause.
    fn check_type_parameter(&self, ty: Option<&String>) -> Result<(), String> {
        let is_conditional = ty.is_some_and(|ty| self.project.files.iter().any(|f| f.has_conditional_impl(ty)));
        if is_conditional && self.new.chars().count() != 1 {
            return Err(format!(
                "`{}` must be a single letter, as a trait implementation for the type has a `when` clause", self.new
            ));
        }
        Ok(())
    }

    /// Fails when a function cannot be called what a builtin one is.
    fn check_builtin(&self) -> Result<(), String> {
        let is_taken = nostos_compiler::compile::check_builtin_shadowing(self.new).is_some();
        if is_taken || self.library.prelude.contains(self.new) {
            return Err(format!("`{}` is the name of a builtin function", self.new));
        }
        Ok(())
    }

    /// A parameter of a top-level function. Calls can name it, and then every
    /// clause and overload that has it is renamed too.
    fn parameter(&mut self, file: usize, symbols: &FileSymbols, symbol: &Symbol, parameter: &Symbol) -> Result<(), String> {
        let Symbol::Parameter { function, .. } = parameter else { return Ok(()) };
        let (Symbol::Global { name: function, .. } | Symbol::Member(function)) = &**function else { return Ok(()) };
        self.check_read()?;
        if self.project.is_decorated(match parameter {
            Symbol::Parameter { function, .. } => function,
            _ => parameter,
        }) {
            return Err(format!("A decorator uses the function, and can make other functions with `{}`", self.old));
        }
        let files: Vec<_> = (0..self.project.files.len()).map(|i| (i, self.project.symbols(i))).collect();
        for (i, symbols) in &files {
            self.add(*i, symbols, &|o| o.symbols.contains(parameter))?;
            let source = &self.project.files[*i];
            if !source.complete && !source.tokens(function).is_empty() && !source.tokens(self.old).is_empty() {
                return Err(self.incomplete(*i));
            }
        }
        if self.edits.is_empty() {
            return self.local(file, symbols, symbol);
        }
        for (i, symbols) in &files {
            for (start, _) in symbols.parameters.iter().filter(|(_, p)| *p == parameter) {
                self.local(*i, symbols, &Symbol::Local(*start))?;
            }
        }
        Ok(())
    }

    /// Fails when a file could not be read, since it may use the symbol.
    fn check_read(&self) -> Result<(), String> {
        match self.project.unread.first() {
            Some(error) => Err(format!("Not all files can be read, and they may use `{}`: {}", self.old, error)),
            None => Ok(()),
        }
    }

    fn incomplete(&self, file: usize) -> String {
        format!(
            "Module `{}` has a syntax error and may use `{}`. Correct the error first",
            self.project.files[file].module, self.old
        )
    }

    /// A symbol that other files can use.
    fn shared(&mut self, symbol: &Symbol) -> Result<(), String> {
        self.check_read()?;
        self.check_definition(symbol)?;
        for file in 0..self.project.files.len() {
            let source = &self.project.files[file];
            let tokens = source.tokens(self.old);
            self.check_imported(file, symbol)?;
            self.check_strings(file, symbol)?;
            if tokens.is_empty() && !source.text.contains(self.old) {
                continue;
            }
            if !source.complete && !tokens.is_empty() {
                return Err(self.incomplete(file));
            }
            let symbols = self.project.symbols(file);
            self.check_resolved(file, symbols, 0..source.text.len())?;
            let is_target = |o: &Occurrence| o.symbols.contains(symbol);
            self.add(file, symbols, &is_target)?;
            self.check_receivers(file, symbols, symbol)?;
            let is_unqualified = |o: &Occurrence| is_target(o) && !o.qualified && o.alias.is_none();
            if symbols.occurrences.iter().any(is_unqualified) {
                self.check_scope(file, symbols)?;
            }
        }
        Ok(())
    }

    /// Fails when a file gets the new name from `use module.*` and already uses
    /// it for something else. The old name does not have to be in the file.
    fn check_imported(&self, file: usize, symbol: &Symbol) -> Result<(), String> {
        let Symbol::Global { module, .. } = symbol else { return Ok(()) };
        let source = &self.project.files[file];
        if source.tokens(self.new).is_empty() || !self.project.wildcards(file).contains(module) {
            return Ok(());
        }
        if !source.complete {
            return Err(self.incomplete(file));
        }
        self.check_unused(file, &self.project.symbols(file), 0..source.text.len())
    }

    /// Fails when a type, variant or field may be found by its name in a string.
    fn check_strings(&self, file: usize, symbol: &Symbol) -> Result<(), String> {
        let is_type = matches!(symbol, Symbol::Global { name, .. } if name.starts_with(char::is_uppercase));
        let is_reflected = self.project.files.iter().any(|file| file.uses_reflection());
        if !is_reflected || !(is_type || self.is_field(symbol)) {
            return Ok(());
        }
        match self.project.files[file].in_string(self.old) {
            Some(offset) => Err(format!("`{}` is also named in a string on {}", self.old, self.place(file, offset))),
            None => Ok(()),
        }
    }

    fn is_field(&self, symbol: &Symbol) -> bool {
        matches!(symbol, Symbol::Member(name) if !self.project.is_trait_method(name))
    }

    /// Fails when a field is taken from a value that can be of a type outside
    /// the project.
    fn check_receivers(&self, file: usize, symbols: &FileSymbols, symbol: &Symbol) -> Result<(), String> {
        let is_field = self.is_field(symbol);
        let use_of_field = symbols.occurrences.iter()
            .find(|o| is_field && o.follows == Follows::Value && o.symbols.contains(symbol));
        if let Some(occurrence) = use_of_field {
            let types = self.library.types_with_field(self.old, &self.project.files);
            if let Some(ty) = types.first() {
                return Err(format!(
                    "`{}` on {} can also be a field of {}, which is not in this project",
                    self.old, self.place(file, occurrence.span.start), ty
                ));
            }
        }
        Ok(())
    }

    fn check_definition(&self, symbol: &Symbol) -> Result<(), String> {
        if self.project.is_decorated(symbol) {
            return Err(format!("A decorator uses `{}`, and can make other names of it", self.old));
        }
        let is_function = matches!(symbol, Symbol::Global { .. })
            || matches!(symbol, Symbol::Member(name) if self.project.is_trait_method(name));
        if is_function {
            self.check_builtin()?;
        }
        if matches!(symbol, Symbol::Global { name, .. } if self.library.builtin_types.contains(name)) {
            return Err(format!("`{}` replaces the builtin type of that name, and cannot be renamed", self.old));
        }
        // Types and variants are found without an import
        let is_type = matches!(symbol, Symbol::Global { .. }) && self.new.starts_with(char::is_uppercase);
        if is_type && self.project.has_definition(self.new) {
            return Err(format!("`{}` is already defined in this project", self.new));
        }
        let taken = |place: &str| Err(format!("`{}` is already defined in {}", self.new, place));
        match symbol {
            Symbol::Global { module, .. } if self.project.defines(module, self.new) => {
                taken(&format!("module `{}`", module))
            }
            Symbol::Module(module) => {
                let sibling = module.rsplit_once('.').map(|(outer, _)| format!("{}.{}", outer, self.new));
                match sibling {
                    Some(sibling) if self.project.is_module(&sibling) => taken("the same module"),
                    _ => Ok(()),
                }
            }
            Symbol::Member(name) => {
                let owners = self.project.owners(name);
                let is_external = |owner: &&&str| {
                    let trait_name = owner.strip_prefix("trait ");
                    trait_name.is_some_and(|name| !self.project.has_definition(name))
                };
                if let Some(owner) = owners.iter().find(is_external) {
                    return Err(format!("`{}` belongs to {}, which is not in this project", name, owner));
                }
                match owners.as_slice() {
                    [] => Err(format!("`{}` is not defined in this project", name)),
                    [owner] if self.project.owners(self.new).contains(owner) => taken(owner),
                    [_] => Ok(()),
                    _ => Err(format!(
                        "`{}` is declared by {}, and it is not known which one each use refers to",
                        name, owners.join(" and ")
                    )),
                }
            }
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbols::SourceFile;
    use std::sync::Arc;

    /// Renames the symbol at `§` in one of the files, given as (module, text),
    /// and returns the new texts.
    fn renamed(files: &[(&str, &str)], new: &str) -> Result<Vec<String>, String> {
        let (file, offset) = files.iter().enumerate()
            .find_map(|(i, (_, text))| text.find('§').map(|offset| (i, offset)))
            .expect("no cursor");
        let project = Project::new(files.iter()
            .map(|(module, text)| Arc::new(SourceFile::new(module.to_string(), text.replace('§', ""))))
            .collect());
        let mut edits = rename(&project, &Library::default(), file, offset, new)?;
        edits.sort_by_key(|edit| std::cmp::Reverse(edit.span.start));
        let mut texts: Vec<_> = project.files.iter().map(|file| file.text.clone()).collect();
        for edit in edits {
            texts[edit.file].replace_range(edit.span, &edit.text);
        }
        Ok(texts)
    }

    #[track_caller]
    fn check(before: &str, new: &str, after: &str) {
        assert_eq!(renamed(&[("main", before)], new).as_deref(), Ok(&[after.to_string()][..]));
    }

    #[track_caller]
    fn check_error(files: &[(&str, &str)], new: &str, message: &str) {
        let error = renamed(files, new).expect_err("the rename must be refused");
        assert!(error.contains(message), "got: {}", error);
    }

    #[test]
    fn test_method_call_with_a_variable_and_a_function_of_that_name() {
        let error = "can refer to";
        check_error(&[("main", "§double(x) = x * 2\nf() = { double = 3; 5.double() + double }\n")], "twice", error);
        check_error(&[("main", "double(x) = x * 2\nf() = { §double = 3; 5.double() + double }\n")], "twice", error);
        // Without a method call there is no doubt
        check(
            "double(x) = x * 2\nf() = { §double = 3; double + 1 }\n", "twice",
            "double(x) = x * 2\nf() = { twice = 3; twice + 1 }\n",
        );
    }

    #[test]
    fn test_parameter_is_renamed_in_its_function_only() {
        check(
            "f(§n: Int) = n + 1\ng(n: Int) = n * 2\n# n in a comment\nmain() = {\n  n = 5\n  println(\"n is ${n}\")\n  f(n)\n}\n",
            "k",
            "f(k: Int) = k + 1\ng(n: Int) = n * 2\n# n in a comment\nmain() = {\n  n = 5\n  println(\"n is ${n}\")\n  f(n)\n}\n",
        );
    }

    #[test]
    fn test_local_variable_with_interpolation_and_text_outside_ascii() {
        check(
            "main() = {\n  a = \"blåbær 😀 ${n(1)}\"; b§ = 1\n  \"æ ${b} b ${a}\"\n}\n",
            "sum",
            "main() = {\n  a = \"blåbær 😀 ${n(1)}\"; sum = 1\n  \"æ ${sum} b ${a}\"\n}\n",
        );
    }

    #[test]
    fn test_lambda_parameter_hides_the_variable_outside() {
        check(
            "f(x) = { y = x.map(§x => x + 1); y ++ x }\n",
            "e",
            "f(x) = { y = x.map(e => e + 1); y ++ x }\n",
        );
        check(
            "f(§x) = { y = x.map(x => x + 1); y ++ x }\n",
            "e",
            "f(e) = { y = e.map(x => x + 1); y ++ e }\n",
        );
    }

    #[test]
    fn test_branches_have_their_own_variables() {
        check(
            "f(c) = if c then { t = 1; t } else { §t = 2; t }\n",
            "u",
            "f(c) = if c then { t = 1; t } else { u = 2; u }\n",
        );
    }

    #[test]
    fn test_assignment_and_match_use_the_visible_variable() {
        check(
            "f() = {\n  var §x = 1\n  if true then { x = 2 } else { () }\n  match 2 {\n    x -> x\n    _ -> 0\n  }\n}\n",
            "y",
            "f() = {\n  var y = 1\n  if true then { y = 2 } else { () }\n  match 2 {\n    y -> y\n    _ -> 0\n  }\n}\n",
        );
    }

    #[test]
    fn test_named_arguments_follow_the_parameter() {
        let files = [
            ("shapes", "pub area(§side: Int) = side * side\n"),
            ("main", "use shapes.{area}\nmain() = { side = 3; area(side: side) + shapes.area(side: 1) }\n"),
        ];
        assert_eq!(renamed(&files, "width").unwrap(), [
            "pub area(width: Int) = width * width\n",
            "use shapes.{area}\nmain() = { side = 3; area(width: side) + shapes.area(width: 1) }\n",
        ]);
    }

    const UTIL: &str = "pub add(a: Int, b: Int) = a + b\npub twice(x: Int) = add(x, x)\n";

    #[test]
    fn test_function_is_renamed_from_its_definition_and_from_a_use() {
        let main = "use util.{add}\nmain() = util.add(1, add(2, 3)).add(4)\n";
        let expected = [
            UTIL.replace("add", "plus"),
            "use util.{plus}\nmain() = util.plus(1, plus(2, 3)).plus(4)\n".to_string(),
        ];
        let from_use = [("util", UTIL), ("main", &main.replace("add(1", "add§(1"))];
        assert_eq!(renamed(&from_use, "plus").unwrap(), expected);
        let from_import = [("util", UTIL), ("main", &main.replace("{add", "{a§dd"))];
        assert_eq!(renamed(&from_import, "plus").unwrap(), expected);
        let from_definition = [("util", &*UTIL.replace("pub add", "pub §add")), ("main", main)];
        assert_eq!(renamed(&from_definition, "plus").unwrap(), expected);
    }

    #[test]
    fn test_function_with_the_same_name_in_another_module_is_left_alone() {
        let files = [
            ("a", "pub area(x: Int) = x\n"),
            ("b", "pub §area(x: Int) = x * x\n"),
            ("main", "use b.*\nmain() = area(2) + a.area(1) + b.area(3)\n"),
            ("other", "area(x: Int) = 0\nf() = area(1)\n"),
        ];
        assert_eq!(renamed(&files, "size").unwrap(), [
            "pub area(x: Int) = x\n",
            "pub size(x: Int) = x * x\n",
            "use b.*\nmain() = size(2) + a.area(1) + b.size(3)\n",
            "area(x: Int) = 0\nf() = area(1)\n",
        ]);
    }

    #[test]
    fn test_alias_and_the_function_behind_it() {
        let main = "use b.{area as f}\nmain() = f(2) + b.area(1)\n";
        let b = "pub area(x: Int) = x\n";
        let from_alias = [("b", b), ("main", &*main.replace("f(2)", "§f(2)"))];
        assert_eq!(renamed(&from_alias, "g").unwrap(), [b, "use b.{area as g}\nmain() = g(2) + b.area(1)\n"]);
        let from_function = [("b", &*b.replace("area", "§area")), ("main", main)];
        assert_eq!(renamed(&from_function, "size").unwrap(), [
            "pub size(x: Int) = x\n",
            "use b.{size as f}\nmain() = f(2) + b.size(1)\n",
        ]);
    }

    #[test]
    fn test_types_variants_and_qualified_names() {
        let files = [
            ("shapes", "pub type §Shape = Circle(Float) | Square{side: Float}\npub unit() -> Shape = Circle(1.0)\n"),
            ("main", "f(s: shapes.Shape) -> List[Shape] = [s]\n"),
        ];
        assert_eq!(renamed(&files, "Figure").unwrap(), [
            "pub type Figure = Circle(Float) | Square{side: Float}\npub unit() -> Figure = Circle(1.0)\n",
            "f(s: shapes.Figure) -> List[Figure] = [s]\n",
        ]);
        let files = [
            ("shapes", "pub type Shape = §Circle(Float) | Dot\n"),
            ("main", "f(s) = match s {\n  Circle(r) -> shapes.Circle(r)\n  Dot -> Dot\n}\n"),
        ];
        assert_eq!(renamed(&files, "Disc").unwrap(), [
            "pub type Shape = Disc(Float) | Dot\n",
            "f(s) = match s {\n  Disc(r) -> shapes.Disc(r)\n  Dot -> Dot\n}\n",
        ]);
    }

    #[test]
    fn test_fields_and_short_patterns() {
        let text = "type P = {x: Int, y: Int}\nf(p) = match p {\n  {x, y: b} -> x + b + p.x\n}\nmain() = f(P(x: 1, y: 2))\n";
        check(
            &text.replace("{x: Int", "{§x: Int"),
            "left",
            "type P = {left: Int, y: Int}\nf(p) = match p {\n  {left: x, y: b} -> x + b + p.left\n}\nmain() = f(P(left: 1, y: 2))\n",
        );
        check(
            &text.replace("-> x", "-> §x"),
            "left",
            "type P = {x: Int, y: Int}\nf(p) = match p {\n  {x: left, y: b} -> left + b + p.x\n}\nmain() = f(P(x: 1, y: 2))\n",
        );
    }

    #[test]
    fn test_trait_method() {
        check(
            "type Dog = {n: Int}\ntrait Loud\n  §loud(self) -> Int\nend\nDog: Loud\n  loud(self) = self.n\nend\nmain() = Dog(n: 1).loud() + loud(Dog(n: 2))\n",
            "noise",
            "type Dog = {n: Int}\ntrait Loud\n  noise(self) -> Int\nend\nDog: Loud\n  noise(self) = self.n\nend\nmain() = Dog(n: 1).noise() + noise(Dog(n: 2))\n",
        );
    }

    #[test]
    fn test_inline_module_and_its_functions() {
        let text = "module Inner\n  pub inc(n: Int) = n + 1\n  pub two(n: Int) = inc(inc(n))\nend\ninc(n: Int) = n\nmain() = Inner.inc(1) + inc(2)\n";
        check(
            &text.replace("Inner.inc", "Inner.§inc"),
            "next",
            "module Inner\n  pub next(n: Int) = n + 1\n  pub two(n: Int) = next(next(n))\nend\ninc(n: Int) = n\nmain() = Inner.next(1) + inc(2)\n",
        );
        check(&text.replace("module Inner", "module §Inner"), "Numbers", &text.replace("Inner", "Numbers"));
    }

    #[test]
    fn test_module_in_the_same_file_is_imported() {
        check(
            "module Inner\n  pub inc(n) = n + 1\nend\nuse Inner.{inc}\nmain() = §inc(1)\n",
            "next",
            "module Inner\n  pub next(n) = n + 1\nend\nuse Inner.{next}\nmain() = next(1)\n",
        );
    }

    #[test]
    fn test_local_function_is_called_before_its_definition() {
        check(
            "f() = {\n  even(n) = if n == 0 then true else odd(n - 1)\n  §odd(n) = if n == 0 then false else even(n - 1)\n  odd(3)\n}\n",
            "uneven",
            "f() = {\n  even(n) = if n == 0 then true else uneven(n - 1)\n  uneven(n) = if n == 0 then false else even(n - 1)\n  uneven(3)\n}\n",
        );
    }

    #[test]
    fn test_named_arguments_of_a_trait_method() {
        check(
            "trait T\n  run(self, §level: Int = 1) -> Int\nend\nInt: T\n  run(self, level: Int = 1) = level\nend\nmain() = 1.run(level: 3)\n",
            "depth",
            "trait T\n  run(self, depth: Int = 1) -> Int\nend\nInt: T\n  run(self, depth: Int = 1) = depth\nend\nmain() = 1.run(depth: 3)\n",
        );
    }

    #[test]
    fn test_type_parameters() {
        let text = "type Box[T] = { v: T }\nf[T](x: T) -> Box[T] = Box(v: x)\n";
        check(&text.replace("f[T]", "f[§T]"), "Item", "type Box[T] = { v: T }\nf[Item](x: Item) -> Box[Item] = Box(v: x)\n");
        check("f(x: §a) -> a = x\n", "b", "f(x: b) -> b = x\n");
        check_error(&[("main", "f(x: §a) -> a = x\n")], "item", "must be a single letter");
    }

    #[test]
    fn test_variant_with_the_name_of_a_builtin_type() {
        check(
            "type Tree = Leaf | §List(List[Tree])\nf() = List([Leaf])\n",
            "Node",
            "type Tree = Leaf | Node(List[Tree])\nf() = Node([Leaf])\n",
        );
    }

    #[test]
    fn test_mvar_is_assigned_from_functions() {
        check(
            "mvar §count: Int = 0\nadd() = { count = count + 1 }\nf(count) = count\n",
            "total",
            "mvar total: Int = 0\nadd() = { total = total + 1 }\nf(count) = count\n",
        );
    }

    #[test]
    fn test_names_that_would_collide_are_refused() {
        check_error(&[("main", "f(§a, b) = a + b\n")], "b", "`b` is already used on line 1");
        check_error(&[("main", "§f() = 1\ng() = 2\n")], "g", "`g` is already defined in module `main`");
        let files = [("util", "pub §add(a) = a\n"), ("main", "use util.*\nplus(a) = a\nmain() = add(1)\n")];
        check_error(&files, "plus", "`plus`");
        let files = [("util", "pub §add(a) = a\n"), ("main", "use util.*\nmain() = { plus = 1; add(plus) }\n")];
        check_error(&files, "plus", "`plus` is already used on line 2 of module `main`");
        // A name with a qualifier cannot collide
        let files = [("util", "pub §add(a) = a\n"), ("main", "plus(a) = a\nmain() = util.add(plus(1))\n")];
        assert!(renamed(&files, "plus").is_ok());
    }

    #[test]
    fn test_doubtful_renames_are_refused() {
        check_error(&[("main", "f() = println§(1)\n")], "g", "`println` is not defined in this project");
        check_error(&[("main", "§main() = 1\n")], "g", "where a program starts");
        check_error(&[("main", "f(§a) = a\n")], "if", "`if` is not a valid name");
        check_error(&[("main", "f(§a) = a\n")], "B", "must start with a lowercase letter");
        let two = "type P = {§x: Int}\ntype Q = {x: Int}\nf(p) = p.x\n";
        check_error(&[("main", two)], "y", "`x` is declared by main.P and main.Q");
        let files = [("util", "pub §add(a) = a\n"), ("main", "use util.{add}\nmain() = add(1\n")];
        check_error(&files, "plus", "Module `main` has a syntax error");
        check_error(&[("main", "f(§a) = (a\n")], "b", "The definition has a syntax error");
        check_error(&[("main", "trait §Show\n  show(self) -> String\nend\n")], "Text", "builtin trait");
        check_error(&[("main", "trait T\n  §show(self) -> String\nend\n")], "text", "builtin");
        check_error(&[("util", "pub f() = 1\n"), ("main", "main() = §util.f()\n")], "other", "Rename that instead");
    }

    #[test]
    fn test_module_in_the_same_directory_needs_its_full_name() {
        let root = ("math", "pub sq(n: Int) = n + 1000\n");
        let user = ("utils.m2", "use math.{sq}\nf() = sq(3) + math.sq(3)\n");
        let files = [root, ("utils.math", "pub §sq(n: Int) = n * n\n"), user];
        assert_eq!(renamed(&files, "square").unwrap(), [root.1, "pub square(n: Int) = n * n\n", user.1]);
        let files = [("math", "pub §sq(n: Int) = n + 1000\n"), ("utils.math", "pub sq(n: Int) = n * n\n"), user];
        assert_eq!(renamed(&files, "square").unwrap(), [
            "pub square(n: Int) = n + 1000\n",
            "pub sq(n: Int) = n * n\n",
            "use math.{square}\nf() = square(3) + math.square(3)\n",
        ]);
    }

    #[test]
    fn test_module_block_uses_the_file_around_it() {
        let text = "§cube(x: Int) = x\nmodule M\n  pub six(x: Int) = cube(x)\nend\n";
        check(text, "third", "third(x: Int) = x\nmodule M\n  pub six(x: Int) = third(x)\nend\n");
        // An import comes first, and counts only in its block
        let lib = ("lib", "pub §f(n: Int) = n\n");
        let main = "f(n: Int) = 0\nmodule A\n  use lib.{f}\n  pub g() = f(1)\nend\nmodule B\n  pub g() = f(1)\nend\n";
        assert_eq!(renamed(&[lib, ("main", main)], "k").unwrap()[1],
            "f(n: Int) = 0\nmodule A\n  use lib.{k}\n  pub g() = k(1)\nend\nmodule B\n  pub g() = f(1)\nend\n");
    }

    #[test]
    fn test_private_types_are_used_in_other_files() {
        let main = ("main", "use a.{mk}\nf(c: Color) = match c { Red -> 1; Green -> 2 }\n");
        let files = [("a", "type Color = §Red | Green\npub mk() = Red\n"), main];
        assert_eq!(renamed(&files, "Rose").unwrap(), [
            "type Color = Rose | Green\npub mk() = Rose\n",
            "use a.{mk}\nf(c: Color) = match c { Rose -> 1; Green -> 2 }\n",
        ]);
        let files = [("a", "pub type §Color = Red\n"), ("b", "type Paint = Oil\n"), ("main", "f(p: Paint) = p\n")];
        check_error(&files, "Paint", "`Paint` is already defined in this project");
    }

    #[test]
    fn test_field_that_types_in_the_library_have() {
        let rename_in = |main: &str| {
            let files = [Arc::new(SourceFile::new("main".to_string(), main.to_string()))];
            let project = Project::new(files.to_vec());
            let fields = [
                ("message".to_string(), vec![("stdlib.logging".to_string(), "Entry".to_string())]),
                ("body".to_string(), vec![(String::new(), "HttpResponse".to_string())]),
            ].into();
            let library = Library { fields, ..Default::default() };
            let offset = main.find("{ ").unwrap() + 2;
            rename(&project, &library, 0, offset, "text").map(|edits| edits.len())
        };
        let note = "type Note = { message: String }\nf(n) = n.message\n";
        assert_eq!(rename_in(note), Ok(2));
        let error = rename_in(&format!("use stdlib.logging.*\n{}", note)).unwrap_err();
        assert!(error.contains("a field of stdlib.logging.Entry"), "{}", error);
        // The type is given where a value is made
        let made = "type Note = { message: String }\nuse stdlib.logging.*\nf() = Note(message: \"a\")\n";
        assert_eq!(rename_in(made), Ok(2));
        assert_eq!(rename_in("type Note = { body: String }\nf(n) = n.body\n"), Ok(2));
        let error = rename_in("type Note = { body: String }\nf(n) = Http.get(n.body)\n").unwrap_err();
        assert!(error.contains("a field of HttpResponse"), "{}", error);
    }

    #[test]
    fn test_new_name_of_a_variable_that_would_be_called_or_assigned() {
        let text = "f() = { §sorted = [2, 1].sort(); sorted.head() }\n";
        check_error(&[("main", text)], "head", "`head` is already used");
        let text = "mvar counter: Int = 0\nmain() = { §me = 5; me * 10 }\n";
        check_error(&[("main", text)], "counter", "`counter` is an mvar");
        let files = [("a", "pub mvar §total: Int = 0\n"), ("main", "use a.*\nmain() = { count = 5; count }\n")];
        check_error(&files, "count", "`count` is already used");
        let files = [("a", "pub §foo() = 1\n"), ("b", "pub bar() = 2\n"), ("main", "use a.*\nuse b.*\nmain() = bar()\n")];
        check_error(&files, "bar", "`bar` is already used");
        assert!(renamed(&files, "other").is_ok());
    }

    #[test]
    fn test_names_that_the_compiler_knows() {
        let text = "type V = { n: Int }\ntrait Num\n  add(self, o) -> V\nend\nV: Num\n  §add(self, o) = self\nend\n";
        check_error(&[("main", text)], "plus", "an operator");
        check_error(&[("main", "§f(n: Int) = n\n")], "length", "a builtin function");
        check_error(&[("main", "trait T\n  §f(self) -> Int\nend\n")], "show", "a builtin function");
        assert!(renamed(&[("main", "f(§n: Int) = n\n")], "length").is_ok());
        let text = "template memo(§fn) = quote { ~param(0) }\n";
        check_error(&[("main", text)], "g", "in a template");
        for (at, name) in [("P =", "Q"), ("x: Int", "y"), ("f(", "g"), ("n: Int", "m")] {
            let text = "@getters\ntype P = { x: Int }\n@logged\nf(n: Int) = get_x(n)\n";
            check_error(&[("main", &text.replacen(at, &format!("§{}", at), 1))], name, "A decorator uses");
        }
        let text = "type §Order = { id: Int }\nf(j) = fromJsonValue(\"Order\", j)\n";
        check_error(&[("main", text)], "Sale", "named in a string on line 2");
        let files = [("a", "type P = { §x: Int }\n"), ("b", "f() = jsonToType[P](parse(\"{\\\"x\\\": 1}\"))\n")];
        check_error(&files, "y", "named in a string on line 1 of module `b`");
    }

    #[test]
    fn test_files_that_cannot_be_read() {
        let text = "pub area(x: Int) = { y = x; y }\n";
        let mut project = Project::new(vec![Arc::new(SourceFile::new("a".to_string(), text.to_string()))]);
        project.unread.push("main.nos: denied".to_string());
        let error = rename(&project, &Library::default(), 0, 4, "size").unwrap_err();
        assert!(error.contains("main.nos: denied"), "{}", error);
        // A local variable cannot be used there
        assert_eq!(rename(&project, &Library::default(), 0, text.find("y =").unwrap(), "z").unwrap().len(), 2);
    }

    #[test]
    fn test_type_parameter_of_a_function_with_several_clauses() {
        check(
            "f[A](0, x: A) -> A = x\nf[§A](n: Int, x: A) -> A = f(n - 1, x)\ng[A](x: A) = x\n",
            "B",
            "f[B](0, x: B) -> B = x\nf[B](n: Int, x: B) -> B = f(n - 1, x)\ng[A](x: A) = x\n",
        );
        check("f(0, x: §a) -> a = x\nf(n: Int, x: a) -> a = x\n", "b", "f(0, x: b) -> b = x\nf(n: Int, x: b) -> b = x\n");
        let text = "f(x: List[Int]) = 1\nf[§T: Show](x: T) = 2\n";
        check_error(&[("main", text)], "Item", "several definitions");
        assert!(renamed(&[("main", text)], "U").is_ok());
        let text = "type Pack[§T] = { v: T }\ntrait Area\n  area(self) -> Int\nend\nPack[T]: Area when T: Area\n  area(self) = 1\nend\n";
        check_error(&[("main", text)], "Elem", "a `when` clause");
    }

    #[test]
    fn test_other_files_with_syntax_errors_do_not_matter_when_they_lack_the_name() {
        let files = [("util", "pub §add(a) = a\n"), ("main", "main() = (1\n")];
        assert!(renamed(&files, "plus").is_ok());
        // A local variable cannot be used in another file
        let files = [("util", "add(§a) = a\n"), ("main", "main() = a(1\n")];
        assert!(renamed(&files, "b").is_ok());
    }
}
