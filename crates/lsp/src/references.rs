//! The places where a symbol is used.

use std::collections::HashMap;
use std::ops::Range;

use crate::symbols::{occurrence_at, FileSymbols, Follows, Occurrence, Project, Symbol};

/// The symbols that the name under the cursor can refer to.
pub struct Target {
    symbols: Vec<Symbol>,
    /// The file with the cursor. Local variables are only known by their place
    /// in a file.
    file: usize,
    /// Whether the cursor is on the name of an argument in a call
    is_argument: bool,
    /// Where the name starts when it is a method on a value.
    method: Option<usize>,
}

impl Target {
    /// `names` are the names in `file`.
    pub fn at(names: &FileSymbols, file: usize, offset: usize) -> Option<Target> {
        let occurrence = occurrence_at(names, offset)?;
        let method = (occurrence.follows == Follows::Receiver).then_some(occurrence.span.start);
        let mut symbols = occurrence.symbols.clone();
        let is_argument = matches!(symbols[..], [Symbol::Parameter { .. }, ..]);
        if let [Symbol::Local(start)] = symbols[..] {
            // Calls can name the parameter
            symbols.extend(names.parameters.get(&start).cloned());
        }
        Some(Target { symbols, file, is_argument, method })
    }

    /// Whether a name in a file refers to the same symbol. A method call that
    /// may as well be to something outside the project does not count.
    pub fn includes(&self, file: usize, names: &FileSymbols, occurrence: &Occurrence) -> bool {
        let is_unknown = |symbol: &Symbol| matches!(symbol, Symbol::Unknown(_));
        if occurrence.symbols.iter().any(is_unknown) && !self.symbols.iter().any(is_unknown) {
            return false;
        }
        occurrence.symbols.iter().any(|symbol| match symbol {
            Symbol::Local(start) => {
                (file == self.file && self.symbols.contains(symbol))
                    || (self.is_argument && names.parameters.get(start).is_some_and(|p| self.symbols.contains(p)))
            }
            _ => self.symbols.contains(symbol),
        })
    }

    /// The occurrences among the names in a file, in order. `{x}` in a pattern
    /// is both a variable and a field, but is only given once.
    pub fn occurrences<'a>(&self, file: usize, names: &'a FileSymbols) -> Vec<&'a Occurrence> {
        let mut found: Vec<_> = names.occurrences.iter()
            .filter(|occurrence| self.includes(file, names, occurrence))
            .collect();
        found.dedup_by_key(|occurrence| occurrence.span.start);
        found
    }

    /// The occurrences that use the symbol, and those that declare it when
    /// `declarations` is true. The alias in `use a.{x as y}` is neither.
    pub fn references<'a>(&self, file: usize, names: &'a FileSymbols, declarations: bool) -> Vec<&'a Occurrence> {
        let mut found = self.occurrences(file, names);
        found.retain(|occurrence| {
            occurrence.alias != Some(occurrence.span.start) && (declarations || !is_declaration(occurrence))
        });
        found
    }

    /// Where the symbol is defined, as files and byte ranges. There are several
    /// places when it is not known which definition is meant. A module that is
    /// a file is defined at the start of it.
    pub fn definitions(&self, project: &Project) -> Vec<(usize, Range<usize>)> {
        let mut found = Vec::new();
        for (file, source) in project.files.iter().enumerate() {
            if self.symbols.contains(&Symbol::Module(source.module.clone())) {
                found.push((file, 0..0));
            }
            let names = project.symbols(file);
            let declared = names.occurrences.iter().filter(|occurrence| {
                is_declaration(occurrence) && occurrence.symbols.iter().any(|symbol| match symbol {
                    Symbol::Local(start) => {
                        let is_same = file == self.file && self.symbols.contains(symbol);
                        is_same || names.parameters.get(start).is_some_and(|p| self.is_argument && self.symbols.contains(p))
                    }
                    _ => self.symbols.contains(symbol),
                })
            });
            for occurrence in declared {
                if !found.contains(&(file, occurrence.span.clone())) {
                    found.push((file, occurrence.span.clone()));
                }
            }
        }
        found
    }

    /// The start of the name when it is a method on a value, which is before
    /// the dot in front of it.
    pub fn method(&self) -> Option<usize> {
        self.method
    }

    /// The names that are not defined in the project.
    pub fn unknown_names(&self) -> impl Iterator<Item = &str> {
        self.symbols.iter().filter_map(|symbol| match symbol {
            Symbol::Unknown(name) => Some(name.as_str()),
            _ => None,
        })
    }
}

/// How many references there are to each symbol, besides the declarations.
pub fn counts(project: &Project) -> HashMap<&Symbol, usize> {
    let mut counts = HashMap::new();
    for file in 0..project.files.len() {
        for occurrence in &project.symbols(file).occurrences {
            let is_unknown = occurrence.symbols.iter().any(|symbol| matches!(symbol, Symbol::Unknown(_)));
            if is_unknown || is_declaration(occurrence) || occurrence.alias == Some(occurrence.span.start) {
                continue;
            }
            for symbol in &occurrence.symbols {
                *counts.entry(symbol).or_insert(0) += 1;
            }
        }
    }
    counts
}

/// Whether the name is where a symbol is declared. A local symbol is, at its
/// first occurrence.
fn is_declaration(occurrence: &Occurrence) -> bool {
    occurrence.declaration || occurrence.symbols.contains(&Symbol::Local(occurrence.span.start))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbols::SourceFile;
    use std::sync::Arc;

    /// The project and the target at `§`.
    fn target(files: &[(&str, &str)]) -> (Project, Option<Target>) {
        let (file, offset) = files.iter().enumerate()
            .find_map(|(i, (_, text))| text.find('§').map(|offset| (i, offset)))
            .expect("no cursor");
        let project = Project::new(files.iter()
            .map(|(module, text)| Arc::new(SourceFile::new(module.to_string(), text.replace('§', ""))))
            .collect());
        let target = Target::at(project.symbols(file), file, offset);
        (project, target)
    }

    /// The definitions of the symbol at `§`, as `module:line:text`.
    fn defined(files: &[(&str, &str)]) -> Vec<String> {
        let (project, target) = target(files);
        target.iter().flat_map(|target| target.definitions(&project)).map(|(file, span)| {
            let source = &project.files[file];
            let line = source.text[..span.start].matches('\n').count();
            format!("{}:{}:{}", source.module, line, &source.text[span])
        }).collect()
    }

    /// Marks each occurrence of the symbol at `§` in the files with `«»`.
    fn marked(files: &[(&str, &str)]) -> Vec<String> {
        let (project, target) = target(files);
        (0..files.len()).map(|i| {
            let mut text = project.files[i].text.clone();
            let names = project.symbols(i);
            for occurrence in target.iter().flat_map(|t| t.occurrences(i, names)).rev() {
                text.insert(occurrence.span.end, '»');
                text.insert(occurrence.span.start, '«');
            }
            text
        }).collect()
    }

    #[test]
    fn test_parameter_with_the_same_name_in_another_function() {
        let text = "f(§n: Int) = n + 1\ng(n: Int) = n * 2\n# n in a comment\nmain() = println(\"n ${f(n: 2)}\")\n";
        let expected = "f(«n»: Int) = «n» + 1\ng(n: Int) = n * 2\n# n in a comment\nmain() = println(\"n ${f(«n»: 2)}\")\n";
        assert_eq!(marked(&[("main", text)]), [expected]);
    }

    #[test]
    fn test_argument_name_leads_to_the_parameter() {
        let files = [("a", "pub f(n: Int) = n\n"), ("b", "use a.{f}\ng(n: Int) = f(§n: n)\n")];
        assert_eq!(marked(&files), ["pub f(«n»: Int) = «n»\n", "use a.{f}\ng(n: Int) = f(«n»: n)\n"]);
    }

    #[test]
    fn test_local_variables_at_the_same_place_in_two_files() {
        let files = [("a", "f() = { §x = 1; x }\n"), ("b", "f() = { x = 1; x }\n")];
        assert_eq!(marked(&files), ["f() = { «x» = 1; «x» }\n", "f() = { x = 1; x }\n"]);
    }

    #[test]
    fn test_method_that_may_be_builtin() {
        let text = "type P = { n: Int }\ntrait T\n  §split(self) -> Int\nend\nP: T\n  split(self) = 1\nend\nf(s) = s.split(\",\")\n";
        let expected = "type P = { n: Int }\ntrait T\n  «split»(self) -> Int\nend\nP: T\n  «split»(self) = 1\nend\nf(s) = s.split(\",\")\n";
        assert_eq!(marked(&[("main", text)]), [expected]);
    }

    #[test]
    fn test_file_with_a_syntax_error() {
        let text = "f(§n: Int) = n + 1\n\ng(n) = (n\n\nh(n) = f(n)\n";
        assert_eq!(marked(&[("main", text)]), ["f(«n»: Int) = «n» + 1\n\ng(n) = (n\n\nh(n) = f(n)\n"]);
        let text = "f(n: Int) = n + 1\n\ng(n) = (n\n\nh(n) = §f(n)\n";
        assert_eq!(marked(&[("main", text)]), ["«f»(n: Int) = n + 1\n\ng(n) = (n\n\nh(n) = «f»(n)\n"]);
    }

    #[test]
    fn test_inside_a_definition_with_a_syntax_error() {
        let text = "g(a) = a\n\npub f(n: Int) = {\n  m = (§n + g(n)\n  m.show(n\n}\n\nh(n) = f(n)\n";
        let expected = "g(a) = a\n\npub f(«n»: Int) = {\n  m = («n» + g(«n»)\n  m.show(«n»\n}\n\nh(n) = f(n)\n";
        assert_eq!(marked(&[("main", text)]), [expected]);
        // The function itself, and one that it calls
        let expected = "g(a) = a\n\npub «f»(n: Int) = {\n  m = (n + g(n)\n  m.show(n\n}\n\nh(n) = «f»(n)\n";
        assert_eq!(marked(&[("main", &text.replace('§', "").replace("= f(", "= §f("))]), [expected]);
        assert_eq!(marked(&[("main", &text.replace('§', "").replace("pub f(", "pub §f("))]), [expected]);
        let expected = "«g»(a) = a\n\npub f(n: Int) = {\n  m = (n + «g»(n)\n  m.show(n\n}\n\nh(n) = f(n)\n";
        assert_eq!(marked(&[("main", &text.replace('§', "").replace("+ g(", "+ §g("))]), [expected]);
        // A function in another module
        let files = [("util", "pub sq(n) = n\n"), ("main", "f(n) = (util.§sq(n)\n")];
        assert_eq!(marked(&files), ["pub «sq»(n) = n\n", "f(n) = (util.«sq»(n)\n"]);
    }

    #[test]
    fn test_module_block_with_a_syntax_error() {
        for indent in ["", "  "] {
            let text = format!("inc(x) = 0\nmodule Inner\n{0}pub inc(n) = n\n{0}two(n) = (inc(n)\nend\nf() = Inner.§inc(1)\n", indent);
            let expected = format!("inc(x) = 0\nmodule Inner\n{0}pub «inc»(n) = n\n{0}two(n) = («inc»(n)\nend\nf() = Inner.«inc»(1)\n", indent);
            assert_eq!(marked(&[("main", &text)]), [expected]);
        }
    }

    const A: (&str, &str) = ("a", "pub area(x: Int) = x\n");
    const B: (&str, &str) = ("b", "pub area(x: Int) = x * x\n");

    #[test]
    fn test_definition_follows_the_imports() {
        for main in [
            "use b.{area}\nmain() = §area(2)\n",
            "use b.*\nmain() = §area(2)\n",
            "use b.{area as f}\nmain() = §f(2)\n",
            "use b.*\nmain() = b.§area(2)\n",
            "use b.{§area}\nmain() = area(2)\n",
        ] {
            assert_eq!(defined(&[A, B, ("main", main)]), ["b:0:area"], "{}", main);
        }
    }

    #[test]
    fn test_definition_in_the_same_module_comes_first() {
        let main = "use b.{area}\narea(x) = 0\nmain() = §area(2)\n";
        assert_eq!(defined(&[A, B, ("main", main)]), ["main:1:area"]);
    }

    #[test]
    fn test_name_that_is_not_imported_has_no_definition() {
        assert_eq!(defined(&[A, B, ("main", "main() = §area(2)\n")]), [""; 0]);
    }

    #[test]
    fn test_name_imported_from_two_modules_has_two_definitions() {
        let main = "use a.*\nuse b.*\nmain() = §area(2)\n";
        assert_eq!(defined(&[A, B, ("main", main)]), ["a:0:area", "b:0:area"]);
    }

    #[test]
    fn test_definition_in_a_module_block() {
        let main = "area(x) = 0\nmodule Inner\n  pub area(x) = 1\nend\nmain() = Inner.§area(2)\n";
        assert_eq!(defined(&[("main", main)]), ["main:2:area"]);
        let main = main.replace("Inner.§", "§Inner.");
        assert_eq!(defined(&[("main", &main)]), ["main:1:Inner"]);
    }

    #[test]
    fn test_definition_of_other_symbols() {
        let main = "type P = { x: Int }\nuse b.*\nf(p: P, n) = { m = n; p.x + m }\n";
        for (at, expected) in [("P, n", "main:0:P"), ("m }", "main:2:m"), ("n; p", "main:2:n"), ("x + m", "main:0:x"), ("b.*", "b:0:")] {
            let text = main.replace(at, &format!("§{}", at));
            assert_eq!(defined(&[B, ("main", &text)]), [expected], "{}", text);
        }
        assert_eq!(defined(&[B, ("main", "use b.{area}\nmain() = area(§x: 2)\n")]), ["b:0:x"]);
    }

    #[test]
    fn test_references_with_and_without_the_declaration() {
        let files = [A, ("b", "pub §area(x: Int) = x\n# area\nf() = \"area\"\n"),
            ("main", "use b.{area as g}\nuse a.*\nmain() = g(1) + b.area(2) + a.area(3)\n")];
        let (project, target) = target(&files);
        let places = |declarations| -> Vec<(usize, Range<usize>)> {
            (0..files.len()).flat_map(|file| {
                target.as_ref().unwrap().references(file, project.symbols(file), declarations)
                    .into_iter().map(|o| (file, o.span.clone())).collect::<Vec<_>>()
            }).collect()
        };
        let uses = [(2, 7..11), (2, 35..36), (2, 44..48)];
        assert_eq!(places(false), uses);
        assert_eq!(places(true), [&[(1, 4..8)], &uses[..]].concat());
    }

    #[test]
    fn test_counts_are_the_number_of_references() {
        let files = [A, ("b", "pub §area(x: Int) = x\n"),
            ("main", "use b.{area as g}\nuse a.*\nmain() = g(1) + b.area(2) + a.area(3)\n")];
        let (project, target) = target(&files);
        let target = target.unwrap();
        let total: usize = (0..files.len()).map(|i| target.references(i, project.symbols(i), false).len()).sum();
        assert_eq!(counts(&project).get(&target.symbols[0]), Some(&total));
        assert_eq!(total, 3);
    }

    #[test]
    fn test_import_in_a_module_block_counts_only_there() {
        let main = "module A\n  use a.{area}\n  pub f() = area(1)\nend\nmodule B\n  use b.{area}\n  pub f() = §area(1)\nend\n";
        assert_eq!(defined(&[A, B, ("main", main)]), ["b:0:area"]);
        let main = main.replace('§', "").replace("= area(1)\nend\nmodule B", "= §area(1)\nend\nmodule B");
        assert_eq!(defined(&[A, B, ("main", &main)]), ["a:0:area"]);
    }

    #[test]
    fn test_definition_inside_a_definition_with_a_syntax_error() {
        assert_eq!(defined(&[A, B, ("main", "use b.*\nmain() = (§area(2)\n")]), ["b:0:area"]);
        assert_eq!(defined(&[("main", "f(n) = (§n\n")]), ["main:0:n"]);
    }

    #[test]
    fn test_unknown_names() {
        let names = |text: &str| -> Vec<String> {
            target(&[("main", text)]).1.unwrap().unknown_names().map(str::to_string).collect()
        };
        assert_eq!(names("use stdlib.json.{parse}\nmain() = §parse(1)\n"), ["stdlib.json.parse"]);
        assert_eq!(names("main() = [1].§map(x => x)\n"), ["map"]);
        assert_eq!(names("main() = stdlib.list.§map([1], x => x)\n"), ["stdlib.list.map"]);
    }
}
