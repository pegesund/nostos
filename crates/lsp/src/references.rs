//! The places where a symbol is used.

use crate::symbols::{occurrence_at, FileSymbols, Occurrence, Project, Symbol};

/// The symbols that the name under the cursor can refer to.
pub struct Target {
    symbols: Vec<Symbol>,
    /// The file with the cursor. Local variables are only known by their place
    /// in a file.
    file: usize,
    /// Whether the cursor is on the name of an argument in a call
    is_argument: bool,
}

impl Target {
    pub fn at(project: &Project, file: usize, offset: usize) -> Option<Target> {
        let names = project.symbols(file);
        let mut symbols = occurrence_at(&names, offset)?.symbols.clone();
        let is_argument = matches!(symbols[..], [Symbol::Parameter { .. }, ..]);
        if let [Symbol::Local(start)] = symbols[..] {
            // Calls can name the parameter
            symbols.extend(names.parameters.get(&start).cloned());
        }
        Some(Target { symbols, file, is_argument })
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

    /// The occurrences in one of the files, in order. `{x}` in a pattern is
    /// both a variable and a field, but is only given once.
    pub fn occurrences(&self, project: &Project, file: usize) -> Vec<Occurrence> {
        let names = project.symbols(file);
        let mut found: Vec<_> = names.occurrences.iter()
            .filter(|occurrence| self.includes(file, names, occurrence))
            .cloned()
            .collect();
        found.dedup_by_key(|occurrence| occurrence.span.start);
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbols::SourceFile;
    use std::sync::Arc;

    /// Marks each occurrence of the symbol at `§` in the files with `«»`.
    fn marked(files: &[(&str, &str)]) -> Vec<String> {
        let (file, offset) = files.iter().enumerate()
            .find_map(|(i, (_, text))| text.find('§').map(|offset| (i, offset)))
            .expect("no cursor");
        let project = Project::new(files.iter()
            .map(|(module, text)| Arc::new(SourceFile::new(module.to_string(), text.replace('§', ""))))
            .collect());
        let target = Target::at(&project, file, offset);
        (0..files.len()).map(|i| {
            let mut text = project.files[i].text.clone();
            for occurrence in target.iter().flat_map(|t| t.occurrences(&project, i)).rev() {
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
}
