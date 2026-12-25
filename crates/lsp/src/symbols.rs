//! Which symbol each name in the source files of a project refers to.
//!
//! The names are resolved from the syntax trees, by the rules of the compiler:
//! local names first, then the module itself, then its imports. No types are
//! known here, so a field or method belongs to every type or trait that
//! declares one of that name.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use nostos_syntax::ast::*;
use nostos_syntax::Token;

/// What a name refers to.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Symbol {
    /// A local variable, parameter or type parameter, by the byte offset of its
    /// first occurrence in the file
    Local(usize),
    /// A top-level definition or a variant
    Global { module: String, name: String },
    /// A parameter of a top-level function or a trait method, named in a call
    Parameter { function: Box<Symbol>, name: String },
    /// A field or a trait method
    Member(String),
    Module(String),
    /// Defined outside the project, or nowhere. Qualified when the source is.
    Unknown(String),
}

/// A name in a file.
#[derive(Debug, Clone, PartialEq)]
pub struct Occurrence {
    /// Byte range in the file
    pub span: Range<usize>,
    /// Usually one. There are more when a name is imported from several
    /// modules, or when the type of a receiver decides which it is.
    pub symbols: Vec<Symbol>,
    pub declaration: bool,
    /// For a name introduced with `as`: the offset of the alias in the import.
    pub alias: Option<usize>,
    /// Whether this is the variable or the field of `{x}` in a pattern, which
    /// is short for `{x: x}`.
    pub pun: Option<Pun>,
    /// Whether the name follows a dot or names a field or an argument, so that
    /// other definitions of the same name in scope do not matter.
    pub qualified: bool,
    /// Whether the name follows a value, which can be of any type
    pub follows: Follows,
}

/// What a name follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Follows {
    Nothing,
    /// A value and a dot, as a field
    Value,
    /// A value and a dot, as a method. A function or variable in scope can be
    /// what is called.
    Receiver,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pun {
    Variable,
    Field,
}

/// All names in a file.
#[derive(Debug, Default)]
pub struct FileSymbols {
    pub occurrences: Vec<Occurrence>,
    /// The parameters that a call can name, by the offset of `Symbol::Local`
    pub parameters: HashMap<usize, Symbol>,
    /// The type parameters that are not declared, by the same offset
    pub implicit_types: HashSet<usize>,
    /// Names that the compiler looks for, by the same offset
    pub fixed: HashSet<usize>,
    /// The types that the declared type parameters of types belong to
    pub types_of_parameters: HashMap<usize, String>,
    /// The type parameters of functions with several definitions
    pub overloaded: HashSet<usize>,
}

/// A source file and its syntax tree.
#[derive(Debug)]
pub struct SourceFile {
    pub module: String,
    pub text: String,
    items: Vec<Item>,
    broken: Vec<Broken>,
    /// False when a part of the file has a syntax error, so that the names in
    /// it are not known for sure
    pub complete: bool,
}

impl SourceFile {
    pub fn new(module: String, text: String) -> Self {
        let mut broken = Vec::new();
        let (items, complete) = match nostos_syntax::parse(&text) {
            (Some(module), errors) if errors.is_empty() => (module.items, true),
            _ => (parse_definitions(&text, 0..text.len(), &[], &mut broken), false),
        };
        SourceFile { module, text, items, broken, complete }
    }

    /// Whether the offset is in a definition with a syntax error.
    pub fn is_broken_at(&self, offset: usize) -> bool {
        self.broken.iter().any(|broken| broken.range.contains(&offset))
    }

    /// Where the names of the functions, types and traits that the file defines
    /// start, in order.
    pub fn definitions(&self) -> Vec<usize> {
        fn find(items: &[Item], starts: &mut Vec<usize>) {
            for item in items {
                match item {
                    Item::FnDef(def) => starts.push(def.name.span.start),
                    Item::TypeDef(def) => starts.push(def.name.span.start),
                    Item::TraitDef(def) => starts.push(def.name.span.start),
                    Item::ModuleDef(def) => find(&def.items, starts),
                    _ => {}
                }
            }
        }
        let mut starts = Vec::new();
        find(&self.items, &mut starts);
        starts.extend(self.broken.iter().filter_map(|broken| Some(broken.name.as_ref()?.0.span.start)));
        starts.sort();
        starts
    }

    /// The range of the top-level definition around an offset.
    pub fn definition_around(&self, offset: usize) -> Range<usize> {
        fn find(items: &[Item], offset: usize) -> Option<Range<usize>> {
            items.iter().find_map(|item| {
                let span = item.span();
                let range = span.start..span.end;
                match item {
                    Item::ModuleDef(def) if range.contains(&offset) => find(&def.items, offset).or(Some(range)),
                    _ => range.contains(&offset).then_some(range),
                }
            })
        }
        find(&self.items, offset).unwrap_or(0..self.text.len())
    }

    /// The identifiers in the file called `name`, outside strings and comments.
    pub fn tokens(&self, name: &str) -> Vec<Range<usize>> {
        nostos_syntax::lex(&self.text)
            .filter(|(token, _)| match token {
                Token::LowerIdent(text) | Token::UpperIdent(text) => text == name,
                _ => false,
            })
            .map(|(_, span)| span)
            .collect()
    }

    /// Whether the file uses a function that finds types, variants or fields by
    /// their names.
    pub fn uses_reflection(&self) -> bool {
        const REFLECTION: [&str; 14] = [
            "typeInfo", "tagOf", "reflect", "makeRecord", "makeRecordByName", "makeVariant", "makeVariantByName",
            "fromJsonValue", "fromJson", "jsonToType", "jsonToTypeByName", "requestToType", "toJson",
            "jsonStringify",
        ];
        REFLECTION.iter().any(|function| !self.tokens(function).is_empty())
    }

    /// Where a string has `name` as a word.
    pub fn in_string(&self, name: &str) -> Option<usize> {
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        nostos_syntax::lex(&self.text)
            .filter(|(_, span)| self.text[span.clone()].starts_with(['"', '\'']))
            .find(|(_, span)| self.text[span.clone()].split(|c| !is_word(c)).any(|word| word == name))
            .map(|(_, span)| span.start)
    }

    /// Whether the file has a trait implementation for `ty` with a `when` clause.
    pub fn has_conditional_impl(&self, ty: &str) -> bool {
        self.items.iter().any(|item| match item {
            Item::TraitImpl(def) if !def.when_clause.is_empty() => match &def.ty {
                TypeExpr::Name(name) | TypeExpr::Generic(name, _) => last_segment(&name.node) == ty,
                _ => false,
            },
            _ => false,
        })
    }
}

/// A definition with a syntax error.
#[derive(Debug)]
struct Broken {
    /// The `module` blocks it is in, from the outside
    blocks: Vec<String>,
    range: Range<usize>,
    /// The function or type that it defines, when that can be seen
    name: Option<(Ident, Visibility)>,
}

impl Broken {
    /// The module it is in, given that of the file.
    fn module(&self, file: &str) -> String {
        self.blocks.iter().fold(file.to_string(), |outer, block| format!("{}.{}", outer, block))
    }
}

/// The definitions in a file with a syntax error, or in a `module` block in it.
/// Those that can be parsed one by one are in `items`, and the rest in `broken`.
fn parse_definitions(text: &str, range: Range<usize>, blocks: &[String], broken: &mut Vec<Broken>) -> Vec<Item> {
    let mut items = Vec::new();
    for part in split_definitions(text, range) {
        // Spaces in front give the spans their place in the file
        let padded = format!("{}{}", " ".repeat(part.start), &text[part.clone()]);
        if let (Some(module), errors) = nostos_syntax::parse(&padded) {
            if errors.is_empty() {
                items.extend(module.items);
                continue;
            }
        }
        match module_block(text, &part) {
            Some((name, visibility, body)) => {
                let mut blocks = blocks.to_vec();
                blocks.push(name.node.clone());
                let inner = parse_definitions(text, body, &blocks, broken);
                let span = Span::new(part.start, part.end);
                items.push(Item::ModuleDef(ModuleDef { visibility, name, items: inner, span }));
            }
            None => broken.push(Broken {
                blocks: blocks.to_vec(),
                name: defined_name(text, &part),
                range: part,
            }),
        }
    }
    items
}

/// Splits a part of a file where a line has the indentation of the first one.
fn split_definitions(text: &str, range: Range<usize>) -> Vec<Range<usize>> {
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
fn module_block(text: &str, range: &Range<usize>) -> Option<(Ident, Visibility, Range<usize>)> {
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

fn defined_name(text: &str, range: &Range<usize>) -> Option<(Ident, Visibility)> {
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

#[derive(Debug, Default)]
struct ModuleNames {
    /// Whether each top-level name can be imported
    names: HashMap<String, Kind>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Kind {
    public: bool,
    mvar: bool,
    /// A variant and not also a type
    variant: bool,
}

/// The files of a project, and the names they define.
pub struct Project {
    pub files: Vec<Arc<SourceFile>>,
    /// The names in each file, when they have been asked for
    symbols: Vec<OnceLock<FileSymbols>>,
    /// The files and directories that could not be read
    pub unread: Vec<String>,
    modules: HashMap<String, ModuleNames>,
    /// The types and traits that declare each field and method
    members: HashMap<String, BTreeSet<String>>,
    trait_methods: HashSet<String>,
    /// The modules that define each type and variant, in order
    type_modules: HashMap<String, Vec<String>>,
    /// The functions, types, variants and fields that a decorator is given
    decorated: HashSet<Symbol>,
    /// The functions with several definitions
    overloaded: HashSet<Symbol>,
}

/// What the project can use without defining it.
#[derive(Debug, Default)]
pub struct Library {
    /// The functions that need no import
    pub prelude: HashSet<String>,
    pub builtin_types: HashSet<String>,
    /// The types that have each field, as the module and the name
    pub fields: HashMap<String, Vec<(String, String)>>,
}

impl Library {
    /// The types of `field` that a project with these files can have values of.
    pub fn types_with_field(&self, field: &str, files: &[Arc<SourceFile>]) -> Vec<String> {
        // Builtin types are not in a module, but come from functions that are
        let source_of = |module: &str, ty: &str| match ty {
            _ if !module.is_empty() => module.to_string(),
            "HttpResponse" => "Http.".to_string(),
            "HttpRequest" => "Server.".to_string(),
            "ProcessInfo" => "Process.".to_string(),
            "ExecResult" => "Exec.".to_string(),
            _ => String::new(),
        };
        self.fields.get(field).into_iter().flatten()
            .filter(|(module, ty)| {
                let source = source_of(module, ty);
                files.iter().any(|file| file.text.contains(&source))
            })
            .map(|(module, ty)| match module.as_str() {
                "" => ty.clone(),
                _ => format!("{}.{}", module, ty),
            })
            .collect()
    }
}

impl Project {
    pub fn new(files: Vec<Arc<SourceFile>>) -> Self {
        let mut project = Project {
            files: Vec::new(),
            symbols: files.iter().map(|_| OnceLock::new()).collect(),
            unread: Vec::new(),
            modules: HashMap::new(),
            members: HashMap::new(),
            trait_methods: HashSet::new(),
            type_modules: HashMap::new(),
            decorated: HashSet::new(),
            overloaded: HashSet::new(),
        };
        for file in &files {
            project.add_definitions(&file.module, &file.items);
            for broken in &file.broken {
                if let Some((name, visibility)) = &broken.name {
                    project.add_name(&broken.module(&file.module), name, *visibility, false);
                }
            }
        }
        project.files = files;
        for (module, names) in &project.modules {
            for name in names.names.keys().filter(|name| is_type_name(name)) {
                project.type_modules.entry(name.clone()).or_default().push(module.clone());
            }
        }
        project.type_modules.values_mut().for_each(|modules| modules.sort());
        project
    }

    fn add_definitions(&mut self, module: &str, items: &[Item]) {
        self.modules.entry(module.to_string()).or_default();
        for item in items {
            self.add_decorated(module, item);
            match item {
                Item::FnDef(def) => {
                    if self.defines(module, &def.name.node) {
                        let name = def.name.node.clone();
                        self.overloaded.insert(Symbol::Global { module: module.to_string(), name });
                    }
                    self.add_name(module, &def.name, def.visibility, false)
                }
                Item::MvarDef(def) => self.add_name(module, &def.name, def.visibility, true),
                Item::ConstDef(def) => self.add_name(module, &def.name, def.visibility, false),
                Item::Binding(binding) => {
                    for name in pattern_variables(&binding.pattern) {
                        self.add_name(module, name, binding.visibility, false);
                    }
                }
                Item::TypeDef(def) => {
                    self.add_name(module, &def.name, def.visibility, false);
                    let owner = format!("{}.{}", module, def.name.node);
                    match &def.body {
                        TypeBody::Record(fields) => self.add_fields(&owner, fields),
                        TypeBody::Variant(variants) => {
                            for variant in variants {
                                self.add_variant(module, &variant.name, def.visibility);
                                if let VariantFields::Named(fields) = &variant.fields {
                                    self.add_fields(&owner, fields);
                                }
                            }
                        }
                        TypeBody::Alias(_) | TypeBody::Empty => {}
                    }
                }
                Item::TraitDef(def) => {
                    self.add_name(module, &def.name, def.visibility, false);
                    for method in &def.methods {
                        self.add_method(&def.name.node, &method.name.node);
                    }
                }
                Item::TraitImpl(def) => {
                    for method in &def.methods {
                        self.add_method(last_segment(&def.trait_name.node), &method.name.node);
                    }
                }
                Item::Extern(def) => match &def.kind {
                    ExternKind::Function { name, .. } | ExternKind::Type { name } => {
                        self.add_name(module, name, Visibility::Public, false)
                    }
                },
                Item::ModuleDef(def) => {
                    self.add_definitions(&format!("{}.{}", module, def.name.node), &def.items)
                }
                Item::Use(_) | Item::Test(_) => {}
            }
        }
    }

    fn add_decorated(&mut self, module: &str, item: &Item) {
        let mut globals = Vec::new();
        let mut fields = Vec::new();
        match item {
            Item::FnDef(def) if !def.decorators.is_empty() => globals.push(&def.name),
            Item::TypeDef(def) if !def.decorators.is_empty() => {
                globals.push(&def.name);
                match &def.body {
                    TypeBody::Record(record) => fields.extend(record),
                    TypeBody::Variant(variants) => for variant in variants {
                        globals.push(&variant.name);
                        if let VariantFields::Named(named) = &variant.fields {
                            fields.extend(named);
                        }
                    },
                    TypeBody::Alias(_) | TypeBody::Empty => {}
                }
            }
            _ => {}
        }
        self.decorated.extend(globals.into_iter().map(|name| Symbol::Global {
            module: module.to_string(),
            name: name.node.clone(),
        }));
        self.decorated.extend(fields.into_iter().map(|field| Symbol::Member(field.name.node.clone())));
    }

    /// Whether a decorator is given the symbol, and can make other names of it.
    pub fn is_decorated(&self, symbol: &Symbol) -> bool {
        self.decorated.contains(symbol)
    }

    fn add_name(&mut self, module: &str, name: &Ident, visibility: Visibility, mvar: bool) {
        let names = &mut self.modules.entry(module.to_string()).or_default().names;
        let kind = names.entry(name.node.clone()).or_insert(Kind { public: false, mvar, variant: false });
        kind.public |= visibility.is_public();
        kind.variant = false;
    }

    fn add_variant(&mut self, module: &str, name: &Ident, visibility: Visibility) {
        let names = &mut self.modules.entry(module.to_string()).or_default().names;
        let kind = names.entry(name.node.clone()).or_insert(Kind { public: false, mvar: false, variant: true });
        kind.public |= visibility.is_public();
    }

    fn add_fields(&mut self, owner: &str, fields: &[Field]) {
        for field in fields {
            self.members.entry(field.name.node.clone()).or_default().insert(owner.to_string());
        }
    }

    fn add_method(&mut self, trait_name: &str, method: &str) {
        self.members.entry(method.to_string()).or_default().insert(format!("trait {}", trait_name));
        self.trait_methods.insert(method.to_string());
    }

    /// Whether `module` has a top-level definition called `name`.
    pub fn defines(&self, module: &str, name: &str) -> bool {
        self.modules.get(module).is_some_and(|m| m.names.contains_key(name))
    }

    pub fn is_trait_method(&self, name: &str) -> bool {
        self.trait_methods.contains(name)
    }

    /// Whether any module has a top-level definition called `name`.
    pub fn has_definition(&self, name: &str) -> bool {
        self.modules.values().any(|m| m.names.contains_key(name))
    }

    /// Whether `module` is a `module` block in a file, and not a file itself.
    pub fn is_inline_module(&self, module: &str) -> bool {
        self.is_module(module) && !self.files.iter().any(|file| file.module == module)
    }

    pub fn is_module(&self, module: &str) -> bool {
        self.modules.contains_key(module)
    }

    /// The types and traits that declare a field or method. A trait that is
    /// defined outside the project counts when a type in the project has it.
    pub fn owners(&self, member: &str) -> Vec<&str> {
        self.members.get(member).into_iter().flatten().map(String::as_str).collect()
    }

    /// Whether `name` means something at the top level of a file, given its
    /// definitions and imports.
    pub fn is_visible(&self, file: usize, name: &str) -> bool {
        !self.resolver(file).lookup(name).0.is_empty()
    }

    /// Whether assigning to `name` in a file changes an mvar.
    pub fn is_visible_mvar(&self, file: usize, name: &str) -> bool {
        let resolver = self.resolver(file);
        let (symbols, _) = resolver.lookup(name);
        symbols.iter().any(|symbol| resolver.kind(symbol).is_some_and(|kind| kind.mvar))
    }

    /// The modules that a file imports everything from.
    pub fn wildcards(&self, file: usize) -> Vec<String> {
        self.resolver(file).wildcards.into_iter().map(|(_, module)| module).collect()
    }

    fn resolver(&self, file: usize) -> Resolver<'_> {
        let source = &self.files[file];
        let mut resolver = Resolver {
            project: self,
            text: &source.text,
            module: source.module.clone(),
            file_module: &source.module,
            imports: HashMap::new(),
            wildcards: Vec::new(),
            scopes: Vec::new(),
            type_scopes: Vec::new(),
            later_functions: Vec::new(),
            local_parameters: HashMap::new(),
            clause: None,
            clause_types: HashMap::new(),
            found: FileSymbols::default(),
        };
        resolver.collect_imports(&source.items);
        resolver
    }

    /// The names in one of the files, in the order of the file.
    pub fn symbols(&self, file: usize) -> &FileSymbols {
        self.symbols[file].get_or_init(|| self.find_symbols(file))
    }

    fn find_symbols(&self, file: usize) -> FileSymbols {
        let source = &self.files[file];
        let mut resolver = self.resolver(file);
        resolver.items(&source.items);
        source.broken.iter().for_each(|broken| resolver.broken(broken));

        // Some expressions are in the tree twice, such as the target of `+=`
        let mut found = resolver.found;
        let mut seen = HashSet::new();
        found.occurrences.retain(|o| seen.insert((o.span.start, o.pun == Some(Pun::Field))));
        found.occurrences.sort_by_key(|o| o.span.start);
        found
    }
}

/// The occurrence at a byte offset. The end of a name counts as part of it,
/// unless another name starts there.
pub fn occurrence_at(symbols: &FileSymbols, offset: usize) -> Option<&Occurrence> {
    let find = |inside: &dyn Fn(&Range<usize>) -> bool| {
        symbols.occurrences.iter().find(|o| o.pun != Some(Pun::Field) && inside(&o.span))
    };
    find(&|span| span.contains(&offset)).or_else(|| find(&|span| span.end == offset))
}

fn last_segment(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

fn is_type_name(name: &str) -> bool {
    name.starts_with(char::is_uppercase)
}

/// Whether there is a builtin function or method called `name`.
pub fn is_builtin(name: &str) -> bool {
    nostos_compiler::compile::is_builtin_method_name(name)
        || nostos_compiler::Compiler::get_builtin_signature(name).is_some()
}

/// The variables that a pattern binds.
fn pattern_variables(pattern: &Pattern) -> Vec<&Ident> {
    let mut names = Vec::new();
    collect_pattern_variables(pattern, &mut names);
    names
}

fn collect_pattern_variables<'a>(pattern: &'a Pattern, names: &mut Vec<&'a Ident>) {
    let from_fields = |fields: &'a [RecordPatternField], names: &mut Vec<&'a Ident>| {
        for field in fields {
            match field {
                RecordPatternField::Punned(name) => names.push(name),
                RecordPatternField::Named(_, pattern) => collect_pattern_variables(pattern, names),
                RecordPatternField::Rest(_) => {}
            }
        }
    };
    match pattern {
        Pattern::Var(name) => names.push(name),
        Pattern::Tuple(patterns, _) | Pattern::Set(patterns, _) | Pattern::Or(patterns, _) => {
            patterns.iter().for_each(|p| collect_pattern_variables(p, names));
        }
        Pattern::List(ListPattern::Cons(heads, tail), _) => {
            heads.iter().for_each(|p| collect_pattern_variables(p, names));
            tail.iter().for_each(|p| collect_pattern_variables(p, names));
        }
        Pattern::StringCons(StringPattern::Cons(_, tail), _) => collect_pattern_variables(tail, names),
        Pattern::Record(fields, _) => from_fields(fields, names),
        Pattern::Map(entries, _) => {
            entries.iter().for_each(|(_, p)| collect_pattern_variables(p, names));
        }
        Pattern::Variant(_, VariantPatternFields::Positional(patterns), _) => {
            patterns.iter().for_each(|p| collect_pattern_variables(p, names));
        }
        Pattern::Variant(_, VariantPatternFields::Named(fields), _) => from_fields(fields, names),
        Pattern::TypeAnnotated(pattern, _, _) => collect_pattern_variables(pattern, names),
        _ => {}
    }
}

/// How the variables of a pattern relate to the variables around it.
#[derive(Clone, Copy, PartialEq)]
enum Binds {
    /// Always new variables: parameters and `var`
    New,
    /// A variable that is already visible is meant, not a new one: `x = 2`
    /// assigns to it, and a match compares with it
    Visible,
}

struct Import {
    /// The module or `module` block with the import, which is where it counts
    /// and in the blocks inside
    scope: String,
    symbol: Symbol,
    alias: Option<usize>,
}

struct Resolver<'a> {
    project: &'a Project,
    text: &'a str,
    module: String,
    /// The module of the file, when `module` is a block in it
    file_module: &'a str,
    imports: HashMap<String, Vec<Import>>,
    /// The modules in `use module.*`, after the scope of the import
    wildcards: Vec<(String, String)>,
    scopes: Vec<Vec<(String, usize)>>,
    type_scopes: Vec<Vec<(String, usize)>>,
    /// The functions defined in the blocks around, which other functions there
    /// can call before the definition
    later_functions: Vec<Vec<(String, usize)>>,
    /// The parameters of local functions, by the function and the name
    local_parameters: HashMap<(usize, String), usize>,
    /// The top-level function being visited, and its number of parameters
    clause: Option<(String, usize)>,
    /// Where each type parameter of a top-level function was first named. The
    /// clauses of a function are separate items, but must agree on it.
    clause_types: HashMap<(String, usize, String), usize>,
    found: FileSymbols,
}

impl<'a> Resolver<'a> {
    // --- Recording ---

    /// The byte range of `name` in the source, given a span that starts with it.
    fn range_of(&self, name: &str, start: usize) -> Option<Range<usize>> {
        let range = start..start + name.len();
        (self.text.get(range.clone()) == Some(name)).then_some(range)
    }

    fn add(&mut self, name: &str, start: usize, symbols: Vec<Symbol>, qualified: bool) -> Option<&mut Occurrence> {
        let span = self.range_of(name, start)?;
        self.found.occurrences.push(Occurrence {
            span,
            symbols,
            declaration: false,
            alias: None,
            pun: None,
            qualified,
            follows: Follows::Nothing,
        });
        self.found.occurrences.last_mut()
    }

    fn declare_global(&mut self, name: &Ident) {
        let symbol = self.global(&name.node);
        if let Some(occurrence) = self.add(&name.node, name.span.start, vec![symbol], false) {
            occurrence.declaration = true;
        }
    }

    fn global(&self, name: &str) -> Symbol {
        Symbol::Global { module: self.module.clone(), name: name.to_string() }
    }

    fn member(&mut self, name: &Ident) -> Option<&mut Occurrence> {
        self.add(&name.node, name.span.start, vec![Symbol::Member(name.node.clone())], true)
    }

    fn member_of_value(&mut self, name: &Ident) {
        if let Some(occurrence) = self.member(name) {
            occurrence.follows = Follows::Value;
        }
    }

    fn declare_member(&mut self, name: &Ident) {
        if let Some(occurrence) = self.member(name) {
            occurrence.declaration = true;
        }
    }

    // --- Scopes ---

    fn scoped(&mut self, visit: impl FnOnce(&mut Self)) {
        self.scopes.push(Vec::new());
        visit(self);
        self.scopes.pop();
    }

    fn local(&self, name: &str) -> Option<usize> {
        let mut names = self.scopes.iter().rev().flat_map(|scope| scope.iter().rev());
        names.find(|(n, _)| n == name).map(|(_, start)| *start)
    }

    /// Records a variable in a pattern, and binds it when it is new.
    fn bind(&mut self, name: &Ident, binds: Binds) -> Option<usize> {
        let existing = match binds {
            Binds::Visible => self.local(&name.node),
            // `(x, x)` is the same variable twice
            Binds::New => self.scopes.last().and_then(|scope| {
                scope.iter().rev().find(|(n, _)| *n == name.node).map(|(_, start)| *start)
            }),
        };
        let start = existing.unwrap_or(name.span.start);
        if let Some(occurrence) = self.add(&name.node, name.span.start, vec![Symbol::Local(start)], false) {
            occurrence.declaration = existing.is_none();
        }
        if existing.is_none() {
            if let Some(scope) = self.scopes.last_mut() {
                scope.push((name.node.clone(), start));
            }
        }
        Some(start)
    }

    // --- Lookup ---

    /// What a name that is not a local variable refers to, and the alias it
    /// was imported with.
    fn lookup(&self, name: &str) -> (Vec<Symbol>, Option<usize>) {
        let project = self.project;
        let defines = |module: &str| project.modules.get(module).and_then(|m| m.names.get(name));
        if defines(&self.module).is_some() {
            return (vec![self.global(name)], None);
        }
        let mut symbols = Vec::new();
        let mut alias = None;
        let is_here = |scope: &str| {
            self.module.strip_prefix(scope).is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
        };
        for import in self.imports.get(name).into_iter().flatten().filter(|import| is_here(&import.scope)) {
            alias = alias.or(import.alias);
            if !symbols.contains(&import.symbol) {
                symbols.push(import.symbol.clone());
            }
        }
        for (_, module) in self.wildcards.iter().filter(|(scope, _)| is_here(scope)) {
            let symbol = Symbol::Global { module: module.clone(), name: name.to_string() };
            if defines(module).is_some_and(|kind| kind.public) && !symbols.contains(&symbol) {
                symbols.push(symbol);
            }
        }
        // A `module` block sees the definitions of the file around it, but not
        // those of another block
        if symbols.is_empty() {
            if let Some((outer, _)) = self.module.rsplit_once('.') {
                if outer == self.file_module && defines(outer).is_some() {
                    symbols.push(Symbol::Global { module: outer.to_string(), name: name.to_string() });
                }
            }
        }
        // Types and variants can be used without an import, also private ones
        if symbols.is_empty() && is_type_name(name) {
            let modules = project.type_modules.get(name).into_iter().flatten();
            symbols.extend(modules.map(|module| Symbol::Global {
                module: module.clone(),
                name: name.to_string(),
            }));
        }
        (symbols, alias)
    }

    /// The module that a path like `utils.math` means here: a block in this
    /// file, or a module by its full name. A module in the same directory needs
    /// its full name too.
    fn module_at(&self, path: &str) -> Option<String> {
        let mut parent = Some(self.module.as_str());
        while let Some(module) = parent {
            let nested = format!("{}.{}", module, path);
            if self.project.modules.contains_key(&nested) {
                return Some(nested);
            }
            parent = module.rsplit_once('.').map(|(outer, _)| outer).filter(|_| module != self.file_module);
        }
        self.project.modules.contains_key(path).then(|| path.to_string())
    }

    /// Records a name without a qualifier, and returns what it refers to.
    fn name(&mut self, name: &str, start: usize) -> Vec<Symbol> {
        let (symbols, alias) = if let Some(local) = self.local(name) {
            (vec![Symbol::Local(local)], None)
        } else {
            let (mut symbols, alias) = self.lookup(name);
            let mut later = self.later_functions.iter().rev().flatten();
            if let Some((_, start)) = later.find(|(n, _)| n == name) {
                symbols.push(Symbol::Local(*start));
            }
            // `show(x)` calls a method as well as `x.show()` does
            if symbols.is_empty() && self.project.trait_methods.contains(name) {
                symbols.push(Symbol::Member(name.to_string()));
                if is_builtin(name) {
                    symbols.push(Symbol::Unknown(name.to_string()));
                }
            }
            if symbols.is_empty() {
                symbols.push(Symbol::Unknown(name.to_string()));
            }
            (symbols, alias)
        };
        if let Some(occurrence) = self.add(name, start, symbols.clone(), false) {
            occurrence.alias = alias;
        }
        symbols
    }

    /// Records a path like `utils.math.sq` or `point.x`, and returns what the
    /// last name refers to.
    fn path(&mut self, names: &[(String, usize)]) -> Vec<Symbol> {
        let joined = |count: usize| {
            names[..count].iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(".")
        };
        let (first, start) = &names[0];
        let mut next = 1;
        let mut symbols = Vec::new();
        let is_value = self.local(first).is_some();
        let module = (1..names.len()).rev()
            .filter(|_| !is_value)
            .find_map(|count| self.module_at(&joined(count)).map(|module| (count, module)));
        if let Some((count, module)) = module {
            self.module_path(&names[..count], &module);
            symbols = vec![Symbol::Module(module.clone())];
            next = count;
            if let Some((name, start)) = names.get(count) {
                let known = self.project.modules[&module].names.contains_key(name);
                symbols = vec![match known {
                    true => Symbol::Global { module, name: name.clone() },
                    false => Symbol::Unknown(format!("{}.{}", module, name)),
                }];
                self.add(name, *start, symbols.clone(), true);
                next += 1;
            }
        } else {
            symbols.extend(self.name(first, *start));
        }
        // What follows a definition that is unknown is unknown too
        for (i, (name, start)) in names.iter().enumerate().skip(next) {
            symbols = match symbols.as_slice() {
                [Symbol::Unknown(_)] => vec![Symbol::Unknown(joined(i + 1))],
                _ => vec![Symbol::Member(name.clone())],
            };
            if let Some(occurrence) = self.add(name, *start, symbols.clone(), true) {
                occurrence.follows = Follows::Value;
            }
        }
        symbols
    }

    /// Records the names of a path to `module`, which can be written without
    /// the modules around it.
    fn module_path(&mut self, names: &[(String, usize)], module: &str) {
        let segments: Vec<&str> = module.split('.').collect();
        let outer = segments.len() - names.len();
        for (i, (name, start)) in names.iter().enumerate() {
            let symbol = Symbol::Module(segments[..=outer + i].join("."));
            self.add(name, *start, vec![symbol], i > 0);
        }
    }

    /// Records a name that the parser gives as one string, such as `shapes.Circle`.
    fn dotted(&mut self, name: &str, start: usize) -> Vec<Symbol> {
        if !name.contains('.') {
            return self.name(name, start);
        }
        let mut names = Vec::new();
        let mut at = start;
        for part in name.split('.') {
            let rest = self.text.get(at..).unwrap_or("");
            at += rest.len() - rest.trim_start_matches(|c: char| c.is_whitespace() || c == '.').len();
            names.push((part.to_string(), at));
            at += part.len();
        }
        self.path(&names)
    }

    // --- Imports and definitions ---

    fn collect_imports(&mut self, items: &[Item]) {
        for item in items {
            let use_stmt = match item {
                Item::Use(use_stmt) => use_stmt,
                Item::ModuleDef(def) => {
                    let block = format!("{}.{}", self.module, def.name.node);
                    let outer = std::mem::replace(&mut self.module, block);
                    self.collect_imports(&def.items);
                    self.module = outer;
                    continue;
                }
                _ => continue,
            };
            let path = join_path(&use_stmt.path);
            let path = self.module_at(&path).unwrap_or(path);
            match &use_stmt.imports {
                UseImports::All => self.wildcards.push((self.module.clone(), path)),
                UseImports::Named(names) => {
                    for item in names {
                        let import = Import {
                            scope: self.module.clone(),
                            symbol: self.imported(&path, &item.name.node),
                            alias: item.alias.as_ref().map(|alias| alias.span.start),
                        };
                        let name = item.alias.as_ref().unwrap_or(&item.name).node.clone();
                        self.imports.entry(name).or_default().push(import);
                    }
                }
            }
        }
    }

    fn imported(&self, module: &str, name: &str) -> Symbol {
        let qualified = format!("{}.{}", module, name);
        if self.project.modules.get(module).is_some_and(|m| m.names.contains_key(name)) {
            Symbol::Global { module: module.to_string(), name: name.to_string() }
        } else if self.project.modules.contains_key(&qualified) {
            Symbol::Module(qualified)
        } else {
            Symbol::Unknown(qualified)
        }
    }

    fn use_stmt(&mut self, use_stmt: &UseStmt) {
        let path = join_path(&use_stmt.path);
        let path = self.module_at(&path).unwrap_or(path);
        let names: Vec<_> = use_stmt.path.iter().map(|name| (name.node.clone(), name.span.start)).collect();
        self.module_path(&names, &path);
        if let UseImports::Named(names) = &use_stmt.imports {
            for item in names {
                let symbol = self.imported(&path, &item.name.node);
                let qualified = item.alias.is_some();
                self.add(&item.name.node, item.name.span.start, vec![symbol.clone()], qualified);
                if let Some(alias) = &item.alias {
                    if let Some(occurrence) = self.add(&alias.node, alias.span.start, vec![symbol], false) {
                        occurrence.alias = Some(alias.span.start);
                    }
                }
            }
        }
    }

    fn items(&mut self, items: &[Item]) {
        for item in items {
            self.scopes.clear();
            self.type_scopes = vec![Vec::new()];
            self.scoped(|r| r.item(item));
        }
    }

    /// Finds the names in a definition without a syntax tree. A parameter or a
    /// variable is taken to be the same in all of it.
    fn broken(&mut self, broken: &Broken) {
        self.module = broken.module(self.file_module);
        self.scopes = vec![Vec::new()];
        self.type_scopes = vec![Vec::new()];
        let text = self.text;
        let tokens: Vec<(Token, usize)> = nostos_syntax::lex(&text[broken.range.clone()])
            .map(|(token, span)| (token, broken.range.start + span.start))
            .collect();
        let token = |i: usize| tokens.get(i).map(|(token, _)| token);
        let name_at = |i: usize| match tokens.get(i) {
            Some((Token::LowerIdent(name) | Token::UpperIdent(name), start)) => Some((name.clone(), *start)),
            _ => None,
        };
        let defined = broken.name.as_ref().map(|(name, _)| name);
        let parameters = parameter_list(&tokens, defined);
        for i in 0..tokens.len() {
            let Some((name, start)) = name_at(i) else { continue };
            let is_first = defined.is_some_and(|defined| defined.span.start == start);
            let follows_dot = i > 0 && token(i - 1) == Some(&Token::Dot);
            if is_first || follows_dot || is_type_name(&name) || self.local(&name).is_some() {
                continue;
            }
            let ident = Ident::new(name.clone(), Span::new(start, start + name.len()));
            let is_bound = match token(i + 1) {
                Some(Token::LParen) => false,
                Some(Token::Eq) => !self.is_mvar(&ident),
                Some(Token::FatArrow) => true,
                // The first name in a path can be a module
                Some(Token::Dot) => parameters.contains(&i),
                _ => parameters.contains(&i) || self.lookup(&name).0.is_empty(),
            };
            if is_bound {
                self.scopes[0].push((name, start));
            }
        }
        let mut i = 0;
        while i < tokens.len() {
            let Some(first) = name_at(i) else {
                i += 1;
                continue;
            };
            let follows_dot = i > 0 && token(i - 1) == Some(&Token::Dot);
            let mut names = vec![first];
            i += 1;
            while let (Some(Token::Dot), Some(name)) = (token(i), name_at(i + 1)) {
                names.push(name);
                i += 2;
            }
            let ident = |(name, start): &(String, usize)| Ident::new(name.clone(), Span::new(*start, start + name.len()));
            if defined.is_some_and(|defined| defined.span.start == names[0].1) {
                self.declare_global(&ident(&names[0]));
            } else if follows_dot {
                names.iter().for_each(|name| self.member_of_value(&ident(name)));
            } else {
                self.path(&names);
            }
        }
        self.scopes.clear();
        self.module = self.file_module.to_string();
    }

    fn item(&mut self, item: &Item) {
        match item {
            Item::FnDef(def) => {
                self.declare_global(&def.name);
                let parameters = def.clauses.first().map_or(0, |clause| clause.params.len());
                self.clause = Some((format!("{}.{}", self.module, def.name.node), parameters));
                self.function(def, Some(self.global(&def.name.node)));
                self.clause = None;
            }
            Item::MvarDef(def) => {
                self.declare_global(&def.name);
                self.type_expr(&def.ty);
                self.expr(&def.value);
            }
            Item::ConstDef(def) => {
                self.declare_global(&def.name);
                self.optional_type(&def.ty);
                self.expr(&def.value);
            }
            Item::Binding(binding) => {
                for name in pattern_variables(&binding.pattern) {
                    self.declare_global(name);
                }
                self.optional_type(&binding.ty);
                self.expr(&binding.value);
            }
            Item::TypeDef(def) => self.type_def(def),
            Item::TraitDef(def) => {
                self.declare_global(&def.name);
                for name in &def.super_traits {
                    self.type_name(name);
                }
                for method in &def.methods {
                    self.declare_member(&method.name);
                    self.scoped(|r| {
                        r.parameters(&method.params, Some(&Symbol::Member(method.name.node.clone())));
                        r.optional_type(&method.return_type);
                        method.default_impl.iter().for_each(|body| r.expr(body));
                    });
                }
            }
            Item::TraitImpl(def) => {
                self.type_expr(&def.ty);
                self.type_name(&def.trait_name);
                for (name, traits) in &def.when_clause {
                    self.type_name(name);
                    traits.iter().for_each(|name| self.type_name(name));
                }
                for method in &def.methods {
                    self.declare_member(&method.name);
                    self.function(method, Some(Symbol::Member(method.name.node.clone())));
                }
            }
            Item::ModuleDef(def) => {
                let outer = self.module.clone();
                self.module = format!("{}.{}", outer, def.name.node);
                let symbol = Symbol::Module(self.module.clone());
                if let Some(occurrence) = self.add(&def.name.node, def.name.span.start, vec![symbol], false) {
                    occurrence.declaration = true;
                }
                self.items(&def.items);
                self.module = outer;
            }
            Item::Use(use_stmt) => self.use_stmt(use_stmt),
            Item::Test(def) => self.expr(&def.body),
            Item::Extern(def) => match &def.kind {
                ExternKind::Function { name, params, return_type, .. } => {
                    self.declare_global(name);
                    let function = self.global(&name.node);
                    for (param, ty) in params {
                        let start = self.bind(param, Binds::New);
                        self.named_parameter(start, &function, &param.node);
                        self.type_expr(ty);
                    }
                    self.type_expr(return_type);
                }
                ExternKind::Type { name } => self.declare_global(name),
            },
        }
    }

    fn type_def(&mut self, def: &TypeDef) {
        self.decorators(&def.decorators);
        self.declare_global(&def.name);
        self.type_parameters(&def.type_params);
        for param in &def.type_params {
            self.found.types_of_parameters.insert(param.name.span.start, def.name.node.clone());
        }
        match &def.body {
            TypeBody::Record(fields) => self.fields(fields),
            TypeBody::Variant(variants) => {
                for variant in variants {
                    self.declare_global(&variant.name);
                    match &variant.fields {
                        VariantFields::Named(fields) => self.fields(fields),
                        VariantFields::Positional(types) => types.iter().for_each(|ty| self.type_expr(ty)),
                        VariantFields::Unit => {}
                    }
                }
            }
            TypeBody::Alias(ty) => self.type_expr(ty),
            TypeBody::Empty => {}
        }
    }

    fn fields(&mut self, fields: &[Field]) {
        for field in fields {
            self.declare_member(&field.name);
            self.type_expr(&field.ty);
        }
    }

    fn decorators(&mut self, decorators: &[Decorator]) {
        for decorator in decorators {
            self.dotted(&decorator.name.node, decorator.name.span.start);
            decorator.args.iter().for_each(|arg| self.expr(arg));
        }
    }

    /// The parts of a function after its name. `symbol` is None for a local one.
    fn function(&mut self, def: &FnDef, symbol: Option<Symbol>) {
        self.decorators(&def.decorators);
        self.type_scopes.push(Vec::new());
        let before = self.found.occurrences.len();
        self.type_parameters(&def.type_params);
        if symbol.as_ref().is_some_and(|symbol| self.project.overloaded.contains(symbol)) {
            for occurrence in &self.found.occurrences[before..] {
                if let [Symbol::Local(start)] = occurrence.symbols[..] {
                    self.found.overloaded.insert(start);
                }
            }
        }
        for clause in &def.clauses {
            self.scoped(|r| {
                r.parameters(&clause.params, symbol.as_ref());
                if def.is_template {
                    // `~param(0)` in a template finds the decorated function here
                    r.found.fixed.extend(r.local("fn"));
                }
                r.optional_type(&clause.return_type);
                clause.guard.iter().for_each(|guard| r.expr(guard));
                r.expr(&clause.body);
            });
        }
        self.type_scopes.pop();
    }

    fn parameters(&mut self, params: &[FnParam], function: Option<&Symbol>) {
        for param in params {
            self.pattern(&param.pattern, Binds::New);
            if let (Some(function), Some(name)) = (function, param.pattern.simple_name()) {
                self.named_parameter(self.local(&name), function, &name);
            }
            self.optional_type(&param.ty);
            param.default.iter().for_each(|value| self.expr(value));
        }
    }

    fn named_parameter(&mut self, start: Option<usize>, function: &Symbol, name: &str) {
        if let Some(start) = start {
            let function = Box::new(function.clone());
            self.found.parameters.insert(start, Symbol::Parameter { function, name: name.to_string() });
        }
    }

    // --- Types ---

    fn type_parameters(&mut self, params: &[TypeParam]) {
        for param in params {
            self.type_parameter(&param.name);
            param.constraints.iter().for_each(|name| self.type_name(name));
        }
    }

    fn type_parameter(&mut self, name: &Ident) {
        let start = match self.clause.clone() {
            Some((function, parameters)) => *self.clause_types
                .entry((function, parameters, name.node.clone()))
                .or_insert(name.span.start),
            None => name.span.start,
        };
        if let Some(occurrence) = self.add(&name.node, name.span.start, vec![Symbol::Local(start)], false) {
            occurrence.declaration = true;
        }
        if let Some(scope) = self.type_scopes.last_mut() {
            scope.push((name.node.clone(), start));
        }
    }

    fn type_name(&mut self, name: &Ident) {
        let mut in_scope = self.type_scopes.iter().rev().flatten();
        if let Some((_, start)) = in_scope.find(|(n, _)| *n == name.node) {
            let symbols = vec![Symbol::Local(*start)];
            self.add(&name.node, name.span.start, symbols, false);
            return;
        }
        // A single letter is a type parameter that is not declared
        if name.node.chars().count() == 1 && self.lookup(&name.node).0.is_empty() {
            self.type_parameter(name);
            if let Some((_, start)) = self.type_scopes.iter().rev().flatten().find(|(n, _)| *n == name.node) {
                self.found.implicit_types.insert(*start);
            }
        } else if self.lookup(&name.node).0.iter().any(|symbol| self.kind(symbol).is_some_and(|k| k.variant)) {
            // A builtin type can have the name of a variant
            self.add(&name.node, name.span.start, vec![Symbol::Unknown(name.node.clone())], false);
        } else {
            // Variables are never types
            let scopes = std::mem::take(&mut self.scopes);
            self.dotted(&name.node, name.span.start);
            self.scopes = scopes;
        }
    }

    fn optional_type(&mut self, ty: &Option<TypeExpr>) {
        ty.iter().for_each(|ty| self.type_expr(ty));
    }

    fn type_expr(&mut self, ty: &TypeExpr) {
        match ty {
            TypeExpr::Name(name) => self.type_name(name),
            TypeExpr::Generic(name, args) => {
                self.type_name(name);
                args.iter().for_each(|ty| self.type_expr(ty));
            }
            TypeExpr::Function(params, result) => {
                params.iter().for_each(|ty| self.type_expr(ty));
                self.type_expr(result);
            }
            TypeExpr::Record(fields) => {
                for (name, ty) in fields {
                    self.member(name);
                    self.type_expr(ty);
                }
            }
            TypeExpr::Tuple(types) => types.iter().for_each(|ty| self.type_expr(ty)),
            TypeExpr::Unit => {}
        }
    }

    // --- Patterns ---

    fn pattern(&mut self, pattern: &Pattern, binds: Binds) {
        match pattern {
            Pattern::Var(name) => {
                self.bind(name, binds);
            }
            Pattern::Tuple(patterns, _) | Pattern::Set(patterns, _) | Pattern::Or(patterns, _) => {
                patterns.iter().for_each(|p| self.pattern(p, binds));
            }
            Pattern::List(ListPattern::Cons(heads, tail), _) => {
                heads.iter().for_each(|p| self.pattern(p, binds));
                tail.iter().for_each(|p| self.pattern(p, binds));
            }
            Pattern::StringCons(StringPattern::Cons(_, tail), _) => self.pattern(tail, binds),
            Pattern::Record(fields, _) => self.field_patterns(fields, true, binds),
            Pattern::Map(entries, _) => {
                for (key, value) in entries {
                    self.expr(key);
                    self.pattern(value, binds);
                }
            }
            Pattern::Variant(name, fields, _) => {
                let known = self.constructor(name);
                match fields {
                    VariantPatternFields::Positional(patterns) => {
                        patterns.iter().for_each(|p| self.pattern(p, binds));
                    }
                    VariantPatternFields::Named(fields) => self.field_patterns(fields, known, binds),
                    VariantPatternFields::Unit => {}
                }
            }
            Pattern::Pin(value, _) => self.expr(value),
            Pattern::TypeAnnotated(pattern, ty, _) => {
                self.pattern(pattern, binds);
                self.type_expr(ty);
            }
            _ => {}
        }
    }

    fn field_patterns(&mut self, fields: &[RecordPatternField], known: bool, binds: Binds) {
        for field in fields {
            match field {
                RecordPatternField::Named(name, pattern) => {
                    self.field(name, known);
                    self.pattern(pattern, binds);
                }
                RecordPatternField::Punned(name) => {
                    // `x: x` is in the tree as `x`, with the span of the first
                    let after = self.text.get(name.span.end..).unwrap_or("");
                    if let Some(rest) = after.trim_start().strip_prefix(':') {
                        self.field(name, known);
                        let start = self.text.len() - rest.trim_start().len();
                        let variable = Ident::new(name.node.clone(), Span::new(start, start + name.node.len()));
                        self.bind(&variable, binds);
                        continue;
                    }
                    let before = self.found.occurrences.len();
                    self.bind(name, binds);
                    self.field(name, known);
                    for occurrence in &mut self.found.occurrences[before..] {
                        let is_field = occurrence.qualified;
                        occurrence.pun = Some(if is_field { Pun::Field } else { Pun::Variable });
                    }
                }
                RecordPatternField::Rest(_) => {}
            }
        }
    }

    /// Records the name of a constructor. Returns whether it is in the project.
    fn constructor(&mut self, name: &Ident) -> bool {
        let scopes = std::mem::take(&mut self.scopes);
        let symbols = self.dotted(&name.node, name.span.start);
        self.scopes = scopes;
        !matches!(symbols[..], [Symbol::Unknown(_)])
    }

    /// Records the name of a field of a type that is in the project, or not.
    fn field(&mut self, name: &Ident, known: bool) {
        let symbol = match known {
            true => Symbol::Member(name.node.clone()),
            false => Symbol::Unknown(name.node.clone()),
        };
        self.add(&name.node, name.span.start, vec![symbol], true);
    }

    // --- Expressions ---

    fn expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Var(name) => {
                self.name(&name.node, name.span.start);
            }
            Expr::String(StringLit::Interpolated(parts), _) => {
                for part in parts {
                    if let StringPart::Expr(expr) = part {
                        self.expr(expr);
                    }
                }
            }
            Expr::BinOp(left, _, right, _) | Expr::Index(left, right, _) | Expr::Send(left, right, _) => {
                self.expr(left);
                self.expr(right);
            }
            Expr::UnaryOp(_, inner, _)
            | Expr::Try_(inner, _)
            | Expr::Quote(inner, _)
            | Expr::Splice(inner, _) => self.expr(inner),
            Expr::Call(function, types, args, _) => {
                let function = match dotted_expr(function) {
                    Some(names) => self.path(&names),
                    None => {
                        self.expr(function);
                        Vec::new()
                    }
                };
                types.iter().for_each(|ty| self.type_expr(ty));
                self.arguments(args, &function);
            }
            Expr::MethodCall(receiver, method, args, _) => {
                let function = self.method(receiver, method);
                self.arguments(args, &function);
            }
            Expr::FieldAccess(receiver, field, _) => match dotted_expr(expr) {
                Some(names) => {
                    self.path(&names);
                }
                None => {
                    self.expr(receiver);
                    self.member_of_value(field);
                }
            },
            Expr::Lambda(params, body, _) => {
                self.lambda(params, body, None);
            }
            Expr::If(condition, then, otherwise, _) => {
                self.expr(condition);
                self.scoped(|r| r.expr(then));
                self.scoped(|r| r.expr(otherwise));
            }
            Expr::Match(value, arms, _) => {
                self.expr(value);
                self.arms(arms);
            }
            Expr::Tuple(values, _) | Expr::Set(values, _) => values.iter().for_each(|e| self.expr(e)),
            Expr::List(values, tail, _) => {
                values.iter().for_each(|e| self.expr(e));
                tail.iter().for_each(|e| self.expr(e));
            }
            Expr::Map(entries, _) => {
                for (key, value) in entries {
                    self.expr(key);
                    self.expr(value);
                }
            }
            Expr::Record(name, fields, _) => {
                let known = self.constructor(name);
                self.record_fields(fields, known);
            }
            Expr::RecordUpdate(name, base, fields, _) => {
                let known = self.constructor(name);
                self.expr(base);
                self.record_fields(fields, known);
            }
            Expr::Block(statements, _) => {
                let functions = statements.iter().filter_map(|statement| match statement {
                    Stmt::LocalFnDef(def) => Some(&def.name),
                    Stmt::Let(binding) => {
                        lambda_parts(&binding.value).and_then(|_| variable(&binding.pattern))
                    }
                    _ => None,
                });
                let functions = functions.map(|name| (name.node.clone(), name.span.start)).collect();
                self.later_functions.push(functions);
                self.scoped(|r| statements.iter().for_each(|s| r.statement(s)));
                self.later_functions.pop();
            }
            Expr::Try(body, arms, finally, _) => {
                self.scoped(|r| r.expr(body));
                self.arms(arms);
                finally.iter().for_each(|e| self.scoped(|r| r.expr(e)));
            }
            Expr::Do(statements, _) => self.scoped(|r| {
                for statement in statements {
                    match statement {
                        DoStmt::Bind(pattern, value) => {
                            r.expr(value);
                            r.pattern(pattern, Binds::Visible);
                        }
                        DoStmt::Expr(value) => r.expr(value),
                    }
                }
            }),
            Expr::While(condition, body, _) => {
                self.expr(condition);
                self.scoped(|r| r.expr(body));
            }
            Expr::For(variable, from, to, body, _) => {
                self.expr(from);
                self.expr(to);
                self.scoped(|r| {
                    r.bind(variable, Binds::New);
                    r.expr(body);
                });
            }
            Expr::Break(value, _) | Expr::Return(value, _) => value.iter().for_each(|e| self.expr(e)),
            Expr::Receive(arms, after, _) => {
                self.arms(arms);
                if let Some((timeout, body)) = after {
                    self.expr(timeout);
                    self.scoped(|r| r.expr(body));
                }
            }
            Expr::Spawn(_, function, args, _) => {
                self.expr(function);
                args.iter().for_each(|e| self.expr(e));
            }
            Expr::TypeAscription(inner, ty, _) => {
                self.expr(inner);
                self.type_expr(ty);
            }
            Expr::Int(..) | Expr::Int8(..) | Expr::Int16(..) | Expr::Int32(..) | Expr::UInt8(..)
            | Expr::UInt16(..) | Expr::UInt32(..) | Expr::UInt64(..) | Expr::BigInt(..) | Expr::Float(..)
            | Expr::Float32(..) | Expr::Decimal(..) | Expr::String(StringLit::Plain(_), _) | Expr::Char(..)
            | Expr::Bool(..) | Expr::Unit(_) | Expr::Wildcard(_) | Expr::Continue(_) => {}
        }
    }

    /// The function in `receiver.method(...)`: one in a module, a method, or a
    /// function in scope that takes the receiver as its first argument.
    fn method(&mut self, receiver: &Expr, method: &Ident) -> Vec<Symbol> {
        let name = &method.node;
        let start = method.span.start;
        if let Some(mut names) = dotted_expr(receiver) {
            let is_module = self.local(&names[0].0).is_none()
                && self.module_at(&names.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(".")).is_some();
            let is_unknown_path = self.local(&names[0].0).is_none()
                && self.lookup(&names[0].0).0.is_empty();
            if is_module || is_unknown_path {
                names.push((name.clone(), start));
                return self.path(&names);
            }
        }
        self.expr(receiver);
        let mut symbols = Vec::new();
        let mut alias = None;
        if self.project.members.contains_key(name) {
            symbols.push(Symbol::Member(name.clone()));
        }
        if let Some(local) = self.local(name) {
            symbols.push(Symbol::Local(local));
        }
        // The type of a variable decides whether it or a function is called
        let (functions, imported_as) = self.lookup(name);
        if !functions.is_empty() {
            symbols.extend(functions);
            alias = imported_as;
        }
        if symbols.is_empty() || is_builtin(name) {
            symbols.push(Symbol::Unknown(name.clone()));
        }
        let qualified = matches!(symbols[0], Symbol::Member(_) | Symbol::Unknown(_));
        if let Some(occurrence) = self.add(name, start, symbols.clone(), qualified) {
            occurrence.alias = alias;
            occurrence.follows = Follows::Receiver;
        }
        symbols
    }

    fn arguments(&mut self, args: &[CallArg], function: &[Symbol]) {
        for arg in args {
            match arg {
                CallArg::Positional(value) => self.expr(value),
                CallArg::Named(name, value) => {
                    let symbols = function.iter().filter_map(|symbol| match symbol {
                        Symbol::Global { .. } | Symbol::Member(_) => Some(Symbol::Parameter {
                            function: Box::new(symbol.clone()),
                            name: name.node.clone(),
                        }),
                        Symbol::Local(function) => self.local_parameters
                            .get(&(*function, name.node.clone()))
                            .map(|start| Symbol::Local(*start)),
                        _ => None,
                    });
                    let mut symbols: Vec<_> = symbols.collect();
                    if symbols.is_empty() {
                        symbols.push(Symbol::Unknown(name.node.clone()));
                    }
                    self.add(&name.node, name.span.start, symbols, true);
                    self.expr(value);
                }
            }
        }
    }

    fn record_fields(&mut self, fields: &[RecordField], known: bool) {
        for field in fields {
            match field {
                RecordField::Positional(value) => self.expr(value),
                RecordField::Named(name, value) => {
                    self.field(name, known);
                    self.expr(value);
                }
            }
        }
    }

    fn arms(&mut self, arms: &[MatchArm]) {
        for arm in arms {
            self.scoped(|r| {
                r.pattern(&arm.pattern, Binds::Visible);
                arm.guard.iter().for_each(|guard| r.expr(guard));
                r.expr(&arm.body);
            });
        }
    }

    /// `function` is the variable the lambda is the value of.
    fn lambda(&mut self, params: &[Pattern], body: &Expr, function: Option<usize>) {
        self.scoped(|r| {
            for param in params {
                r.pattern(param, Binds::New);
                if let (Some(function), Some(name)) = (function, param.simple_name()) {
                    if let Some(start) = r.local(&name) {
                        r.local_parameters.insert((function, name), start);
                    }
                }
            }
            r.expr(body);
        });
    }

    fn statement(&mut self, statement: &Stmt) {
        match statement {
            Stmt::Expr(expr) => self.expr(expr),
            Stmt::Let(binding) => self.local_binding(binding),
            Stmt::Assign(target, value, _) => {
                self.expr(value);
                match target {
                    AssignTarget::Var(name) if self.is_mvar(name) => {
                        self.name(&name.node, name.span.start);
                    }
                    AssignTarget::Var(name) => {
                        self.bind(name, Binds::Visible);
                    }
                    AssignTarget::Field(object, field) => {
                        self.expr(object);
                        self.member_of_value(field);
                    }
                    AssignTarget::Index(collection, index) => {
                        self.expr(collection);
                        self.expr(index);
                    }
                }
            }
            Stmt::LocalFnDef(def) => {
                let function = self.bind(&def.name, Binds::Visible);
                self.function(def, None);
                // The parameters are recorded, but out of scope
                for param in def.clauses.iter().flat_map(|clause| &clause.params) {
                    if let (Some(function), Some(name)) = (function, variable(&param.pattern)) {
                        self.local_parameters.insert((function, name.node.clone()), name.span.start);
                    }
                }
            }
        }
    }

    fn local_binding(&mut self, binding: &Binding) {
        self.optional_type(&binding.ty);
        let binds = if binding.mutable { Binds::New } else { Binds::Visible };
        let name = variable(&binding.pattern).filter(|name| binding.mutable || !self.is_mvar(name));
        // A function can call itself
        if let (Some(name), Some((params, body, ty))) = (name, lambda_parts(&binding.value)) {
            let function = self.bind(name, binds);
            self.lambda(params, body, function);
            ty.iter().for_each(|ty| self.type_expr(ty));
            return;
        }
        self.expr(&binding.value);
        match name {
            _ if binding.mutable => {
                // `var x` hides an `x` from before, also in the same block
                self.scopes.push(Vec::new());
                self.pattern(&binding.pattern, binds);
                let new = self.scopes.pop().unwrap_or_default();
                if let Some(scope) = self.scopes.last_mut() {
                    scope.extend(new);
                }
            }
            Some(name) => {
                self.bind(name, binds);
            }
            None => match variable(&binding.pattern) {
                Some(mvar) => {
                    self.name(&mvar.node, mvar.span.start);
                }
                None => self.pattern(&binding.pattern, binds),
            },
        }
    }

    /// Whether `name = value` assigns to an mvar here, rather than introducing
    /// a new variable.
    fn is_mvar(&self, name: &Ident) -> bool {
        self.local(&name.node).is_none()
            && self.lookup(&name.node).0.iter().any(|symbol| self.kind(symbol).is_some_and(|k| k.mvar))
    }

    fn kind(&self, symbol: &Symbol) -> Option<Kind> {
        match symbol {
            Symbol::Global { module, name } => self.project.modules.get(module)?.names.get(name).copied(),
            _ => None,
        }
    }
}

/// The tokens between the parentheses after the name of a function.
fn parameter_list(tokens: &[(Token, usize)], name: Option<&Ident>) -> Range<usize> {
    let name = name.and_then(|name| tokens.iter().position(|(_, start)| *start == name.span.start));
    let Some(name) = name else { return 0..0 };
    // Type parameters can come first
    let is_open = |(token, _): &(Token, usize)| matches!(token, Token::LParen | Token::Eq);
    let Some(open) = tokens[name..].iter().position(is_open).map(|i| name + i) else { return 0..0 };
    if tokens[open].0 == Token::Eq {
        return 0..0;
    }
    let mut depth = 0;
    for (i, (token, _)) in tokens.iter().enumerate().skip(open) {
        match token {
            Token::LParen => depth += 1,
            Token::RParen => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return open..i;
        }
    }
    open..tokens.len()
}

fn join_path(path: &[Ident]) -> String {
    path.iter().map(|name| name.node.as_str()).collect::<Vec<_>>().join(".")
}

fn variable(pattern: &Pattern) -> Option<&Ident> {
    match pattern {
        Pattern::Var(name) => Some(name),
        Pattern::TypeAnnotated(pattern, _, _) => variable(pattern),
        _ => None,
    }
}

fn lambda_parts(value: &Expr) -> Option<(&[Pattern], &Expr, Option<&TypeExpr>)> {
    match value {
        Expr::Lambda(params, body, _) => Some((params, body, None)),
        Expr::TypeAscription(inner, ty, _) => {
            let (params, body, _) = lambda_parts(inner)?;
            Some((params, body, Some(ty)))
        }
        _ => None,
    }
}

/// The names in `a.b.c`, with their offsets. None for other expressions.
fn dotted_expr(expr: &Expr) -> Option<Vec<(String, usize)>> {
    match expr {
        Expr::Var(name) => Some(vec![(name.node.clone(), name.span.start)]),
        // A type or a constructor without arguments
        Expr::Record(name, fields, _) if fields.is_empty() && !name.node.contains('.') => {
            Some(vec![(name.node.clone(), name.span.start)])
        }
        Expr::FieldAccess(inner, name, _) => {
            let mut names = dotted_expr(inner)?;
            names.push((name.node.clone(), name.span.start));
            Some(names)
        }
        _ => None,
    }
}
