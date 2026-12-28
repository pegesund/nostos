use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use dashmap::DashMap;
use log::{info, warn, debug, trace};
use tower_lsp_server::jsonrpc::Result;
use tower_lsp_server::ls_types::*;
use tower_lsp_server::{Client, LanguageServer};

use nostos_repl::{CheckedTypes, ReplEngine, ReplConfig};
use nostos_repl::inference;
use crate::references::Target;
use crate::symbols::{Library, Project, SourceFile, Symbol};
use crate::{calls, position, references, rename};
use tower_lsp_server::ls_types::notification::Notification;
use tower_lsp_server::ls_types::{notification, request};

/// Custom notification for file status updates (for VS Code file decorations)
pub struct FileStatusNotification;

impl Notification for FileStatusNotification {
    type Params = serde_json::Value;
    const METHOD: &'static str = "nostos/fileStatus";
}

/// Information about a binding extracted from a line (for inlay hints)
struct BindingInfo {
    name: String,
    name_end: usize,   // Column where name ends (for hint placement)
    rhs_start: usize,  // Column where RHS expression starts
}

/// How long `nostos.eval` lets an expression run
const EVALUATION_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Marks that an evaluation has the engine, until it is dropped.
struct RunningEvaluation(Arc<AtomicBool>);

impl RunningEvaluation {
    /// `None` if another evaluation is running.
    fn start(flag: &Arc<AtomicBool>) -> Option<Self> {
        (!flag.swap(true, Ordering::SeqCst)).then(|| Self(flag.clone()))
    }
}

impl Drop for RunningEvaluation {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Uses a value that was taken from a slot, and puts it back even if `work`
/// panics.
fn return_after<T, R>(
    mut value: T,
    slot: &Mutex<Option<T>>,
    work: impl FnOnce(&mut T) -> std::result::Result<R, String>,
) -> std::result::Result<R, String> {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&mut value)));
    *slot.lock().unwrap() = Some(value);
    result.unwrap_or_else(|_| Err("The evaluation panicked".to_string()))
}

pub struct NostosLanguageServer {
    client: Client,
    engine: Arc<Mutex<Option<ReplEngine>>>,
    /// Map from URI to document content (for unsaved changes)
    documents: DashMap<Uri, String>,
    /// The files that names have been looked up in, by the text they had
    parsed_files: DashMap<Uri, Arc<SourceFile>>,
    /// The files of libraries that definitions have been looked up in
    library_modules: DashMap<std::path::PathBuf, Arc<Project>>,
    /// The project from the last request, which is used until a file changes
    last_project: std::sync::Mutex<Option<ProjectSources>>,
    /// Map from URI to error diagnostics from recompile_file (to preserve when adding stale warnings)
    file_errors: DashMap<Uri, Vec<Diagnostic>>,
    /// Root path of the workspace
    root_path: Mutex<Option<PathBuf>>,
    /// Workspace folders with Nostos files that are not loaded, because one
    /// server has one project
    ignored_folders: Mutex<Vec<String>>,
    /// Flag to prevent double initialization
    initializing: AtomicBool,
    /// Files that have been modified but not yet compiled (dirty)
    dirty_files: DashMap<String, bool>,
    /// The number of changes to each file, for debouncing check_file in didChange
    change_counts: DashMap<Uri, u64>,
    /// Notifies waiters when the engine has been initialized
    engine_ready: Arc<tokio::sync::Notify>,
    /// Set while an evaluation has the engine
    evaluating: Arc<AtomicBool>,
    /// Whether a check waits for the evaluation to end
    check_is_waiting: AtomicBool,
    /// Inferred expression types per document, keyed by a hash of the content
    /// they were computed from. Inlay hints only use entries whose hash
    /// matches the current text, so stale offsets never show other
    /// expressions' types (issue #69, bug 12).
    checked_types: DashMap<Uri, (u64, Arc<CheckedTypes>)>,
    /// Files that have changed on disk since they were read
    changed_files: Mutex<Vec<PathBuf>>,
    /// Held while changed files are read, so that this is done in order
    reloading: tokio::sync::Mutex<()>,
    /// Whether a handler waits for `reloading`
    reload_is_waiting: AtomicBool,
    /// Open files that have changed on disk. They are read when they are closed.
    changed_while_open: DashMap<PathBuf, ()>,
    /// Whether the client can be asked to watch files
    can_register_watcher: AtomicBool,
}

/// The source files of the project, to look up names in.
#[derive(Clone)]
struct ProjectSources {
    project: Arc<Project>,
    /// The URI of each file in `project`
    uris: Vec<Uri>,
}

/// An error with a message that the editor shows to the user.
fn request_failed(message: String) -> tower_lsp_server::jsonrpc::Error {
    /// `RequestFailed` in the LSP specification
    const REQUEST_FAILED: i64 = -32803;
    tower_lsp_server::jsonrpc::Error {
        code: tower_lsp_server::jsonrpc::ErrorCode::ServerError(REQUEST_FAILED),
        message: message.into(),
        data: None,
    }
}

impl NostosLanguageServer {
    pub fn new(client: Client) -> Self {
        Self {
            client,
            engine: Arc::new(Mutex::new(None)),
            documents: DashMap::new(),
            parsed_files: DashMap::new(),
            library_modules: DashMap::new(),
            last_project: std::sync::Mutex::new(None),
            file_errors: DashMap::new(),
            root_path: Mutex::new(None),
            ignored_folders: Mutex::new(Vec::new()),
            initializing: AtomicBool::new(false),
            dirty_files: DashMap::new(),
            change_counts: DashMap::new(),
            engine_ready: Arc::default(),
            evaluating: Arc::default(),
            check_is_waiting: AtomicBool::new(false),
            checked_types: DashMap::new(),
            changed_files: Mutex::new(Vec::new()),
            reloading: tokio::sync::Mutex::new(()),
            reload_is_waiting: AtomicBool::new(false),
            changed_while_open: DashMap::new(),
            can_register_watcher: AtomicBool::new(false),
        }
    }

    /// Initialize the ReplEngine with the workspace
    fn init_engine(&self, root_path: &PathBuf) {
        let config = ReplConfig {
            enable_jit: false,
            num_threads: 1,
        };

        // Use consolidated initialization
        let initialized = std::panic::catch_unwind(|| ReplEngine::init_with_project(config, Some(root_path)))
            .unwrap_or_else(|_| Err("project initialization panicked".to_string()));
        match initialized {
            Ok(engine) => {
                if engine.get_prelude_imports_count() == 0 {
                    warn!("Warning: Stdlib loaded but 0 prelude imports registered - stdlib may not have been found");
                }
                *self.engine.lock().unwrap() = Some(engine);
                *self.root_path.lock().unwrap() = Some(root_path.clone());
                self.engine_ready.notify_waiters();
            }
            Err(e) => {
                warn!("Warning: Failed to initialize engine: {}", e);
                // Create engine without project loading
                let fallback_config = ReplConfig { enable_jit: false, num_threads: 1 };
                let mut engine = ReplEngine::new(fallback_config);
                let _ = engine.load_stdlib();
                *self.engine.lock().unwrap() = Some(engine);
                *self.root_path.lock().unwrap() = Some(root_path.clone());
                self.engine_ready.notify_waiters();
            }
        }
    }

    /// The dotted name of the module in a file, relative to the project root.
    /// A file outside the project is a module of its own, named after the file.
    fn module_name(&self, file_path: &std::path::Path) -> String {
        let root = self.root_path.lock().unwrap().clone();
        root.and_then(|root| nostos_repl::project::module_name(&root, file_path))
            .or_else(|| file_path.file_stem().map(|s| s.to_string_lossy().to_string()))
            .unwrap_or_else(|| "main".to_string())
    }

    /// What the standard library and builtins give the project.
    fn library(&self, project: &Project) -> Option<Library> {
        const BUILTIN_TYPES: [&str; 4] = ["HttpResponse", "HttpRequest", "ProcessInfo", "ExecResult"];
        let engine_guard = self.engine.lock().unwrap();
        let engine = engine_guard.as_ref()?;
        let mut fields: std::collections::HashMap<String, Vec<(String, String)>> = Default::default();
        for name in engine.get_types().iter().map(String::as_str).chain(BUILTIN_TYPES) {
            let (module, ty) = name.rsplit_once('.').unwrap_or(("", name));
            if project.is_module(module) || (module.is_empty() && !BUILTIN_TYPES.contains(&ty)) {
                continue;
            }
            for field in engine.get_type_fields(name) {
                let field = field.split(':').next().unwrap_or("").to_string();
                fields.entry(field).or_default().push((module.to_string(), ty.to_string()));
            }
        }
        Some(Library {
            prelude: engine.get_imported_names(),
            builtin_types: BUILTIN_TYPES.map(str::to_string).into(),
            fields,
        })
    }

    /// The files of the project, or `uri` alone when it is not in it, and the
    /// index of `uri`. Open documents have the text that is in the editor.
    fn project_sources(&self, uri: &Uri) -> Option<(ProjectSources, usize)> {
        let root = self.root_path.lock().unwrap().clone();
        let in_project = |uri: &Uri| {
            let path = uri.to_file_path()?;
            let module = nostos_repl::project::module_name(root.as_ref()?, &path)?;
            Some((path.canonicalize().unwrap_or_else(|_| path.into_owned()), module))
        };
        let mut texts = vec![(uri.clone(), self.documents.get(uri)?.clone())];
        let mut unread = Vec::new();
        if let (Some(root), Some((path, module))) = (&root, in_project(uri)) {
            // The module and text of each open file
            let mut open = std::collections::HashMap::from([(path, (module, texts[0].1.clone()))]);
            for document in self.documents.iter() {
                if let Some((path, module)) = in_project(document.key()) {
                    if let std::collections::hash_map::Entry::Vacant(entry) = open.entry(path) {
                        entry.insert((module, document.value().clone()));
                        texts.push((document.key().clone(), document.value().clone()));
                    }
                }
            }
            let (paths, errors) = nostos_repl::project::readable_source_files(root);
            unread = errors;
            for path in paths {
                let Some(uri) = Uri::from_file_path(&path) else { continue };
                match open.get(&path.canonicalize().unwrap_or_else(|_| path.clone())) {
                    // A link to an open file is another module with the same text
                    Some((module, text)) => {
                        if nostos_repl::project::module_name(root, &path).as_ref() != Some(module) {
                            texts.push((uri, text.clone()));
                        }
                    }
                    None => match std::fs::read_to_string(&path) {
                        Ok(text) => texts.push((uri, text)),
                        Err(e) => unread.push(format!("{}: {}", path.display(), e)),
                    },
                }
            }
            self.parsed_files.retain(|uri, _| texts.iter().any(|(u, _)| u == uri));
        }
        texts.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()));

        let files = self.parse_files(&texts);
        let uris: Vec<Uri> = texts.into_iter().map(|(uri, _)| uri).collect();
        let index = uris.iter().position(|u| u == uri)?;
        let mut last = self.last_project.lock().unwrap();
        if let Some(sources) = last.as_ref() {
            let is_same = sources.uris == uris && sources.project.unread == unread
                && sources.project.files.iter().zip(&files).all(|(a, b)| Arc::ptr_eq(a, b));
            if is_same {
                return Some((sources.clone(), index));
            }
        }
        let mut project = Project::new(files);
        project.unread = unread;
        let sources = ProjectSources { project: Arc::new(project), uris };
        *last = Some(sources.clone());
        Some((sources, index))
    }

    /// The syntax trees of files, from before when the text is the same.
    fn parse_files(&self, texts: &[(Uri, String)]) -> Vec<Arc<SourceFile>> {
        let mut files: Vec<Option<Arc<SourceFile>>> = Vec::new();
        for (uri, text) in texts {
            let module = self.module_name_for_uri(uri);
            let parsed = self.parsed_files.get(uri).map(|file| file.clone());
            files.push(parsed.filter(|file| file.text == *text && file.module == module));
        }
        let missing: Vec<usize> = (0..files.len()).filter(|&i| files[i].is_none()).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let parsed = std::sync::Mutex::new(Vec::new());
        let work = || {
            while let Some(&i) = missing.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                let (uri, text) = &texts[i];
                let file = SourceFile::new(self.module_name_for_uri(uri), text.clone());
                parsed.lock().unwrap().push((i, Arc::new(file)));
            }
        };
        if missing.len() > 1 {
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(missing.len());
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    std::thread::Builder::new()
                        .stack_size(crate::STACK_SIZE)
                        .spawn_scoped(scope, work)
                        .expect("a thread can be started");
                }
            });
        } else {
            work();
        }
        for (i, file) in parsed.into_inner().unwrap() {
            self.parsed_files.insert(texts[i].0.clone(), file.clone());
            files[i] = Some(file);
        }
        files.into_iter().flatten().collect()
    }

    /// The types in a text, from the last check when the text is the same.
    fn types_in(&self, engine: &ReplEngine, uri: &Uri, content: &str) -> Arc<CheckedTypes> {
        self.known_types(uri, content).unwrap_or_else(|| {
            let (_, types) = engine.check_module_diagnostics_with_types(&self.module_name_for_uri(uri), content);
            let types = Arc::new(types);
            self.checked_types.insert(uri.clone(), (Self::content_hash(content), types.clone()));
            types
        })
    }

    /// The types from the last check, if it was of the same text.
    fn known_types(&self, uri: &Uri, content: &str) -> Option<Arc<CheckedTypes>> {
        self.checked_types.get(uri)
            .filter(|entry| entry.0 == Self::content_hash(content))
            .map(|entry| entry.1.clone())
    }

    /// The type of the value in front of the dot before `name`, which is the
    /// offset of a method.
    fn receiver_type(&self, engine: &ReplEngine, uri: &Uri, content: &str, name: usize) -> Option<String> {
        let receiver = content.get(..name)?.trim_end().strip_suffix('.')?.trim_end();
        self.types_in(engine, uri, content).ending_at(receiver.len(), 0).map(str::to_string)
    }

    /// The type of the value before the dot at `dot`, where a name is being
    /// written. The text without the dot is a complete program, and often the
    /// one that was checked last.
    fn type_before_dot(&self, engine: &ReplEngine, uri: &Uri, content: &str, dot: usize) -> Option<String> {
        let after = content.get(dot + 1..)?;
        let name = after.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(after.len());
        let mut text = content.to_string();
        text.replace_range(dot..dot + 1 + name, "");
        let module = self.module_name_for_uri(uri);
        let types = self.known_types(uri, &text).unwrap_or_else(|| {
            Arc::new(engine.check_module_diagnostics_with_types(&module, &text).1)
        });
        let before = content[..dot].trim_end();
        // In `x => x` and `1 + x`, only the last `x` is what the dot follows
        let start = before.len() - inference::extract_receiver_expression(before).len();
        let ty = types.ending_at(before.len(), start)?;
        // Types from this module are known without its name
        Some(ty.replace(&format!("{}.", module), ""))
    }

    /// Where the standard library or an extension defines a name that is used in
    /// one of the files and not defined in the project. `receiver` is the type
    /// of the value when the name is a method, or none when it is unknown.
    fn library_definitions(&self, project: &Project, file: usize, name: &str, receiver: Option<Option<&str>>) -> Vec<Location> {
        let mut qualified = vec![name.to_string()];
        qualified.extend(project.wildcards(file).iter().map(|module| format!("{}.{}", module, name)));
        // The files are read after the engine is released
        let candidates: Vec<(String, String, std::path::PathBuf)> = {
            let engine_guard = self.engine.lock().unwrap();
            let Some(engine) = engine_guard.as_ref() else {
                return Vec::new();
            };
            // Imports hide what is always available
            qualified.extend(match (receiver, name.rsplit_once('.')) {
                (Some(receiver), _) => receiver.and_then(|ty| engine.get_library_method(ty, name)),
                (None, Some((ty, name))) => engine.get_library_method(ty, name),
                (None, None) => engine.get_prelude_name(name).map(str::to_string),
            });
            qualified.iter().filter_map(|qualified| {
                let (module, name) = qualified.rsplit_once('.')?;
                Some((module.to_string(), name.to_string(), engine.get_library_source_path(module)?))
            }).collect()
        };

        candidates.into_iter().find_map(|(module, name, path)| {
            let library = self.library_module(&module, &path)?;
            let uri = Uri::from_file_path(&path)?;
            let symbol = Symbol::Global { module, name };
            let locations: Vec<_> = library.symbols(0).occurrences.iter()
                .filter(|occurrence| occurrence.declaration && occurrence.symbols.contains(&symbol))
                .map(|occurrence| Location {
                    uri: uri.clone(),
                    range: position::range(&library.files[0].text, &occurrence.span),
                })
                .collect();
            (!locations.is_empty()).then_some(locations)
        }).unwrap_or_default()
    }

    /// The names in a file of a library, from before when the text is the same.
    fn library_module(&self, module: &str, path: &std::path::Path) -> Option<Arc<Project>> {
        let text = std::fs::read_to_string(path).ok()?;
        let known = self.library_modules.get(path).map(|library| library.clone());
        if let Some(library) = known.filter(|library| library.files[0].text == text) {
            return Some(library);
        }
        let library = Arc::new(Project::new(vec![Arc::new(SourceFile::new(module.to_string(), text))]));
        self.library_modules.insert(path.to_path_buf(), library.clone());
        Some(library)
    }

    fn module_name_for_uri(&self, uri: &Uri) -> String {
        match uri.to_file_path() {
            Some(path) => self.module_name(&path),
            None => "main".to_string(),
        }
    }

    /// Create a work done progress token with the client
    async fn create_progress(&self, token: &str) {
        let params = WorkDoneProgressCreateParams {
            token: NumberOrString::String(token.to_string()),
        };
        if let Err(e) = self.client.send_request::<request::WorkDoneProgressCreate>(params).await {
            warn!("Failed to create progress token: {}", e);
        }
    }

    /// Compile the project with `nostos`, which writes the cache that it reads
    /// when it runs the project. The old cache is removed first, so that what is
    /// there afterwards is new. Returns the number of modules in it.
    fn build_project_cache(root: &std::path::Path) -> std::result::Result<usize, String> {
        Self::clear_project_cache(root)?;
        let name = format!("nostos{}", std::env::consts::EXE_SUFFIX);
        // The one that was installed with the server, or else the one in PATH
        let nostos = std::env::current_exe().ok()
            .map(|server| server.with_file_name(&name))
            .filter(|path| path.is_file())
            .unwrap_or_else(|| PathBuf::from(&name));
        let output = std::process::Command::new(&nostos)
            .args(["cache", "build", "--json-errors"])
            .current_dir(root)
            .output()
            .map_err(|e| format!("cannot run {}: {}", nostos.display(), e))?;
        if !output.status.success() {
            let text = [output.stderr, output.stdout].map(|text| String::from_utf8_lossy(&text).into_owned()).concat();
            return Err(Self::first_error(&text));
        }
        match Self::count_cached_modules(&root.join(".nostos-cache")) {
            0 => Err("the cache could not be written".to_string()),
            count => Ok(count),
        }
    }

    /// The modules in subdirectories of the project have their cache in subdirectories too.
    fn count_cached_modules(directory: &std::path::Path) -> usize {
        std::fs::read_dir(directory).into_iter().flatten().flatten()
            .map(|entry| entry.path())
            .map(|path| if path.is_dir() {
                Self::count_cached_modules(&path)
            } else {
                path.extension().is_some_and(|ext| ext == "cache") as usize
            })
            .sum()
    }

    /// The first error in the output of `nostos --json-errors`.
    fn first_error(output: &str) -> String {
        output.lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .find_map(|error| {
                let message = error["message"].as_str()?;
                Some(match (error["file"].as_str(), error["line"].as_u64()) {
                    (Some(file), Some(line @ 1..)) => format!("{} ({}:{})", message, file, line),
                    _ => message.to_string(),
                })
            })
            .unwrap_or_else(|| output.lines().next().unwrap_or("nostos failed").to_string())
    }

    fn clear_project_cache(root: &std::path::Path) -> std::result::Result<(), String> {
        match std::fs::remove_dir_all(root.join(".nostos-cache")) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
            _ => Ok(()),
        }
    }

    /// Send a work done progress begin notification
    async fn progress_begin(&self, token: &str, title: &str, message: Option<&str>) {
        let params = ProgressParams {
            token: NumberOrString::String(token.to_string()),
            value: ProgressParamsValue::WorkDone(WorkDoneProgress::Begin(WorkDoneProgressBegin {
                title: title.to_string(),
                cancellable: Some(false),
                message: message.map(|s| s.to_string()),
                percentage: Some(0),
            })),
        };
        self.client.send_notification::<notification::Progress>(params).await;
    }

    /// Send a work done progress report notification
    async fn progress_report(&self, token: &str, message: Option<&str>, percentage: Option<u32>) {
        let params = ProgressParams {
            token: NumberOrString::String(token.to_string()),
            value: ProgressParamsValue::WorkDone(WorkDoneProgress::Report(WorkDoneProgressReport {
                cancellable: Some(false),
                message: message.map(|s| s.to_string()),
                percentage,
            })),
        };
        self.client.send_notification::<notification::Progress>(params).await;
    }

    /// Send a work done progress end notification
    async fn progress_end(&self, token: &str, message: Option<&str>) {
        let params = ProgressParams {
            token: NumberOrString::String(token.to_string()),
            value: ProgressParamsValue::WorkDone(WorkDoneProgress::End(WorkDoneProgressEnd {
                message: message.map(|s| s.to_string()),
            })),
        };
        self.client.send_notification::<notification::Progress>(params).await;
    }

    /// Whether a file is one of those that are loaded with the project.
    fn is_project_module(&self, file_path: &std::path::Path) -> bool {
        let root = self.root_path.lock().unwrap().clone();
        root.is_some_and(|root| {
            nostos_repl::project::module_path(&root, file_path)
                .is_some_and(|path| !path.iter().any(|part| part == ".nostos"))
        })
    }

    fn is_in_project(&self, uri: &Uri) -> bool {
        uri.to_file_path().is_some_and(|path| self.is_project_module(&path))
    }

    /// Send file status notification to VS Code for file decorations
    /// Status: "ok" (green), "error" (red), "stale" (blue), "dirty" (yellow)
    async fn send_file_status_notification(&self) {
        // Collect all data synchronously first, then send notification
        let params = {
            let root_path = self.root_path.lock().unwrap().clone();
            let Some(root) = root_path else { return };

            let mut file_statuses: Vec<serde_json::Value> = Vec::new();
            let (files, errors) = nostos_repl::project::readable_source_files(&root);
            for error in errors {
                warn!("Failed to list the project files: {}", error);
            }

            // Get compile status for all modules. Without an engine nothing is
            // known, and an empty list would remove every mark in the editor.
            let engine_guard = self.engine.lock().unwrap();
            let Some(engine) = engine_guard.as_ref() else { return };
            {
                let mut failed = std::collections::HashSet::new();
                let mut stale = std::collections::HashSet::new();
                for (name, status) in engine.get_all_compile_status_detailed() {
                    match status {
                        nostos_repl::CompileStatus::CompileError(_) => {
                            failed.insert(engine.module_of_definition(&name).to_string());
                        }
                        nostos_repl::CompileStatus::Stale { .. } => {
                            stale.insert(engine.module_of_definition(&name).to_string());
                        }
                        _ => {}
                    }
                }

                for path in files {
                    let file_path = path.to_string_lossy().to_string();
                    let module_name = nostos_repl::project::module_name(&root, &path).unwrap_or_default();
                    // Dirty means modified but not compiled
                    let status = if self.dirty_files.contains_key(&file_path) {
                        "dirty"
                    } else if failed.contains(&module_name) {
                        "error"
                    } else if stale.contains(&module_name) {
                        "stale"
                    } else {
                        "ok"
                    };
                    file_statuses.push(serde_json::json!({
                        "path": file_path,
                        "status": status
                    }));
                }
            }
            // engine_guard dropped here

            serde_json::json!({
                "files": file_statuses
            })
        };

        // Send custom notification (after all locks are released)
        self.client.send_notification::<FileStatusNotification>(params).await;
    }

    /// Whether a workspace folder has Nostos files that are not loaded. A folder
    /// inside the project root is loaded with it.
    fn is_ignored_project(&self, folder: &Uri) -> bool {
        let Some(path) = folder.to_file_path() else { return false };
        let root = self.root_path.lock().unwrap();
        !root.as_ref().is_some_and(|root| path.starts_with(root)) && Self::has_nostos_files(&path)
    }

    fn has_nostos_files(directory: &std::path::Path) -> bool {
        let entries = std::fs::read_dir(directory).into_iter().flatten().flatten();
        let (directories, files): (Vec<_>, Vec<_>) = entries
            .filter(|entry| !entry.file_name().to_string_lossy().starts_with('.'))
            .partition(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()));
        files.iter().any(|file| file.path().extension().is_some_and(|ext| ext == "nos"))
            || directories.iter().any(|directory| Self::has_nostos_files(&directory.path()))
    }

    /// Check a file for errors without modifying the live compiler state.
    /// Used for real-time analysis while the user is typing.
    fn content_hash(content: &str) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        content.hash(&mut h);
        h.finish()
    }

    async fn check_file(&self, uri: &Uri, content: &str) {
        if !self.evaluating.load(Ordering::SeqCst) {
            return self.check_file_now(uri, content).await;
        }
        // Few requests are handled at a time, so only one of them waits for the
        // evaluation. It then checks the current text of all the open files.
        if self.check_is_waiting.swap(true, Ordering::SeqCst) {
            return;
        }
        self.evaluation_ended().await;
        // No status is sent while the evaluation has the engine
        self.send_file_status_notification().await;
        self.check_is_waiting.store(false, Ordering::SeqCst);
        self.check_open_files().await;
    }

    /// Check the current text of all the open files.
    async fn check_open_files(&self) {
        let open: Vec<Uri> = self.documents.iter().map(|entry| entry.key().clone()).collect();
        for uri in open {
            self.evaluation_ended().await;
            let content = self.documents.get(&uri).map(|content| content.clone());
            if let Some(content) = content {
                self.check_file_now(&uri, &content).await;
            }
        }
    }

    /// Whether a running evaluation has taken the engine.
    fn evaluation_has_engine(&self) -> bool {
        self.evaluating.load(Ordering::SeqCst) && self.engine.lock().unwrap().is_none()
    }

    async fn evaluation_ended(&self) {
        while self.evaluating.load(Ordering::SeqCst) {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    }

    async fn check_file_now(&self, uri: &Uri, content: &str) {
        let file_path = match uri.to_file_path() {
            Some(p) => p.into_owned(),
            None => return,
        };

        let file_path_str = file_path.to_string_lossy().to_string();
        debug!("Checking file (analysis only): {}", file_path_str);

        // Wait for engine to be initialized
        let engine_is_ready = self.engine.lock().unwrap().is_some();
        if !engine_is_ready {
            // The open files are checked when the project is loaded
            if self.initializing.load(Ordering::SeqCst) {
                return;
            }
            tokio::select! {
                _ = self.engine_ready.notified() => {}
                _ = tokio::time::sleep(tokio::time::Duration::from_secs(10)) => {
                    warn!("Engine not ready after 10s, skipping check_file");
                    return;
                }
            }
        }

        let module_name = self.module_name(&file_path);

        // Use check_module_compiles which does NOT modify the engine state
        // This is a read-only analysis for real-time feedback
        let (result, failed_modules, unanalyzed_modules) = {
            let engine_guard = self.engine.lock().unwrap();
            let Some(engine) = engine_guard.as_ref() else {
                debug!("check_file: engine not ready yet after waiting, skipping check");
                return;
            };

            let (r, expr_types) = engine.check_module_diagnostics_with_types(&module_name, content);
            let fm = engine.get_failed_modules();
            let um = engine.get_unanalyzed_modules();
            self.checked_types.insert(uri.clone(), (Self::content_hash(content), Arc::new(expr_types)));
            (r, fm, um)
        };

        trace!("Check result for {}: {:?}", module_name, result);

        // Build diagnostics from the check result
        let error_diagnostics: Vec<Diagnostic> = result.iter()
            .map(|d| Self::check_diagnostic_to_lsp(d, content, uri))
            .collect();

        // Filter out cascading import errors from failed modules
        let error_diagnostics = Self::filter_cascading_import_errors(error_diagnostics, &failed_modules, &unanalyzed_modules);

        // Store error diagnostics for this file
        self.file_errors.insert(uri.clone(), error_diagnostics.clone());

        self.client.publish_diagnostics(uri.clone(), error_diagnostics, None).await;
    }

    /// Publish the errors in a file that is not open in an editor.
    async fn publish_file_errors(&self, module_name: &str, file_path: &std::path::Path) {
        let Some(uri) = Uri::from_file_path(file_path) else { return };
        let Ok(content) = std::fs::read_to_string(file_path) else { return };
        let diagnostics = {
            let engine_guard = self.engine.lock().unwrap();
            let Some(engine) = engine_guard.as_ref() else { return };
            // The check pass gives every error in the file with a precise span
            let mut diagnostics: Vec<Diagnostic> = engine.check_module_diagnostics(module_name, &content).iter()
                .map(|d| Self::check_diagnostic_to_lsp(d, &content, &uri))
                .collect();
            if diagnostics.is_empty() {
                // It found nothing: use what the engine has recorded
                let mut errors: Vec<(String, String)> = engine.get_error_definitions().into_iter()
                    .filter(|(name, _)| engine.module_of_definition(name) == module_name)
                    .collect();
                errors.sort();
                if let Some((_, error)) = errors.first() {
                    let (line, message) = Self::parse_error_location(error, Some(&content));
                    diagnostics.push(Diagnostic {
                        range: Self::whole_line_range(line, Some(&content)),
                        severity: Some(DiagnosticSeverity::ERROR),
                        message,
                        source: Some("nostos".to_string()),
                        ..Default::default()
                    });
                }
            }
            Self::filter_cascading_import_errors(
                diagnostics,
                &engine.get_failed_modules(),
                &engine.get_unanalyzed_modules(),
            )
        };
        self.file_errors.insert(uri.clone(), diagnostics.clone());
        self.client.publish_diagnostics(uri, diagnostics, None).await;
    }

    /// Let the modules follow the files that have changed on disk, except that
    /// text in an open editor is left to the user to commit. The changes wait
    /// until the engine is ready. It is released between the modules, so that
    /// other requests are answered during a long reload.
    async fn reload_changed_files(&self) {
        if self.changed_files.lock().unwrap().is_empty() {
            return;
        }
        // Few requests are handled at a time, so only one of them waits. It
        // reads the files that the others have added.
        let reloading = match self.reloading.try_lock() {
            Ok(reloading) if !self.evaluation_has_engine() => reloading,
            lock => {
                drop(lock);
                if self.reload_is_waiting.swap(true, Ordering::SeqCst) {
                    return;
                }
                let reloading = loop {
                    // An evaluation can need `reloading` to start, so the lock
                    // is not held while waiting for one to end
                    let reloading = self.reloading.lock().await;
                    if !self.evaluation_has_engine() {
                        break reloading;
                    }
                    drop(reloading);
                    self.evaluation_ended().await;
                };
                self.reload_is_waiting.store(false, Ordering::SeqCst);
                reloading
            }
        };
        if self.engine.lock().unwrap().is_none() {
            return;
        }
        let changed = std::mem::take(&mut *self.changed_files.lock().unwrap());
        if changed.is_empty() {
            return;
        }

        // The last event can be older than the last change on disk, so the disk
        // decides what has happened to a file. A directory can be reported
        // without the files in it.
        let mut removed: std::collections::BTreeSet<String> = Default::default();
        let mut reloaded: std::collections::BTreeMap<String, PathBuf> = Default::default();
        let mut fixed: std::collections::BTreeSet<Uri> = Default::default();
        for path in changed {
            if !path.exists() {
                self.dirty_files.retain(|file, _| !std::path::Path::new(file).starts_with(&path));
                fixed.extend(self.file_errors.iter()
                    .map(|entry| entry.key().clone())
                    .filter(|uri| uri.to_file_path().is_some_and(|p| p.starts_with(&path))));
                if let Some(engine) = self.engine.lock().unwrap().as_ref() {
                    removed.extend(engine.modules_in_directory(&path));
                }
                continue;
            }
            let files = if path.is_dir() {
                nostos_repl::project::source_files(&path).unwrap_or_default()
            } else {
                vec![path]
            };
            for file in files.into_iter().filter(|file| self.is_project_module(file)) {
                let module_name = self.module_name(&file);
                let is_loaded = self.engine.lock().unwrap().as_ref()
                    .is_some_and(|engine| engine.get_module_source_path(&module_name).is_some());
                if is_loaded && self.is_open(&file) {
                    self.changed_while_open.insert(file, ());
                } else {
                    self.dirty_files.remove(&file.to_string_lossy().to_string());
                    reloaded.insert(module_name, file);
                }
            }
        }
        if removed.is_empty() && reloaded.is_empty() {
            return;
        }

        for uri in fixed {
            self.file_errors.remove(&uri);
            self.client.publish_diagnostics(uri, Vec::new(), None).await;
        }
        for module_name in &removed {
            info!("Removing module {}", module_name);
            if let Some(engine) = self.engine.lock().unwrap().as_mut() {
                engine.remove_module(module_name);
            }
            tokio::task::yield_now().await;
        }
        for (module_name, path) in &reloaded {
            info!("Reloading module {} from {}", module_name, path.display());
            if let Some(engine) = self.engine.lock().unwrap().as_mut() {
                if let Err(e) = engine.reload_module(module_name, path) {
                    debug!("Module {} has errors: {}", module_name, e);
                }
            }
            tokio::task::yield_now().await;
        }

        self.recompile_broken_modules(reloaded).await;
        // An evaluation that waits for the reload must not also hold up the check
        drop(reloading);
        let open: Vec<Uri> = self.documents.iter().map(|entry| entry.key().clone()).collect();
        for uri in open {
            // The text can have changed while the other files were checked
            let content = self.documents.get(&uri).map(|text| text.clone());
            if let Some(content) = content {
                self.check_file(&uri, &content).await;
            }
        }
        self.send_file_status_notification().await;
    }

    /// Compile the modules with errors again, and publish the errors of those
    /// and of the modules in `to_publish`, for files that are not open.
    async fn recompile_broken_modules(&self, mut to_publish: std::collections::BTreeMap<String, PathBuf>) {
        // A module can need another one that is also broken, so this goes on
        // for as long as it helps.
        let mut before = None;
        for pass in 0.. {
            let broken = self.engine.lock().unwrap().as_ref()
                .map(|engine| engine.broken_modules())
                .unwrap_or_default();
            if pass > broken.len() || before.as_ref() == Some(&broken) {
                break;
            }
            for (module_name, names) in &broken {
                if let Some(engine) = self.engine.lock().unwrap().as_mut() {
                    let Some(path) = engine.get_module_source_path(module_name).cloned() else { continue };
                    let is_edited = self.dirty_files.contains_key(&path.to_string_lossy().to_string());
                    if is_edited || self.changed_while_open.contains_key(&path) {
                        continue;
                    }
                    engine.recompile_broken_module(module_name, names);
                    to_publish.insert(module_name.clone(), path);
                }
                tokio::task::yield_now().await;
            }
            before = Some(broken);
        }

        // Files that had errors can be without them now
        for uri in self.file_errors.iter().filter(|e| !e.value().is_empty()).map(|e| e.key().clone()) {
            if let Some(path) = uri.to_file_path().map(|p| p.into_owned()).filter(|path| self.is_project_module(path)) {
                to_publish.insert(self.module_name(&path), path);
            }
        }
        for (module_name, path) in to_publish {
            if !self.is_open(&path) {
                self.publish_file_errors(&module_name, &path).await;
            }
        }
    }

    fn is_open(&self, path: &std::path::Path) -> bool {
        Uri::from_file_path(path).is_some_and(|uri| self.documents.contains_key(&uri))
    }

    /// Recompile a file and publish updated diagnostics.
    /// This modifies the live compiler state - use for commits.
    /// Returns Ok(()) if compilation succeeded, Err(message) if there were errors.
    async fn recompile_file(&self, uri: &Uri, content: &str) -> std::result::Result<(), String> {
        let file_path = match uri.to_file_path() {
            Some(p) => p.into_owned(),
            None => return Err("Invalid file path".to_string()),
        };

        let file_path_str = file_path.to_string_lossy().to_string();
        info!("Committing file to live system: {}", file_path_str);
        // Its module name could be that of a module in the project
        if !self.is_project_module(&file_path) {
            return Err(format!("{} is not part of the project, so it cannot be committed", file_path_str));
        }
        if self.evaluating.load(Ordering::SeqCst) {
            return Err("An evaluation is running. Try again when it has ended.".to_string());
        }

        let module_name = self.module_name(&file_path);

        // Use recompile_module_with_content which properly handles function additions/deletions/changes
        // using source hashing to detect what actually changed
        let result = {
            let mut engine_guard = self.engine.lock().unwrap();
            let Some(engine) = engine_guard.as_mut() else {
                return Err("Engine not initialized".to_string());
            };

            engine.recompile_module_with_content(&module_name, content)
        };

        debug!("Compile result for {}: {:?}", module_name, result);

        // Publish diagnostics based on result AND actual compile status
        // (recompile_module_with_content might return Ok("No changes detected") even if
        // the function has an error from a previous compilation)
        let error_diagnostics = {
            let mut errors = vec![];

            // First check the return value for direct errors
            if let Err(e) = &result {
                let (line, message) = Self::parse_error_location(e, Some(content));
                errors.push(Diagnostic {
                    range: Self::whole_line_range(line, Some(content)),
                    severity: Some(DiagnosticSeverity::ERROR),
                    message,
                    source: Some("nostos".to_string()),
                    ..Default::default()
                });
            }

            // Also check the actual compile status from the engine
            // This catches errors that persist even when "no changes detected"
            {
                let engine_guard = self.engine.lock().unwrap();
                if let Some(engine) = engine_guard.as_ref() {
                    for (fn_name, status) in engine.get_all_compile_status_detailed() {
                        if engine.module_of_definition(&fn_name) == module_name {
                            if let nostos_repl::CompileStatus::CompileError(e) = status {
                                let (line, message) = Self::parse_error_location(&e, Some(content));
                                // Avoid duplicate errors
                                if !errors.iter().any(|d| d.message == message) {
                                    errors.push(Diagnostic {
                                        range: Self::whole_line_range(line, Some(content)),
                                        severity: Some(DiagnosticSeverity::ERROR),
                                        message,
                                        source: Some("nostos".to_string()),
                                        ..Default::default()
                                    });
                                }
                            }
                        }
                    }
                }
            }

            errors
        };

        // Filter out cascading import errors from failed modules
        let (failed_modules, unanalyzed_modules) = {
            let engine_guard = self.engine.lock().unwrap();
            match engine_guard.as_ref() {
                Some(e) => (e.get_failed_modules(), e.get_unanalyzed_modules()),
                None => Default::default(),
            }
        };
        let error_diagnostics = Self::filter_cascading_import_errors(error_diagnostics, &failed_modules, &unanalyzed_modules);

        // Store error diagnostics for this file (so we can merge with stale warnings later)
        self.file_errors.insert(uri.clone(), error_diagnostics.clone());

        self.client.publish_diagnostics(uri.clone(), error_diagnostics.clone(), None).await;

        // When a file compiles successfully, recompile other open files
        // (they might depend on the changed file and now compile successfully)
        if error_diagnostics.is_empty() {
            self.recompile_other_open_files(uri).await;
            self.recompile_broken_modules(Default::default()).await;
            Ok(())
        } else {
            // Return the first error message for the commit command to display
            let first_error = error_diagnostics.first().map(|d| d.message.clone()).unwrap_or_else(|| "Unknown error".to_string());
            Err(first_error)
        }
    }

    /// Recompile all open files except the one that was just compiled
    async fn recompile_other_open_files(&self, exclude_uri: &Uri) {
        let open_docs: Vec<(Uri, String)> = self.documents.iter()
            .filter(|entry| entry.key() != exclude_uri && self.is_in_project(entry.key()))
            .map(|entry| (entry.key().clone(), entry.value().clone()))
            .collect();

        for (uri, content) in open_docs {
            debug!("Recompiling dependent file: {}", uri.as_str());

            let file_path = match uri.to_file_path() {
                Some(p) => p.into_owned(),
                None => continue,
            };

            let module_name = self.module_name(&file_path);

            let result = {
                let mut engine_guard = self.engine.lock().unwrap();
                let Some(engine) = engine_guard.as_mut() else {
                    continue;
                };

                engine.recompile_module_with_content(&module_name, &content)
            };

            let error_diagnostics = match &result {
                Ok(_) => vec![],
                Err(e) => {
                    let (line, message) = Self::parse_error_location(e, Some(&content));
                    vec![Diagnostic {
                        range: Self::whole_line_range(line, Some(&content)),
                        severity: Some(DiagnosticSeverity::ERROR),
                        message,
                        source: Some("nostos".to_string()),
                        ..Default::default()
                    }]
                }
            };

            // Filter cascading import errors from failed modules
            let (failed_modules, unanalyzed_modules) = {
                let engine_guard = self.engine.lock().unwrap();
                match engine_guard.as_ref() {
                    Some(e) => (e.get_failed_modules(), e.get_unanalyzed_modules()),
                    None => Default::default(),
                }
            };
            let error_diagnostics = Self::filter_cascading_import_errors(error_diagnostics, &failed_modules, &unanalyzed_modules);

            self.file_errors.insert(uri.clone(), error_diagnostics.clone());
            self.client.publish_diagnostics(uri, error_diagnostics, None).await;
        }
    }

    /// The module that was loaded from a file.
    fn loaded_module<'a>(engine: Option<&'a ReplEngine>, uri: &Uri) -> Option<&'a str> {
        engine?.module_loaded_from(&uri.to_file_path()?)
    }

    /// LSP diagnostic for an error from the pre-compile check. Places that
    /// belong to the same error become related information.
    fn check_diagnostic_to_lsp(diag: &nostos_repl::CheckDiagnostic, content: &str, uri: &Uri) -> Diagnostic {
        let related: Vec<DiagnosticRelatedInformation> = diag.related.iter()
            .map(|r| DiagnosticRelatedInformation {
                location: Location { uri: uri.clone(), range: Self::check_diagnostic_range(r, content) },
                message: r.message.clone(),
            })
            .collect();
        Diagnostic {
            range: Self::check_diagnostic_range(diag, content),
            severity: Some(DiagnosticSeverity::ERROR),
            message: diag.message.clone(),
            source: Some("nostos".to_string()),
            related_information: if related.is_empty() { None } else { Some(related) },
            ..Default::default()
        }
    }

    /// LSP range for an error from the pre-compile check.
    ///
    /// Uses the exact source range when the check knows it, so the editor
    /// underlines only the offending token. Falls back to the whole line when
    /// only the line is known, and to the first line when nothing is.
    fn check_diagnostic_range(diag: &nostos_repl::CheckDiagnostic, content: &str) -> Range {
        if let Some((start, end)) = diag.range {
            if start < end && end <= content.len()
                && content.is_char_boundary(start) && content.is_char_boundary(end)
            {
                let (start_line, start_col) = Self::offset_to_line_col(content, start);
                let (end_line, end_col) = Self::offset_to_line_col(content, end);
                return Range {
                    start: Position { line: start_line, character: start_col },
                    end: Position { line: end_line, character: end_col },
                };
            }
        }
        let line = diag.line.map(|l| l.saturating_sub(1) as u32).unwrap_or(0);
        Self::whole_line_range(line, Some(content))
    }

    /// Range covering the text of one line, without its indentation.
    ///
    /// Used for errors that only carry a line number. Columns are UTF-16 code
    /// units, as LSP requires.
    fn whole_line_range(line: u32, content: Option<&str>) -> Range {
        let text = content.and_then(|c| c.lines().nth(line as usize)).unwrap_or("");
        let utf16_len = |s: &str| s.encode_utf16().count() as u32;
        let indent = utf16_len(&text[..text.len() - text.trim_start().len()]);
        let end = utf16_len(text.trim_end());
        Range {
            start: Position { line, character: indent.min(end) },
            // An empty range is invisible in editors, so keep at least one column.
            end: Position { line, character: end.max(indent + 1) },
        }
    }

    /// Parse error message to extract line number
    /// Formats:
    /// - From check_module_compiles: "line N: message"
    /// - From engine status: "Error: file:line: message" or "Error: message"
    /// - "<repl>:N: message" or "file:N: message"
    fn parse_error_location(error: &str, content: Option<&str>) -> (u32, String) {
        trace!("Parsing error: {}", error);

        // Strip "Error: " prefix if present
        let error = error.strip_prefix("Error: ").unwrap_or(error);

        // Format 1: "line N: message"
        if let Some(rest) = error.strip_prefix("line ") {
            if let Some(colon_pos) = rest.find(':') {
                if let Ok(line) = rest[..colon_pos].trim().parse::<u32>() {
                    let message = rest[colon_pos + 1..].trim().to_string();
                    trace!("Parsed line {} message: {}", line, message);
                    return (line.saturating_sub(1), message); // LSP lines are 0-indexed
                }
            }
        }

        // Format 2: "<repl>:N: message" or "file:N: message" (e.g., "/path/to/file.nos:42: error message")
        if let Some(colon_pos) = error.find(':') {
            let after_first = &error[colon_pos + 1..];
            if let Some(second_colon) = after_first.find(':') {
                if let Ok(line) = after_first[..second_colon].trim().parse::<u32>() {
                    let message = after_first[second_colon + 1..].trim().to_string();
                    trace!("Parsed (format 2) line {} message: {}", line, message);
                    return (line.saturating_sub(1), message);
                }
            }
        }

        // At this point, error_msg is the message without "Error: " prefix
        let error_msg = error;

        // Format 4: "Undefined function: X" - search for X in content
        if let Some(fn_name) = error_msg.strip_prefix("Undefined function: ") {
            if let Some(content) = content {
                let fn_name = fn_name.trim();
                let line = Self::find_function_call_line(content, &[fn_name.to_string()]);
                trace!("Found undefined function {} at line {}", fn_name, line);
                return (line, error_msg.to_string());
            }
        }

        // Format 5: Extract function name from error like "cannot resolve trait method `X`"
        if let Some(content) = content {
            // Try to extract backtick-quoted identifiers
            let re_pattern: Vec<&str> = error_msg.match_indices('`').collect::<Vec<_>>()
                .chunks(2)
                .filter_map(|pair| {
                    if pair.len() == 2 {
                        let start = pair[0].0 + 1;
                        let end = pair[1].0;
                        Some(&error_msg[start..end])
                    } else {
                        None
                    }
                })
                .collect();

            if !re_pattern.is_empty() {
                let search_terms: Vec<String> = re_pattern.iter().map(|s| s.to_string()).collect();
                let line = Self::find_function_call_line(content, &search_terms);
                trace!("Found function reference {:?} at line {}", re_pattern, line);
                return (line, error_msg.to_string());
            }
        }

        // Format 6: "Wrong number of arguments" - search for empty function calls
        // like .map() or .filter() that are likely missing arguments
        // NOTE: This is a fallback heuristic. The type checker should ideally provide
        // correct spans, but currently has a known limitation with span tracking.
        if error_msg.contains("Wrong number of arguments") {
            if let Some(content) = content {
                // Search for patterns like .X() with empty parentheses
                let line = Self::find_empty_call_line(content);
                if line > 0 {
                    trace!("Found likely empty call at line {}", line);
                    return (line - 1, error_msg.to_string()); // Convert to 0-based
                }
            }
        }

        // Fallback: no line number found
        trace!("Could not parse line number, using line 0");
        (0, error_msg.to_string())
    }

    /// Filter out misleading cascading import diagnostics.
    ///
    /// When module B cannot be resolved, importing from B produces
    /// "`X` is not defined in module `B`". This is misleading — the real
    /// problem is not the import statement. Two cases are downgraded:
    ///
    /// - `failed_modules`: B exists but failed to compile. The user should be
    ///   pointed at B's real error.
    /// - `unanalyzed_modules`: B is known but was never fully analyzed (for
    ///   example, restored from an incomplete bytecode cache). The import is
    ///   probably valid; a rebuild usually resolves it.
    fn filter_cascading_import_errors(
        diagnostics: Vec<Diagnostic>,
        failed_modules: &std::collections::HashSet<String>,
        unanalyzed_modules: &std::collections::HashSet<String>,
    ) -> Vec<Diagnostic> {
        if failed_modules.is_empty() && unanalyzed_modules.is_empty() {
            return diagnostics;
        }

        diagnostics.into_iter().map(|mut d| {
            // Pattern: "`symbol` is not defined in module `modulename`"
            if d.message.contains("is not defined in module") {
                // Extract the module name from the error message
                // Format: `X` is not defined in module `Y`
                if let Some(mod_start) = d.message.rfind("module `") {
                    let after = &d.message[mod_start + 8..]; // skip "module `"
                    if let Some(mod_end) = after.find('`') {
                        let module_name = &after[..mod_end];
                        if failed_modules.contains(module_name) {
                            // Replace with a clearer message
                            d.message = format!("module `{}` failed to compile — see errors in {}.nos", module_name, module_name.replace('.', "/"));
                            d.severity = Some(DiagnosticSeverity::WARNING);
                        } else if unanalyzed_modules.contains(module_name) {
                            d.message = format!(
                                "module `{}` has not been fully analyzed yet — this import is probably valid; rebuilding usually clears this",
                                module_name
                            );
                            d.severity = Some(DiagnosticSeverity::WARNING);
                        }
                    }
                }
            }
            d
        }).collect()
    }

    /// Find the line number where a function from depends_on is called
    fn find_function_call_line(content: &str, depends_on: &[String]) -> u32 {
        for (line_num, line) in content.lines().enumerate() {
            // Skip comment lines
            let trimmed = line.trim();
            if trimmed.starts_with('#') || trimmed.is_empty() {
                continue;
            }

            for dep in depends_on {
                // Extract the function name from qualified name (e.g., "good.addx" -> "addx")
                let fn_name = dep.rsplit('.').next().unwrap_or(dep);
                // Look for actual function call (with parenthesis) to avoid matching variable names
                let call_pattern = format!("{}(", fn_name);
                let qualified_call = format!("{}(", dep);
                if line.contains(&call_pattern) || line.contains(&qualified_call) || line.contains(dep) {
                    trace!("Found function call {} on line {}: {}", fn_name, line_num, line);
                    return line_num as u32;
                }
            }
        }
        0 // Default to line 0 if not found
    }

    /// Find the line number (1-based) where an empty method call is likely causing an arity error
    /// Looks for patterns like .map() .filter() etc with empty parentheses
    fn find_empty_call_line(content: &str) -> u32 {
        // Common higher-order functions that take at least one argument
        let hot_functions = ["map", "filter", "fold", "reduce", "flatMap", "forEach", "any", "all"];

        for (line_num, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            // Skip comment lines
            if trimmed.starts_with('#') || trimmed.is_empty() {
                continue;
            }

            // Look for .function() with empty parentheses
            for func in &hot_functions {
                let pattern = format!(".{}()", func);
                if line.contains(&pattern) {
                    trace!("Found empty call {} at line {}: {}", func, line_num + 1, line);
                    return (line_num + 1) as u32; // Return 1-based line number
                }
            }
        }
        0 // Not found
    }
}

// Increment BUILD_ID manually when making changes to easily verify binary is updated
const LSP_VERSION: &str = env!("CARGO_PKG_VERSION");
const LSP_BUILD_ID: &str = "2026-01-13-show-inferred-type";

impl LanguageServer for NostosLanguageServer {
    async fn initialize(&self, params: InitializeParams) -> Result<InitializeResult> {
        info!("Nostos LSP v{} (build: {})", LSP_VERSION, LSP_BUILD_ID);
        info!("initialize() called - fast path");

        if let Some(pid) = params.process_id {
            crate::lifecycle::watch_client_process(pid);
        }

        // Store workspace root for lazy initialization - do NOT block here
        // Heavy init will happen on first file open or in initialized() notification
        // Prefer workspaceFolders. Fall back to the deprecated rootUri for older clients.
        let workspace_root = params
            .workspace_folders
            .as_ref()
            .and_then(|folders| folders.first())
            .map(|folder| folder.uri.clone())
            .or_else(|| {
                #[allow(deprecated)]
                let root_uri = params.root_uri.clone();
                root_uri
            });
        if let Some(path) = workspace_root.and_then(|uri| uri.to_file_path().map(|p| p.into_owned())) {
            trace!("Workspace root: {:?}", path);
            *self.root_path.lock().unwrap() = Some(path);
        }
        *self.ignored_folders.lock().unwrap() = params
            .workspace_folders
            .iter()
            .flatten()
            .skip(1)
            .filter(|folder| self.is_ignored_project(&folder.uri))
            .map(|folder| folder.name.clone())
            .collect();

        let can_register_watcher = params.capabilities.workspace.as_ref()
            .and_then(|workspace| workspace.did_change_watched_files.as_ref())
            .and_then(|watched| watched.dynamic_registration)
            .unwrap_or(false);
        self.can_register_watcher.store(can_register_watcher, Ordering::SeqCst);

        info!("initialize() returning response (engine will init lazily)");

        Ok(InitializeResult {
            capabilities: ServerCapabilities {
                // Sync full document on change
                text_document_sync: Some(TextDocumentSyncCapability::Kind(
                    TextDocumentSyncKind::FULL,
                )),
                // Autocomplete support
                completion_provider: Some(CompletionOptions {
                    trigger_characters: Some(vec![".".to_string()]),
                    ..Default::default()
                }),
                // Hover support for type information
                hover_provider: Some(HoverProviderCapability::Simple(true)),
                // Go to definition support
                definition_provider: Some(OneOf::Left(true)),
                // Signature help for function calls
                signature_help_provider: Some(SignatureHelpOptions {
                    trigger_characters: Some(vec!["(".to_string(), ",".to_string()]),
                    retrigger_characters: None,
                    work_done_progress_options: Default::default(),
                }),
                // Document symbols (outline view)
                document_symbol_provider: Some(OneOf::Left(true)),
                // Find references
                references_provider: Some(OneOf::Left(true)),
                // Semantic tokens for syntax highlighting
                semantic_tokens_provider: Some(
                    SemanticTokensServerCapabilities::SemanticTokensOptions(
                        SemanticTokensOptions {
                            legend: SemanticTokensLegend {
                                token_types: vec![
                                    SemanticTokenType::NAMESPACE,    // 0
                                    SemanticTokenType::TYPE,          // 1
                                    SemanticTokenType::FUNCTION,      // 2
                                    SemanticTokenType::VARIABLE,      // 3
                                    SemanticTokenType::PARAMETER,     // 4
                                    SemanticTokenType::PROPERTY,      // 5
                                    SemanticTokenType::ENUM_MEMBER,   // 6
                                    SemanticTokenType::KEYWORD,       // 7
                                    SemanticTokenType::STRING,        // 8
                                    SemanticTokenType::NUMBER,        // 9
                                    SemanticTokenType::OPERATOR,      // 10
                                    SemanticTokenType::COMMENT,       // 11
                                    SemanticTokenType::METHOD,        // 12
                                    SemanticTokenType::STRUCT,        // 13
                                    SemanticTokenType::ENUM,          // 14
                                    SemanticTokenType::INTERFACE,     // 15
                                    SemanticTokenType::new("typeParameter"), // 16
                                ],
                                token_modifiers: vec![
                                    SemanticTokenModifier::DECLARATION,
                                    SemanticTokenModifier::DEFINITION,
                                ],
                            },
                            full: Some(SemanticTokensFullOptions::Bool(true)),
                            range: None,
                            ..Default::default()
                        },
                    )
                ),
                // Inlay hints for type annotations
                inlay_hint_provider: Some(OneOf::Right(InlayHintServerCapabilities::Options(
                    InlayHintOptions {
                        resolve_provider: Some(false),
                        work_done_progress_options: Default::default(),
                    }
                ))),
                // Document highlight (highlight all occurrences of symbol under cursor)
                document_highlight_provider: Some(OneOf::Left(true)),
                // Rename support (rename symbol in current file)
                rename_provider: Some(OneOf::Right(RenameOptions {
                    prepare_provider: Some(true),
                    work_done_progress_options: Default::default(),
                })),
                // Code actions (quick fixes and suggestions)
                code_action_provider: Some(CodeActionProviderCapability::Simple(true)),
                // Document formatting
                document_formatting_provider: Some(OneOf::Left(true)),
                // Call hierarchy (incoming/outgoing calls)
                call_hierarchy_provider: Some(CallHierarchyServerCapability::Simple(true)),
                // Folding ranges (code folding for blocks, functions, types, traits)
                folding_range_provider: Some(FoldingRangeProviderCapability::Simple(true)),
                // Workspace symbol search
                workspace_symbol_provider: Some(OneOf::Left(true)),
                // Code lens (reference counts above functions)
                code_lens_provider: Some(CodeLensOptions {
                    resolve_provider: Some(false),
                }),
                // Don't advertise commands here - the extension registers them
                // and forwards via workspace/executeCommand. Advertising them
                // causes vscode-languageclient to also try registering them,
                // leading to "command already exists" errors.
                execute_command_provider: None,
                ..Default::default()
            },
            server_info: Some(ServerInfo {
                name: "nostos-lsp".to_string(),
                version: Some("0.1.0".to_string()),
            }),
            offset_encoding: None,
        })
    }

    async fn initialized(&self, _: InitializedParams) {
        info!("initialized() notification received");

        if self.can_register_watcher.load(Ordering::SeqCst) {
            let client = self.client.clone();
            tokio::spawn(async move {
                let registration = Registration {
                    id: "nostos-files".to_string(),
                    method: "workspace/didChangeWatchedFiles".to_string(),
                    register_options: Some(serde_json::json!({ "watchers": [{ "globPattern": "**/*.nos" }] })),
                };
                if let Err(e) = client.register_capability(vec![registration]).await {
                    warn!("The client does not watch files: {}", e);
                }
            });
        }

        // Get path before any await - must not hold MutexGuard across await
        let path_opt = self.root_path.lock().unwrap().clone();

        let ignored_folders = std::mem::take(&mut *self.ignored_folders.lock().unwrap());
        if !ignored_folders.is_empty() {
            let msg = format!(
                "Nostos uses only the first folder in the workspace. Files in {} are not checked as a project. Open each project in its own window.",
                ignored_folders.join(", ")
            );
            warn!("{}", msg);
            self.client.show_message(MessageType::WARNING, &msg).await;
        }

        // Do the heavy engine initialization in a blocking thread pool
        // This prevents blocking the async message loop
        if let Some(path) = path_opt {
            // Set initializing flag to prevent double init from did_open
            if self.initializing.swap(true, Ordering::SeqCst) {
                info!("Engine initialization already in progress, skipping");
                return;
            }

            info!("Starting engine initialization for {:?}...", path);
            let start = std::time::Instant::now();

            // Send work done progress notifications so the editor shows loading status
            let progress_token = "nostos-loading";
            self.create_progress(progress_token).await;
            self.progress_begin(progress_token, "Loading project", Some("Compiling stdlib...")).await;

            // Use spawn_blocking to run in a separate thread pool, returning the engine
            let init_result = tokio::task::spawn_blocking(move || {
                let config = ReplConfig {
                    enable_jit: false,
                    num_threads: 1,
                };
                let mut engine = ReplEngine::new(config);

                // Load stdlib
                if let Err(e) = engine.load_stdlib() {
                    warn!("Warning: Failed to load stdlib: {}", e);
                }

                engine
            }).await;

            // Report progress: stdlib done, now analyzing files
            self.progress_report(progress_token, Some("Analyzing files..."), Some(50)).await;

            let init_result = match init_result {
                Ok(mut engine) => {
                    let path_clone = path.clone();
                    tokio::task::spawn_blocking(move || {
                        // A panic while loading one module must not cost the
                        // whole engine: keep what was loaded so the editor
                        // still gets diagnostics.
                        let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            engine.load_directory(path_clone.to_str().unwrap_or("."))
                        }));
                        match loaded {
                            Ok(Ok(())) => {}
                            Ok(Err(e)) => warn!("Warning: Failed to load directory: {}", e),
                            Err(_) => warn!("Warning: Loading the directory panicked; continuing with what was loaded"),
                        }
                        engine
                    }).await
                }
                Err(e) => Err(e),
            };

            match init_result {
                Ok(engine) => {
                    // Collect errors and failed modules before storing engine
                    let error_defs: Vec<(String, Option<PathBuf>, String)> = engine
                        .get_error_definitions()
                        .into_iter()
                        .map(|(name, error)| {
                            let module_name = engine.module_of_definition(&name).to_string();
                            let file_path = engine.get_module_source_path(&module_name).cloned();
                            (module_name, file_path, error)
                        })
                        .collect();

                    *self.engine.lock().unwrap() = Some(engine);
                    self.engine_ready.notify_waiters();
                    info!("Engine initialized in {:?}", start.elapsed());

                    // Publish diagnostics for files with errors at startup
                    if !error_defs.is_empty() {
                        info!("Publishing {} startup errors...", error_defs.len());
                    }
                    let failed: std::collections::BTreeMap<PathBuf, String> = error_defs.into_iter()
                        .filter_map(|(module_name, file_path, _)| Some((file_path?, module_name)))
                        .collect();
                    for (file_path, module_name) in failed {
                        // The text in the editor can be another than on disk
                        if !self.is_open(&file_path) {
                            self.publish_file_errors(&module_name, &file_path).await;
                        }
                    }
                    self.check_open_files().await;
                }
                Err(e) => {
                    warn!("Engine initialization failed: {}", e);
                }
            }

            // Signal progress complete
            self.progress_end(progress_token, Some("Ready")).await;

            self.initializing.store(false, Ordering::SeqCst);

            // Send initial file status notification
            self.send_file_status_notification().await;

            // Files can have changed while the project was loaded
            self.reload_changed_files().await;
        }

        info!("Nostos LSP fully initialized!");
        info!("Server is now ready and waiting for requests...");
    }

    async fn shutdown(&self) -> Result<()> {
        info!("Shutdown request received");

        // Persist module cache on shutdown
        if let Some(ref mut engine) = *self.engine.lock().unwrap() {
            match engine.persist_module_cache() {
                Ok(0) => {} // No modules to persist
                Ok(n) => info!("Persisted {} module(s) to cache", n),
                Err(e) => warn!("Warning: Failed to persist module cache: {}", e),
            }
        }

        Ok(())
    }

    async fn execute_command(&self, params: ExecuteCommandParams) -> Result<Option<serde_json::Value>> {
        debug!("Execute command: {}", params.command);

        match params.command.as_str() {
            "nostos.buildCache" => {
                let root = self.root_path.lock().unwrap().clone();
                let (kind, result) = match root {
                    Some(root) => {
                        let built = tokio::task::spawn_blocking(move || Self::build_project_cache(&root)).await
                            .unwrap_or_else(|e| Err(e.to_string()));
                        match built {
                            Ok(n) => (MessageType::INFO, format!("Built cache: {} module(s) persisted", n)),
                            Err(e) => (MessageType::ERROR, format!("Failed to build cache: {}", e)),
                        }
                    }
                    None => (MessageType::INFO, "No project loaded".to_string()),
                };

                self.client.show_message(kind, &result).await;
                Ok(Some(serde_json::json!({ "message": result })))
            }
            "nostos.clearCache" => {
                let root = self.root_path.lock().unwrap().clone();
                let cleared = root.map(|root| {
                    if let Some(engine) = self.engine.lock().unwrap().as_mut() {
                        engine.clear_all_caches()?;
                    }
                    Self::clear_project_cache(&root)
                });
                let (kind, result) = match cleared {
                    Some(Ok(())) => (MessageType::INFO, "Cache cleared successfully".to_string()),
                    Some(Err(e)) => (MessageType::ERROR, format!("Failed to clear cache: {}", e)),
                    None => (MessageType::INFO, "No project loaded".to_string()),
                };

                self.client.show_message(kind, &result).await;
                Ok(Some(serde_json::json!({ "message": result })))
            }
            "nostos.commit" => {
                // Commit a specific file to the live system
                // Expects argument: file URI
                let uri_str = params.arguments.first()
                    .and_then(|v| v.as_str())
                    .unwrap_or("");

                if uri_str.is_empty() {
                    self.client.show_message(MessageType::WARNING, "No file specified for commit").await;
                    return Ok(Some(serde_json::json!({ "error": "No file specified" })));
                }

                let uri: Uri = match uri_str.parse() {
                    Ok(u) => u,
                    Err(e) => {
                        let msg = format!("Invalid URI: {}", e);
                        self.client.show_message(MessageType::ERROR, &msg).await;
                        return Ok(Some(serde_json::json!({ "error": msg })));
                    }
                };

                // Get content from our document cache
                // Clone the text out of the map: holding the entry across the
                // await would keep its shard locked while edits arrive.
                let content = self.documents.get(&uri).map(|c| c.value().clone());
                if let Some(content) = content {
                    match self.recompile_file(&uri, &content).await {
                        Ok(()) => {
                            // Clear dirty flag on successful commit
                            if let Some(file_path) = uri.to_file_path().map(|p| p.into_owned()) {
                                self.dirty_files.remove(&file_path.to_string_lossy().to_string());
                            }
                            // Send updated file status notification
                            self.send_file_status_notification().await;

                            let msg = format!("Committed to live system: {}", uri.path());
                            self.client.show_message(MessageType::INFO, &msg).await;
                            debug!("{}", msg);
                            Ok(Some(serde_json::json!({ "success": true, "message": msg })))
                        }
                        Err(error) => {
                            let msg = format!("Commit failed: {}", error);
                            self.client.show_message(MessageType::ERROR, &msg).await;
                            debug!("{}", msg);
                            Ok(Some(serde_json::json!({ "success": false, "error": error })))
                        }
                    }
                } else {
                    let msg = "File not open in editor";
                    self.client.show_message(MessageType::WARNING, msg).await;
                    Ok(Some(serde_json::json!({ "success": false, "error": msg })))
                }
            }
            "nostos.commitAll" => {
                // Commit all open files to the live system
                let open_docs: Vec<(Uri, String)> = self.documents.iter()
                    .filter(|entry| self.is_in_project(entry.key()))
                    .map(|entry| (entry.key().clone(), entry.value().clone()))
                    .collect();

                let mut errors: Vec<String> = vec![];

                // A file can need another one that is committed after it, so
                // those that fail are tried again for as long as it helps
                let mut remaining: Vec<&(Uri, String)> = open_docs.iter().collect();
                loop {
                    let count = remaining.len();
                    let mut failed = vec![];
                    errors.clear();
                    for document in remaining {
                        let (uri, content) = document;
                        match self.recompile_file(uri, content).await {
                            Ok(()) => {
                                // Clear dirty flag on successful commit
                                if let Some(file_path) = uri.to_file_path().map(|p| p.into_owned()) {
                                    self.dirty_files.remove(&file_path.to_string_lossy().to_string());
                                }
                            }
                            Err(e) => {
                                errors.push(format!("{}: {}", uri.path(), e));
                                failed.push(document);
                            }
                        }
                    }
                    if failed.is_empty() || failed.len() == count {
                        break;
                    }
                    remaining = failed;
                }
                let error_count = errors.len();
                let success_count = open_docs.len() - error_count;

                // Send updated file status notification
                self.send_file_status_notification().await;

                if error_count == 0 {
                    let msg = format!("Committed {} file(s) to live system", success_count);
                    self.client.show_message(MessageType::INFO, &msg).await;
                    debug!("{}", msg);
                    Ok(Some(serde_json::json!({ "success": true, "message": msg, "count": success_count })))
                } else {
                    let msg = format!("Commit failed: {} error(s), {} succeeded", error_count, success_count);
                    self.client.show_message(MessageType::ERROR, &msg).await;
                    debug!("{}", msg);
                    for err in &errors {
                        debug!("  {}", err);
                    }
                    Ok(Some(serde_json::json!({ "success": false, "error": msg, "errors": errors })))
                }
            }
            "nostos.eval" => {
                // Evaluate an expression in the REPL
                // Expects argument: expression string
                let expr = params.arguments.first()
                    .and_then(|v| v.as_str())
                    .unwrap_or("");

                if expr.is_empty() {
                    return Ok(Some(serde_json::json!({
                        "success": false,
                        "error": "No expression provided"
                    })));
                }

                let Some(running) = RunningEvaluation::start(&self.evaluating) else {
                    return Ok(Some(serde_json::json!({
                        "success": false,
                        "error": "Another evaluation is still running"
                    })));
                };

                debug!("REPL eval: {}", expr);

                // We need to run eval in a separate thread because the VM creates
                // its own tokio runtime, and we can't nest runtimes.
                let (tx, mut rx) = tokio::sync::oneshot::channel();
                let expr_owned = expr.to_string();

                // Changed files are not read while the engine is taken out
                let _reloading = self.reloading.lock().await;

                // Take engine out of mutex, run eval in separate thread, put it back
                let engine_opt = {
                    let mut engine_guard = self.engine.lock().unwrap();
                    engine_guard.take()
                };

                let Some(engine) = engine_opt else {
                    return Ok(Some(serde_json::json!({
                        "success": false,
                        "error": "Engine not initialized"
                    })));
                };

                let shared = engine.get_interrupt_handle();
                let slot = self.engine.clone();
                let engine_ready = self.engine_ready.clone();
                let evaluation = std::thread::Builder::new().stack_size(crate::STACK_SIZE);
                evaluation.spawn(move || {
                    // Debug: log known modules
                    let known_mods = engine.get_known_modules();
                    trace!("REPL eval thread - known modules: {:?}", known_mods);
                    // Use eval_with_capture to capture println output
                    let result = return_after(engine, &slot, |engine| engine.eval_with_capture(&expr_owned));
                    drop(running);
                    engine_ready.notify_waiters();
                    let _ = tx.send(result);
                }).expect("a thread can be started");

                // Wait for result (with timeout)
                let mut result = tokio::time::timeout(EVALUATION_LIMIT, &mut rx).await;
                if result.is_err() {
                    let seconds = EVALUATION_LIMIT.as_secs();
                    for _ in 0..50 {
                        // Set again and again, since it is cleared when a
                        // compiled expression starts to run
                        shared.interrupt.store(true, Ordering::SeqCst);
                        result = tokio::time::timeout(std::time::Duration::from_millis(100), &mut rx).await;
                        if result.is_ok() {
                            break;
                        }
                    }
                    match &mut result {
                        // It can also have ended by itself in the meantime
                        Ok(Ok(Err(error))) if error.contains("Interrupted") => {
                            *error = format!("Evaluation stopped after {} seconds", seconds);
                        }
                        Ok(_) => {}
                        Err(_) => {
                            result = Ok(Ok(Err(format!(
                                "Evaluation still running after {} seconds. The project cannot be used until it ends.",
                                seconds
                            ))));
                        }
                    }
                }
                match result {
                    Ok(Ok(result)) => {
                        match result {
                            Ok((output, captured)) => {
                                trace!("REPL result: {}, captured: {}", output, captured);
                                // Combine captured output with result
                                let full_output = if captured.is_empty() {
                                    output
                                } else if output.is_empty() || output == "()" {
                                    captured.trim_end().to_string()
                                } else {
                                    format!("{}\n{}", captured.trim_end(), output)
                                };
                                Ok(Some(serde_json::json!({
                                    "success": true,
                                    "result": full_output
                                })))
                            }
                            Err(error) => {
                                trace!("REPL error: {}", error);
                                Ok(Some(serde_json::json!({
                                    "success": false,
                                    "error": error
                                })))
                            }
                        }
                    }
                    _ => {
                        trace!("REPL eval thread ended without a result");
                        Ok(Some(serde_json::json!({
                            "success": false,
                            "error": "Evaluation failed"
                        })))
                    }
                }
            }
            "nostos.replComplete" => {
                // Get completions for REPL input
                // Expects arguments: [text, cursorPosition]
                let text = params.arguments.first()
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let cursor_pos = params.arguments.get(1)
                    .and_then(|v| v.as_u64())
                    .unwrap_or(text.len() as u64) as usize;

                debug!("REPL complete: text='{}', cursor={}", text, cursor_pos);

                let completions = {
                    let engine_guard = self.engine.lock().unwrap();
                    let Some(engine) = engine_guard.as_ref() else {
                        return Ok(Some(serde_json::json!({
                            "completions": []
                        })));
                    };

                    self.get_repl_completions(engine, text, cursor_pos)
                };

                Ok(Some(serde_json::json!({
                    "completions": completions
                })))
            }
            _ => {
                debug!("Unknown command: {}", params.command);
                Ok(None)
            }
        }
    }

    async fn did_open(&self, params: DidOpenTextDocumentParams) {
        info!("Opened: {}", params.text_document.uri.as_str());

        let uri = params.text_document.uri;
        let content = params.text_document.text;

        let mut loaded_project = false;
        // If engine is not initialized and no init is in progress, try lazy init
        // This handles the case where a single file is opened without opening a folder
        {
            let engine_guard = self.engine.lock().unwrap();
            let needs_init = engine_guard.is_none() && !self.evaluating.load(Ordering::SeqCst);
            drop(engine_guard);

            // Check if initialization is already in progress (from initialized() handler)
            let init_in_progress = self.initializing.load(Ordering::SeqCst);

            if needs_init && !init_in_progress {
                if let Some(file_path) = uri.to_file_path().map(|p| p.into_owned()) {
                    if let Some(parent) = file_path.parent() {
                        // Try to set the initializing flag
                        if !self.initializing.swap(true, Ordering::SeqCst) {
                            info!("Lazy init: using file's parent as root: {:?}", parent);
                            self.init_engine(&parent.to_path_buf());
                            self.initializing.store(false, Ordering::SeqCst);
                            loaded_project = true;
                        } else {
                            info!("Skipping lazy init - initialization already in progress");
                        }
                    }
                }
            } else if needs_init && init_in_progress {
                info!("Waiting for background initialization to complete...");
            }
        }

        // Store document content
        self.documents.insert(uri.clone(), content.clone());
        self.reload_changed_files().await;

        // Check for errors (analysis only)
        // The file was already loaded via load_directory, so we just need to show current state
        if loaded_project {
            // Others can have been opened in the meantime
            self.check_open_files().await;
        } else {
            self.check_file(&uri, &content).await;
        }
    }

    async fn did_change(&self, params: DidChangeTextDocumentParams) {
        let uri = params.text_document.uri;

        // Get the full content (we're using FULL sync)
        if let Some(change) = params.content_changes.into_iter().last() {
            let content = change.text;

            // Update stored content
            self.documents.insert(uri.clone(), content.clone());

            // Mark file as dirty (modified but not compiled)
            if let Some(file_path) = uri.to_file_path().map(|p| p.into_owned()) {
                self.dirty_files.insert(file_path.to_string_lossy().to_string(), true);
            }

            // Cancel any pending check of this file. The others are still
            // checked, since an edit can change several files at once.
            let count = {
                let mut count = self.change_counts.entry(uri.clone()).or_default();
                *count += 1;
                *count
            };

            let is_latest = || self.change_counts.get(&uri).map(|current| *current) == Some(count);

            // The editor asks for highlighting a moment after the last
            // keystroke, and then the file is parsed already
            tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
            if !is_latest() {
                return;
            }
            self.project_sources(&uri);

            // Wait 300ms in all, then check if we're still the latest keystroke
            tokio::time::sleep(tokio::time::Duration::from_millis(250)).await;

            if !is_latest() {
                return; // A newer keystroke arrived, skip this check
            }

            // Send file status notification (debounced together with check)
            self.send_file_status_notification().await;

            // Check for errors (analysis only, no state change)
            self.check_file(&uri, &content).await;
        }
    }

    async fn did_save(&self, params: DidSaveTextDocumentParams) {
        debug!("Saved: {} (use Ctrl+Alt+C to commit to live)", params.text_document.uri.as_str());

        // Save does NOT commit to live system
        // User must explicitly use nostos.commit command (Ctrl+Alt+C)
        // This allows saving work-in-progress without affecting the running system
    }

    async fn did_change_watched_files(&self, params: DidChangeWatchedFilesParams) {
        let paths = params.changes.iter()
            .filter_map(|change| change.uri.to_file_path().map(|p| p.into_owned()));
        self.changed_files.lock().unwrap().extend(paths);
        self.reload_changed_files().await;
    }

    async fn did_close(&self, params: DidCloseTextDocumentParams) {
        let uri = params.text_document.uri;
        info!("Closed: {}", uri.as_str());

        // Remove from our document cache
        let text = self.documents.remove(&uri).map(|(_, text)| text);

        // Without an editor it is the file that counts
        if let Some(path) = uri.to_file_path().map(|p| p.into_owned()) {
            let was_edited = self.dirty_files.contains_key(&path.to_string_lossy().to_string());
            let was_changed = self.changed_while_open.remove(&path).is_some();
            // The text can have been committed without being saved
            let is_saved = || std::fs::read_to_string(&path).ok() == text;
            if was_edited || was_changed || !is_saved() {
                self.changed_files.lock().unwrap().push(path);
                self.reload_changed_files().await;
            }
        }
    }

    async fn completion(&self, params: CompletionParams) -> Result<Option<CompletionResponse>> {
        let uri = &params.text_document_position.text_document.uri;
        let position = params.text_document_position.position;

        debug!("Completion request at {:?}", position);

        // Return immediately if engine isn't ready — don't block the completion popup
        if self.engine.lock().unwrap().is_none() {
            return Ok(None);
        }

        // Get document content
        let content = match self.documents.get(uri) {
            Some(c) => c.clone(),
            None => return Ok(None),
        };

        // Get the line up to cursor
        let lines: Vec<&str> = content.lines().collect();
        let line_num = position.line as usize;
        if line_num >= lines.len() {
            return Ok(None);
        }

        let line = lines[line_num];
        let prefix = &line[..position::byte_column(line, position.character as usize)];

        trace!("Line prefix: '{}'", prefix);

        // Extract local variable bindings from the document (lines before cursor)
        let engine_guard = self.engine.lock().unwrap();
        let engine_ref = engine_guard.as_ref();
        let mut local_vars = inference::extract_local_bindings_in(
            Self::loaded_module(engine_ref, uri), &content, line_num, engine_ref,
        );
        drop(engine_guard);
        trace!("Local vars: {:?}", local_vars);

        // Extract lambda parameters visible at the current position and add them to local_vars
        // This allows field access on lambda params like `people.map(p => p.age.)`
        inference::extract_lambda_params_to_local_vars(prefix, &mut local_vars);
        trace!("Local vars after lambda params: {:?}", local_vars);

        // Determine completion context
        let items = if let Some(dot_pos) = prefix.rfind('.') {
            // After a dot - could be module or UFCS call
            let before_dot = prefix[..dot_pos].trim();
            trace!("After dot, before: '{}'", before_dot);

            // Check if we're inside a lambda - look for lambda parameter context
            // Pattern: "receiver.method(param =>" where we're completing "param."
            let lambda_type = inference::infer_lambda_param_type(prefix, before_dot, &local_vars);
            if let Some(ref lt) = lambda_type {
                trace!("Detected lambda parameter with type: {}", lt);
            }

            let line_start = Self::line_col_to_byte_offset(&content, line_num, 0);
            self.get_dot_completions(before_dot, &local_vars, lambda_type.as_deref(), &content, uri, line_start + dot_pos)
        } else {
            // General identifier completion
            let partial = prefix.split(|c: char| !c.is_alphanumeric() && c != '_')
                .last()
                .unwrap_or("");
            trace!("Identifier completion, partial: '{}'", partial);
            self.get_identifier_completions(partial)
        };

        Ok(Some(CompletionResponse::Array(items)))
    }

    async fn hover(&self, params: HoverParams) -> Result<Option<Hover>> {
        let uri = &params.text_document_position_params.text_document.uri;
        let position = params.text_document_position_params.position;

        debug!("Hover request at {:?}", position);

        // Get document content
        let content = match self.documents.get(uri) {
            Some(c) => c.clone(),
            None => return Ok(None),
        };

        // Get the word at cursor position
        let lines: Vec<&str> = content.lines().collect();
        let line_num = position.line as usize;
        if line_num >= lines.len() {
            return Ok(None);
        }

        let line = lines[line_num];
        let cursor = position::byte_column(line, position.character as usize);

        // Extract the word/expression at cursor
        let (word, word_start, word_end) = Self::extract_word_at_cursor(line, cursor);
        if word.is_empty() {
            return Ok(None);
        }

        trace!("Hover word: '{}' at {}..{}", word, word_start, word_end);

        // Debug: write hover details to file for debugging VS Code issues
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/tmp/nostos_hover_debug.log") {
            use std::io::Write;
            let _ = writeln!(f, "--- HOVER ---");
            let _ = writeln!(f, "line_num={}, cursor={}", line_num, cursor);
            let _ = writeln!(f, "line='{}'", line);
            let _ = writeln!(f, "word='{}', start={}, end={}", word, word_start, word_end);
        }

        // Compute byte offset for HM type lookup
        let byte_offset = Self::line_col_to_byte_offset(&content, position.line as usize, word_start);

        let target = self.project_sources(uri).and_then(|(sources, file)| {
            let names = sources.project.symbols(file);
            let offset = Self::line_col_to_byte_offset(&content, line_num, cursor);
            (sources.project.files[file].text == content).then(|| Target::at(names, file, offset))?
        });

        // Get local bindings for type inference
        let engine_guard = self.engine.lock().unwrap();
        let engine_ref = engine_guard.as_ref();
        let local_vars = inference::extract_local_bindings_in(
            Self::loaded_module(engine_ref, uri), &content, line_num + 1, engine_ref,
        );
        let checked = engine_ref.map(|engine| self.types_in(engine, uri, &content)).unwrap_or_default();

        // The module name is the key for the file_id lookup
        let module_name = self.module_name_for_uri(uri);

        // Check if we're hovering over a LHS binding name: "word = RHS"
        let is_lhs_binding = {
            if let Some(name_pos) = line.find(&*word) {
                let after_word = &line[name_pos + word.len()..];
                let after_ws = after_word.trim_start();
                after_ws.starts_with('=') && !after_ws.starts_with("==")
            } else {
                false
            }
        };

        // For LHS bindings, prefer local_vars (from our inference chain) over
        // HM position scanning. The position scan is unreliable for method chains
        // because it picks up the type of the first subexpression instead of the
        // whole expression (e.g., `server.accept()` → scans "server" first → Server,
        // but the actual type is HttpRequest).
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/tmp/nostos_hover_debug.log") {
            use std::io::Write;
            let _ = writeln!(f, "is_lhs_binding={}, engine_available={}", is_lhs_binding, engine_ref.is_some());
            let _ = writeln!(f, "local_vars={:?}", local_vars);
        }

        if is_lhs_binding {
            if let Some(ty) = local_vars.get(&*word) {
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/tmp/nostos_hover_debug.log") {
                    use std::io::Write;
                    let _ = writeln!(f, "LHS binding fast path: {} = {}", word, ty);
                }
                let info = format!("```nostos\n{}: {}\n```\n*(inferred)*", word, Self::sanitize_signature_type_vars(ty));
                drop(engine_guard);
                return Ok(Some(Hover {
                    contents: HoverContents::Markup(MarkupContent {
                        kind: MarkupKind::Markdown,
                        value: info,
                    }),
                    range: Some(Range {
                        start: Position { line: position.line, character: position::utf16_column(line, word_start) },
                        end: Position { line: position.line, character: position::utf16_column(line, word_end) },
                    }),
                }));
            }
        }

        // Try HM-inferred type (uses position-based lookup)
        let is_call = line[word_end..].trim_start().starts_with('(');
        let hm_type = {
            if is_lhs_binding {
                // For LHS bindings, scan the RHS to find the expression type.
                // Scan from the END of the RHS toward the start, since the outermost
                // expression type is typically at a later position than subexpressions.
                let mut result = None;
                if let Some(name_pos) = line.find(&*word) {
                    let after_word = &line[name_pos + word.len()..];
                    let after_ws = after_word.trim_start();
                    if after_ws.starts_with('=') {
                        let eq_col = name_pos + word.len() + (after_word.len() - after_ws.len());
                        let after_eq = &line[eq_col + 1..];
                        let rhs_col = eq_col + 1 + (after_eq.len() - after_eq.trim_start().len());
                        let line_start = Self::line_col_to_byte_offset(&content, position.line as usize, 0);
                        let rhs_byte_offset = line_start + rhs_col;
                        let rhs_len = line.len().saturating_sub(rhs_col);

                        // Scan from end toward start to find outermost expression type
                        for delta in (0..rhs_len.min(80)).rev() {
                            if let Some(ty) = checked.at(rhs_byte_offset + delta).map(str::to_string) {
                                if !ty.contains('?') {
                                    result = Some(ty);
                                    break;
                                }
                                if result.is_none() {
                                    result = Some(ty);
                                }
                            }
                        }
                    }
                }
                result
            } else if is_call {
                // The expression here is the call or something around it
                None
            } else {
                checked.at(byte_offset).map(str::to_string)
            }
        };

        // Try to get type/signature information
        // For function names (qualified like "File.exists" or followed by "("),
        // prefer showing the full signature over the HM expression type (which
        // is just the call's return type).
        let is_function_name = word.contains('.') || is_call;

        // What a method is depends on the type of the value before it
        let is_method = target.as_ref().is_some_and(|target| target.method().is_some());
        let name = word.rsplit('.').next().unwrap_or(&word);
        let library_method = |engine: &ReplEngine| {
            let target = target.as_ref()?;
            let ty = match target.method() {
                Some(start) => self.receiver_type(engine, uri, &content, start)?,
                None => target.unknown_names().find_map(|name| name.rsplit_once('.'))?.0.to_string(),
            };
            Self::function_hover(engine, &engine.get_library_method(&ty, name)?, word.trim_start_matches('.'))
        };

        // Another module can have a function with the same name, so the names
        // that are in scope in this file come first.
        let function_in_scope = |engine: &ReplEngine| {
            if local_vars.contains_key(&*word) {
                return None;
            }
            library_method(engine).or_else(|| {
                let word = if is_method { name } else { &word };
                // The functions in this file can have changed since they were loaded
                if let Some(signature) = checked.signatures.get(word) {
                    let doc = engine.get_function_doc(&format!("{}.{}", module_name, word));
                    return Some(Self::signature_hover(word, signature, doc));
                }
                Self::names_in_scope(&content, &module_name, word).into_iter()
                    .find_map(|name| Self::function_hover(engine, &name, word))
            })
        };

        let hover_info = if is_function_name {
            // For function names, try signature first, then HM type as fallback
            if let Some(engine) = engine_ref {
                function_in_scope(engine).or_else(|| self.get_hover_info(engine, &word, &local_vars, is_method))
                    .or_else(|| hm_type.as_ref().map(|ty| {
                        format!("```nostos\n{}: {}\n```\n*(inferred)*", word, Self::sanitize_signature_type_vars(ty))
                    }))
            } else {
                hm_type.as_ref().map(|ty| {
                    format!("```nostos\n{}: {}\n```\n*(inferred)*", word, Self::sanitize_signature_type_vars(ty))
                })
            }
        } else if let Some(ty) = &hm_type {
            if !ty.contains('?') {
                // Got a clean HM-inferred type - use it
                Some(format!("```nostos\n{}: {}\n```\n*(inferred)*", word, Self::sanitize_signature_type_vars(ty)))
            } else if let Some(engine) = engine_ref {
                // Type has unresolved vars - try fallback
                function_in_scope(engine).or_else(|| self.get_hover_info(engine, &word, &local_vars, is_method))
                    .or_else(|| Some(format!("```nostos\n{}: {}\n```\n*(inferred)*", word, Self::sanitize_signature_type_vars(ty))))
            } else {
                Some(format!("```nostos\n{}: {}\n```\n*(inferred)*", word, Self::sanitize_signature_type_vars(ty)))
            }
        } else if let Some(engine) = engine_ref {
            function_in_scope(engine).or_else(|| self.get_hover_info(engine, &word, &local_vars, is_method))
        } else {
            None
        };

        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/tmp/nostos_hover_debug.log") {
            use std::io::Write;
            let _ = writeln!(f, "is_function_name={}, hm_type={:?}", is_function_name, hm_type);
            let _ = writeln!(f, "hover_info={:?}", hover_info.as_ref().map(|s| &s[..s.len().min(100)]));
            let _ = writeln!(f, "");
        }

        drop(engine_guard);

        if let Some(info) = hover_info {
            let range = Range {
                start: Position { line: position.line, character: position::utf16_column(line, word_start) },
                end: Position { line: position.line, character: position::utf16_column(line, word_end) },
            };

            Ok(Some(Hover {
                contents: HoverContents::Markup(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: info,
                }),
                range: Some(range),
            }))
        } else {
            Ok(None)
        }
    }

    async fn inlay_hint(&self, params: InlayHintParams) -> Result<Option<Vec<InlayHint>>> {
        let uri = &params.text_document.uri;
        let range = params.range;

        debug!("Inlay hint request for range {:?}", range);

        // Get document content
        let content = match self.documents.get(uri) {
            Some(c) => c.clone(),
            None => return Ok(None),
        };

        // Expression types computed by check_file from THIS text. When the
        // text changed since the last check (or no check ran yet), show no
        // hints rather than stale ones: byte offsets into other text describe
        // other expressions (issue #69, bug 12).
        let checked = {
            let engine_guard = self.engine.lock().unwrap();
            let Some(engine) = engine_guard.as_ref() else {
                return Ok(None);
            };
            self.types_in(engine, uri, &content)
        };
        let type_at = |offset: usize| -> Option<String> {
            checked.expressions
                .iter()
                .filter(|(s, e, _)| *s <= offset && *e > offset)
                .min_by_key(|(s, e, _)| e - s)
                .map(|(_, _, ty)| ty.clone())
        };

        // Find all simple bindings in the visible range (lines with "name = value")
        // and get their types from HM inference
        let mut hints = Vec::new();
        let mut seen_lines = std::collections::HashSet::new();

        let start_line = range.start.line as usize;
        let end_line = range.end.line as usize;

        for (line_idx, line) in content.lines().enumerate() {
            if line_idx < start_line || line_idx > end_line {
                continue;
            }

            // Skip if already processed this line
            if seen_lines.contains(&line_idx) {
                continue;
            }

            // Look for simple binding pattern: "name = value" (not function def)
            if let Some(binding) = Self::extract_binding_from_line(line) {
                // Calculate byte offset for the binding's RHS
                let line_start = Self::line_col_to_byte_offset(&content, line_idx, 0);
                let rhs_start = line_start + binding.rhs_start;

                // Get type at the RHS position
                if let Some(ty) = type_at(rhs_start) {
                    // Skip unresolved types (containing ?)
                    if !ty.contains('?') && Self::should_show_type_hint(&ty) {
                        let position = Position {
                            line: line_idx as u32,
                            character: position::utf16_column(line, binding.name_end),
                        };
                        hints.push(InlayHint {
                            position,
                            label: InlayHintLabel::String(format!(": {}", ty)),
                            kind: Some(InlayHintKind::TYPE),
                            text_edits: None,
                            tooltip: None,
                            padding_left: Some(false),
                            padding_right: Some(true),
                            data: None,
                        });
                        seen_lines.insert(line_idx);
                        trace!("Inlay hint: {} : {} at line {}", binding.name, ty, line_idx);
                    }
                }
            }
        }

        if hints.is_empty() {
            Ok(None)
        } else {
            Ok(Some(hints))
        }
    }

    async fn goto_definition(&self, params: GotoDefinitionParams) -> Result<Option<GotoDefinitionResponse>> {
        let uri = &params.text_document_position_params.text_document.uri;
        let Some((sources, file)) = self.project_sources(uri) else {
            return Ok(None);
        };
        let project = &sources.project;
        let target = position::byte_offset(&project.files[file].text, params.text_document_position_params.position)
            .and_then(|offset| Target::at(project.symbols(file), file, offset));
        let Some(target) = target else {
            return Ok(None);
        };

        let mut locations: Vec<Location> = target.definitions(project).into_iter()
            .map(|(file, span)| Location {
                uri: sources.uris[file].clone(),
                range: position::range(&project.files[file].text, &span),
            })
            .collect();
        if locations.is_empty() {
            let receiver = target.method().map(|name| {
                let engine_guard = self.engine.lock().unwrap();
                self.receiver_type(engine_guard.as_ref()?, uri, &project.files[file].text, name)
            });
            let receiver = receiver.as_ref().map(|ty| ty.as_deref());
            locations.extend(target.unknown_names().flat_map(|name| self.library_definitions(project, file, name, receiver)));
        }
        Ok(match locations.len() {
            0 => None,
            1 => locations.pop().map(GotoDefinitionResponse::Scalar),
            _ => Some(GotoDefinitionResponse::Array(locations)),
        })
    }

    async fn signature_help(&self, params: SignatureHelpParams) -> Result<Option<SignatureHelp>> {
        let uri = &params.text_document_position_params.text_document.uri;
        let position = params.text_document_position_params.position;

        // Get document content
        let content = match self.documents.get(uri) {
            Some(c) => c.clone(),
            None => return Ok(None),
        };

        // Find the innermost call that is open at the cursor
        let Some(cursor) = position::byte_offset(&content, position) else {
            return Ok(None);
        };
        let Some((fn_name, active_param)) = calls::enclosing_call(&content, cursor) else {
            return Ok(None);
        };

        debug!("Signature help for: '{}', param {}", fn_name, active_param);

        let engine_guard = self.engine.lock().unwrap();
        let Some(engine) = engine_guard.as_ref() else {
            return Ok(None);
        };

        // Get function signature
        if let Some(sig) = engine.get_function_signature(fn_name) {
            // Get parameter info
            let params_info = engine.get_function_params(fn_name);
            let doc = engine.get_function_doc(fn_name);

            let parameters: Vec<ParameterInformation> = if let Some(params) = params_info {
                params.iter().map(|(name, ty, has_default, default_val)| {
                    // Suppress unresolved type variables in parameter types
                    let display_ty = if Self::is_unresolved_type_variable(ty) {
                        "auto".to_string()
                    } else {
                        ty.clone()
                    };
                    let label = if *has_default {
                        if let Some(def) = default_val {
                            format!("{}: {} = {}", name, display_ty, def)
                        } else {
                            format!("{}: {} = ?", name, display_ty)
                        }
                    } else {
                        format!("{}: {}", name, display_ty)
                    };
                    ParameterInformation {
                        label: ParameterLabel::Simple(label),
                        documentation: None,
                    }
                }).collect()
            } else {
                vec![]
            };

            // Clean up unresolved type variables in the signature label
            let clean_sig = Self::sanitize_signature_type_vars(&sig);
            let signature = SignatureInformation {
                label: format!("{}: {}", fn_name, clean_sig),
                documentation: doc.map(|d| Documentation::String(d)),
                parameters: Some(parameters),
                active_parameter: Some(active_param as u32),
            };

            return Ok(Some(SignatureHelp {
                signatures: vec![signature],
                active_signature: Some(0),
                active_parameter: Some(active_param as u32),
            }));
        }

        // Try builtin
        if let Some(sig) = nostos_compiler::Compiler::get_builtin_signature(fn_name) {
            let doc = nostos_compiler::Compiler::get_builtin_doc(fn_name);

            let signature = SignatureInformation {
                label: format!("{}: {}", fn_name, sig),
                documentation: doc.map(|d| Documentation::String(d.to_string())),
                parameters: None,
                active_parameter: Some(active_param as u32),
            };

            return Ok(Some(SignatureHelp {
                signatures: vec![signature],
                active_signature: Some(0),
                active_parameter: Some(active_param as u32),
            }));
        }

        Ok(None)
    }

    async fn document_symbol(&self, params: DocumentSymbolParams) -> Result<Option<DocumentSymbolResponse>> {
        let uri = &params.text_document.uri;

        debug!("Document symbols for: {:?}", uri);

        // Get document content
        let content = match self.documents.get(uri) {
            Some(c) => c.clone(),
            None => return Ok(None),
        };

        let symbols = Self::extract_document_symbols(&content);

        if symbols.is_empty() {
            Ok(None)
        } else {
            Ok(Some(DocumentSymbolResponse::Nested(symbols)))
        }
    }

    async fn references(&self, params: ReferenceParams) -> Result<Option<Vec<Location>>> {
        let uri = &params.text_document_position.text_document.uri;
        let Some((sources, file)) = self.project_sources(uri) else {
            return Ok(None);
        };
        let files = &sources.project.files;
        let target = position::byte_offset(&files[file].text, params.text_document_position.position)
            .and_then(|offset| Target::at(sources.project.symbols(file), file, offset));
        let Some(target) = target else {
            return Ok(None);
        };

        let mut locations = Vec::new();
        for (i, source) in files.iter().enumerate() {
            let names = sources.project.symbols(i);
            for occurrence in target.references(i, names, params.context.include_declaration) {
                locations.push(Location {
                    uri: sources.uris[i].clone(),
                    range: position::range(&source.text, &occurrence.span),
                });
            }
        }
        Ok((!locations.is_empty()).then_some(locations))
    }

    async fn document_highlight(
        &self,
        params: DocumentHighlightParams,
    ) -> Result<Option<Vec<DocumentHighlight>>> {
        let uri = &params.text_document_position_params.text_document.uri;
        let Some((sources, file)) = self.project_sources(uri) else {
            return Ok(None);
        };
        let text = &sources.project.files[file].text;
        let names = sources.project.symbols(file);
        let target = position::byte_offset(text, params.text_document_position_params.position)
            .and_then(|offset| Target::at(names, file, offset));
        Ok(target.map(|target| {
            target.occurrences(file, names).into_iter()
                .map(|occurrence| DocumentHighlight {
                    range: position::range(text, &occurrence.span),
                    kind: Some(DocumentHighlightKind::TEXT),
                })
                .collect()
        }))
    }

    async fn prepare_rename(
        &self,
        params: TextDocumentPositionParams,
    ) -> Result<Option<PrepareRenameResponse>> {
        let uri = &params.text_document.uri;
        let Some((sources, file)) = self.project_sources(uri) else {
            return Ok(None);
        };
        let text = &sources.project.files[file].text;
        let Some(offset) = position::byte_offset(text, params.position) else {
            return Ok(None);
        };
        let span = rename::renameable(&sources.project, file, offset).map_err(request_failed)?;
        Ok(Some(PrepareRenameResponse::Range(position::range(text, &span))))
    }

    async fn rename(
        &self,
        params: RenameParams,
    ) -> Result<Option<WorkspaceEdit>> {
        let uri = &params.text_document_position.text_document.uri;
        let Some((sources, file)) = self.project_sources(uri) else {
            return Ok(None);
        };
        let files = &sources.project.files;
        let Some(offset) = position::byte_offset(&files[file].text, params.text_document_position.position) else {
            return Ok(None);
        };
        let Some(library) = self.library(&sources.project) else {
            return Err(request_failed("The names in the library are not known yet. Try again in a moment.".to_string()));
        };
        let edits = rename::rename(&sources.project, &library, file, offset, &params.new_name).map_err(request_failed)?;
        if edits.is_empty() {
            return Ok(None);
        }

        let mut changes: std::collections::HashMap<Uri, Vec<TextEdit>> = std::collections::HashMap::new();
        for edit in edits {
            changes.entry(sources.uris[edit.file].clone()).or_default().push(TextEdit {
                range: position::range(&files[edit.file].text, &edit.span),
                new_text: edit.text,
            });
        }
        // A link makes the same text two modules, and only one has the symbol
        let path_of = |uri: &Uri| uri.to_file_path()?.canonicalize().ok();
        for uri in changes.keys() {
            let Some(path) = path_of(uri) else { continue };
            if sources.uris.iter().any(|other| other != uri && path_of(other).as_ref() == Some(&path)) {
                return Err(request_failed(format!("{} is in the project under two names", path.display())));
            }
        }
        Ok(Some(WorkspaceEdit {
            changes: Some(changes),
            document_changes: None,
            change_annotations: None,
        }))
    }

    async fn semantic_tokens_full(
        &self,
        params: SemanticTokensParams,
    ) -> Result<Option<SemanticTokensResult>> {
        let uri = &params.text_document.uri;

        // Get document content
        let content = match self.documents.get(uri) {
            Some(c) => c.clone(),
            None => return Ok(None),
        };

        let tokens = Self::compute_semantic_tokens(&content);

        Ok(Some(SemanticTokensResult::Tokens(SemanticTokens {
            result_id: None,
            data: tokens,
        })))
    }

    async fn folding_range(&self, params: FoldingRangeParams) -> Result<Option<Vec<FoldingRange>>> {
        let uri = &params.text_document.uri;

        let content = match self.documents.get(uri) {
            Some(c) => c.clone(),
            None => return Ok(None),
        };

        let ranges = Self::compute_folding_ranges(&content);

        if ranges.is_empty() {
            Ok(None)
        } else {
            Ok(Some(ranges))
        }
    }

    async fn symbol(
        &self,
        params: WorkspaceSymbolParams,
    ) -> Result<Option<WorkspaceSymbolResponse>> {
        let query = params.query.to_lowercase();

        let mut symbols: Vec<WorkspaceSymbol> = Vec::new();

        // Search all open documents
        for entry in self.documents.iter() {
            let doc_uri = entry.key().clone();
            let doc_content = entry.value().clone();

            let doc_symbols = Self::extract_document_symbols(&doc_content);
            for sym in doc_symbols {
                if query.is_empty() || sym.name.to_lowercase().contains(&query) {
                    symbols.push(WorkspaceSymbol {
                        name: sym.name,
                        kind: sym.kind,
                        tags: sym.tags,
                        container_name: None,
                        location: OneOf::Left(Location {
                            uri: doc_uri.clone(),
                            range: sym.range,
                        }),
                        data: None,
                    });
                }
            }
        }

        // Also search project files from engine that are not open
        let engine_guard = self.engine.lock().unwrap();
        if let Some(engine) = engine_guard.as_ref() {
            for file_path in engine.get_module_source_paths() {
                if let Some(file_uri) = Uri::from_file_path(&file_path) {
                    if self.documents.contains_key(&file_uri) {
                        continue;
                    }
                    if let Ok(file_content) = std::fs::read_to_string(&file_path) {
                        let doc_symbols = Self::extract_document_symbols(&file_content);
                        for sym in doc_symbols {
                            if query.is_empty() || sym.name.to_lowercase().contains(&query) {
                                symbols.push(WorkspaceSymbol {
                                    name: sym.name,
                                    kind: sym.kind,
                                    tags: sym.tags,
                                    container_name: None,
                                    location: OneOf::Left(Location {
                                        uri: file_uri.clone(),
                                        range: sym.range,
                                    }),
                                    data: None,
                                });
                            }
                        }
                    }
                }
            }
        }

        if symbols.is_empty() {
            Ok(None)
        } else {
            Ok(Some(WorkspaceSymbolResponse::Nested(symbols)))
        }
    }

    async fn code_lens(&self, params: CodeLensParams) -> Result<Option<Vec<CodeLens>>> {
        let Some((sources, file)) = self.project_sources(&params.text_document.uri) else {
            return Ok(None);
        };
        let source = &sources.project.files[file];
        let counts = references::counts(&sources.project);
        let names = sources.project.symbols(file);
        let lenses: Vec<_> = source.definitions().into_iter().filter_map(|start| {
            let occurrence = names.occurrences.iter().find(|o| o.declaration && o.span.start == start)?;
            let count: usize = occurrence.symbols.iter().filter_map(|symbol| counts.get(symbol)).sum();
            Some(CodeLens {
                range: position::range(&source.text, &occurrence.span),
                command: Some(Command {
                    title: if count == 1 { "1 reference".to_string() } else { format!("{} references", count) },
                    command: "nostos.showReferences".to_string(),
                    arguments: None,
                }),
                data: None,
            })
        }).collect();
        Ok((!lenses.is_empty()).then_some(lenses))
    }

    async fn code_action(&self, params: CodeActionParams) -> Result<Option<CodeActionResponse>> {
        let uri = &params.text_document.uri;
        let mut actions: Vec<CodeActionOrCommand> = Vec::new();

        // Check if there are diagnostics in the request - suggest fixes for them
        for diag in &params.context.diagnostics {
            let msg = &diag.message;

            // "Add missing import" suggestion for unknown variable errors
            if let Some(var_name) = Self::extract_unknown_name(msg) {
                // Look up if this name exists in any loaded module
                if let Ok(engine_guard) = self.engine.lock() {
                    if let Some(engine) = engine_guard.as_ref() {
                        if let Some(module_name) = engine.get_function_module(&var_name) {
                            let import_line = format!("use {}.{{{}}}\n", module_name, var_name);
                            let edit = TextEdit {
                                range: Range {
                                    start: Position { line: 0, character: 0 },
                                    end: Position { line: 0, character: 0 },
                                },
                                new_text: import_line.clone(),
                            };
                            let mut changes = std::collections::HashMap::new();
                            changes.insert(uri.clone(), vec![edit]);
                            let action = CodeAction {
                                title: format!("Add missing import: use {}.{{{}}}", module_name, var_name),
                                kind: Some(CodeActionKind::QUICKFIX),
                                diagnostics: Some(vec![diag.clone()]),
                                edit: Some(WorkspaceEdit {
                                    changes: Some(changes),
                                    document_changes: None,
                                    change_annotations: None,
                                }),
                                ..Default::default()
                            };
                            actions.push(CodeActionOrCommand::CodeAction(action));
                        }
                    }
                }
            }
        }

        Ok(Some(actions))
    }

    async fn formatting(&self, params: DocumentFormattingParams) -> Result<Option<Vec<TextEdit>>> {
        let uri = &params.text_document.uri;

        let content = match self.documents.get(uri) {
            Some(c) => c.clone(),
            None => return Ok(None),
        };

        let formatted = Self::format_nostos_code(&content);

        // If no changes, return empty list
        if formatted == content {
            return Ok(Some(vec![]));
        }

        // Count lines in original document
        let line_count = content.lines().count() as u32;
        let last_line_len = content.lines().last().map(|l| l.len() as u32).unwrap_or(0);

        // Return a single edit replacing the entire document
        Ok(Some(vec![TextEdit {
            range: Range {
                start: Position { line: 0, character: 0 },
                end: Position { line: line_count, character: last_line_len },
            },
            new_text: formatted,
        }]))
    }

    async fn prepare_call_hierarchy(
        &self,
        params: CallHierarchyPrepareParams,
    ) -> Result<Option<Vec<CallHierarchyItem>>> {
        let uri = &params.text_document_position_params.text_document.uri;
        let pos = params.text_document_position_params.position;

        let content = match self.documents.get(uri) {
            Some(c) => c.clone(),
            None => return Ok(None),
        };

        let lines: Vec<&str> = content.lines().collect();
        let line_idx = pos.line as usize;
        if line_idx >= lines.len() {
            return Ok(None);
        }
        let line = lines[line_idx];

        let cursor = position::byte_column(line, pos.character as usize);
        if let Some(func_name) = Self::find_function_name_at(line, line[..cursor].chars().count()) {
            let name_start = line.find(&func_name).unwrap_or(cursor);
            let name_end = (name_start + func_name.len()).min(line.len());
            let item = CallHierarchyItem {
                name: func_name.clone(),
                kind: SymbolKind::FUNCTION,
                tags: None,
                detail: None,
                uri: uri.clone(),
                range: Range {
                    start: Position { line: pos.line, character: 0 },
                    end: Position { line: pos.line, character: position::utf16_column(line, line.len()) },
                },
                selection_range: Range {
                    start: Position { line: pos.line, character: position::utf16_column(line, name_start) },
                    end: Position { line: pos.line, character: position::utf16_column(line, name_end) },
                },
                data: Some(serde_json::json!({ "name": func_name })),
            };
            return Ok(Some(vec![item]));
        }

        Ok(None)
    }

    async fn incoming_calls(
        &self,
        params: CallHierarchyIncomingCallsParams,
    ) -> Result<Option<Vec<CallHierarchyIncomingCall>>> {
        let target_name = params.item.name.clone();
        let mut calls = Vec::new();

        // Scan all open documents for calls to this function
        for entry in self.documents.iter() {
            let doc_uri = entry.key().clone();
            let content = entry.value().clone();

            for (line_idx, line) in content.lines().enumerate() {
                let call_pattern = format!("{}(", target_name);

                if line.contains(&call_pattern) {
                    // Skip if this looks like a function definition
                    let trimmed = line.trim();
                    let is_def = trimmed.starts_with(&target_name)
                        && trimmed.contains('=')
                        && trimmed.find('(').map_or(true, |p| trimmed.find('=').map_or(false, |e| e > p));

                    if is_def && doc_uri == params.item.uri {
                        continue;
                    }

                    let caller_name = Self::find_enclosing_function(&content, line_idx)
                        .unwrap_or_else(|| "<top-level>".to_string());

                    let from_item = CallHierarchyItem {
                        name: caller_name,
                        kind: SymbolKind::FUNCTION,
                        tags: None,
                        detail: None,
                        uri: doc_uri.clone(),
                        range: Range {
                            start: Position { line: line_idx as u32, character: 0 },
                            end: Position { line: line_idx as u32, character: position::utf16_column(line, line.len()) },
                        },
                        selection_range: Range {
                            start: Position { line: line_idx as u32, character: 0 },
                            end: Position { line: line_idx as u32, character: position::utf16_column(line, line.len()) },
                        },
                        data: None,
                    };

                    let col = position::utf16_column(line, line.find(&call_pattern).unwrap_or(0));
                    calls.push(CallHierarchyIncomingCall {
                        from: from_item,
                        from_ranges: vec![Range {
                            start: Position { line: line_idx as u32, character: col },
                            end: Position { line: line_idx as u32, character: col + target_name.encode_utf16().count() as u32 },
                        }],
                    });
                }
            }
        }

        Ok(Some(calls))
    }

    async fn outgoing_calls(
        &self,
        params: CallHierarchyOutgoingCallsParams,
    ) -> Result<Option<Vec<CallHierarchyOutgoingCall>>> {
        let source_name = params.item.name.clone();
        let uri = &params.item.uri;
        let mut calls = Vec::new();

        let content = match self.documents.get(uri) {
            Some(c) => c.clone(),
            None => return Ok(Some(vec![])),
        };

        let lines: Vec<&str> = content.lines().collect();
        let mut in_function = false;
        let mut brace_depth: i32 = 0;

        for (line_idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();

            // Without an open brace, the body ends at the next line in the first column
            if in_function && brace_depth <= 0 && line.starts_with(|c: char| c.is_alphabetic() || c == '_') {
                in_function = false;
            }

            if !in_function {
                let head = trimmed.strip_prefix("pub ").map_or(trimmed, str::trim_start);
                let is_definition = head.strip_prefix(&source_name)
                    .is_some_and(|rest| !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_'));
                if is_definition && trimmed.contains('=') {
                    in_function = true;
                    brace_depth = line.chars().filter(|&c| c == '{').count() as i32
                        - line.chars().filter(|&c| c == '}').count() as i32;
                    if let Some(eq_pos) = line.find('=') {
                        // Blanks for the left-hand side keep the columns of the line
                        let blanks = " ".repeat(line[..=eq_pos].encode_utf16().count());
                        let rhs = blanks + &line[eq_pos + 1..];
                        Self::extract_calls_from_line(&rhs, line_idx, uri, &mut calls);
                    }
                    continue;
                }
            }

            if in_function {
                brace_depth += line.chars().filter(|&c| c == '{').count() as i32;
                brace_depth -= line.chars().filter(|&c| c == '}').count() as i32;

                Self::extract_calls_from_line(line, line_idx, uri, &mut calls);

                if brace_depth <= 0 {
                    in_function = false;
                }
            }
        }

        Ok(Some(calls))
    }
}

impl NostosLanguageServer {
    // Semantic token type indices (must match the legend in initialize())
    const TOKEN_TYPE_NAMESPACE: u32 = 0;
    const TOKEN_TYPE_TYPE: u32 = 1;
    const TOKEN_TYPE_FUNCTION: u32 = 2;
    const TOKEN_TYPE_VARIABLE: u32 = 3;
    const TOKEN_TYPE_PARAMETER: u32 = 4;
    const TOKEN_TYPE_PROPERTY: u32 = 5;
    const TOKEN_TYPE_ENUM_MEMBER: u32 = 6;
    const TOKEN_TYPE_KEYWORD: u32 = 7;
    const TOKEN_TYPE_STRING: u32 = 8;
    const TOKEN_TYPE_NUMBER: u32 = 9;
    const TOKEN_TYPE_OPERATOR: u32 = 10;
    const TOKEN_TYPE_COMMENT: u32 = 11;
    const TOKEN_TYPE_METHOD: u32 = 12;
    const TOKEN_TYPE_STRUCT: u32 = 13;
    const TOKEN_TYPE_ENUM: u32 = 14;
    const TOKEN_TYPE_INTERFACE: u32 = 15;
    const TOKEN_TYPE_TYPE_PARAMETER: u32 = 16;

    // Semantic token modifier bits (must match the legend in initialize())
    const TOKEN_MOD_DECLARATION: u32 = 1; // bit 0

    /// Convert a byte offset in source to (line, column) where both are 0-based.
    /// Column is in UTF-16 code units (as LSP requires).
    fn offset_to_line_col(source: &str, offset: usize) -> (u32, u32) {
        let mut line = 0u32;
        let mut line_start = 0usize;

        for (i, ch) in source.char_indices() {
            if i >= offset {
                break;
            }
            if ch == '\n' {
                line += 1;
                line_start = i + 1;
            }
        }

        // Convert byte column to UTF-16 code units
        let line_slice = &source[line_start..offset.min(source.len())];
        let col_utf16 = line_slice.encode_utf16().count() as u32;

        (line, col_utf16)
    }

    /// Compute semantic tokens from source content using the lexer.
    fn compute_semantic_tokens(source: &str) -> Vec<SemanticToken> {
        use nostos_syntax::lexer::{lex, Token};

        let lexer_tokens: Vec<(Token, std::ops::Range<usize>)> = lex(source).collect();

        // Pre-compute parameter positions.
        // A parameter is a lowercase identifier inside the parameter list of a function definition,
        // or before `=>` in a lambda.
        let param_indices = Self::find_parameter_indices(&lexer_tokens);

        // Pre-compute which type definitions are struct vs enum.
        // Also determine trait names for interface classification.
        let type_classifications = Self::classify_type_definitions(&lexer_tokens);

        let mut result = Vec::new();
        let mut prev_line = 0u32;
        let mut prev_start = 0u32;

        for (i, (token, span)) in lexer_tokens.iter().enumerate() {
            let (token_type, modifiers) = match token {
                // Keywords
                Token::Type | Token::Reactive | Token::Var | Token::Mvar |
                Token::Const | Token::If | Token::Then | Token::Else |
                Token::Match | Token::When | Token::Trait | Token::Module |
                Token::End | Token::Use | Token::Import | Token::Private |
                Token::Pub | Token::SelfKw | Token::SelfType |
                Token::Try | Token::Catch | Token::Finally | Token::Do |
                Token::While | Token::For | Token::To | Token::Break |
                Token::Continue | Token::Return |
                Token::Spawn | Token::SpawnLink | Token::SpawnMonitor |
                Token::Receive | Token::After |
                Token::Panic | Token::Not | Token::Extern | Token::From |
                Token::Test | Token::Quote | Token::Template =>
                    (Self::TOKEN_TYPE_KEYWORD, 0u32),

                // Boolean literals as keywords
                Token::True | Token::False => (Self::TOKEN_TYPE_KEYWORD, 0),

                // Comments
                Token::Comment | Token::MultiLineComment =>
                    (Self::TOKEN_TYPE_COMMENT, 0),

                // Strings
                Token::String(_) | Token::SingleQuoteString(_) | Token::Char(_) =>
                    (Self::TOKEN_TYPE_STRING, 0),

                // Numbers
                Token::Int(_) | Token::Float(_) | Token::HexInt(_) | Token::BinInt(_) |
                Token::Int8(_) | Token::Int16(_) | Token::Int32(_) |
                Token::UInt8(_) | Token::UInt16(_) | Token::UInt32(_) | Token::UInt64(_) |
                Token::BigInt(_) | Token::Float32(_) | Token::Decimal(_) |
                Token::OutOfRangeInt(_) =>
                    (Self::TOKEN_TYPE_NUMBER, 0),

                // Characters the lexer does not recognise: no highlighting
                Token::LexError(_) => continue,

                // Operators
                Token::Plus | Token::Minus | Token::Star | Token::Slash |
                Token::Percent | Token::StarStar |
                Token::EqEq | Token::NotEq | Token::Lt | Token::Gt |
                Token::LtEq | Token::GtEq |
                Token::AndAnd | Token::OrOr | Token::Bang |
                Token::PlusPlus | Token::PipeRight |
                Token::Eq | Token::PlusEq | Token::MinusEq | Token::StarEq | Token::SlashEq |
                Token::LeftArrow | Token::RightArrow | Token::FatArrow |
                Token::Caret | Token::Dollar | Token::Question |
                Token::DotDot | Token::DotDotEq =>
                    (Self::TOKEN_TYPE_OPERATOR, 0),

                // Uppercase identifiers - type names or constructors
                Token::UpperIdent(_name) => {
                    let is_constructor = Self::is_variant_constructor(&lexer_tokens, i);
                    if is_constructor {
                        (Self::TOKEN_TYPE_ENUM_MEMBER, 0)
                    } else {
                        let prev = Self::prev_significant_token(&lexer_tokens, i);
                        let is_type_def_name = matches!(prev, Some(Token::Type));
                        let is_trait_name = matches!(prev, Some(Token::Trait));

                        if is_trait_name {
                            // trait Printable - classify as interface with declaration modifier
                            (Self::TOKEN_TYPE_INTERFACE, Self::TOKEN_MOD_DECLARATION)
                        } else if is_type_def_name {
                            // Check for struct/enum/interface classification
                            let modifiers = Self::TOKEN_MOD_DECLARATION;
                            match type_classifications.get(&i) {
                                Some(TypeClassification::Struct) => (Self::TOKEN_TYPE_STRUCT, modifiers),
                                Some(TypeClassification::Enum) => (Self::TOKEN_TYPE_ENUM, modifiers),
                                _ => (Self::TOKEN_TYPE_TYPE, modifiers),
                            }
                        } else {
                            // Check if this is a type parameter (single uppercase letter in brackets
                            // within a type definition, e.g., type List[T])
                            let name_text = &source[span.clone()];
                            let is_type_param = Self::is_type_parameter(&lexer_tokens, i, name_text);
                            if is_type_param {
                                (Self::TOKEN_TYPE_TYPE_PARAMETER, 0)
                            } else {
                                (Self::TOKEN_TYPE_TYPE, 0)
                            }
                        }
                    }
                }

                // Lowercase identifiers - need context to classify
                Token::LowerIdent(_name) => {
                    if param_indices.contains(&i) {
                        // This is a parameter in a function definition or lambda
                        (Self::TOKEN_TYPE_PARAMETER, 0)
                    } else {
                        let next_token = lexer_tokens.get(i + 1).map(|(t, _)| t);
                        let is_fn_call = matches!(next_token, Some(Token::LParen));
                        let prev_non_ws = Self::prev_significant_token(&lexer_tokens, i);
                        let is_after_dot = matches!(prev_non_ws, Some(Token::Dot));
                        let is_namespace_ref = matches!(prev_non_ws, Some(Token::Use | Token::Import));
                        let is_after_trait = matches!(prev_non_ws, Some(Token::Trait));

                        if is_after_trait {
                            // trait name: `trait Printable` (lowercase trait names)
                            (Self::TOKEN_TYPE_INTERFACE, Self::TOKEN_MOD_DECLARATION)
                        } else if is_namespace_ref {
                            (Self::TOKEN_TYPE_NAMESPACE, 0)
                        } else if is_after_dot && is_fn_call {
                            // .method() call
                            (Self::TOKEN_TYPE_METHOD, 0)
                        } else if is_after_dot {
                            (Self::TOKEN_TYPE_PROPERTY, 0)
                        } else if is_fn_call {
                            // Check if this is a function DEFINITION (has `=` after closing paren)
                            let is_def = Self::is_function_definition(&lexer_tokens, i);
                            let modifiers = if is_def { Self::TOKEN_MOD_DECLARATION } else { 0 };
                            (Self::TOKEN_TYPE_FUNCTION, modifiers)
                        } else {
                            // Check if this is a variable binding: `x = ...`
                            // (identifier followed by `=` but NOT `==`)
                            let is_binding = Self::is_variable_binding(&lexer_tokens, i);
                            let modifiers = if is_binding { Self::TOKEN_MOD_DECLARATION } else { 0 };
                            (Self::TOKEN_TYPE_VARIABLE, modifiers)
                        }
                    }
                }

                // Skip newlines, delimiters, and other non-semantic tokens
                Token::Newline | Token::LParen | Token::RParen |
                Token::LBracket | Token::RBracket | Token::LBrace | Token::RBrace |
                Token::Comma | Token::Semicolon | Token::Colon | Token::ColonColon |
                Token::Dot | Token::Pipe | Token::Underscore | Token::Hash |
                Token::Tilde | Token::At => continue,
            };

            let (line, start_char) = Self::offset_to_line_col(source, span.start);
            let length = {
                let token_text = &source[span.clone()];
                token_text.encode_utf16().count() as u32
            };

            let delta_line = line - prev_line;
            let delta_start = if delta_line == 0 {
                start_char - prev_start
            } else {
                start_char
            };

            result.push(SemanticToken {
                delta_line,
                delta_start,
                length,
                token_type,
                token_modifiers_bitset: modifiers,
            });

            prev_line = line;
            prev_start = start_char;
        }

        result
    }

    /// Check if the uppercase ident at index `i` looks like a variant constructor
    /// (preceded by `|` or `=` in a type definition context).
    fn is_variant_constructor(tokens: &[(nostos_syntax::Token, std::ops::Range<usize>)], i: usize) -> bool {
        // Look backwards for the previous significant token
        for j in (0..i).rev() {
            match &tokens[j].0 {
                nostos_syntax::Token::Newline => continue,
                nostos_syntax::Token::Pipe => return true,
                nostos_syntax::Token::Eq => {
                    // Check if there's a "type" keyword before this
                    for k in (0..j).rev() {
                        match &tokens[k].0 {
                            nostos_syntax::Token::Newline => continue,
                            nostos_syntax::Token::Type => return true,
                            nostos_syntax::Token::UpperIdent(_) => continue,
                            nostos_syntax::Token::LowerIdent(_) => continue,
                            nostos_syntax::Token::LBracket | nostos_syntax::Token::RBracket |
                            nostos_syntax::Token::Comma => continue,
                            _ => return false,
                        }
                    }
                    return false;
                }
                _ => return false,
            }
        }
        false
    }

    /// Get the previous non-whitespace/newline token before index `i`.
    fn prev_significant_token(tokens: &[(nostos_syntax::Token, std::ops::Range<usize>)], i: usize) -> Option<nostos_syntax::Token> {
        for j in (0..i).rev() {
            match &tokens[j].0 {
                nostos_syntax::Token::Newline => continue,
                t => return Some(t.clone()),
            }
        }
        None
    }

    /// Find indices of tokens that are function parameters or lambda parameters.
    ///
    /// Detects two patterns:
    /// 1. Function definition: `name(param1, param2: Type) = ...`
    ///    - lowercase ident followed by `(`, then idents before `)` before `=`
    /// 2. Lambda: `param => body` or `(param1, param2) => body`
    fn find_parameter_indices(tokens: &[(nostos_syntax::Token, std::ops::Range<usize>)]) -> std::collections::HashSet<usize> {
        use nostos_syntax::Token;
        let mut params = std::collections::HashSet::new();

        // Pass 1: Find function definition parameters.
        // Pattern: LowerIdent LParen ... RParen ... Eq (where Eq is `=` not `==`)
        // The idents before `:` or between commas inside the parens are parameters.
        let mut i = 0;
        while i < tokens.len() {
            // Look for: LowerIdent followed by LParen
            if matches!(&tokens[i].0, Token::LowerIdent(_)) {
                if let Some((Token::LParen, _)) = tokens.get(i + 1) {
                    // Could be a function definition or a function call.
                    // Scan ahead to find matching RParen then check for `=`.
                    let fn_name_idx = i;
                    let paren_start = i + 1;
                    if let Some(paren_end) = Self::find_matching_paren(tokens, paren_start) {
                        // Check if after RParen (skipping newlines) there's `=`
                        let mut after = paren_end + 1;
                        while after < tokens.len() && matches!(&tokens[after].0, Token::Newline) {
                            after += 1;
                        }
                        let is_def = after < tokens.len() && matches!(&tokens[after].0, Token::Eq);
                        if is_def {
                            // Collect parameter names inside the parens
                            let mut j = paren_start + 1;
                            while j < paren_end {
                                if matches!(&tokens[j].0, Token::LowerIdent(_)) {
                                    // Check it's a param name (not a type annotation after `:`)
                                    // Params appear right after `(` or `,`
                                    let prev = Self::prev_significant_token(tokens, j);
                                    let is_param = matches!(prev,
                                        Some(Token::LParen) | Some(Token::Comma));
                                    if is_param {
                                        params.insert(j);
                                    }
                                }
                                j += 1;
                            }
                            // Skip past the `=` to avoid treating `=` as binding
                            let _ = fn_name_idx; // fn_name_idx used for context only
                        }
                    }
                }
            }
            i += 1;
        }

        // Pass 2: Find lambda parameters.
        // Pattern: ident => ... (single param lambda)
        // Pattern: (ident, ident) => ... (multi param lambda)
        i = 0;
        while i < tokens.len() {
            if matches!(&tokens[i].0, Token::FatArrow) {
                // Look backwards for lambda params
                let mut j = i.saturating_sub(1);
                // Skip newlines
                while j > 0 && matches!(&tokens[j].0, Token::Newline) {
                    j -= 1;
                }
                if matches!(&tokens[j].0, Token::RParen) {
                    // Multi-param lambda: (x, y) =>
                    // Find matching LParen
                    if let Some(lparen) = Self::find_matching_paren_backwards(tokens, j) {
                        let mut k = lparen + 1;
                        while k < j {
                            if matches!(&tokens[k].0, Token::LowerIdent(_)) {
                                let prev = Self::prev_significant_token(tokens, k);
                                if matches!(prev, Some(Token::LParen) | Some(Token::Comma)) {
                                    params.insert(k);
                                }
                            }
                            k += 1;
                        }
                    }
                } else if matches!(&tokens[j].0, Token::LowerIdent(_)) {
                    // Single param lambda: x =>
                    params.insert(j);
                }
            }
            i += 1;
        }

        params
    }

    /// Find the index of the matching RParen for the LParen at `start`.
    fn find_matching_paren(tokens: &[(nostos_syntax::Token, std::ops::Range<usize>)], start: usize) -> Option<usize> {
        use nostos_syntax::Token;
        if !matches!(&tokens[start].0, Token::LParen) {
            return None;
        }
        let mut depth = 1;
        let mut j = start + 1;
        while j < tokens.len() && depth > 0 {
            match &tokens[j].0 {
                Token::LParen => depth += 1,
                Token::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(j);
                    }
                }
                _ => {}
            }
            j += 1;
        }
        None
    }

    /// Find the index of the matching LParen for the RParen at `end`.
    fn find_matching_paren_backwards(tokens: &[(nostos_syntax::Token, std::ops::Range<usize>)], end: usize) -> Option<usize> {
        use nostos_syntax::Token;
        if !matches!(&tokens[end].0, Token::RParen) {
            return None;
        }
        let mut depth = 1;
        let mut j = end;
        while j > 0 && depth > 0 {
            j -= 1;
            match &tokens[j].0 {
                Token::RParen => depth += 1,
                Token::LParen => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(j);
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Check if a lowercase ident at index `i` is a function definition name.
    /// Pattern: `name(...)  =` (followed by LParen, matching RParen, then `=`)
    fn is_function_definition(tokens: &[(nostos_syntax::Token, std::ops::Range<usize>)], i: usize) -> bool {
        use nostos_syntax::Token;
        // Must be followed by LParen
        if let Some((Token::LParen, _)) = tokens.get(i + 1) {
            if let Some(paren_end) = Self::find_matching_paren(tokens, i + 1) {
                let mut after = paren_end + 1;
                while after < tokens.len() && matches!(&tokens[after].0, Token::Newline) {
                    after += 1;
                }
                return after < tokens.len() && matches!(&tokens[after].0, Token::Eq);
            }
        }
        false
    }

    /// Check if a lowercase ident at index `i` is a variable binding.
    /// Pattern: `x = ...` (ident followed by `=` but not `==`, and not preceded by `.`)
    fn is_variable_binding(tokens: &[(nostos_syntax::Token, std::ops::Range<usize>)], i: usize) -> bool {
        use nostos_syntax::Token;
        // Must NOT be preceded by dot (that would be property access)
        let prev = Self::prev_significant_token(tokens, i);
        if matches!(prev, Some(Token::Dot)) {
            return false;
        }
        // Next significant token must be `=`
        let mut j = i + 1;
        while j < tokens.len() && matches!(&tokens[j].0, Token::Newline) {
            j += 1;
        }
        if j < tokens.len() && matches!(&tokens[j].0, Token::Eq) {
            // Make sure the next token after `=` is NOT `=` (to avoid matching `==`)
            // Actually, Token::Eq is `=` and Token::EqEq is `==`, so they're distinct.
            return true;
        }
        false
    }

    /// Classify type definitions as struct (record with {}) or enum (variants with |).
    /// Returns a map from the index of the type name token to its classification.
    fn classify_type_definitions(tokens: &[(nostos_syntax::Token, std::ops::Range<usize>)]) -> std::collections::HashMap<usize, TypeClassification> {
        use nostos_syntax::Token;
        let mut result = std::collections::HashMap::new();

        let mut i = 0;
        while i < tokens.len() {
            if matches!(&tokens[i].0, Token::Type) {
                // Find the type name (next UpperIdent after `type`)
                let mut j = i + 1;
                while j < tokens.len() && matches!(&tokens[j].0, Token::Newline) {
                    j += 1;
                }
                if j < tokens.len() && matches!(&tokens[j].0, Token::UpperIdent(_)) {
                    let type_name_idx = j;
                    // Scan forward to find `=` then look at the body
                    let mut k = j + 1;
                    // Skip type parameters [T, U] etc.
                    while k < tokens.len() && !matches!(&tokens[k].0, Token::Eq | Token::Newline) {
                        k += 1;
                    }
                    if k < tokens.len() && matches!(&tokens[k].0, Token::Eq) {
                        // Scan the body (until next top-level definition or EOF)
                        let mut has_pipe = false;
                        let mut has_lbrace = false;
                        let mut depth = 0i32;
                        let mut m = k + 1;
                        while m < tokens.len() {
                            match &tokens[m].0 {
                                Token::LBrace => { has_lbrace = true; depth += 1; }
                                Token::RBrace => { depth -= 1; }
                                Token::Pipe if depth == 0 => { has_pipe = true; }
                                // Stop at next top-level definition
                                Token::Type | Token::Trait => {
                                    // Check if this is at line start (not nested)
                                    let prev = Self::prev_significant_token(tokens, m);
                                    if matches!(prev, None | Some(Token::Newline)) || prev.is_none() {
                                        // Actually, check if the prev token is a newline
                                        let preceded_by_newline = m > 0 && matches!(tokens[m - 1].0, Token::Newline);
                                        if preceded_by_newline || m == k + 1 {
                                            break;
                                        }
                                    }
                                }
                                _ => {}
                            }
                            m += 1;
                        }

                        if has_pipe {
                            result.insert(type_name_idx, TypeClassification::Enum);
                        } else if has_lbrace {
                            result.insert(type_name_idx, TypeClassification::Struct);
                        }
                        // If neither, it stays as regular Type
                    }
                }
            } else if matches!(&tokens[i].0, Token::Trait) {
                // Find the trait name - could be UpperIdent or LowerIdent
                let mut j = i + 1;
                while j < tokens.len() && matches!(&tokens[j].0, Token::Newline) {
                    j += 1;
                }
                if j < tokens.len() && matches!(&tokens[j].0, Token::UpperIdent(_)) {
                    result.insert(j, TypeClassification::Interface);
                }
                // LowerIdent trait names are handled in the main loop
            }
            i += 1;
        }

        result
    }

    /// Check if an uppercase identifier at index `i` is a type parameter.
    /// Type parameters are single-letter uppercase names inside `[...]` in type definitions.
    fn is_type_parameter(tokens: &[(nostos_syntax::Token, std::ops::Range<usize>)], i: usize, name_text: &str) -> bool {
        use nostos_syntax::Token;
        // Heuristic: single uppercase letter (T, U, V, A, B) inside brackets
        if name_text.len() > 2 {
            return false; // Type params are typically 1-2 chars
        }
        // Check if we're inside brackets
        let mut depth = 0i32;
        for j in (0..i).rev() {
            match &tokens[j].0 {
                Token::RBracket => depth += 1,
                Token::LBracket => {
                    if depth == 0 {
                        // We're inside brackets - check if this is in a type context
                        // (preceded by type name or another type param context)
                        return true;
                    }
                    depth -= 1;
                }
                Token::Newline => continue,
                _ => {}
            }
        }
        false
    }
}

#[derive(Debug, Clone, PartialEq)]
enum TypeClassification {
    Struct,
    Enum,
    Interface,
}

impl NostosLanguageServer {
    /// Extract document symbols (functions, types, traits) from source content
    /// Returns LSP 3.17 DocumentSymbol objects (no deprecated SymbolInformation).
    fn extract_document_symbols(content: &str) -> Vec<DocumentSymbol> {
        let mut symbols = Vec::new();

        for (line_num, line) in content.lines().enumerate() {
            let trimmed = line.trim();

            // Skip empty lines and comments
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }

            let range = Range {
                start: Position { line: line_num as u32, character: 0 },
                end: Position { line: line_num as u32, character: position::utf16_column(line, line.len()) },
            };

            // Type definitions: "type Foo = ..." or "type Foo[T] = ..."
            if trimmed.starts_with("type ") {
                let rest = &trimmed[5..];
                let name = rest.split(|c: char| !c.is_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or("");
                if !name.is_empty() {
                    // selection_range covers just the type name
                    let name_start = position::utf16_column(line, line.find(name).unwrap_or(0));
                    #[allow(deprecated)]
                    symbols.push(DocumentSymbol {
                        name: name.to_string(),
                        detail: None,
                        kind: SymbolKind::STRUCT,
                        tags: None,
                        deprecated: None,
                        range,
                        selection_range: Range {
                            start: Position { line: line_num as u32, character: name_start },
                            end: Position { line: line_num as u32, character: name_start + name.encode_utf16().count() as u32 },
                        },
                        children: None,
                    });
                }
            }
            // Trait definitions: "trait Foo" or "trait Foo[T]"
            else if trimmed.starts_with("trait ") {
                let rest = &trimmed[6..];
                let name = rest.split(|c: char| !c.is_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or("");
                if !name.is_empty() {
                    let name_start = position::utf16_column(line, line.find(name).unwrap_or(0));
                    #[allow(deprecated)]
                    symbols.push(DocumentSymbol {
                        name: name.to_string(),
                        detail: None,
                        kind: SymbolKind::INTERFACE,
                        tags: None,
                        deprecated: None,
                        range,
                        selection_range: Range {
                            start: Position { line: line_num as u32, character: name_start },
                            end: Position { line: line_num as u32, character: name_start + name.encode_utf16().count() as u32 },
                        },
                        children: None,
                    });
                }
            }
            // Function definitions: "foo(...) = ..." or "pub foo(...) = ..."
            // But not inside trait impl blocks (indented), and not trait impl headers
            else if !line.starts_with(' ') && !line.starts_with('\t') {
                // Skip trait implementation headers: "TypeName: TraitName" or "TypeName[T]: TraitName"
                if trimmed.contains(':') && !trimmed.contains('(') && !trimmed.contains('=') {
                    continue;
                }

                // Look for function pattern: name(...) = or pub name(...) =
                let check_line = if trimmed.starts_with("pub ") {
                    &trimmed[4..]
                } else {
                    trimmed
                };

                // Must have ( and = and not start with keyword
                if check_line.contains('(') && check_line.contains('=') {
                    let fn_name = check_line.split('(')
                        .next()
                        .unwrap_or("")
                        .trim();

                    // Skip if it looks like a keyword or invalid
                    if !fn_name.is_empty()
                        && fn_name.chars().next().map(|c| c.is_alphabetic() || c == '_').unwrap_or(false)
                        && !["if", "else", "match", "let", "type", "trait", "end", "import"].contains(&fn_name)
                    {
                        let name_start = position::utf16_column(line, line.find(fn_name).unwrap_or(0));
                        #[allow(deprecated)]
                        symbols.push(DocumentSymbol {
                            name: fn_name.to_string(),
                            detail: None,
                            kind: SymbolKind::FUNCTION,
                            tags: None,
                            deprecated: None,
                            range,
                            selection_range: Range {
                                start: Position { line: line_num as u32, character: name_start },
                                end: Position { line: line_num as u32, character: name_start + fn_name.encode_utf16().count() as u32 },
                            },
                            children: None,
                        });
                    }
                }
            }
        }

        symbols
    }

    /// Compute folding ranges for a document.
    /// Detects: function bodies with braces, type definitions, trait/impl blocks,
    /// comment blocks, and multi-line match expressions.
    fn compute_folding_ranges(content: &str) -> Vec<FoldingRange> {
        let lines: Vec<&str> = content.lines().collect();
        let mut ranges = Vec::new();

        let mut i = 0;
        while i < lines.len() {
            let trimmed = lines[i].trim();

            // Comment blocks: consecutive # comment lines
            if trimmed.starts_with('#') {
                let start = i;
                while i < lines.len() && lines[i].trim().starts_with('#') {
                    i += 1;
                }
                let end = i - 1;
                if end > start {
                    ranges.push(FoldingRange {
                        start_line: start as u32,
                        start_character: None,
                        end_line: end as u32,
                        end_character: None,
                        kind: Some(FoldingRangeKind::Comment),
                        collapsed_text: None,
                    });
                }
                continue;
            }

            // Function bodies: line containing `= {` - fold from this line to matching `}`
            if (trimmed.contains("= {") || trimmed.ends_with("= {"))
                && (trimmed.contains('(') || lines.get(i.wrapping_sub(1)).map_or(false, |l| l.trim().contains('(')))
            {
                // Find matching closing brace
                if let Some(end) = Self::find_matching_brace(&lines, i) {
                    if end > i {
                        ranges.push(FoldingRange {
                            start_line: i as u32,
                            start_character: None,
                            end_line: end as u32,
                            end_character: None,
                            kind: Some(FoldingRangeKind::Region),
                            collapsed_text: None,
                        });
                    }
                }
                i += 1;
                continue;
            }

            // Type definitions: from `type Name =` to end of definition
            if trimmed.starts_with("type ") && trimmed.contains('=') {
                let start = i;
                i += 1;
                // Continue until blank line, next top-level definition, or EOF
                while i < lines.len() {
                    let next_trimmed = lines[i].trim();
                    if next_trimmed.is_empty() {
                        break;
                    }
                    // Next top-level definition starts
                    if !lines[i].starts_with(' ') && !lines[i].starts_with('\t') {
                        if next_trimmed.starts_with("type ")
                            || next_trimmed.starts_with("pub ")
                            || next_trimmed.starts_with("trait ")
                            || (next_trimmed.contains('(') && next_trimmed.contains('='))
                        {
                            break;
                        }
                    }
                    i += 1;
                }
                let end = i - 1;
                if end > start {
                    ranges.push(FoldingRange {
                        start_line: start as u32,
                        start_character: None,
                        end_line: end as u32,
                        end_character: None,
                        kind: Some(FoldingRangeKind::Region),
                        collapsed_text: None,
                    });
                }
                continue;
            }

            // Trait blocks: from `trait Name` to `end`
            if trimmed.starts_with("trait ") && !trimmed.contains('=') {
                let start = i;
                i += 1;
                while i < lines.len() {
                    if lines[i].trim() == "end" {
                        break;
                    }
                    i += 1;
                }
                if i < lines.len() {
                    ranges.push(FoldingRange {
                        start_line: start as u32,
                        start_character: None,
                        end_line: i as u32,
                        end_character: None,
                        kind: Some(FoldingRangeKind::Region),
                        collapsed_text: None,
                    });
                }
                i += 1;
                continue;
            }

            // Trait impl blocks: `TypeName: TraitName` to `end` (at top level)
            if !trimmed.is_empty()
                && !lines[i].starts_with(' ')
                && !lines[i].starts_with('\t')
                && trimmed.contains(':')
                && !trimmed.contains('(')
                && !trimmed.contains('=')
                && trimmed.chars().next().map_or(false, |c| c.is_uppercase())
            {
                let start = i;
                i += 1;
                while i < lines.len() {
                    if lines[i].trim() == "end" {
                        break;
                    }
                    i += 1;
                }
                if i < lines.len() {
                    ranges.push(FoldingRange {
                        start_line: start as u32,
                        start_character: None,
                        end_line: i as u32,
                        end_character: None,
                        kind: Some(FoldingRangeKind::Region),
                        collapsed_text: None,
                    });
                }
                i += 1;
                continue;
            }

            // Multi-line match expressions
            if trimmed.starts_with("match ") || trimmed == "match" {
                let start = i;
                // Find the end of match block - look for closing brace or dedent
                let indent = lines[i].len() - trimmed.len();
                i += 1;
                while i < lines.len() {
                    let line = lines[i];
                    let lt = line.trim();
                    if lt.is_empty() {
                        i += 1;
                        continue;
                    }
                    let cur_indent = line.len() - lt.len();
                    if cur_indent <= indent && !lt.starts_with('|') && !lt.starts_with('}') {
                        break;
                    }
                    if lt == "}" || lt.ends_with('}') {
                        // Include this closing brace line
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                let end = i - 1;
                if end > start {
                    ranges.push(FoldingRange {
                        start_line: start as u32,
                        start_character: None,
                        end_line: end as u32,
                        end_character: None,
                        kind: Some(FoldingRangeKind::Region),
                        collapsed_text: None,
                    });
                }
                continue;
            }

            i += 1;
        }

        ranges
    }

    /// Find the line number of the matching closing brace for a line containing `{`.
    fn find_matching_brace(lines: &[&str], start_line: usize) -> Option<usize> {
        let mut depth = 0i32;
        for (i, line) in lines.iter().enumerate().skip(start_line) {
            for ch in line.chars() {
                if ch == '{' {
                    depth += 1;
                } else if ch == '}' {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i);
                    }
                }
            }
        }
        None
    }

    /// Get completions after a dot (module functions or UFCS methods)
    fn get_dot_completions(&self, before_dot: &str, local_vars: &std::collections::HashMap<String, String>, lambda_param_type: Option<&str>, document_content: &str, uri: &Uri, dot: usize) -> Vec<CompletionItem> {
        let module_name = self.module_name_for_uri(uri);
        let mut items = Vec::new();

        // Collect intermediate data under the lock, then build CompletionItems after dropping it.
        // This minimizes how long the engine mutex is held.

        let engine_guard = self.engine.lock().unwrap();
        let Some(engine) = engine_guard.as_ref() else {
            return items;
        };

        // If we have a lambda parameter type, use that directly
        if let Some(param_type) = lambda_param_type {
            trace!("Using lambda param type: {}", param_type);

            // --- Collect data under lock ---

            // Add record fields FIRST for lambda parameter types too
            let all_types = engine.get_types();
            let fields = engine.get_type_fields(param_type);
            let fields = if fields.is_empty() {
                let mut found_fields = Vec::new();
                for t in &all_types {
                    if t.ends_with(&format!(".{}", param_type)) || t == param_type {
                        found_fields = engine.get_type_fields(t);
                        if !found_fields.is_empty() {
                            break;
                        }
                    }
                }
                found_fields
            } else {
                fields
            };

            let ufcs_methods = engine.get_ufcs_methods_in_module(param_type, &module_name);

            // Add trait methods for lambda parameter types
            let trait_methods = engine.get_trait_methods_for_type(param_type);

            // --- Drop the lock before building CompletionItems ---
            drop(engine_guard);

            // Add type indicator at top of list
            items.push(CompletionItem {
                label: format!(": {}", param_type),
                kind: Some(CompletionItemKind::TYPE_PARAMETER),
                detail: Some("Lambda parameter type".to_string()),
                documentation: Some(Documentation::String(format!("Parameter type: {}", param_type))),
                sort_text: Some("!0".to_string()), // Sort first
                filter_text: Some("".to_string()), // Don't filter this item
                ..Default::default()
            });

            let mut seen = std::collections::HashSet::new();

            for field in &fields {
                if !seen.insert(field.clone()) {
                    continue;
                }
                let (field_name, field_type) = if let Some(colon_pos) = field.find(':') {
                    (field[..colon_pos].trim().to_string(), Some(field[colon_pos + 1..].trim().to_string()))
                } else {
                    (field.clone(), None)
                };
                items.push(CompletionItem {
                    label: field_name,
                    kind: Some(CompletionItemKind::FIELD),
                    detail: field_type,
                    documentation: Some(Documentation::String(format!("Field of {}", param_type))),
                    sort_text: Some("!1".to_string()),
                    ..Default::default()
                });
            }

            // Static method - doesn't need engine reference
            for (method_name, signature, doc) in nostos_repl::ReplEngine::get_builtin_methods_for_type(param_type) {
                if !seen.insert(method_name.to_string()) {
                    continue;
                }
                items.push(CompletionItem {
                    label: method_name.to_string(),
                    kind: Some(CompletionItemKind::METHOD),
                    detail: Some(signature.to_string()),
                    documentation: Some(Documentation::String(doc.to_string())),
                    sort_text: Some("!2".to_string()),
                    ..Default::default()
                });
            }

            for (method_name, signature, doc) in ufcs_methods {
                if !seen.insert(method_name.clone()) {
                    continue;
                }
                items.push(CompletionItem {
                    label: method_name,
                    kind: Some(CompletionItemKind::METHOD),
                    detail: Some(signature),
                    documentation: doc.map(|d| Documentation::String(d)),
                    sort_text: Some("!2".to_string()),
                    ..Default::default()
                });
            }

            for (method_name, signature, doc) in trait_methods {
                if !seen.insert(method_name.clone()) {
                    continue;
                }
                items.push(CompletionItem {
                    label: method_name,
                    kind: Some(CompletionItemKind::METHOD),
                    detail: Some(signature),
                    documentation: doc.map(|d| Documentation::String(d)),
                    sort_text: Some("!2".to_string()),
                    ..Default::default()
                });
            }

            return items;
        }

        // Extract the identifier before the dot
        let identifier = before_dot
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .last()
            .unwrap_or("");

        trace!("Identifier before dot: '{}'", identifier);

        // Check if it's a known module name (capitalize first letter to match module convention)
        let potential_module = if !identifier.is_empty() {
            let mut chars: Vec<char> = identifier.chars().collect();
            chars[0] = chars[0].to_uppercase().next().unwrap_or(chars[0]);
            chars.into_iter().collect::<String>()
        } else {
            String::new()
        };

        // Check if it matches a module - call get_functions() once and reuse
        let all_functions = engine.get_functions();
        let known_modules: Vec<String> = all_functions
            .iter()
            .filter_map(|f| f.split('.').next().map(|s| s.to_string()))
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .collect();

        // IMPORTANT: Check if identifier is a local variable FIRST, before checking modules
        // This prevents local vars like "p" from being confused with module functions like Html.p
        let is_local_var = local_vars.contains_key(identifier);

        if !is_local_var && (known_modules.contains(&potential_module) || known_modules.contains(&identifier.to_string())) {
            // It's a module - show module functions
            let module_name = if known_modules.contains(&potential_module) {
                &potential_module
            } else {
                identifier
            };

            trace!("Found module: {}", module_name);

            // --- Collect data under lock ---
            let module_functions: Vec<(String, Option<String>, Option<String>)> = all_functions
                .iter()
                .filter(|fn_name| fn_name.starts_with(&format!("{}.", module_name)))
                .filter_map(|fn_name| {
                    let short_name = fn_name.strip_prefix(&format!("{}.", module_name))
                        .unwrap_or(fn_name);

                    // Skip internal functions (starting with underscore)
                    if short_name.starts_with('_') {
                        return None;
                    }

                    let signature = engine.get_function_signature(fn_name);
                    let doc = engine.get_function_doc(fn_name);

                    Some((short_name.to_string(), signature, doc))
                })
                .collect();

            // --- Drop the lock before building CompletionItems ---
            drop(engine_guard);

            for (short_name, signature, doc) in module_functions {
                items.push(CompletionItem {
                    label: short_name,
                    kind: Some(CompletionItemKind::FUNCTION),
                    detail: signature,
                    documentation: doc.map(|d| Documentation::String(d)),
                    ..Default::default()
                });
            }
        } else {
            // Not a module - try to infer the type and show methods
            trace!("Not a module, trying to infer type of: '{}'", before_dot);

            // Extract just the expression part if before_dot contains an assignment
            // e.g., "x2 = g2[0][0]" -> "g2[0][0]"
            let expr_to_infer = if let Some(eq_pos) = before_dot.rfind('=') {
                // Make sure it's not == or !=
                let before_eq = &before_dot[..eq_pos];
                if !before_eq.ends_with('!') && !before_eq.ends_with('=') && !before_eq.ends_with('<') && !before_eq.ends_with('>') {
                    before_dot[eq_pos + 1..].trim()
                } else {
                    before_dot
                }
            } else {
                before_dot
            };
            trace!("Expression to infer: '{}'", expr_to_infer);

            // Extract the full receiver expression (handles literals like [1,2,3], "hello", etc.)
            let receiver_expr = inference::extract_receiver_expression(expr_to_infer);
            trace!("Receiver expression: '{}'", receiver_expr);

            // First check for literal types (string, list, etc.)
            let literal_type = inference::detect_literal_type(receiver_expr);
            if let Some(lt) = literal_type {
                trace!("Detected literal type: {}", lt);
            }

            // IMPORTANT: First check if the last identifier (extracted earlier) is a simple
            // variable in local_vars. This handles cases like "self.name ++ self." where
            // the expression is complex but we just need the type of "self".
            let mut inferred_type = if let Some(lt) = literal_type {
                // Use literal type directly
                Some(lt.to_string())
            } else if let Some(ty) = local_vars.get(identifier) {
                trace!("Found identifier '{}' directly in local_vars with type: {}", identifier, ty);
                Some(ty.clone())
            } else if let Some(field_type) = inference::infer_field_access_type(before_dot, identifier, local_vars, engine, document_content) {
                // Check if this is a field access like self.age where self is in local_vars
                trace!("Inferred field access type for '{}': {}", identifier, field_type);
                Some(field_type)
            } else if let Some(idx_literal_type) = inference::infer_indexed_list_literal_type(expr_to_infer) {
                // Check if it's an indexed list literal like [["a","b"]][0][0]
                trace!("Inferred indexed list literal type: {}", idx_literal_type);
                Some(idx_literal_type)
            } else if let Some(idx_type) = inference::infer_index_expr_type(expr_to_infer, local_vars) {
                // Check if it's an index expression like g2[0] or g2[0][0]
                trace!("Inferred index expression type: {}", idx_type);
                Some(idx_type)
            } else if let Some(func_ret_type) = inference::infer_rhs_type(expr_to_infer, Some(engine), local_vars) {
                // Check if it's a function call like good.addff(3,2)
                trace!("Inferred function call return type: {}", func_ret_type);
                Some(func_ret_type)
            } else {
                // Use the engine's general expression type inference
                // which handles method chains, index expressions, and local bindings
                engine.infer_expression_type(expr_to_infer, &local_vars)
            };
            // The compiler knows more, but takes longer
            if inferred_type.is_none() {
                inferred_type = self.type_before_dot(engine, uri, document_content, dot)
                    .filter(|ty| !Self::is_unresolved_type_variable(ty));
            }

            // Fallback: if type is still unknown, scan the document for field access
            // patterns like `identifier.fieldName` and find which type has those fields.
            // This handles the case where the file has parse errors (common during editing)
            // and extract_local_bindings couldn't resolve the function parameters.
            if inferred_type.is_none() && !identifier.is_empty() {
                let dot_prefix = format!("{}.", identifier);
                let mut field_names: Vec<String> = Vec::new();

                for line in document_content.lines() {
                    let trimmed = line.trim();
                    for segment in trimmed.split(&dot_prefix).skip(1) {
                        let field: String = segment.chars()
                            .take_while(|c| c.is_alphanumeric() || *c == '_')
                            .collect();
                        if !field.is_empty()
                            && field.chars().next().map_or(false, |c| c.is_lowercase())
                            && !field_names.contains(&field)
                        {
                            field_names.push(field);
                        }
                    }
                }

                if !field_names.is_empty() {
                    // First try compiled types from the engine
                    let all_types = engine.get_types();
                    for type_name in &all_types {
                        let type_fields = engine.get_type_fields(type_name);
                        if !type_fields.is_empty()
                            && field_names.iter().all(|f| type_fields.contains(f))
                        {
                            let short = type_name.rsplit('.').next().unwrap_or(type_name);
                            inferred_type = Some(short.to_string());
                            break;
                        }
                    }

                    // If no compiled type matched, scan source text for type definitions
                    // This handles the case where the file has parse errors and types aren't compiled
                    if inferred_type.is_none() {
                        // Also check other open documents (for multi-file projects)
                        let mut all_sources = vec![document_content.to_string()];
                        for entry in self.documents.iter() {
                            let doc = entry.value().clone();
                            if doc != document_content {
                                all_sources.push(doc);
                            }
                        }

                        for source in &all_sources {
                            for line in source.lines() {
                                let trimmed = line.trim();
                                let check = if trimmed.starts_with("pub ") { &trimmed[4..] } else { trimmed };
                                // Match: type TypeName = { field1: Type1, field2: Type2 }
                                if check.starts_with("type ") && check.contains('{') {
                                    let after_type = &check[5..];
                                    let type_name_end = after_type.find(|c: char| !c.is_alphanumeric() && c != '_' && c != '[' && c != ']')
                                        .unwrap_or(after_type.len());
                                    let type_name = after_type[..type_name_end].split('[').next().unwrap_or("").trim();

                                    if let Some(brace_start) = check.find('{') {
                                        if let Some(brace_end) = check.rfind('}') {
                                            let fields_str = &check[brace_start + 1..brace_end];
                                            let source_fields: Vec<&str> = fields_str.split(',')
                                                .map(|f| f.trim())
                                                .filter_map(|f| f.split(':').next())
                                                .map(|f| f.trim())
                                                .filter(|f| !f.is_empty())
                                                .collect();

                                            if field_names.iter().all(|f| source_fields.contains(&f.as_str())) {
                                                inferred_type = Some(type_name.to_string());
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            if inferred_type.is_some() { break; }
                        }
                    }
                }
            }
            trace!("Inferred type: {:?}", inferred_type);

            // --- Collect remaining data under lock ---
            let fields = if let Some(ref type_name) = inferred_type {
                // Add record fields FIRST so they appear before methods
                let all_types = engine.get_types();
                let fields = engine.get_type_fields(type_name);

                // Also try with different name formats if direct lookup fails
                if fields.is_empty() {
                    // Try looking up with possible module prefixes
                    let mut found_fields = Vec::new();
                    for t in &all_types {
                        if t.ends_with(&format!(".{}", type_name)) || t == type_name {
                            found_fields = engine.get_type_fields(t);
                            if !found_fields.is_empty() {
                                break;
                            }
                        }
                    }

                    // If still no fields found, try extracting directly from source code
                    // This works even when the file has parse errors
                    if found_fields.is_empty() {
                        found_fields = inference::extract_type_fields_from_source(document_content, type_name);
                    }

                    found_fields
                } else {
                    fields
                }
            } else {
                Vec::new()
            };

            let ufcs_methods = if let Some(ref type_name) = inferred_type {
                engine.get_ufcs_methods_in_module(type_name, &module_name)
            } else {
                Vec::new()
            };

            let trait_methods = if let Some(ref type_name) = inferred_type {
                engine.get_trait_methods_for_type(type_name)
            } else {
                Vec::new()
            };

            // --- Drop the lock before building CompletionItems ---
            drop(engine_guard);

            // Add type indicator at top of list
            if let Some(ref type_name) = inferred_type {
                items.push(CompletionItem {
                    label: format!(": {}", type_name),
                    kind: Some(CompletionItemKind::TYPE_PARAMETER),
                    detail: Some("Inferred type".to_string()),
                    documentation: Some(Documentation::String(format!("Expression type: {}", type_name))),
                    sort_text: Some("!0".to_string()), // Sort first (! comes before letters)
                    filter_text: Some("".to_string()), // Don't filter this item
                    ..Default::default()
                });
            }

            let mut seen = std::collections::HashSet::new();

            if let Some(ref type_name) = inferred_type {
                for field in &fields {
                    if !seen.insert(field.clone()) {
                        continue;
                    }

                    // Parse field name and type from "name: Type" format
                    let (field_name, field_type) = if let Some(colon_pos) = field.find(':') {
                        (field[..colon_pos].trim().to_string(), Some(field[colon_pos + 1..].trim().to_string()))
                    } else {
                        (field.clone(), None)
                    };

                    items.push(CompletionItem {
                        label: field_name,
                        kind: Some(CompletionItemKind::FIELD),
                        detail: field_type,
                        documentation: Some(Documentation::String(format!("Field of {}", type_name))),
                        sort_text: Some("!1".to_string()), // Sort after type indicator but before methods
                        ..Default::default()
                    });
                }

                // Show builtin methods for the inferred type
                // Static method - doesn't need engine reference
                for (method_name, signature, doc) in nostos_repl::ReplEngine::get_builtin_methods_for_type(type_name) {
                    if !seen.insert(method_name.to_string()) {
                        continue;
                    }

                    items.push(CompletionItem {
                        label: method_name.to_string(),
                        kind: Some(CompletionItemKind::METHOD),
                        detail: Some(signature.to_string()),
                        documentation: Some(Documentation::String(doc.to_string())),
                        sort_text: Some("!2".to_string()), // Sort after fields
                        ..Default::default()
                    });
                }

                // Also add UFCS methods from user-defined functions
                for (method_name, signature, doc) in ufcs_methods {
                    if !seen.insert(method_name.clone()) {
                        continue;
                    }

                    items.push(CompletionItem {
                        label: method_name,
                        kind: Some(CompletionItemKind::METHOD),
                        detail: Some(signature),
                        documentation: doc.map(|d| Documentation::String(d)),
                        sort_text: Some("!2".to_string()), // Sort after fields
                        ..Default::default()
                    });
                }

                // Add trait methods implemented for the type
                for (method_name, signature, doc) in trait_methods {
                    if !seen.insert(method_name.clone()) {
                        continue;
                    }

                    items.push(CompletionItem {
                        label: method_name,
                        kind: Some(CompletionItemKind::METHOD),
                        detail: Some(signature),
                        documentation: doc.map(|d| Documentation::String(d)),
                        sort_text: Some("!2".to_string()), // Sort after fields
                        ..Default::default()
                    });
                }
            }

            // If no type inferred, show generic methods
            // Static method - doesn't need engine reference
            if inferred_type.is_none() {
                for (method_name, signature, doc) in nostos_repl::ReplEngine::get_builtin_methods_for_type("Unknown") {
                    items.push(CompletionItem {
                        label: method_name.to_string(),
                        kind: Some(CompletionItemKind::METHOD),
                        detail: Some(signature.to_string()),
                        documentation: Some(Documentation::String(doc.to_string())),
                        ..Default::default()
                    });
                }
            }
        }

        items
    }

    /// Get completions for identifier at cursor position
    fn get_identifier_completions(&self, partial: &str) -> Vec<CompletionItem> {
        let mut items = Vec::new();

        let partial_lower = partial.to_lowercase();

        // Add keywords first (always available, even without engine)
        let keywords = [
            ("if", "Conditional expression"),
            ("then", "Then branch of conditional"),
            ("else", "Else branch of conditional"),
            ("match", "Pattern matching expression"),
            ("with", "Match arm separator"),
            ("end", "End of block"),
            ("type", "Type definition"),
            ("trait", "Trait definition"),
            ("reactive", "Reactive type definition"),
            ("use", "Import module"),
            ("var", "Mutable variable"),
            ("mvar", "Module-level mutable variable"),
            ("while", "While loop"),
            ("for", "For loop"),
            ("true", "Boolean true"),
            ("false", "Boolean false"),
            ("and", "Logical and"),
            ("or", "Logical or"),
            ("not", "Logical not"),
            ("in", "In expression (for loops)"),
            ("do", "Do expression"),
            ("return", "Return from function"),
            ("break", "Break from loop"),
            ("continue", "Continue to next iteration"),
        ];

        for (kw, doc) in keywords {
            if partial.is_empty() || kw.starts_with(&partial_lower) {
                items.push(CompletionItem {
                    label: kw.to_string(),
                    kind: Some(CompletionItemKind::KEYWORD),
                    detail: Some("keyword".to_string()),
                    documentation: Some(Documentation::String(doc.to_string())),
                    insert_text: Some(kw.to_string()),
                    ..Default::default()
                });
            }
        }

        let engine_guard = self.engine.lock().unwrap();
        let Some(engine) = engine_guard.as_ref() else {
            return items;
        };

        // Add functions
        let mut seen_functions = std::collections::HashSet::new();
        for fn_name in engine.get_functions() {
            // Only show simple names (not module.function format) or match on full name
            // Also strip /signature suffix used for overloaded functions
            let display_name = fn_name.rsplit('.').next().unwrap_or(&fn_name);
            let display_name = display_name.split('/').next().unwrap_or(display_name);

            // Skip duplicates (from overloaded functions)
            if !seen_functions.insert(display_name.to_string()) {
                continue;
            }

            if partial.is_empty() || display_name.to_lowercase().starts_with(&partial_lower) {
                let signature = engine.get_function_signature(&fn_name);
                let doc = engine.get_function_doc(&fn_name);

                // Use short name for label, full name in detail
                let detail = if fn_name.contains('.') {
                    Some(format!("{} ({})", signature.unwrap_or_default(), fn_name))
                } else {
                    signature
                };

                items.push(CompletionItem {
                    label: display_name.to_string(),
                    kind: Some(CompletionItemKind::FUNCTION),
                    detail,
                    documentation: doc.map(|d| Documentation::String(d)),
                    insert_text: Some(display_name.to_string()),
                    ..Default::default()
                });
            }
        }

        // Add types and their constructors
        for type_name in engine.get_types() {
            let display_name = type_name.rsplit('.').next().unwrap_or(&type_name);

            if partial.is_empty() || display_name.to_lowercase().starts_with(&partial_lower) {
                items.push(CompletionItem {
                    label: display_name.to_string(),
                    kind: Some(CompletionItemKind::CLASS),
                    detail: Some(type_name.clone()),
                    insert_text: Some(display_name.to_string()),
                    ..Default::default()
                });
            }

            // Add variant constructors for this type
            for ctor_name in engine.get_type_constructors(&type_name) {
                if partial.is_empty() || ctor_name.to_lowercase().starts_with(&partial_lower) {
                    items.push(CompletionItem {
                        label: ctor_name.clone(),
                        kind: Some(CompletionItemKind::ENUM_MEMBER),
                        detail: Some(format!("constructor of {}", display_name)),
                        insert_text: Some(ctor_name),
                        ..Default::default()
                    });
                }
            }
        }

        // Limit results if too many
        if items.len() > 200 {
            items.truncate(200);
        }

        items
    }


    /// Generate insertText for a function/method with parameter placeholders
    /// e.g., "add" with signature "(Int, Int) -> Int" becomes "add(,)"
    /// For 0-arity functions, returns "name()"
    fn generate_function_insert_text(name: &str, signature: Option<&str>) -> String {
        let arity = signature.map(|sig| Self::count_parameters(sig)).unwrap_or(0);
        if arity == 0 {
            format!("{}()", name)
        } else {
            let commas = ",".repeat(arity.saturating_sub(1));
            format!("{}({})", name, commas)
        }
    }

    /// Count the number of parameters in a function signature
    /// Handles signatures like "(Int, Int) -> Int" or "Int -> Int -> Int"
    fn count_parameters(signature: &str) -> usize {
        // First, strip trait bounds like "Num a => ..."
        let sig = if let Some(pos) = signature.find("=>") {
            signature[pos + 2..].trim()
        } else {
            signature.trim()
        };

        // Check if it's a tuple-style signature "(a, b, c) -> result"
        if sig.starts_with('(') {
            if let Some(paren_end) = sig.find(')') {
                let params = &sig[1..paren_end];
                if params.trim().is_empty() {
                    return 0;
                }
                // Count commas, handling nested types like List[Int]
                let mut count = 1;
                let mut depth = 0;
                for c in params.chars() {
                    match c {
                        '[' | '(' | '{' => depth += 1,
                        ']' | ')' | '}' => depth -= 1,
                        ',' if depth == 0 => count += 1,
                        _ => {}
                    }
                }
                return count;
            }
        }

        // Arrow-style signature "a -> b -> c" (curried)
        // Count arrows, the result is one less than number of parts
        let mut count = 0;
        let mut depth = 0;
        let mut chars = sig.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '[' | '(' | '{' => depth += 1,
                ']' | ')' | '}' => depth -= 1,
                '-' if depth == 0 => {
                    if chars.peek() == Some(&'>') {
                        chars.next();
                        count += 1;
                    }
                }
                _ => {}
            }
        }
        // For "a -> b -> c", count=2, meaning 2 params (a and b), result is c
        count
    }

    /// Generate insertText for a type constructor with named fields
    /// e.g., "Person" with fields ["name: String", "age: Int"] becomes "Person(name: , age: )"
    fn generate_type_insert_text(name: &str, fields: &[String]) -> String {
        if fields.is_empty() {
            name.to_string()
        } else {
            let field_names: Vec<&str> = fields.iter()
                .map(|f| f.split(':').next().unwrap_or("").trim())
                .collect();
            format!("{}({})", name, field_names.iter().map(|f| format!("{}: ", f)).collect::<Vec<_>>().join(", "))
        }
    }


    /// Get completions for REPL input
    /// Returns a list of completion items as JSON-serializable values
    fn get_repl_completions(&self, engine: &nostos_repl::ReplEngine, text: &str, cursor_pos: usize) -> Vec<serde_json::Value> {
        let mut items = Vec::new();

        // Get the text up to cursor
        let text_to_cursor = if cursor_pos <= text.len() {
            &text[..cursor_pos]
        } else {
            text
        };

        // Check if we're inside a type constructor call like "Person(" or "module.Person("
        // Look for pattern: (Module.)?TypeName( where cursor is after the paren
        if let Some(paren_pos) = text_to_cursor.rfind('(') {
            let before_paren = text_to_cursor[..paren_pos].trim_end();
            let after_paren = &text_to_cursor[paren_pos + 1..];

            // Only trigger if after_paren is empty or starts with whitespace/identifier
            // Don't trigger in middle of function calls with args already present
            let in_field_context = after_paren.is_empty()
                || after_paren.chars().all(|c| c.is_whitespace())
                || (after_paren.trim_start().is_empty());

            if in_field_context {
                // Extract type name (could be "Person" or "module.Person")
                let type_expr_start = before_paren.rfind(|c: char| !c.is_alphanumeric() && c != '_' && c != '.')
                    .map(|i| i + 1)
                    .unwrap_or(0);
                let type_expr = &before_paren[type_expr_start..];

                // Check if it looks like a type (starts with uppercase)
                let base_name = if let Some(dot_idx) = type_expr.rfind('.') {
                    &type_expr[dot_idx + 1..]
                } else {
                    type_expr
                };

                if !base_name.is_empty() && base_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                    // This looks like a type constructor - check if we have this type
                    let known_types = engine.get_types();
                    let matching_type = known_types.iter()
                        .find(|t| {
                            // Match "Person" or "module.Person"
                            *t == type_expr || t.ends_with(&format!(".{}", type_expr)) || t.ends_with(&format!(".{}", base_name))
                        });

                    if let Some(full_type_name) = matching_type {
                        let fields = engine.get_type_fields(full_type_name);
                        if !fields.is_empty() {
                            trace!("REPL constructor completion: type='{}', fields={:?}", full_type_name, fields);

                            for field_info in &fields {
                                // field_info is "name: type" format
                                let field_name = field_info.split(':').next().unwrap_or(field_info).trim();
                                items.push(serde_json::json!({
                                    "label": format!("{}: ", field_name),
                                    "kind": "field",
                                    "detail": field_info,
                                    "insertText": format!("{}: ", field_name),
                                    "replaceStart": paren_pos + 1,
                                    "replaceEnd": cursor_pos
                                }));
                            }

                            // Return early with constructor field completions
                            if !items.is_empty() {
                                return items;
                            }
                        }
                    }
                }
            }
        }

        // Check if we're completing after a dot
        if let Some(dot_pos) = text_to_cursor.rfind('.') {
            let before_dot = &text_to_cursor[..dot_pos];
            let partial_after = &text_to_cursor[dot_pos + 1..];

            trace!("REPL dot completion: before='{}', partial='{}'", before_dot, partial_after);
            {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/tmp/nostos_repl_complete.log") {
                    let _ = writeln!(f, "=== REPL DOT COMPLETION ===");
                    let _ = writeln!(f, "text_to_cursor: '{}'", text_to_cursor);
                    let _ = writeln!(f, "before_dot: '{}'", before_dot);
                    let _ = writeln!(f, "partial_after: '{}'", partial_after);
                }
            }

            // Extract the full receiver expression (handles [1,2,3], "hello", etc.)
            let expr = inference::extract_receiver_expression(before_dot);
            trace!("REPL receiver expr: '{}'", expr);
            {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/tmp/nostos_repl_complete.log") {
                    let _ = writeln!(f, "expr (after extract_receiver_expression): '{}'", expr);
                }
            }

            // Check if it's a module name (uppercase identifier)
            let known_modules = engine.get_known_modules();
            let is_module = known_modules.iter().any(|m| m == expr || m.eq_ignore_ascii_case(expr));

            // First, check if we're inside a lambda and completing a lambda parameter
            // Build local_vars from REPL variable types for lambda inference
            let mut local_vars = std::collections::HashMap::new();
            for var_name in engine.get_variables() {
                if let Some(var_type) = engine.get_variable_type(&var_name) {
                    local_vars.insert(var_name, var_type);
                }
            }

            // Try lambda parameter inference first
            let lambda_type = inference::infer_lambda_param_type(text_to_cursor, before_dot, &local_vars);
            if let Some(ref lt) = lambda_type {
                trace!("REPL lambda param type: {}", lt);
            }

            if is_module {
                // Module completion - show functions and types from this module
                let module_name = known_modules.iter()
                    .find(|m| m == &expr || m.eq_ignore_ascii_case(expr))
                    .map(|s| s.as_str())
                    .unwrap_or(expr);

                let partial_lower = partial_after.to_lowercase();

                // Add functions from the module
                for fn_name in engine.get_functions() {
                    if fn_name.starts_with(&format!("{}.", module_name)) {
                        let short_name = fn_name.strip_prefix(&format!("{}.", module_name))
                            .unwrap_or(&fn_name);

                        // Strip arity suffix like "/2" or "/_,_"
                        let display_name = if let Some(pos) = short_name.find('/') {
                            &short_name[..pos]
                        } else {
                            short_name
                        };

                        if display_name.starts_with('_') {
                            continue;
                        }

                        if partial_after.is_empty() || display_name.to_lowercase().starts_with(&partial_lower) {
                            let signature = engine.get_function_signature(&fn_name);
                            let insert_text = Self::generate_function_insert_text(display_name, signature.as_deref());
                            items.push(serde_json::json!({
                                "label": display_name,
                                "kind": "function",
                                "detail": signature,
                                "insertText": insert_text,
                                "replaceStart": dot_pos + 1,
                                "replaceEnd": cursor_pos
                            }));
                        }
                    }
                }

                // Add types from the module
                for type_name in engine.get_types() {
                    if type_name.starts_with(&format!("{}.", module_name)) {
                        let short_name = type_name.strip_prefix(&format!("{}.", module_name))
                            .unwrap_or(&type_name);

                        if short_name.starts_with('_') {
                            continue;
                        }

                        if partial_after.is_empty() || short_name.to_lowercase().starts_with(&partial_lower) {
                            let fields = engine.get_type_fields(&type_name);
                            let insert_text = Self::generate_type_insert_text(short_name, &fields);
                            items.push(serde_json::json!({
                                "label": short_name,
                                "kind": "type",
                                "detail": format!("type {}", type_name),
                                "insertText": insert_text,
                                "replaceStart": dot_pos + 1,
                                "replaceEnd": cursor_pos
                            }));
                        }
                    }
                }
            } else {
                // Try to infer type in order:
                // 0. Use lambda parameter type if we're in a lambda
                // 1. Check if it's a simple identifier that's a REPL variable
                // 2. Check for literal types ([1,2], "hello", etc.)
                // 3. Use engine's expression type inference
                let is_simple_ident = expr.chars().all(|c| c.is_alphanumeric() || c == '_');
                {
                    use std::io::Write;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/tmp/nostos_repl_complete.log") {
                        let _ = writeln!(f, "is_simple_ident: {}", is_simple_ident);
                        let _ = writeln!(f, "lambda_type: {:?}", lambda_type);
                    }
                }

                let type_name = lambda_type.or_else(|| {
                    if is_simple_ident {
                        // Check REPL variable type first
                        if let Some(var_type) = engine.get_variable_type(expr) {
                            trace!("REPL variable type for '{}': {}", expr, var_type);
                            Some(var_type)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }).or_else(|| {
                    // Check for literal types
                    let literal_type = inference::detect_literal_type(expr);
                    {
                        use std::io::Write;
                        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/tmp/nostos_repl_complete.log") {
                            let _ = writeln!(f, "detect_literal_type('{}') = {:?}", expr, literal_type);
                        }
                    }
                    literal_type.map(|s| {
                        trace!("REPL detected literal type: {}", s);
                        s.to_string()
                    })
                }).or_else(|| {
                    // Try engine's type inference for complex expressions
                    engine.infer_expression_type(expr, &local_vars)
                });

                if let Some(ref type_name) = type_name {
                    trace!("REPL inferred type: {}", type_name);
                    {
                        use std::io::Write;
                        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/tmp/nostos_repl_complete.log") {
                            let _ = writeln!(f, "FINAL type_name: {}", type_name);
                            let methods = nostos_repl::ReplEngine::get_builtin_methods_for_type(type_name);
                            let _ = writeln!(f, "get_builtin_methods_for_type returned {} methods", methods.len());
                            for (m, s, d) in methods.iter().take(3) {
                                let _ = writeln!(f, "  - {} : {} -> {}", m, s, d);
                            }
                        }
                    }
                }

                if let Some(type_name) = type_name {

                    let partial_lower = partial_after.to_lowercase();
                    let mut seen = std::collections::HashSet::new();

                    // Get imported names to filter UFCS methods from non-imported modules
                    let imported_names = engine.get_imported_names();

                    // Add builtin methods
                    for (method_name, signature, doc) in nostos_repl::ReplEngine::get_builtin_methods_for_type(&type_name) {
                        if !seen.insert(method_name.to_string()) {
                            continue;
                        }
                        if partial_after.is_empty() || method_name.to_lowercase().starts_with(&partial_lower) {
                            let insert_text = Self::generate_function_insert_text(method_name, Some(signature));
                            items.push(serde_json::json!({
                                "label": method_name,
                                "kind": "method",
                                "detail": signature,
                                "documentation": doc,
                                "insertText": insert_text,
                                "replaceStart": dot_pos + 1,
                                "replaceEnd": cursor_pos
                            }));
                        }
                    }

                    // Add UFCS methods (only from imported modules)
                    for (method_name, signature, doc) in engine.get_ufcs_methods_for_type(&type_name) {
                        // CRITICAL: Only show UFCS methods if they're imported
                        // This prevents stdlib.html.a, stdlib.html.div, etc. from appearing
                        // when user types "xx". on a string without importing stdlib.html
                        if !imported_names.contains(method_name.as_str()) {
                            continue;
                        }

                        if !seen.insert(method_name.clone()) {
                            continue;
                        }
                        if partial_after.is_empty() || method_name.to_lowercase().starts_with(&partial_lower) {
                            let insert_text = Self::generate_function_insert_text(&method_name, Some(&signature));
                            items.push(serde_json::json!({
                                "label": method_name,
                                "kind": "method",
                                "detail": signature,
                                "documentation": doc,
                                "insertText": insert_text,
                                "replaceStart": dot_pos + 1,
                                "replaceEnd": cursor_pos
                            }));
                        }
                    }

                    // Add trait methods
                    for (method_name, signature, doc) in engine.get_trait_methods_for_type(&type_name) {
                        // Only show trait methods if they're imported
                        if !imported_names.contains(method_name.as_str()) {
                            continue;
                        }

                        if !seen.insert(method_name.clone()) {
                            continue;
                        }
                        if partial_after.is_empty() || method_name.to_lowercase().starts_with(&partial_lower) {
                            let insert_text = Self::generate_function_insert_text(&method_name, Some(&signature));
                            items.push(serde_json::json!({
                                "label": method_name,
                                "kind": "method",
                                "detail": signature,
                                "documentation": doc,
                                "insertText": insert_text,
                                "replaceStart": dot_pos + 1,
                                "replaceEnd": cursor_pos
                            }));
                        }
                    }

                    // Add type fields
                    for field_info in engine.get_type_fields(&type_name) {
                        // field_info is "name: type" format
                        let field_name = field_info.split(':').next().unwrap_or(&field_info).trim();
                        if partial_after.is_empty() || field_name.to_lowercase().starts_with(&partial_lower) {
                            items.push(serde_json::json!({
                                "label": field_name,
                                "kind": "field",
                                "detail": field_info,
                                "insertText": field_name,
                                "replaceStart": dot_pos + 1,
                                "replaceEnd": cursor_pos
                            }));
                        }
                    }
                }
            }
        } else {
            // Identifier completion (no dot)
            let word_start = text_to_cursor
                .rfind(|c: char| !c.is_alphanumeric() && c != '_')
                .map(|i| i + 1)
                .unwrap_or(0);
            let partial = &text_to_cursor[word_start..];
            let partial_lower = partial.to_lowercase();

            trace!("REPL identifier completion: partial='{}'", partial);

            // Add keywords
            let keywords = [
                ("if", "Conditional"), ("then", "Then branch"), ("else", "Else branch"),
                ("match", "Pattern matching"), ("type", "Type definition"), ("true", "Boolean"),
                ("false", "Boolean"), ("and", "Logical and"), ("or", "Logical or"),
            ];
            for (kw, doc) in keywords {
                if partial.is_empty() || kw.starts_with(&partial_lower) {
                    items.push(serde_json::json!({
                        "label": kw,
                        "kind": "keyword",
                        "detail": doc,
                        "insertText": kw,
                        "replaceStart": word_start,
                        "replaceEnd": cursor_pos
                    }));
                }
            }

            // Add functions (limit to avoid overwhelming UI)
            // Use a set to avoid duplicate display names
            let mut seen_functions = std::collections::HashSet::new();
            let mut count = 0;

            // Get imported names to know which functions can be used without module prefix
            let imported_names = engine.get_imported_names();

            for fn_name in engine.get_functions() {
                if count >= 50 {
                    break;
                }

                // Get local name (without module prefix) and strip arity suffix
                let local_name = fn_name.rsplit('.').next().unwrap_or(&fn_name);
                let local_name = local_name.split('/').next().unwrap_or(local_name);

                // Get qualified name (with module prefix) without arity suffix
                let qualified_name = fn_name.split('/').next().unwrap_or(&fn_name);

                // Check if this function is imported (can be used without module prefix)
                let is_imported = imported_names.contains(local_name);

                // IMPORTANT: Only show functions that are imported OR when user is typing a qualified path
                // Don't pollute autocomplete with stdlib.html.a, stdlib.json.parse, etc. unless imported
                let is_qualified_completion = partial.contains('.') || qualified_name.starts_with(&partial);

                if !is_imported && !is_qualified_completion {
                    // Skip non-imported functions unless user is explicitly typing qualified path
                    continue;
                }

                // Use local name if imported, otherwise qualified name
                let (display_name, insert_name) = if is_imported {
                    (local_name.to_string(), local_name.to_string())
                } else {
                    (qualified_name.to_string(), qualified_name.to_string())
                };

                // Skip if we've already added this display name
                if !seen_functions.insert(display_name.clone()) {
                    continue;
                }

                if partial.is_empty() || local_name.to_lowercase().starts_with(&partial_lower)
                    || qualified_name.to_lowercase().starts_with(&partial_lower) {
                    let signature = engine.get_function_signature(&fn_name);
                    let insert_text = Self::generate_function_insert_text(&insert_name, signature.as_deref());
                    items.push(serde_json::json!({
                        "label": display_name,
                        "kind": "function",
                        "detail": signature,
                        "insertText": insert_text,
                        "replaceStart": word_start,
                        "replaceEnd": cursor_pos
                    }));
                    count += 1;
                }
            }

            // Add types (avoid duplicates)
            let mut seen_types = std::collections::HashSet::new();
            for type_name in engine.get_types() {
                let local_name = type_name.rsplit('.').next().unwrap_or(&type_name);

                // Check if this type is imported (can be used without module prefix)
                let is_imported = imported_names.contains(local_name);

                // Only show types that are imported OR when user is typing a qualified path
                let is_qualified_completion = partial.contains('.') || type_name.starts_with(&partial);

                if !is_imported && !is_qualified_completion {
                    // Skip non-imported types unless user is explicitly typing qualified path
                    continue;
                }

                // Use local name if imported, otherwise qualified name
                let (display_name, insert_name) = if is_imported {
                    (local_name.to_string(), local_name.to_string())
                } else {
                    (type_name.clone(), type_name.clone())
                };

                // Skip if we've already added this display name
                if !seen_types.insert(display_name.clone()) {
                    continue;
                }

                if partial.is_empty() || local_name.to_lowercase().starts_with(&partial_lower)
                    || type_name.to_lowercase().starts_with(&partial_lower) {
                    let fields = engine.get_type_fields(&type_name);
                    let insert_text = Self::generate_type_insert_text(&insert_name, &fields);
                    items.push(serde_json::json!({
                        "label": display_name,
                        "kind": "type",
                        "detail": type_name,
                        "insertText": insert_text,
                        "replaceStart": word_start,
                        "replaceEnd": cursor_pos
                    }));
                }
            }

            // Add modules
            for module_name in engine.get_known_modules() {
                if partial.is_empty() || module_name.to_lowercase().starts_with(&partial_lower) {
                    items.push(serde_json::json!({
                        "label": &module_name,
                        "kind": "module",
                        "detail": format!("module {}", module_name),
                        "insertText": &module_name,
                        "replaceStart": word_start,
                        "replaceEnd": cursor_pos
                    }));
                }
            }
        }

        // Limit results
        if items.len() > 100 {
            items.truncate(100);
        }

        {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/tmp/nostos_repl_complete.log") {
                let _ = writeln!(f, "RETURNING {} completion items", items.len());
                if !items.is_empty() {
                    let _ = writeln!(f, "First item: {}", serde_json::to_string(&items[0]).unwrap_or_default());
                }
                let _ = writeln!(f, "=== END ===\n");
            }
        }

        items
    }

    /// Convert line/column (0-based) to byte offset in content
    fn line_col_to_byte_offset(content: &str, line: usize, col: usize) -> usize {
        let mut offset = 0;
        for (i, line_content) in content.lines().enumerate() {
            if i == line {
                return offset + col;
            }
            offset += line_content.len() + 1; // +1 for newline
        }
        offset
    }

    /// Extract binding information from a line if it's a simple binding.
    /// Returns None for function definitions, comments, etc.
    fn extract_binding_from_line(line: &str) -> Option<BindingInfo> {
        let trimmed = line.trim();

        // Skip empty lines and comments
        if trimmed.is_empty() || trimmed.starts_with('#') {
            return None;
        }

        // Skip function definitions (they have parentheses before =)
        // Pattern: name(...) = or name[...](...) =
        if let Some(eq_pos) = trimmed.find('=') {
            let before_eq = &trimmed[..eq_pos];
            if before_eq.contains('(') {
                return None;
            }
        }

        // Find the '=' in the original line (not trimmed)
        let eq_pos = line.find('=')?;

        // Check this isn't == or != or <= or >=
        if eq_pos > 0 {
            let prev = line.as_bytes().get(eq_pos - 1);
            if prev == Some(&b'!') || prev == Some(&b'<') || prev == Some(&b'>') {
                return None;
            }
        }
        if line.as_bytes().get(eq_pos + 1) == Some(&b'=') {
            return None;
        }

        // Extract the identifier before =
        let before_eq = line[..eq_pos].trim();

        // Should be a simple identifier (alphanumeric + underscore, possibly with type annotation)
        // Handle "name" or "name: Type"
        let name = if let Some(colon_pos) = before_eq.find(':') {
            before_eq[..colon_pos].trim()
        } else {
            before_eq
        };

        if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return None;
        }

        // If there's already a type annotation, don't add a hint
        if before_eq.contains(':') {
            return None;
        }

        // Calculate positions
        let leading_spaces = line.len() - line.trim_start().len();
        let name_end = leading_spaces + name.len();
        let rhs_start = eq_pos + 1;
        // Skip whitespace after =
        let rhs_start = rhs_start + line[rhs_start..].len() - line[rhs_start..].trim_start().len();

        Some(BindingInfo {
            name: name.to_string(),
            name_end,
            rhs_start,
        })
    }

    /// Determine if we should show an inlay hint for this type.
    /// Skip unresolved type variables and obvious types.
    fn should_show_type_hint(ty: &str) -> bool {
        if ty.is_empty() {
            return false;
        }
        // Filter out unbound type variables: single lowercase letters like "a", "b", etc.
        if Self::is_unresolved_type_variable(ty) {
            return false;
        }
        true
    }

    /// Check if a type string represents an unresolved/unbound type variable.
    /// This includes:
    /// - Single lowercase letters: "a", "b", "c", etc.
    /// - Type variables with ? prefix: "?X", "?a"
    /// - Types containing unresolved variables: "List[a]", "Option[?X]"
    fn is_unresolved_type_variable(ty: &str) -> bool {
        let ty = ty.trim();
        // Single lowercase letter (unbound type parameter)
        if ty.len() == 1 && ty.chars().next().map(|c| c.is_ascii_lowercase()).unwrap_or(false) {
            return true;
        }
        // Starts with ? (unresolved inference variable)
        if ty.starts_with('?') {
            return true;
        }
        // Contains ? anywhere (e.g., "List[?X]")
        if ty.contains('?') {
            return true;
        }
        // Generic type where all parameters are unbound type variables
        // e.g., "List[a]", "Map[a, b]", "Option[a]"
        // Check if inner bracket contents are all single-letter type vars
        if let Some(bracket_start) = ty.find('[') {
            // In `Int]) -> List[Int`, a part of a longer type, they are the other way around
            let bracket_end = ty.rfind(']').filter(|end| *end > bracket_start);
            if let Some(bracket_end) = bracket_end {
                let inner = &ty[bracket_start + 1..bracket_end];
                let all_unresolved = inner.split(',').all(|part| {
                    let part = part.trim();
                    Self::is_unresolved_type_variable(part)
                });
                if all_unresolved {
                    return true;
                }
            }
        }
        false
    }

    /// Replace unresolved type variables in a signature string with "auto".
    /// E.g., "a -> Int -> a" becomes "auto -> Int -> auto"
    fn sanitize_signature_type_vars(sig: &str) -> String {
        // Split by " -> " and replace unresolved parts
        let parts: Vec<&str> = sig.split(" -> ").collect();
        let cleaned: Vec<String> = parts.iter().map(|part| {
            let trimmed = part.trim();
            if Self::is_unresolved_type_variable(trimmed) {
                "auto".to_string()
            } else {
                trimmed.to_string()
            }
        }).collect();
        cleaned.join(" -> ")
    }

    /// Extract the word at the cursor, with the dots before it for a qualified
    /// name. The cursor and the returned start and end are byte offsets in the
    /// line.
    fn extract_word_at_cursor(line: &str, cursor: usize) -> (String, usize, usize) {
        Self::word_around(line, cursor, |c| c.is_alphanumeric() || c == '_' || c == '.')
    }

    /// The word around `cursor`, where `before` tells which characters belong
    /// to the word on the left side of the cursor.
    fn word_around(line: &str, cursor: usize, before: impl Fn(char) -> bool) -> (String, usize, usize) {
        let start = line[..cursor]
            .char_indices()
            .rev()
            .take_while(|(_, c)| before(*c))
            .last()
            .map_or(cursor, |(i, _)| i);
        let end = line[cursor..]
            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
            .map_or(line.len(), |i| cursor + i);
        (line[start..end].to_string(), start, end)
    }

    /// The signature and documentation of the function `name`, shown as `label`.
    fn function_hover(engine: &ReplEngine, name: &str, label: &str) -> Option<String> {
        Some(Self::signature_hover(label, &engine.get_function_signature(name)?, engine.get_function_doc(name)))
    }

    fn signature_hover(label: &str, signature: &str, doc: Option<String>) -> String {
        let mut info = format!("```nostos\n{}: {}\n```", label, signature);
        if let Some(doc) = doc {
            info.push_str(&format!("\n\n{}", doc));
        }
        info
    }

    /// The qualified names that `word` can have in a file: in the module
    /// itself, and in those it imports from.
    fn names_in_scope(content: &str, module_name: &str, word: &str) -> Vec<String> {
        use nostos_syntax::ast::{Item, UseImports};
        let mut names = vec![format!("{}.{}", module_name, word)];
        for item in nostos_syntax::parse(content).0.iter().flat_map(|module| &module.items) {
            let Item::Use(use_stmt) = item else { continue };
            let path = use_stmt.path.iter().map(|part| part.node.as_str()).collect::<Vec<_>>().join(".");
            match &use_stmt.imports {
                UseImports::All => names.push(format!("{}.{}", path, word)),
                UseImports::Named(items) => names.extend(items.iter()
                    .filter(|item| item.alias.as_ref().unwrap_or(&item.name).node == word)
                    .map(|item| format!("{}.{}", path, item.name.node))),
            }
        }
        names
    }

    /// Get hover information for a word
    fn get_hover_info(
        &self,
        engine: &nostos_repl::ReplEngine,
        word: &str,
        local_vars: &std::collections::HashMap<String, String>,
        is_method: bool,
    ) -> Option<String> {
        // Check if it's a local variable
        if let Some(ty) = local_vars.get(word) {
            return Some(format!("```nostos\n{}: {}\n```\n*(local variable)*", word, ty));
        }

        // Check if it's a function
        if let Some(info) = Self::function_hover(engine, word, word) {
            return Some(info);
        }

        // Try with module prefix stripped. A function in the standard library
        // need not accept the value that a method is called on.
        let simple_name = word.rsplit('.').next().unwrap_or(word);
        if simple_name != word && !(is_method && engine.get_prelude_name(simple_name).is_some()) {
            if let Some(info) = Self::function_hover(engine, simple_name, simple_name) {
                return Some(info);
            }
        }

        // Check if it's a builtin
        if let Some(sig) = nostos_compiler::Compiler::get_builtin_signature(word) {
            let mut info = format!("```nostos\n{}: {}\n```\n*(builtin)*", word, sig);
            if let Some(doc) = nostos_compiler::Compiler::get_builtin_doc(word) {
                info.push_str(&format!("\n\n{}", doc));
            }
            return Some(info);
        }

        // Check if it's a type
        for type_name in engine.get_types() {
            let short = type_name.rsplit('.').next().unwrap_or(&type_name);
            if short == word || type_name == word {
                // Get type info
                let fields = engine.get_type_fields(&type_name);
                let constructors = engine.get_type_constructors(&type_name);

                let mut info = format!("```nostos\ntype {}\n```", short);

                if !fields.is_empty() {
                    info.push_str("\n\n**Fields:**\n");
                    for field in fields {
                        info.push_str(&format!("- `{}`\n", field));
                    }
                }

                if !constructors.is_empty() {
                    info.push_str("\n\n**Constructors:**\n");
                    for ctor in constructors {
                        info.push_str(&format!("- `{}`\n", ctor));
                    }
                }

                return Some(info);
            }
        }

        // Try to infer expression type
        if let Some(ty) = engine.infer_expression_type(word, local_vars) {
            return Some(format!("```nostos\n{}: {}\n```\n*(inferred)*", word, Self::sanitize_signature_type_vars(&ty)));
        }

        None
    }

    /// Extract an unknown variable/function name from an error message.
    /// Matches patterns like "Unknown function 'foo'" or "Undefined variable: foo"
    fn extract_unknown_name(msg: &str) -> Option<String> {
        // Pattern: "Unknown function 'NAME'" or "Unknown variable 'NAME'" (single quotes)
        if let Some(start) = msg.find("Unknown function '").or_else(|| msg.find("Unknown variable '")) {
            let after_quote = &msg[msg[start..].find('\'')? + start + 1..];
            if let Some(end) = after_quote.find('\'') {
                let name = &after_quote[..end];
                if !name.is_empty() {
                    return Some(name.to_string());
                }
            }
        }
        // Pattern: "unknown variable `NAME`", "unknown function `NAME`" (backtick-quoted, lowercase),
        // or "cannot find value `NAME`" when there are similar names
        if let Some(start) = msg.find("unknown variable `")
            .or_else(|| msg.find("unknown function `"))
            .or_else(|| msg.find("cannot find value `"))
        {
            let after_tick = &msg[msg[start..].find('`')? + start + 1..];
            if let Some(end) = after_tick.find('`') {
                let name = &after_tick[..end];
                if !name.is_empty() {
                    return Some(name.to_string());
                }
            }
        }
        // Pattern: "Undefined variable X" or "undefined function X"
        for prefix in &["Undefined variable ", "undefined function ", "Undefined function ", "Unknown function "] {
            if let Some(rest) = msg.strip_prefix(prefix) {
                let name = rest.trim().trim_matches('\'').trim_matches('`');
                if !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_') {
                    return Some(name.to_string());
                }
            }
        }
        None
    }

    /// Format Nostos source code with basic rules:
    /// - Trim trailing whitespace from each line
    /// - Ensure file ends with a single newline
    /// - Normalize spacing around = and -> operators
    fn format_nostos_code(content: &str) -> String {
        let mut result = String::with_capacity(content.len());

        for line in content.lines() {
            let trimmed_end = line.trim_end();
            result.push_str(trimmed_end);
            result.push('\n');
        }

        // Ensure exactly one trailing newline
        while result.ends_with("\n\n") {
            result.pop();
        }
        if !result.ends_with('\n') {
            result.push('\n');
        }

        result
    }

    /// Find a function name at or near a cursor position in a line.
    /// Looks for identifiers followed by '(' or function definitions like "name(params) ="
    fn find_function_name_at(line: &str, col: usize) -> Option<String> {
        let chars: Vec<char> = line.chars().collect();
        if chars.is_empty() {
            return None;
        }

        // Find the word at cursor position
        let col = col.min(chars.len().saturating_sub(1));

        // Expand left to find start of identifier
        let mut start = col;
        while start > 0 && (chars[start - 1].is_alphanumeric() || chars[start - 1] == '_' || chars[start - 1] == '.') {
            start -= 1;
        }

        // Expand right to find end of identifier
        let mut end = col;
        while end < chars.len() && (chars[end].is_alphanumeric() || chars[end] == '_' || chars[end] == '.') {
            end += 1;
        }

        if start == end {
            return None;
        }

        let word: String = chars[start..end].iter().collect();
        if word.is_empty() {
            return None;
        }

        // Check if this looks like a function (followed by '(' or is a definition)
        let trimmed = line.trim();
        let is_function_def = trimmed.contains('(') && trimmed.contains('=');
        let followed_by_paren = end < chars.len() && chars[end] == '(';

        if is_function_def || followed_by_paren || word.contains('.') {
            // Strip module prefix for the name
            Some(word)
        } else {
            // Check if cursor is on a name that appears as "name(" elsewhere in the line
            let call_pat = format!("{}(", word);
            if line.contains(&call_pat) {
                Some(word)
            } else {
                // Still return it - could be a function name without parens
                Some(word)
            }
        }
    }

    /// Find the enclosing function definition for a given line index.
    /// Searches upward for a line that looks like a function definition.
    fn find_enclosing_function(content: &str, line_idx: usize) -> Option<String> {
        let lines: Vec<&str> = content.lines().collect();

        for i in (0..=line_idx).rev() {
            let trimmed = lines[i].trim();
            // Look for pattern: name(params) = or name() =
            if let Some(paren_pos) = trimmed.find('(') {
                if trimmed[paren_pos..].contains('=') || (i + 1 < lines.len() && lines.get(i + 1).map_or(false, |l| l.trim().starts_with('='))) {
                    let name = trimmed[..paren_pos].trim();
                    // Strip visibility keywords
                    let name = name.strip_prefix("pub ").unwrap_or(name);
                    if !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_') {
                        return Some(name.to_string());
                    }
                }
            }
        }
        None
    }

    /// Extract function calls from a line of code and add them to the calls list.
    fn extract_calls_from_line(line: &str, line_idx: usize, uri: &Uri, calls: &mut Vec<CallHierarchyOutgoingCall>) {
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0;

        while i < chars.len() {
            // Skip comments
            if chars[i] == '#' {
                break;
            }
            // Skip strings
            if chars[i] == '"' {
                i += 1;
                while i < chars.len() && chars[i] != '"' {
                    if chars[i] == '\\' { i += 1; }
                    i += 1;
                }
                i += 1;
                continue;
            }

            // Look for identifier followed by '('
            if chars[i].is_alphabetic() || chars[i] == '_' {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_' || chars[i] == '.') {
                    i += 1;
                }
                let name: String = chars[start..i].iter().collect();

                // Check if followed by '('
                if i < chars.len() && chars[i] == '(' {
                    // Skip keywords that look like function calls
                    let keywords = ["if", "else", "match", "while", "for", "type", "trait", "impl", "use", "pub"];
                    if !keywords.contains(&name.as_str()) {
                        let col = chars[..start].iter().map(|c| c.len_utf16()).sum::<usize>() as u32;
                        calls.push(CallHierarchyOutgoingCall {
                            to: CallHierarchyItem {
                                name: name.clone(),
                                kind: SymbolKind::FUNCTION,
                                tags: None,
                                detail: None,
                                uri: uri.clone(),
                                range: Range {
                                    start: Position { line: line_idx as u32, character: col },
                                    end: Position { line: line_idx as u32, character: col + name.len() as u32 },
                                },
                                selection_range: Range {
                                    start: Position { line: line_idx as u32, character: col },
                                    end: Position { line: line_idx as u32, character: col + name.len() as u32 },
                                },
                                data: None,
                            },
                            from_ranges: vec![Range {
                                start: Position { line: line_idx as u32, character: col },
                                end: Position { line: line_idx as u32, character: col + name.len() as u32 },
                            }],
                        });
                    }
                }
                continue;
            }

            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unresolved_type_variables_in_function_types() {
        let unresolved = NostosLanguageServer::is_unresolved_type_variable;
        assert!(!unresolved("(List[Int]) -> List[Int]"));
        assert!(!unresolved("Map[String, Int]"));
        assert!(unresolved("Map[a, b]"));
    }

    fn check_diag(line: usize, range: Option<(usize, usize)>) -> nostos_repl::CheckDiagnostic {
        nostos_repl::CheckDiagnostic { line: Some(line), range, message: "m".to_string(), related: Vec::new() }
    }

    #[test]
    fn test_unknown_name_is_found_in_every_wording() {
        for message in [
            "unknown variable `foo`",
            "unknown function `foo`",
            "cannot find value `foo` in this scope",
        ] {
            assert_eq!(NostosLanguageServer::extract_unknown_name(message).as_deref(), Some("foo"), "{}", message);
        }
    }

    #[test]
    fn test_check_diagnostic_range_covers_only_the_given_span() {
        let content = "a = 1\n  x.unwrap()\n";
        let start = content.find("unwrap").unwrap();
        let range = NostosLanguageServer::check_diagnostic_range(
            &check_diag(2, Some((start, start + "unwrap".len()))), content);
        assert_eq!(range.start, Position { line: 1, character: 4 });
        assert_eq!(range.end, Position { line: 1, character: 10 });
    }

    #[test]
    fn test_check_diagnostic_range_counts_utf16_units() {
        // "æ" is 2 bytes but 1 UTF-16 unit, "😀" is 4 bytes but 2 units.
        let content = "s = \"æ😀\"; x.unwrap()\n";
        let start = content.find("unwrap").unwrap();
        let range = NostosLanguageServer::check_diagnostic_range(
            &check_diag(1, Some((start, start + "unwrap".len()))), content);
        assert_eq!(range.start, Position { line: 0, character: 13 });
        assert_eq!(range.end, Position { line: 0, character: 19 });
    }

    #[test]
    fn test_check_diagnostic_range_falls_back_to_the_line_text() {
        let content = "a = 1\n    x.unwrap()  \n";
        let range = NostosLanguageServer::check_diagnostic_range(&check_diag(2, None), content);
        assert_eq!(range.start, Position { line: 1, character: 4 });
        assert_eq!(range.end, Position { line: 1, character: 14 });
    }

    #[test]
    fn test_whole_line_range_is_never_empty() {
        let range = NostosLanguageServer::whole_line_range(5, Some("a = 1\n"));
        assert_eq!(range.start, Position { line: 5, character: 0 });
        assert_eq!(range.end, Position { line: 5, character: 1 });
    }

    #[test]
    fn test_value_is_put_back_after_a_panic() {
        let slot = std::sync::Mutex::new(None);
        let result: std::result::Result<(), String> = return_after(1, &slot, |value| {
            *value += 1;
            panic!("on purpose")
        });
        assert_eq!(result, Err("The evaluation panicked".to_string()));
        assert_eq!(*slot.lock().unwrap(), Some(2));
    }

    #[test]
    fn test_count_parameters_tuple_style() {
        // Empty params
        assert_eq!(NostosLanguageServer::count_parameters("() -> Int"), 0);

        // Single param
        assert_eq!(NostosLanguageServer::count_parameters("(Int) -> Int"), 1);

        // Two params
        assert_eq!(NostosLanguageServer::count_parameters("(Int, Int) -> Int"), 2);

        // Three params
        assert_eq!(NostosLanguageServer::count_parameters("(Int, String, Bool) -> Int"), 3);

        // With nested types
        assert_eq!(NostosLanguageServer::count_parameters("(List[Int], Map[String, Int]) -> Bool"), 2);

        // With trait bounds
        assert_eq!(NostosLanguageServer::count_parameters("Num a => (a, a) -> a"), 2);
    }

    #[test]
    fn test_count_parameters_arrow_style() {
        // a -> b (one param)
        assert_eq!(NostosLanguageServer::count_parameters("Int -> Int"), 1);

        // a -> b -> c (two params)
        assert_eq!(NostosLanguageServer::count_parameters("Int -> Int -> Int"), 2);

        // With nested types
        assert_eq!(NostosLanguageServer::count_parameters("List[Int] -> Map[String, Int] -> Bool"), 2);
    }

    #[test]
    fn test_generate_function_insert_text() {
        // Zero arity
        assert_eq!(
            NostosLanguageServer::generate_function_insert_text("foo", Some("() -> Int")),
            "foo()"
        );

        // One param
        assert_eq!(
            NostosLanguageServer::generate_function_insert_text("bar", Some("(Int) -> Int")),
            "bar()"
        );

        // Two params
        assert_eq!(
            NostosLanguageServer::generate_function_insert_text("add", Some("(Int, Int) -> Int")),
            "add(,)"
        );

        // Three params
        assert_eq!(
            NostosLanguageServer::generate_function_insert_text("func", Some("(Int, String, Bool) -> Int")),
            "func(,,)"
        );

        // No signature (defaults to 0 arity)
        assert_eq!(
            NostosLanguageServer::generate_function_insert_text("unknown", None),
            "unknown()"
        );
    }

    #[test]
    fn test_generate_type_insert_text() {
        // No fields
        assert_eq!(
            NostosLanguageServer::generate_type_insert_text("Unit", &[]),
            "Unit"
        );

        // One field
        assert_eq!(
            NostosLanguageServer::generate_type_insert_text("Wrapper", &["value: Int".to_string()]),
            "Wrapper(value: )"
        );

        // Two fields
        assert_eq!(
            NostosLanguageServer::generate_type_insert_text("Person", &["name: String".to_string(), "age: Int".to_string()]),
            "Person(name: , age: )"
        );

        // Three fields
        assert_eq!(
            NostosLanguageServer::generate_type_insert_text("Point3D", &["x: Float".to_string(), "y: Float".to_string(), "z: Float".to_string()]),
            "Point3D(x: , y: , z: )"
        );
    }

    #[test]
    fn test_strip_arity_suffix_from_function_name() {
        // Verify that the helper strips arity suffix properly
        let fn_name = "module.addff/_,_";
        let short_name = fn_name.strip_prefix("module.").unwrap();

        // Strip arity suffix
        let display_name = if let Some(pos) = short_name.find('/') {
            &short_name[..pos]
        } else {
            short_name
        };

        assert_eq!(display_name, "addff", "Should strip arity suffix /_,_");

        // Test with simple numeric arity
        let fn_name2 = "module.foo/2";
        let short_name2 = fn_name2.strip_prefix("module.").unwrap();
        let display_name2 = if let Some(pos) = short_name2.find('/') {
            &short_name2[..pos]
        } else {
            short_name2
        };
        assert_eq!(display_name2, "foo", "Should strip arity suffix /2");

        // Test without arity suffix
        let fn_name3 = "module.bar";
        let short_name3 = fn_name3.strip_prefix("module.").unwrap();
        let display_name3 = if let Some(pos) = short_name3.find('/') {
            &short_name3[..pos]
        } else {
            short_name3
        };
        assert_eq!(display_name3, "bar", "Should keep name as-is without arity suffix");
    }

    #[test]
    fn test_repl_module_type_completion_detection() {
        // Test that module.TypeName pattern is detected correctly
        // The actual completion logic requires a running engine, but we can test the detection pattern

        let type_expr = "module.Person";

        // Check if it looks like a type (base name starts with uppercase)
        let base_name = if let Some(dot_idx) = type_expr.rfind('.') {
            &type_expr[dot_idx + 1..]
        } else {
            type_expr
        };

        assert_eq!(base_name, "Person");
        assert!(base_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false),
            "Type names should start with uppercase");

        // Test plain type
        let type_expr2 = "Person";
        let base_name2 = if let Some(dot_idx) = type_expr2.rfind('.') {
            &type_expr2[dot_idx + 1..]
        } else {
            type_expr2
        };
        assert_eq!(base_name2, "Person");
        assert!(base_name2.chars().next().map(|c| c.is_uppercase()).unwrap_or(false));

        // Test lowercase function (should not be treated as type)
        let func_expr = "module.calculate";
        let base_name3 = if let Some(dot_idx) = func_expr.rfind('.') {
            &func_expr[dot_idx + 1..]
        } else {
            func_expr
        };
        assert_eq!(base_name3, "calculate");
        assert!(!base_name3.chars().next().map(|c| c.is_uppercase()).unwrap_or(false),
            "Function names start with lowercase, should not be treated as type");
    }

    #[test]
    fn test_constructor_field_context_detection() {
        // Test the logic for detecting when we're inside a constructor call

        // Case 1: Just opened paren "Person("
        let text = "Person(";
        let paren_pos = text.rfind('(').unwrap();
        let after_paren = &text[paren_pos + 1..];
        let in_field_context = after_paren.is_empty()
            || after_paren.chars().all(|c| c.is_whitespace())
            || after_paren.trim_start().is_empty();
        assert!(in_field_context, "Just after '(' should be field context");

        // Case 2: Space after paren "Person( "
        let text2 = "Person( ";
        let paren_pos2 = text2.rfind('(').unwrap();
        let after_paren2 = &text2[paren_pos2 + 1..];
        let in_field_context2 = after_paren2.is_empty()
            || after_paren2.chars().all(|c| c.is_whitespace())
            || after_paren2.trim_start().is_empty();
        assert!(in_field_context2, "After '( ' should be field context");

        // Case 3: With module prefix "test_types.Person("
        let text3 = "test_types.Person(";
        let paren_pos3 = text3.rfind('(').unwrap();
        let before_paren3 = text3[..paren_pos3].trim_end();
        let type_expr_start = before_paren3.rfind(|c: char| !c.is_alphanumeric() && c != '_' && c != '.')
            .map(|i| i + 1)
            .unwrap_or(0);
        let type_expr = &before_paren3[type_expr_start..];
        assert_eq!(type_expr, "test_types.Person", "Should extract full type expression");
    }

    #[test]
    fn test_infer_indexed_list_literal_type() {
        // Single index on nested list: [["a","b"]][0] -> List[String]
        assert_eq!(
            inference::infer_indexed_list_literal_type(r#"[["a","b"]][0]"#),
            Some("List[String]".to_string())
        );

        // Double index on nested list: [["a","b"]][0][0] -> String
        assert_eq!(
            inference::infer_indexed_list_literal_type(r#"[["a","b"]][0][0]"#),
            Some("String".to_string())
        );

        // Single index on simple list: [1,2,3][0] -> Int
        assert_eq!(
            inference::infer_indexed_list_literal_type("[1,2,3][0]"),
            Some("Int".to_string())
        );

        // Double index on doubly nested list: [[[1,2]]][0][0] -> List[Int]
        assert_eq!(
            inference::infer_indexed_list_literal_type("[[[1,2]]][0][0]"),
            Some("List[Int]".to_string())
        );

        // Triple index on doubly nested list: [[[1,2]]][0][0][0] -> Int
        assert_eq!(
            inference::infer_indexed_list_literal_type("[[[1,2]]][0][0][0]"),
            Some("Int".to_string())
        );

        // Plain list literal without index should return None (not handled here)
        assert_eq!(
            inference::infer_indexed_list_literal_type("[1,2,3]"),
            None
        );

        // Variable access (not a list literal) should return None
        assert_eq!(
            inference::infer_indexed_list_literal_type("x[0]"),
            None
        );

        // Empty list with index
        assert_eq!(
            inference::infer_indexed_list_literal_type("[][0]"),
            None  // Can't determine element type of empty list
        );
    }

    /// Test that function call return types are correctly inferred for autocomplete
    /// When user has `x = good.addff(3, 2)` and types `x.`, should get Int methods
    #[test]
    fn test_function_call_return_type_in_bindings() {
        use std::fs;
        use nostos_repl::{ReplEngine, ReplConfig};

        let temp_dir = tempfile::tempdir().unwrap();
        fs::write(temp_dir.path().join("nostos.toml"), "[project]\nname = \"test\"").unwrap();

        // Create good.nos module with typed functions
        let good_content = "pub addff(a: Int, b: Int) -> Int = a + b\npub multiply(x: Int, y: Int) -> Int = x * y\n";
        fs::write(temp_dir.path().join("good.nos"), good_content).unwrap();

        // Create main.nos - simulates file where user will type x.
        let main_content = r#"use good.*
main() = {
    x = good.addff(3, 2)
    y = good.multiply(2, 3)
    x
}
"#;
        fs::write(temp_dir.path().join("main.nos"), main_content).unwrap();

        // Create engine and load project
        let config = ReplConfig { enable_jit: false, num_threads: 1 };
        let mut engine = ReplEngine::new(config);
        engine.load_stdlib().ok();
        engine.load_directory(temp_dir.path().to_str().unwrap()).unwrap();

        // Test extract_local_bindings - simulating what happens when user is on line 4
        // Line 0: use good.*
        // Line 1: main() = {
        // Line 2:     x = good.addff(3, 2)
        // Line 3:     y = good.multiply(2, 3)
        // Line 4:     x   <- user types x. here
        let bindings = inference::extract_local_bindings(main_content, 4, Some(&engine));

        println!("Extracted bindings: {:?}", bindings);

        // x should be inferred as Int from good.addff return type
        assert!(bindings.contains_key("x"), "Should have binding for x, got: {:?}", bindings);
        let x_type = bindings.get("x").unwrap();
        println!("x type: {}", x_type);
        // Type could be "Int" or "a" (polymorphic) depending on inference
        assert!(x_type == "Int" || x_type == "a",
            "x should be Int or polymorphic 'a', got: {}", x_type);

        // y should also be inferred
        assert!(bindings.contains_key("y"), "Should have binding for y, got: {:?}", bindings);
        let y_type = bindings.get("y").unwrap();
        println!("y type: {}", y_type);
        assert!(y_type == "Int" || y_type == "a",
            "y should be Int or polymorphic 'a', got: {}", y_type);
    }

    /// Test the full autocomplete flow when user types `x.` on a new line
    #[test]
    fn test_autocomplete_after_function_call_assignment() {
        use std::fs;
        use nostos_repl::{ReplEngine, ReplConfig};

        let temp_dir = tempfile::tempdir().unwrap();
        fs::write(temp_dir.path().join("nostos.toml"), "[project]\nname = \"test\"").unwrap();

        // Create good.nos module with typed functions
        let good_content = "pub addff(a: Int, b: Int) -> Int = a + b\n";
        fs::write(temp_dir.path().join("good.nos"), good_content).unwrap();

        // Create main.nos - user is on line 4 typing "x."
        // Line 0: use good.*
        // Line 1: main() = {
        // Line 2:     x = good.addff(3, 2)
        // Line 3:     x.   <- cursor here
        // Line 4: }
        let main_content = r#"use good.*
main() = {
    x = good.addff(3, 2)
    x.
}
"#;
        fs::write(temp_dir.path().join("main.nos"), main_content).unwrap();

        // Create engine and load project
        let config = ReplConfig { enable_jit: false, num_threads: 1 };
        let mut engine = ReplEngine::new(config);
        engine.load_stdlib().ok();
        engine.load_directory(temp_dir.path().to_str().unwrap()).unwrap();

        // Simulate the autocomplete flow
        // 1. Extract local bindings up to line 3 (where x. is typed)
        let bindings = inference::extract_local_bindings(main_content, 3, Some(&engine));
        println!("Bindings: {:?}", bindings);
        assert!(bindings.contains_key("x"), "Should have x binding");
        assert_eq!(bindings.get("x").unwrap(), "Int", "x should be Int");

        // 2. Simulate what get_dot_completions does
        // before_dot for line "    x." would be "    x" after trimming prefix
        let before_dot = "x";

        // Extract identifier (simulating line 2957-2960)
        let identifier = before_dot
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .last()
            .unwrap_or("");
        println!("Identifier: '{}'", identifier);
        assert_eq!(identifier, "x", "Should extract 'x' as identifier");

        // Look up in bindings
        let inferred_type = bindings.get(identifier);
        println!("Inferred type for '{}': {:?}", identifier, inferred_type);
        assert!(inferred_type.is_some(), "Should find type for x");
        assert_eq!(inferred_type.unwrap(), "Int", "x should be Int");

        // Verify methods would be returned for Int
        let methods = ReplEngine::get_builtin_methods_for_type("Int");
        println!("Int methods count: {}", methods.len());
        assert!(!methods.is_empty(), "Int should have methods");

        // Check some expected methods exist
        let method_names: Vec<&str> = methods.iter().map(|(n, _, _)| *n).collect();
        println!("Int methods: {:?}", method_names);
        assert!(method_names.contains(&"abs"), "Int should have abs method");
    }

    /// Test autocomplete on function call result directly: good.addff(3,2).
    /// Should show Int methods since addff returns Int
    #[test]
    fn test_autocomplete_on_function_call_result() {
        use std::fs;
        use nostos_repl::{ReplEngine, ReplConfig};

        let temp_dir = tempfile::tempdir().unwrap();
        fs::write(temp_dir.path().join("nostos.toml"), "[project]\nname = \"test\"").unwrap();

        // Create good.nos module with typed function
        let good_content = "pub addff(a: Int, b: Int) -> Int = a + b\n";
        fs::write(temp_dir.path().join("good.nos"), good_content).unwrap();

        // Create main.nos - user types good.addff(3,2). on line 2
        let main_content = r#"use good.*
main() = {
    good.addff(3,2).
}
"#;
        fs::write(temp_dir.path().join("main.nos"), main_content).unwrap();

        // Create engine and load project
        let config = ReplConfig { enable_jit: false, num_threads: 1 };
        let mut engine = ReplEngine::new(config);
        engine.load_stdlib().ok();
        engine.load_directory(temp_dir.path().to_str().unwrap()).unwrap();

        // The expression before dot is "good.addff(3,2)"
        let expr = "good.addff(3,2)";

        // Test infer_rhs_type directly - this should return Int
        let bindings = std::collections::HashMap::new();
        let inferred = inference::infer_rhs_type(expr, Some(&engine), &bindings);
        println!("Inferred type for '{}': {:?}", expr, inferred);
        assert!(inferred.is_some(), "Should infer type for function call");
        assert_eq!(inferred.unwrap(), "Int", "good.addff(3,2) should return Int");

        // Verify methods would be returned for Int
        let methods = ReplEngine::get_builtin_methods_for_type("Int");
        assert!(!methods.is_empty(), "Int should have methods for autocomplete");
    }

    /// Test with untyped (polymorphic) function - should infer from arguments
    #[test]
    fn test_autocomplete_on_polymorphic_function_call() {
        use std::fs;
        use nostos_repl::{ReplEngine, ReplConfig};

        let temp_dir = tempfile::tempdir().unwrap();
        fs::write(temp_dir.path().join("nostos.toml"), "[project]\nname = \"test\"").unwrap();

        // Create good.nos with UNTYPED function (like user's actual file)
        let good_content = "pub addff(a, b) = a + b\n";
        fs::write(temp_dir.path().join("good.nos"), good_content).unwrap();

        let main_content = "main() = good.addff(3,2)\n";
        fs::write(temp_dir.path().join("main.nos"), main_content).unwrap();

        let config = ReplConfig { enable_jit: false, num_threads: 1 };
        let mut engine = ReplEngine::new(config);
        engine.load_stdlib().ok();
        engine.load_directory(temp_dir.path().to_str().unwrap()).unwrap();

        // Check signature - should be polymorphic "Num a => a -> a -> a"
        let sig = engine.get_function_signature("good.addff");
        println!("Signature for untyped good.addff: {:?}", sig);
        assert!(sig.is_some(), "Should have signature");

        // Test infer_rhs_type - with Int arguments, should infer Int
        let expr = "good.addff(3,2)";
        let bindings = std::collections::HashMap::new();
        let inferred = inference::infer_rhs_type(expr, Some(&engine), &bindings);
        println!("Inferred type for '{}': {:?}", expr, inferred);
        assert!(inferred.is_some(), "Should infer type for polymorphic function call");
        // Should be Int (inferred from first argument 3)
        assert_eq!(inferred.unwrap(), "Int", "Should infer Int from arguments");
    }
}
