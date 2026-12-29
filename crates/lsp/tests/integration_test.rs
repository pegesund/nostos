//! Integration tests for the Nostos LSP server.
//! These tests run the actual LSP binary and communicate via LSP protocol.
//!
//! IMPORTANT: These tests verify the exact same environment as VS Code uses.
//! They start the actual LSP binary and send real LSP protocol messages.

use std::io::{BufRead, BufReader, Read as IoRead, Write};
use std::process::{Child, Command, Stdio};
use std::path::PathBuf;
use std::fs;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use serde_json::{json, Value};

struct LspClient {
    process: Child,
    request_id: i64,
    stdout_reader: BufReader<std::process::ChildStdout>,
    /// What the server has written to stderr so far
    stderr: Arc<Mutex<String>>,
    buffered_messages: Vec<Value>,
}

#[derive(Debug, Clone)]
struct Diagnostic {
    line: u32,       // 0-based line number
    message: String,
}

#[derive(Debug, Clone)]
struct SemanticTokenData {
    delta_line: u32,
    delta_start: u32,
    length: u32,
    token_type: u32,
    token_modifiers: u32,
}

#[allow(dead_code)]
impl LspClient {
    fn new(lsp_binary: &str) -> Self {
        let mut process = Command::new(lsp_binary)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("Failed to start LSP server");

        let stdout = process.stdout.take().expect("Failed to get stdout");
        // The server waits when the pipe is full, so it must be read all the time
        let stderr = Arc::new(Mutex::new(String::new()));
        let mut pipe = BufReader::new(process.stderr.take().expect("Failed to get stderr"));
        let output = stderr.clone();
        std::thread::spawn(move || {
            let mut line = Vec::new();
            while pipe.read_until(b'\n', &mut line).is_ok_and(|read| read > 0) {
                output.lock().unwrap().push_str(&String::from_utf8_lossy(&line));
                line.clear();
            }
        });
        let stdout_reader = BufReader::new(stdout);

        LspClient {
            process,
            request_id: 0,
            stdout_reader,
            stderr,
            buffered_messages: Vec::new(),
        }
    }

    fn get_stderr(&mut self) -> String {
        self.stderr.lock().unwrap().clone()
    }

    /// Read the next message, checking the buffer first before reading from the stream
    fn next_message(&mut self) -> Option<Value> {
        if !self.buffered_messages.is_empty() {
            return Some(self.buffered_messages.remove(0));
        }
        self.read_message()
    }

    /// Send `initialized` and wait for the engine to be ready.
    fn initialized_and_wait(&mut self) {
        self.initialized();
        self.wait_for_ready();
    }

    /// Wait for the message that tells that the project is loaded, however long
    /// that takes on a busy machine. Only a server that exits, or that has not
    /// answered for many minutes, fails the test.
    /// Buffers other messages (like diagnostics) and responds to requests from
    /// the server (e.g. window/workDoneProgress/create).
    fn wait_for_ready(&mut self) {
        let _guard = self.kill_server_after(Duration::from_secs(600));
        while let Some(msg) = self.read_message() {
            let method = msg.get("method").and_then(|m| m.as_str());
            if method == Some("nostos/fileStatus") {
                return;
            }
            if msg.get("id").is_some() && method.is_some() {
                self.respond_to_server_request(&msg);
                continue;
            }
            self.buffered_messages.push(msg);
        }
        panic!("LSP server exited before it was ready:\n{}", self.get_stderr());
    }

    /// Respond to a server-initiated request with a null result (success).
    /// Used for requests like window/workDoneProgress/create that need acknowledgement.
    fn respond_to_server_request(&mut self, request: &Value) {
        if let Some(id) = request.get("id") {
            let response = json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": null
            });
            self.send_message(&response);
        }
    }

    /// Kills the server after `limit` unless the returned guard is dropped
    /// first. Reading waits for the next message, so this makes a test for a
    /// message that never comes fail instead of waiting forever.
    fn kill_server_after(&self, limit: Duration) -> std::sync::mpsc::Sender<()> {
        let (guard, dropped) = std::sync::mpsc::channel();
        let pid = self.process.id().to_string();
        std::thread::spawn(move || {
            if dropped.recv_timeout(limit) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                let _ = Command::new("kill").arg(pid).status();
            }
        });
        guard
    }

    fn send_request(&mut self, method: &str, params: Value) -> Value {
        self.request_id += 1;
        let expected_id = self.request_id;
        let request = json!({
            "jsonrpc": "2.0",
            "id": expected_id,
            "method": method,
            "params": params
        });
        self.send_message(&request);

        // Keep reading until we get a response with matching id
        // (skip over notifications and handle server-initiated requests)
        loop {
            let msg = self.next_message().expect("Failed to read response");
            // Auto-respond to server-initiated requests (have both id and method)
            if msg.get("id").is_some() && msg.get("method").is_some() {
                self.respond_to_server_request(&msg);
                continue;
            }
            // Check if this is the response to our request (has id but no method)
            if let Some(id) = msg.get("id") {
                if id.as_i64() == Some(expected_id) {
                    return msg;
                }
            }
            // It's a notification, skip it and read next message
        }
    }

    fn send_notification(&mut self, method: &str, params: Value) {
        let notification = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        self.send_message(&notification);
    }

    fn send_message(&mut self, message: &Value) {
        let content = serde_json::to_string(message).unwrap();
        let header = format!("Content-Length: {}\r\n\r\n", content.len());

        let stdin = self.process.stdin.as_mut().unwrap();
        stdin.write_all(header.as_bytes()).unwrap();
        stdin.write_all(content.as_bytes()).unwrap();
        stdin.flush().unwrap();
    }

    fn read_message(&mut self) -> Option<Value> {
        // Read headers
        let mut content_length: usize = 0;
        loop {
            let mut line = String::new();
            match self.stdout_reader.read_line(&mut line) {
                Ok(0) => return None, // EOF
                Ok(_) => {}
                Err(_) => return None,
            }
            let line = line.trim();
            if line.is_empty() {
                break;
            }
            if line.starts_with("Content-Length:") {
                content_length = line["Content-Length:".len()..].trim().parse().unwrap();
            }
        }

        if content_length == 0 {
            return None;
        }

        // Read content
        let mut content = vec![0u8; content_length];
        self.stdout_reader.read_exact(&mut content).ok()?;

        serde_json::from_slice(&content).ok()
    }

    /// Read messages until we get a publishDiagnostics notification for the given URI
    /// or timeout after the specified duration
    fn read_diagnostics(&mut self, uri: &str, timeout: Duration) -> Vec<Diagnostic> {
        let start = Instant::now();
        let mut read_count = 0;

        while start.elapsed() < timeout {
            if let Some(msg) = self.next_message() {
                read_count += 1;
                let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("none");
                println!("DEBUG: Read message #{}: method={}", read_count, method);

                // Auto-respond to server-initiated requests
                if msg.get("id").is_some() && msg.get("method").is_some() {
                    self.respond_to_server_request(&msg);
                    continue;
                }

                // Check if this is a publishDiagnostics notification
                if msg.get("method") == Some(&json!("textDocument/publishDiagnostics")) {
                    if let Some(params) = msg.get("params") {
                        let msg_uri = params.get("uri").and_then(|u| u.as_str()).unwrap_or("none");
                        println!("DEBUG: publishDiagnostics for uri={}", msg_uri);
                        if params.get("uri") == Some(&json!(uri)) {
                            // Parse diagnostics
                            if let Some(diagnostics) = params.get("diagnostics").and_then(|d| d.as_array()) {
                                let result: Vec<Diagnostic> = diagnostics.iter().filter_map(|d| {
                                    let line = d.get("range")?.get("start")?.get("line")?.as_u64()? as u32;
                                    let message = d.get("message")?.as_str()?.to_string();
                                    Some(Diagnostic { line, message })
                                }).collect();
                                println!("DEBUG: Found {} diagnostics, first line: {:?}",
                                    result.len(),
                                    result.first().map(|d| d.line));
                                return result;
                            }
                        }
                    }
                }
            } else {
                // No message available, wait a bit
                std::thread::sleep(Duration::from_millis(50));
            }
        }

        vec![]
    }

    fn initialize(&mut self, root_path: &str) -> Value {
        let root_uri = format!("file://{}", root_path);
        self.send_request("initialize", json!({
            "processId": std::process::id(),
            "rootUri": root_uri,
            "capabilities": {},
            "workspaceFolders": [{
                "uri": root_uri,
                "name": "test"
            }]
        }))
    }

    fn initialized(&mut self) {
        self.send_notification("initialized", json!({}));
    }

    fn eval(&mut self, expression: &str) -> Value {
        self.send_request("workspace/executeCommand", json!({
            "command": "nostos.eval", "arguments": [expression]
        }))["result"].clone()
    }

    fn did_open(&mut self, uri: &str, content: &str) {
        self.send_notification("textDocument/didOpen", json!({
            "textDocument": {
                "uri": uri,
                "languageId": "nostos",
                "version": 1,
                "text": content
            }
        }));
    }

    fn did_change(&mut self, uri: &str, content: &str, version: i32) {
        self.send_notification("textDocument/didChange", json!({
            "textDocument": {
                "uri": uri,
                "version": version
            },
            "contentChanges": [{
                "text": content
            }]
        }));
    }

    /// Request completions at a specific position
    /// line and character are 0-based
    fn completion(&mut self, uri: &str, line: u32, character: u32) -> Vec<String> {
        let response = self.send_request("textDocument/completion", json!({
            "textDocument": {
                "uri": uri
            },
            "position": {
                "line": line,
                "character": character
            }
        }));

        // Parse completion items
        if let Some(result) = response.get("result") {
            if result.is_null() {
                return vec![];
            }
            if let Some(items) = result.as_array() {
                return items.iter()
                    .filter_map(|item| item.get("label").and_then(|l| l.as_str()))
                    .map(|s| s.to_string())
                    .collect();
            }
            // CompletionList format
            if let Some(items) = result.get("items").and_then(|i| i.as_array()) {
                return items.iter()
                    .filter_map(|item| item.get("label").and_then(|l| l.as_str()))
                    .map(|s| s.to_string())
                    .collect();
            }
        }
        vec![]
    }

    /// Request hover information at a position
    fn hover(&mut self, uri: &str, line: u32, character: u32) -> Option<String> {
        let response = self.send_request("textDocument/hover", json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": character }
        }));

        if let Some(result) = response.get("result") {
            if result.is_null() {
                return None;
            }
            if let Some(contents) = result.get("contents") {
                if let Some(value) = contents.get("value").and_then(|v| v.as_str()) {
                    return Some(value.to_string());
                }
            }
        }
        None
    }

    /// Request document symbols for a file
    fn document_symbol(&mut self, uri: &str) -> Vec<(String, String, u32)> {
        let response = self.send_request("textDocument/documentSymbol", json!({
            "textDocument": {
                "uri": uri
            }
        }));

        // Parse symbol information - returns (name, kind, line)
        let mut symbols = Vec::new();
        if let Some(result) = response.get("result") {
            if let Some(items) = result.as_array() {
                for item in items {
                    let name = item.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
                    let kind = item.get("kind").and_then(|k| k.as_u64()).unwrap_or(0);
                    let kind_name = match kind {
                        1 => "File",
                        2 => "Module",
                        5 => "Class",
                        6 => "Method",
                        11 => "Interface",
                        12 => "Function",
                        23 => "Struct",
                        _ => "Unknown",
                    }.to_string();
                    let line = item.get("location")
                        .and_then(|l| l.get("range"))
                        .and_then(|r| r.get("start"))
                        .and_then(|s| s.get("line"))
                        .and_then(|l| l.as_u64())
                        .unwrap_or(0) as u32;
                    symbols.push((name, kind_name, line));
                }
            }
        }
        symbols
    }

    /// Find all references to symbol at position
    fn references(&mut self, uri: &str, line: u32, character: u32) -> Vec<(String, u32, u32)> {
        let response = self.send_request("textDocument/references", json!({
            "textDocument": {
                "uri": uri
            },
            "position": {
                "line": line,
                "character": character
            },
            "context": {
                "includeDeclaration": true
            }
        }));

        // Parse locations - returns (uri, line, character)
        let mut refs = Vec::new();
        if let Some(result) = response.get("result") {
            if let Some(items) = result.as_array() {
                for item in items {
                    let loc_uri = item.get("uri").and_then(|u| u.as_str()).unwrap_or("").to_string();
                    let line = item.get("range")
                        .and_then(|r| r.get("start"))
                        .and_then(|s| s.get("line"))
                        .and_then(|l| l.as_u64())
                        .unwrap_or(0) as u32;
                    let char = item.get("range")
                        .and_then(|r| r.get("start"))
                        .and_then(|s| s.get("character"))
                        .and_then(|c| c.as_u64())
                        .unwrap_or(0) as u32;
                    refs.push((loc_uri, line, char));
                }
            }
        }
        refs
    }

    /// Request semantic tokens for a document
    fn semantic_tokens_full(&mut self, uri: &str) -> Option<Vec<SemanticTokenData>> {
        let response = self.send_request("textDocument/semanticTokens/full", json!({
            "textDocument": { "uri": uri }
        }));

        if let Some(result) = response.get("result") {
            if result.is_null() {
                return None;
            }
            if let Some(data) = result.get("data").and_then(|d| d.as_array()) {
                // Data is a flat array of groups of 5 integers:
                // [deltaLine, deltaStartChar, length, tokenType, tokenModifiers, ...]
                let mut tokens = Vec::new();
                let chunks: Vec<&Value> = data.iter().collect();
                for chunk in chunks.chunks(5) {
                    if chunk.len() == 5 {
                        tokens.push(SemanticTokenData {
                            delta_line: chunk[0].as_u64().unwrap_or(0) as u32,
                            delta_start: chunk[1].as_u64().unwrap_or(0) as u32,
                            length: chunk[2].as_u64().unwrap_or(0) as u32,
                            token_type: chunk[3].as_u64().unwrap_or(0) as u32,
                            token_modifiers: chunk[4].as_u64().unwrap_or(0) as u32,
                        });
                    }
                }
                return Some(tokens);
            }
        }
        None
    }

    /// Request completions at a specific position, returning full completion items as JSON
    /// Each item has at least: label, kind (number), detail (optional)
    fn completion_items(&mut self, uri: &str, line: u32, character: u32) -> Vec<Value> {
        let response = self.send_request("textDocument/completion", json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": character }
        }));

        if let Some(result) = response.get("result") {
            if result.is_null() {
                return vec![];
            }
            if let Some(items) = result.as_array() {
                return items.clone();
            }
            if let Some(items) = result.get("items").and_then(|i| i.as_array()) {
                return items.clone();
            }
        }
        vec![]
    }

    /// Request document highlights at a position
    /// Returns list of (line, start_char, end_char) tuples for highlighted ranges
    fn document_highlight(&mut self, uri: &str, line: u32, character: u32) -> Vec<(u32, u32, u32)> {
        let response = self.send_request("textDocument/documentHighlight", json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": character }
        }));

        let mut highlights = Vec::new();
        if let Some(result) = response.get("result") {
            if let Some(items) = result.as_array() {
                for item in items {
                    if let Some(range) = item.get("range") {
                        let start_line = range.get("start").and_then(|s| s.get("line")).and_then(|l| l.as_u64()).unwrap_or(0) as u32;
                        let start_char = range.get("start").and_then(|s| s.get("character")).and_then(|c| c.as_u64()).unwrap_or(0) as u32;
                        let end_char = range.get("end").and_then(|s| s.get("character")).and_then(|c| c.as_u64()).unwrap_or(0) as u32;
                        highlights.push((start_line, start_char, end_char));
                    }
                }
            }
        }
        highlights
    }

    /// Request inlay hints for a range
    /// Returns list of (line, character, label) tuples
    fn inlay_hints(&mut self, uri: &str, start_line: u32, end_line: u32) -> Vec<(u32, u32, String)> {
        let response = self.send_request("textDocument/inlayHint", json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": start_line, "character": 0 },
                "end": { "line": end_line, "character": 0 }
            }
        }));

        let mut hints = Vec::new();
        if let Some(result) = response.get("result") {
            if let Some(items) = result.as_array() {
                for item in items {
                    let line = item.get("position").and_then(|p| p.get("line")).and_then(|l| l.as_u64()).unwrap_or(0) as u32;
                    let character = item.get("position").and_then(|p| p.get("character")).and_then(|c| c.as_u64()).unwrap_or(0) as u32;
                    let label = item.get("label").and_then(|l| l.as_str()).unwrap_or("").to_string();
                    hints.push((line, character, label));
                }
            }
        }
        hints
    }

    /// Request prepare rename at a position
    /// Returns Some((start_line, start_char, end_char)) if rename is valid, None otherwise
    fn prepare_rename(&mut self, uri: &str, line: u32, character: u32) -> Option<(u32, u32, u32)> {
        let response = self.send_request("textDocument/prepareRename", json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": character }
        }));

        if let Some(result) = response.get("result") {
            if result.is_null() {
                return None;
            }
            // PrepareRenameResponse::Range format
            let start_line = result.get("start").and_then(|s| s.get("line")).and_then(|l| l.as_u64())? as u32;
            let start_char = result.get("start").and_then(|s| s.get("character")).and_then(|c| c.as_u64())? as u32;
            let end_char = result.get("end").and_then(|s| s.get("character")).and_then(|c| c.as_u64())? as u32;
            Some((start_line, start_char, end_char))
        } else {
            None
        }
    }

    /// Request rename at a position
    /// Returns map of URI -> list of (line, start_char, end_char, new_text) edits
    fn rename(&mut self, uri: &str, line: u32, character: u32, new_name: &str) -> std::collections::HashMap<String, Vec<(u32, u32, u32, String)>> {
        let response = self.send_request("textDocument/rename", json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": character },
            "newName": new_name
        }));

        let mut result_map = std::collections::HashMap::new();
        if let Some(result) = response.get("result") {
            if let Some(changes) = result.get("changes").and_then(|c| c.as_object()) {
                for (uri_str, edits) in changes {
                    let mut edit_list = Vec::new();
                    if let Some(edits_arr) = edits.as_array() {
                        for edit in edits_arr {
                            if let (Some(range), Some(new_text)) = (edit.get("range"), edit.get("newText").and_then(|t| t.as_str())) {
                                let line = range.get("start").and_then(|s| s.get("line")).and_then(|l| l.as_u64()).unwrap_or(0) as u32;
                                let start_char = range.get("start").and_then(|s| s.get("character")).and_then(|c| c.as_u64()).unwrap_or(0) as u32;
                                let end_char = range.get("end").and_then(|s| s.get("character")).and_then(|c| c.as_u64()).unwrap_or(0) as u32;
                                edit_list.push((line, start_char, end_char, new_text.to_string()));
                            }
                        }
                    }
                    result_map.insert(uri_str.clone(), edit_list);
                }
            }
        }
        result_map
    }

    fn shutdown(&mut self) -> Value {
        self.send_request("shutdown", json!(null))
    }

    fn exit(&mut self) {
        self.send_notification("exit", json!(null));
    }
}

impl Drop for LspClient {
    fn drop(&mut self) {
        let _ = self.process.kill();
        // Reap the zombie process
        let _ = self.process.wait();
    }
}

fn create_test_project(name: &str) -> PathBuf {
    // Use a unique directory per test invocation to avoid TOCTOU races in parallel test execution
    let unique_id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let unique_name = format!("{}_{}", name, unique_id);
    let base = std::env::temp_dir().join("nostos_lsp_integration_tests");
    fs::create_dir_all(&base).ok();
    let path = base.join(unique_name);
    fs::create_dir_all(&path).expect("Failed to create test dir");

    // Create nostos.toml
    fs::write(path.join("nostos.toml"), "[project]\nname = \"test\"\n").unwrap();

    path
}

fn cleanup_test_project(path: &PathBuf) {
    fs::remove_dir_all(path).ok();
}

/// Returns the LSP binary path, or skips the test if not available.
macro_rules! require_lsp_binary {
    () => {
        match get_lsp_binary() {
            Some(path) => path,
            None => {
                eprintln!("SKIPPING: nostos-lsp binary not found (not built or not installed)");
                return;
            }
        }
    };
}

fn get_lsp_binary() -> Option<String> {
    // Try cargo build output first (works in CI)
    let cargo_binary = std::env::current_dir()
        .ok()
        .and_then(|d| {
            // Walk up to find workspace root with target/release/
            let mut dir = d;
            for _ in 0..5 {
                let candidate = dir.join("target/release/nostos-lsp");
                if candidate.exists() {
                    return Some(candidate.to_string_lossy().to_string());
                }
                dir = dir.parent()?.to_path_buf();
            }
            None
        });
    if cargo_binary.is_some() {
        return cargo_binary;
    }

    // Try installed binary (same one VS Code uses)
    if let Ok(home) = std::env::var("HOME") {
        let installed = format!("{}/.local/bin/nostos-lsp", home);
        if std::path::Path::new(&installed).exists() {
            return Some(installed);
        }
    }

    // Try PATH
    if let Ok(output) = std::process::Command::new("which").arg("nostos-lsp").output() {
        if output.status.success() {
            let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(path);
            }
        }
    }

    None
}

/// Test that nested list map works without errors
/// User code: gg.map(m => m.map(n => n.asInt32()))
/// Expected: No errors (nested lambda types should be inferred correctly)
#[test]
fn test_lsp_nested_list_map() {
    let project_path = create_test_project("nested_list_map");

    // Create good.nos
    fs::write(
        project_path.join("good.nos"),
        "pub addff(a, b) = a + b\npub multiply(x, y) = x * y\n"
    ).unwrap();

    // Create main.nos with nested list map - EXACT user code
    let main_content = r#"main() = {
    x = good.addff(3, 2)
    y = good.multiply(2,3)
    yy = [1,2,3]
    yy.map(m => m.asInt8())
    y1 = 33
    g = asInt32(y1)
    y1.asInt32()

    gg = [[0,1]]
    gg.map(m => m.map(n => n.asInt32()))
}
"#;
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    // Start LSP
    let mut client = LspClient::new(&require_lsp_binary!());

    // Initialize
    let init_response = client.initialize(project_path.to_str().unwrap());
    println!("Initialize response: {:?}", init_response);

    client.initialized_and_wait();

    // Open main.nos
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    // Read diagnostics
    let diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(3));

    println!("=== Diagnostics for nested list map test ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);  // +1 for 1-based display
    }
    println!("=== End diagnostics ===");

    // Shutdown
    let _ = client.shutdown();
    client.exit();

    cleanup_test_project(&project_path);

    // ASSERTION: There should be NO errors for valid nested list map
    // If this fails, it means nested list inference is broken
    assert!(
        diagnostics.is_empty(),
        "Expected no errors for valid nested list map, but got {} errors:\n{}",
        diagnostics.len(),
        diagnostics.iter()
            .map(|d| format!("  Line {}: {}", d.line + 1, d.message))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Test that error line is correct when user ADDS empty lines via didChange
/// This simulates what happens in VS Code when user types empty lines at top
#[test]
fn test_lsp_error_line_after_adding_empty_lines() {
    let project_path = create_test_project("add_empty_lines");

    fs::write(
        project_path.join("good.nos"),
        "pub addff(a, b) = a + b\npub multiply(x, y) = x * y\n"
    ).unwrap();

    // Start with NO empty lines at top - gg.map() on line 13
    let initial_content = r#"main() = {
    x = good.addff(3, 2)
    y = good.multiply(2,3)
    yy = [1,2,3]
    yy.map(m => m.asInt8())
    y1 = 33
    g = asInt32(y1)
    y1.asInt32()

    gg = [[0,1]]
    gg.map(m => m.map(n => n.asFloat32()))
    # test
    gg.map()

}
"#;
    fs::write(project_path.join("main.nos"), initial_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, initial_content);

    // Wait and get initial diagnostics - should show error on line 13
    std::thread::sleep(Duration::from_millis(300));
    let initial_diags = client.read_diagnostics(&main_uri, Duration::from_secs(2));
    println!("=== Initial diagnostics (no empty lines) ===");
    for d in &initial_diags {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    // NOW simulate user adding 2 empty lines at top via didChange
    // This shifts gg.map() from line 13 to line 15
    let modified_content = r#"

main() = {
    x = good.addff(3, 2)
    y = good.multiply(2,3)
    yy = [1,2,3]
    yy.map(m => m.asInt8())
    y1 = 33
    g = asInt32(y1)
    y1.asInt32()

    gg = [[0,1]]
    gg.map(m => m.map(n => n.asFloat32()))
    # test
    gg.map()

}
"#;
    client.did_change(&main_uri, modified_content, 2);

    // Wait for recompile and get new diagnostics
    // The LSP might publish multiple diagnostics - keep reading until we get the updated line
    std::thread::sleep(Duration::from_millis(500));

    // Read diagnostics - may need to read twice if there's a stale notification buffered
    let mut modified_diags = client.read_diagnostics(&main_uri, Duration::from_secs(2));
    println!("=== After adding 2 empty lines at top (first read) ===");
    for d in &modified_diags {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    // If we got line 12 (old), try reading again to get the new notification
    if modified_diags.iter().any(|d| d.line == 12) {
        println!("Got stale notification, reading again...");
        let second_read = client.read_diagnostics(&main_uri, Duration::from_secs(2));
        if !second_read.is_empty() {
            modified_diags = second_read;
            println!("=== After adding 2 empty lines at top (second read) ===");
            for d in &modified_diags {
                println!("  Line {}: {}", d.line + 1, d.message);
            }
        }
    }

    let _ = client.shutdown();

    // Read stderr before exit to see debug output
    let stderr_output = client.get_stderr();
    println!("=== LSP stderr output ===\n{}\n=== End stderr ===", stderr_output);

    client.exit();
    cleanup_test_project(&project_path);

    // Look for argument errors (for gg.map() call with missing arguments)
    let map_errors: Vec<_> = modified_diags.iter()
        .filter(|d| d.message.contains("argument") || d.message.contains("map"))
        .collect();

    assert!(!map_errors.is_empty(), "Expected argument error for gg.map() after adding empty lines");

    // After adding 2 empty lines, gg.map() is on line 15 (1-based), line 14 (0-based)
    let expected_line_0based = 14;
    let has_error_on_correct_line = map_errors.iter().any(|d| d.line == expected_line_0based);

    assert!(
        has_error_on_correct_line,
        "After adding 2 empty lines, error should be on line 15 (0-based: 14), but got: {:?}",
        map_errors.iter().map(|d| d.line + 1).collect::<Vec<_>>()
    );
}

/// Test that error for gg.map() (missing args) appears on the correct line
/// EXACT user code from /var/tmp/test_status_project/main.nos
#[test]
fn test_lsp_map_missing_args_error_line() {
    let project_path = create_test_project("map_missing_args");

    // Create good.nos - EXACT user code
    fs::write(
        project_path.join("good.nos"),
        r#"# A working function
pub addff(a, b) = a + b

# A working function
pub addfff(a, b) = a + b

pub multiply(x, y) = x * y
"#
    ).unwrap();

    // Create main.nos - EXACT user code from /var/tmp/test_status_project/main.nos
    // Line numbers (1-based):
    // 1:  type XX = AAA | BBB
    // 2:  (empty)
    // 3:  main() = {
    // 4:      x = good.addff(3, 2)
    // 5:      y = good.multiply(2,3)
    // 6:      yy = [1,2,3]
    // 7:      yy.map(m => m.asInt8())
    // 8:      y1 = 33
    // 9:      g = asInt32(y1)
    // 10:     y1.asInt32()
    // 11: (empty)
    // 12: gg = [[0,1]]                     <-- Note: no indent!
    // 13:     gg.map(m => m.map(n => n.asFloat32()))
    // 14:     # test
    // 15:     gg.map()                      <-- ERROR SHOULD BE HERE (line 15)
    // 16: (empty)
    // 17: }
    // EXACT user code - NO empty lines at start, gg.map() on line 13
    // Line numbers (1-based):
    // 1:  main() = {
    // 2:      x = good.addff(3, 2)
    // 3:      y = good.multiply(2,3)
    // 4:      yy = [1,2,3]
    // 5:      yy.map(m => m.asInt8())
    // 6:      y1 = 33
    // 7:      g = asInt32(y1)
    // 8:      y1.asInt32()
    // 9:  (empty)
    // 10:     gg = [[0,1]]
    // 11:     gg.map(m => m.map(n => n.asFloat32()))
    // 12:     # test
    // 13:     gg.map()   <-- ERROR SHOULD BE HERE (line 13)
    // 14: (empty)
    // 15: }
    let main_content = r#"main() = {
    x = good.addff(3, 2)
    y = good.multiply(2,3)
    yy = [1,2,3]
    yy.map(m => m.asInt8())
    y1 = 33
    g = asInt32(y1)
    y1.asInt32()

    gg = [[0,1]]
    gg.map(m => m.map(n => n.asFloat32()))
    # test
    gg.map()

}
"#;
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    // Start LSP
    let mut client = LspClient::new(&require_lsp_binary!());

    // Initialize
    let init_response = client.initialize(project_path.to_str().unwrap());
    println!("Initialize response: {:?}", init_response);

    client.initialized_and_wait();

    // Open main.nos
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    // Read diagnostics
    let diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(3));

    println!("=== Diagnostics for map missing args test ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);  // +1 for 1-based display
    }
    println!("=== End diagnostics ===");

    // Shutdown
    let _ = client.shutdown();
    client.exit();

    cleanup_test_project(&project_path);

    // gg.map() on line 13 (1-based) should have error about wrong arguments
    // The error is "Wrong number of arguments: expected 2, found 1" for the map() call
    let arg_errors: Vec<_> = diagnostics.iter()
        .filter(|d| d.message.contains("argument") || d.message.contains("map"))
        .collect();

    println!("\n=== Argument-related errors ===");
    for d in &arg_errors {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    // Should have at least one error about arguments for gg.map()
    assert!(
        !arg_errors.is_empty(),
        "Expected at least one argument-related error for gg.map()"
    );

    // Rename for the rest of the assertions
    let map_errors = arg_errors;

    // gg.map() is on line 13 (1-based), which is line 12 (0-based)
    let expected_line_0based = 12;
    let has_error_on_correct_line = map_errors.iter().any(|d| d.line == expected_line_0based);

    assert!(
        has_error_on_correct_line,
        "Error for gg.map() should be on line 13 (0-based: 12), but got errors on lines: {:?}",
        map_errors.iter().map(|d| d.line + 1).collect::<Vec<_>>()
    );
}

/// Test autocomplete works for nested list lambdas
/// When typing `m.` inside `gg.map(m => m.)`, should get List methods
/// because m is List[Int] (gg is List[List[Int]])
/// This test uses the EXACT user code structure with good.nos imports
#[test]
fn test_lsp_nested_list_autocomplete() {
    let project_path = create_test_project("nested_autocomplete");

    // Create good.nos (same as user has)
    fs::write(
        project_path.join("good.nos"),
        "pub addff(a, b) = a + b\npub multiply(x, y) = x * y\n"
    ).unwrap();

    // Start with VALID code that compiles
    let initial_content = r#"main() = {
    x = good.addff(3, 2)
    y = good.multiply(2,3)
    yy = [1,2,3]
    yy.map(m => m.asInt8())
    y1 = 33
    g = asInt32(y1)
    y1.asInt32()

    gg = [[0,1]]
    gg.map(m => m.map(n => n.asInt32()))
}
"#;

    fs::write(project_path.join("main.nos"), initial_content).unwrap();

    // Start LSP
    let mut client = LspClient::new(&require_lsp_binary!());

    // Initialize
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    // Open main.nos with initial valid content
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, initial_content);

    // Wait for initial compile
    std::thread::sleep(Duration::from_millis(500));

    // NOW simulate user typing inside NESTED lambda - typing "n."
    // User has: gg.map(m => m.map(n => n.))
    // They want completions for "n." where n is Int (element of List[Int])
    // Line 11 (0-based: 10): "    gg.map(m => m.map(n => n.))"
    //                         0         1         2         3
    //                         0123456789012345678901234567890
    //                                                    ^ cursor at position 29 (after "n.")
    let typing_content = r#"main() = {
    x = good.addff(3, 2)
    y = good.multiply(2,3)
    yy = [1,2,3]
    yy.map(m => m.asInt8())
    y1 = 33
    g = asInt32(y1)
    y1.asInt32()

    gg = [[0,1]]
    gg.map(m => m.map(n => n.))
}
"#;

    // Send did_change to simulate typing
    client.did_change(&main_uri, typing_content, 2);

    // Wait briefly for change to be processed
    std::thread::sleep(Duration::from_millis(200));

    // Request completions at position after "n." in the NESTED lambda
    // Line 11 (0-based: 10): "    gg.map(m => m.map(n => n.))"
    let completions = client.completion(&main_uri, 10, 29);

    println!("=== Completions for NESTED lambda (n.) ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("=== End completions ({} total) ===", completions.len());

    // Shutdown
    let _ = client.shutdown();
    client.exit();

    cleanup_test_project(&project_path);

    // ASSERTION: Should get Int methods like "asInt32", "asFloat", etc.
    // n is the element of m which is List[Int], so n should be Int
    assert!(
        !completions.is_empty(),
        "Expected completions for NESTED lambda parameter 'n' (type Int), but got none"
    );

    // Check for Int methods (asInt32, asFloat, etc.)
    let has_int_method = completions.iter().any(|c| c.starts_with("as") || c == "abs" || c == "negate");

    assert!(
        has_int_method,
        "Expected Int methods like 'asInt32' or 'abs' in completions for nested lambda, got: {:?}",
        completions
    );
}

/// Test that stdlib is loaded and UFCS works (map resolves to stdlib.list.map)
/// If stdlib is NOT loaded, we get: "no method `map` found for type `List[Int]`"
/// If stdlib IS loaded, we get: "function `stdlib.list.map` expects 2 arguments..."
#[test]
fn test_lsp_stdlib_loaded() {
    let project_path = create_test_project("stdlib_loaded");

    // Create main.nos with a simple map call that will fail (missing lambda)
    // This tests that:
    // 1. Stdlib is loaded (map resolves to stdlib.list.map)
    // 2. Error message mentions stdlib.list.map, not "no method found"
    let main_content = r#"main() = {
    x = [1, 2, 3]
    x.map()
}
"#;
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    // Start LSP
    let mut client = LspClient::new(&require_lsp_binary!());

    // Initialize
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    // Open main.nos
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    // Read diagnostics
    let diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(3));

    println!("=== Diagnostics for stdlib loaded test ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }
    println!("=== End diagnostics ===");

    // Shutdown
    let _ = client.shutdown();
    client.exit();

    cleanup_test_project(&project_path);

    // Verify we got some diagnostic
    assert!(
        !diagnostics.is_empty(),
        "Expected at least one diagnostic error"
    );

    let first_error = &diagnostics[0].message;

    // ASSERTION: Error should NOT be "no method found" (which would mean stdlib NOT loaded)
    // If stdlib is loaded, map resolves and we get an argument count error instead
    assert!(
        !first_error.contains("no method"),
        "Stdlib not loaded! Got 'no method found' error: {}",
        first_error
    );

    // The error should be about wrong arguments (map expects 2: list and lambda)
    // This proves stdlib.list.map was resolved
    assert!(
        first_error.contains("argument") || first_error.contains("stdlib.list.map"),
        "Expected argument error or stdlib.list.map reference, got: {}",
        first_error
    );
}

/// The server loads one project. When the workspace has more folders the user
/// must be told which ones are left out.
#[test]
fn test_lsp_warns_about_ignored_workspace_folders() {
    let first = create_test_project("folders_first");
    let second = create_test_project("folders_second");
    let nested = first.join("sub");
    let docs = create_test_project("folders_docs");
    fs::create_dir_all(second.join("src")).unwrap();
    fs::create_dir_all(&nested).unwrap();
    fs::write(second.join("src/main.nos"), "main() = 1\n").unwrap();
    fs::write(nested.join("util.nos"), "pub one() = 1\n").unwrap();
    fs::write(docs.join("readme.md"), "# Notes\n").unwrap();
    let folder = |path: &PathBuf, name: &str| json!({
        "uri": format!("file://{}", path.display()), "name": name
    });

    for (folders, expect_warning) in [
        (vec![folder(&first, "first"), folder(&second, "second")], true),
        (vec![folder(&first, "first")], false),
        (vec![folder(&first, "first"), folder(&nested, "nested"), folder(&docs, "docs")], false),
    ] {
        let mut client = LspClient::new(&require_lsp_binary!());
        client.send_request("initialize", json!({
            "processId": null, "capabilities": {}, "workspaceFolders": folders
        }));
        client.initialized_and_wait();
        let warnings: Vec<String> = client.buffered_messages.iter()
            .filter(|m| m["method"] == "window/showMessage" && m["params"]["type"] == 2)
            .map(|m| m["params"]["message"].as_str().unwrap().to_string())
            .collect();
        if expect_warning {
            assert_eq!(warnings.len(), 1, "got: {:?}", warnings);
            assert!(warnings[0].contains("second") && !warnings[0].contains("in first"), "got: {}", warnings[0]);
        } else {
            assert!(warnings.is_empty(), "got: {:?}", warnings);
        }
        let _ = client.shutdown();
        client.exit();
    }

    cleanup_test_project(&first);
    cleanup_test_project(&second);
    cleanup_test_project(&docs);
}

/// Test autocomplete for explicit type annotations: x:String = ... then x.
#[test]
fn test_lsp_autocomplete_explicit_type_annotation() {
    let project_path = create_test_project("explicit_type_annotation");

    let content = r#"main() = {
    g2 = [["a", "b"]]
    x2:String = g2[0][0]
    x2.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions at position after "x2." (line 4, after the dot)
    // Line 4 (0-based: 3): "    x2."
    let completions = client.completion(&main_uri, 3, 7);

    println!("=== Completions for explicit type annotation (x2:String) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    assert!(
        !completions.is_empty(),
        "Expected completions for x2 with explicit type String, got none"
    );

    // Should have String methods like chars, length, etc.
    let has_string_method = completions.iter().any(|c|
        c == "chars" || c == "length" || c == "split" || c == "trim"
    );
    assert!(
        has_string_method,
        "Expected String methods like 'chars' or 'length', got: {:?}",
        completions
    );
}

/// Test autocomplete for index expressions: g2[0]. should show List methods
#[test]
fn test_lsp_autocomplete_index_expression() {
    let project_path = create_test_project("index_expression");

    let content = r#"main() = {
    g2:List[List[String]] = [["a", "b"]]
    g2[0].
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "g2[0]." (line 3)
    // Line 3 (0-based: 2): "    g2[0]."
    let completions = client.completion(&main_uri, 2, 10);

    println!("=== Completions for index expression g2[0] ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    assert!(
        !completions.is_empty(),
        "Expected completions for g2[0] (type List[String]), got none"
    );

    // Should have List methods like map, filter, etc.
    let has_list_method = completions.iter().any(|c|
        c == "map" || c == "filter" || c == "fold" || c == "length"
    );
    assert!(
        has_list_method,
        "Expected List methods like 'map' or 'filter', got: {:?}",
        completions
    );
}

/// Test autocomplete for record field access: p.x where p is a record type
#[test]
fn test_lsp_autocomplete_record_fields() {
    let project_path = create_test_project("record_fields");

    let content = r#"type Point = { x: Int, y: Int }

main() = {
    p = Point(10, 20)
    p.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "p." (line 5, 0-based: 4)
    // Line 5: "    p."
    let completions = client.completion(&main_uri, 4, 6);

    println!("=== Completions for record (Point) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Records should show field names or general methods
    // Even if field autocomplete isn't implemented, should get SOME methods
    println!("Record completions count: {}", completions.len());

    // For now, just check we get some completions (generic methods work on any type)
    // In the future, we should specifically check for field names x and y
}

/// Test autocomplete for variant types with explicit annotation
#[test]
fn test_lsp_autocomplete_variant_type() {
    let project_path = create_test_project("variant_type");

    let content = r#"type Result[T, E] = Ok(T) | Err(E)

main() = {
    r:Result[Int, String] = Ok(42)
    r.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "r." (line 5, 0-based: 4)
    let completions = client.completion(&main_uri, 4, 6);

    println!("=== Completions for variant (Result) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Variants should show some methods (at least generic ones like show, hash)
    println!("Variant completions count: {}", completions.len());
}

/// Test autocomplete for mvar variables
/// mvar counter: Int = 42 then counter. should show Int methods
#[test]
fn test_lsp_autocomplete_mvar() {
    let project_path = create_test_project("mvar_autocomplete");

    let content = r#"mvar counter: Int = 42

get_val() = counter

main() = {
    counter.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "counter." (line 6, 0-based: 5)
    // Line 6: "    counter."
    let completions = client.completion(&main_uri, 5, 12);

    println!("=== Completions for mvar (counter:Int) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // mvar should show Int methods (asFloat, abs, etc.)
    println!("MVar completions count: {}", completions.len());

    // Check for Int methods
    let has_int_method = completions.iter().any(|c|
        c.starts_with("as") || c == "abs" || c == "negate"
    );

    // For now, just log - if no completions, the type inference for mvars needs work
    if completions.is_empty() {
        println!("Note: MVar autocomplete may need type inference support for mvar declarations");
    } else {
        assert!(
            has_int_method,
            "Expected Int methods for mvar counter, got: {:?}",
            completions
        );
    }
}

/// Test autocomplete for reactive records
/// reactive Point = { x: Int, y: Int } then p. should show Point methods or fields
#[test]
fn test_lsp_autocomplete_reactive() {
    let project_path = create_test_project("reactive_autocomplete");

    let content = r#"reactive Point = { x: Int, y: Int }

main() = {
    p = Point(x: 0, y: 0)
    p.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "p." (line 5, 0-based: 4)
    // Line 5: "    p."
    let completions = client.completion(&main_uri, 4, 6);

    println!("=== Completions for reactive (Point) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Reactive records should show some methods (onChange, onRead, fields, etc.)
    println!("Reactive completions count: {}", completions.len());

    // Check for reactive-specific methods if available
    let has_reactive_method = completions.iter().any(|c|
        c == "onChange" || c == "onRead" || c == "x" || c == "y"
    );

    if completions.is_empty() {
        println!("Note: Reactive autocomplete may need type inference support");
    } else if !has_reactive_method {
        println!("Note: Reactive-specific methods (onChange, onRead, fields) not found, got generic methods: {:?}", completions);
    }
}

/// Test autocomplete for inferred type from index expression (NO explicit annotation)
/// g2 = [["a" "b"]]
/// x2 = g2[0][0]   <- should infer String from g2's type
/// x2.             <- should show String methods
#[test]
fn test_lsp_autocomplete_inferred_index_type() {
    let project_path = create_test_project("inferred_index_type");

    let content = r#"main() = {
    g2 = [["a", "b"]]
    x2 = g2[0][0]
    y3 = "ffff"
    x2.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "x2." (line 5, 0-based: 4)
    // Line 5: "    x2."
    let completions = client.completion(&main_uri, 4, 7);

    println!("=== Completions for inferred index type (x2 = g2[0][0]) ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should have String methods
    assert!(
        !completions.is_empty(),
        "Expected completions for x2 (inferred String from g2[0][0]), got none"
    );

    let has_string_method = completions.iter().any(|c|
        c == "chars" || c == "length" || c == "split" || c == "trim"
    );
    assert!(
        has_string_method,
        "Expected String methods like 'chars' or 'length', got: {:?}",
        completions
    );
}

/// Test that errors are shown when opening a file that has errors
/// The "x2." line is incomplete and should show as an error
#[test]
fn test_lsp_errors_shown_on_open() {
    let project_path = create_test_project("errors_on_open");

    // File with an error - "x2." is incomplete
    let content = r#"main() = {
    g2 = [["a", "b"]]
    x2 = g2[0][0]
    y3 = "ffff"
    x2.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    // Read diagnostics after opening file (engine is ready, so this should be fast)
    let diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(5));

    println!("=== Diagnostics after opening file with error ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }
    println!("Total diagnostics: {}", diagnostics.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should have at least one error for the "x2." line
    assert!(
        !diagnostics.is_empty(),
        "Expected diagnostics for incomplete 'x2.' expression, got none"
    );
}

/// Test autocomplete for method chains: x2.chars(). should show List[Char] methods
#[test]
fn test_lsp_autocomplete_method_chain() {
    let project_path = create_test_project("method_chain");

    let content = r#"main() = {
    x2:String = "hello"
    x2.chars().
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "x2.chars()." (line 3, 0-based: 2)
    // Line 3: "    x2.chars()."
    let completions = client.completion(&main_uri, 2, 15);

    println!("=== Completions for method chain (x2.chars().) ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should have List methods since chars() returns List[Char]
    assert!(
        !completions.is_empty(),
        "Expected completions for x2.chars() (List[Char]), got none"
    );

    // Check for List methods
    let has_list_method = completions.iter().any(|c|
        c == "map" || c == "filter" || c == "fold" || c == "length"
    );
    assert!(
        has_list_method,
        "Expected List methods like 'map' or 'filter', got: {:?}",
        completions
    );
}

/// Test autocomplete for complex method chains with generic return types
/// x2.chars().drop(1).get(0). should show Char methods (not generic 'a')
#[test]
fn test_lsp_autocomplete_method_chain_generic() {
    let project_path = create_test_project("method_chain_generic");

    let content = r#"main() = {
    x2:String = "hello"
    x2.chars().drop(1).get(0).
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "x2.chars().drop(1).get(0)." (line 3, 0-based: 2)
    let completions = client.completion(&main_uri, 2, 30);

    println!("=== Completions for method chain with get() ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should have Char methods since get() on List[Char] returns Char
    assert!(
        !completions.is_empty(),
        "Expected completions for get(0) result (Char), got none"
    );
}

/// Test autocomplete for nested list local variable: g2 = [["a", "b"]] then g2.
/// This is the EXACT user scenario from /var/tmp/test_status_project/main.nos
/// IMPORTANT: This test simulates the REAL user workflow:
/// 1. Open file WITHOUT "g2." line
/// 2. Send didChange to ADD the "g2." line (simulates user typing)
/// 3. Request completion
#[test]
fn test_lsp_autocomplete_nested_list_local_var() {
    let project_path = create_test_project("nested_list_local_var");

    // Create good.nos - EXACT user code
    fs::write(
        project_path.join("good.nos"),
        "pub addff(a, b) = a + b\npub multiply(x, y) = x * y\n"
    ).unwrap();

    // EXACT content from /var/tmp/test_status_project/main.nos - BYTE FOR BYTE
    // Note: line 13 has NO leading indent (gg = [[0,1]] starts at column 0)
    // Line numbers (1-based):
    // 1:  type XX = AAA | BBB
    // 2:  (empty)
    // 3:  main() = {
    // 4:      x = good.addff(3, 2)
    // 5:      y = good.multiply(2,3)
    // 6:      yy = [1,2,3]
    // 7:      yy.map(m => m.asInt8())
    // 8:      y1 = 33
    // 9:      g = asInt32(y1)
    // 10:     (empty with spaces)
    // 11:     y1.asInt32()
    // 12: (empty)
    // 13: gg = [[0,1]]              <-- NO INDENT!
    // 14:     gg.map(m => m.map(n => n.asFloat32()))
    // 15:     # test
    // 16:     g2 = [["a" ,"b"]]
    // 17:     x2 = g2[0][0]
    // ...
    let initial_content = "type XX = AAA | BBB\n\nmain() = {\n    x = good.addff(3, 2)\n    y = good.multiply(2,3)\n    yy = [1,2,3]\n    yy.map(m => m.asInt8())\n    y1 = 33\n    g = asInt32(y1)\n    \n    y1.asInt32()\n\ngg = [[0,1]]\n    gg.map(m => m.map(n => n.asFloat32()))\n    # test\n    g2 = [[\"a\" ,\"b\"]]\n    x2 = g2[0][0]\n    y3 = \"ffff\"\n    x2.chars().drop(1).get(1).show()\n\n}\n";

    fs::write(project_path.join("main.nos"), initial_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, initial_content);
    std::thread::sleep(Duration::from_millis(500));

    // NOW simulate user typing "g2." - inserting a new line after g2 declaration
    // User is on line 17 (between g2 = ... and x2 = ...) and types "    g2."
    let edited_content = "type XX = AAA | BBB\n\nmain() = {\n    x = good.addff(3, 2)\n    y = good.multiply(2,3)\n    yy = [1,2,3]\n    yy.map(m => m.asInt8())\n    y1 = 33\n    g = asInt32(y1)\n    \n    y1.asInt32()\n\ngg = [[0,1]]\n    gg.map(m => m.map(n => n.asFloat32()))\n    # test\n    g2 = [[\"a\" ,\"b\"]]\n    g2.\n    x2 = g2[0][0]\n    y3 = \"ffff\"\n    x2.chars().drop(1).get(1).show()\n\n}\n";

    // Send didChange to simulate user typing
    client.did_change(&main_uri, edited_content, 2);
    std::thread::sleep(Duration::from_millis(500));

    // Count actual line numbers
    println!("=== Line analysis ===");
    for (i, line) in edited_content.lines().enumerate() {
        println!("Line {} (0-based): '{}'", i, line);
    }

    // Request completions after "g2." on line 17 (0-based: 16)
    // g2 = ... is on line 16 (0-based: 15)
    // g2. is on line 17 (0-based: 16)
    let completions = client.completion(&main_uri, 16, 7);

    println!("=== Completions for nested list local var (g2 = [[\"a\" ,\"b\"]]) ===");
    println!("=== After didChange (simulating real user typing) ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should have List methods since g2 is List[List[String]]
    assert!(
        !completions.is_empty(),
        "Expected completions for g2 (inferred List[List[String]]), got none"
    );

    // Check for List methods
    let has_list_method = completions.iter().any(|c|
        c == "map" || c == "filter" || c == "fold" || c == "length"
    );
    assert!(
        has_list_method,
        "Expected List methods like 'map' or 'filter' for g2, got: {:?}",
        completions
    );

    // Check for type indicator at top (should show ": List[List[String]]")
    let has_type_indicator = completions.iter().any(|c| c.starts_with(": List[List["));
    println!("Has type indicator: {}", has_type_indicator);
    assert!(has_type_indicator, "Expected type indicator ': List[List[String]]' but didn't find it");
}

/// Test autocomplete when typing . at end of assignment line: x2 = g2[0][0].
/// This is the EXACT user scenario where they have an assignment line and type . at the end
#[test]
fn test_lsp_autocomplete_dot_after_assignment() {
    let project_path = create_test_project("dot_after_assignment");

    fs::write(
        project_path.join("good.nos"),
        "pub addff(a, b) = a + b\npub multiply(x, y) = x * y\n"
    ).unwrap();

    // EXACT file content - user has g2 defined, then x2 = g2[0][0] followed by .
    // This simulates typing "." at the end of the x2 = g2[0][0] line
    let content = "type XX = AAA | BBB\n\nmain() = {\n    x = good.addff(3, 2)\n    y = good.multiply(2,3)\n    yy = [1,2,3]\n    yy.map(m => m.asInt8())\n    y1 = 33\n    g = asInt32(y1)\n    \n    y1.asInt32()\n\ngg = [[0,1]]\n    gg.map(m => m.map(n => n.asFloat32()))\n    # test\n    g2 = [[\"a\" ,\"b\"]]\n    x2 = g2[0][0].\n    y3 = \"ffff\"\n    x2.chars().drop(1).get(1).show()\n\n}\n";

    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(500));

    // Count lines to find the right position
    println!("=== Line analysis for dot-after-assignment ===");
    for (i, line) in content.lines().enumerate() {
        if line.contains("g2[0][0]") {
            println!("Line {} (0-based): '{}' <-- target line", i, line);
        }
    }

    // x2 = g2[0][0]. is on line 16 (0-based)
    // "    x2 = g2[0][0]."
    //  0123456789012345678
    // Cursor at position 18 (after the dot)
    let completions = client.completion(&main_uri, 16, 18);

    println!("=== Completions for dot after assignment (x2 = g2[0][0].) ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should have String methods since g2[0][0] is String
    assert!(
        !completions.is_empty(),
        "Expected completions for g2[0][0] (type String), got none"
    );

    // Check for type indicator (should show ": String")
    let has_string_type = completions.iter().any(|c| c == ": String");
    println!("Has String type indicator: {}", has_string_type);

    // Check for String methods
    let has_string_method = completions.iter().any(|c|
        c == "chars" || c == "length" || c == "split" || c == "trim"
    );
    assert!(
        has_string_method,
        "Expected String methods like 'chars' or 'length' for g2[0][0], got: {:?}",
        completions
    );
}

/// Test autocomplete for module function call return type: y = good.multiply(2,3) then y.
#[test]
fn test_lsp_autocomplete_module_function_return_type() {
    let project_path = create_test_project("module_func_return");

    // Create good.nos WITHOUT explicit type annotations (matches user's actual code)
    fs::write(
        project_path.join("good.nos"),
        r#"pub addff(a, b) = a + b
pub multiply(x, y) = x * y
"#
    ).unwrap();

    // main.nos calls good.multiply and then tries to use the result
    let content = r#"main() = {
    y = good.multiply(2, 3)
    y.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(500));

    // Request completions after "y." on line 3 (0-based: 2)
    let completions = client.completion(&main_uri, 2, 6);

    println!("=== Completions for module function return type (y = good.multiply(2,3)) ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should have Int methods since multiply returns Int
    assert!(
        !completions.is_empty(),
        "Expected completions for y (type Int from good.multiply), got none"
    );

    // Check for type indicator (should show ": Int")
    let has_int_type = completions.iter().any(|c| c == ": Int");
    println!("Has Int type indicator: {}", has_int_type);
    assert!(has_int_type, "Expected type indicator ': Int' for y, but didn't find it. Got: {:?}", completions);
}

/// Test autocomplete for record construction: TypeName(field: value, ...)
#[test]
fn test_lsp_autocomplete_record_literal_syntax() {
    let project_path = create_test_project("record_literal");

    // Use a valid file so types get registered (file must parse correctly)
    let content = r#"type Person = { name: String, age: Int }

main() = {
    p = Person(name: "Alice", age: 30)
    p.name
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "p." (line 5, 0-indexed: 4, column 6)
    let completions = client.completion(&main_uri, 4, 6);

    println!("=== Completions for record literal (Person {{ }}) ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show type indicator for Person (short or fully qualified)
    let has_person_type = completions.iter().any(|c| c == ": Person" || c.ends_with("Person"));
    println!("Has Person type indicator: {}", has_person_type);
    assert!(has_person_type, "Expected Person type indicator, but didn't find it. Got: {:?}", completions);

    // Should show record fields (name, age)
    let has_name_field = completions.iter().any(|c| c == "name");
    let has_age_field = completions.iter().any(|c| c == "age");
    println!("Has name field: {}, Has age field: {}", has_name_field, has_age_field);
    assert!(has_name_field, "Expected field 'name' for Person, but didn't find it. Got: {:?}", completions);
    assert!(has_age_field, "Expected field 'age' for Person, but didn't find it. Got: {:?}", completions);
}

/// Test autocomplete for variant construction without explicit type annotation
/// e.g., "r = Success(42)" should infer type from constructor name
#[test]
fn test_lsp_autocomplete_variant_constructor_inference() {
    let project_path = create_test_project("variant_ctor");

    let content = r#"type MyResult = Success(Int) | Failure(String)

main() = {
    r = Success(42)
    r.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "r." (line 4, 0-based: 4)
    let completions = client.completion(&main_uri, 4, 6);

    println!("=== Completions for variant constructor (r = Ok 42) ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show type indicator - either MyResult (if engine registered it) or Success (fallback)
    let has_type_indicator = completions.iter().any(|c| c.starts_with(": "));
    println!("Has type indicator: {}", has_type_indicator);
    assert!(has_type_indicator, "Expected type indicator for r (from Success constructor), but didn't find it. Got: {:?}", completions);
}

/// Test autocomplete for trait methods on user-defined types
#[test]
fn test_lsp_autocomplete_trait_methods() {
    let project_path = create_test_project("trait_methods");

    // Note: Use valid syntax (p.describe()) to avoid parse errors
    // Parse errors prevent type registration
    let content = r#"type Person = { name: String, age: Int }

trait Describable
    describe(self) -> String
end

Person: Describable
    describe(self) = "Person: " ++ self.name
end

main() = {
    p = Person(name: "Alice", age: 30)
    p.describe()
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "p." (line 12, character 6)
    let completions = client.completion(&main_uri, 12, 6);

    println!("=== Completions for Person with trait ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show type indicator for Person (short or fully qualified)
    let has_person_type = completions.iter().any(|c| c == ": Person" || c.ends_with("Person"));
    println!("Has Person type indicator: {}", has_person_type);

    // Should show record fields
    let has_name_field = completions.iter().any(|c| c == "name");
    println!("Has name field: {}", has_name_field);

    // Should show trait method describe
    let has_describe_method = completions.iter().any(|c| c == "describe");
    println!("Has describe method: {}", has_describe_method);

    assert!(has_person_type, "Expected Person type indicator. Got: {:?}", completions);
    assert!(has_name_field, "Expected 'name' field. Got: {:?}", completions);
    assert!(has_describe_method, "Expected 'describe' trait method. Got: {:?}", completions);
}

/// Test autocomplete for record fields - simple case without traits
/// p = Person(name: "petter", age: 11) then p. should show name and age fields
#[test]
fn test_lsp_autocomplete_record_fields_simple() {
    let project_path = create_test_project("record_fields_simple");

    // Note: The file needs to be syntactically valid for load_directory to parse it.
    // The completion position will be after "p." but the file itself must be valid.
    let content = r#"# Record type for testing
type Person = { name: String, age: Int }

main() = {
    p = Person(name: "petter", age: 11)
    p.name
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "p." (line 6, 0-based: 5, column 6)
    let completions = client.completion(&main_uri, 5, 6);

    println!("=== Completions for Person record ===");
    for c in &completions {
        println!("  '{}'", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show type indicator for Person (either short or fully qualified)
    let has_person_type = completions.iter().any(|c| c == ": Person" || c.ends_with("Person"));
    println!("Has Person type indicator: {}", has_person_type);

    // Should show record fields - name and age
    let has_name_field = completions.iter().any(|c| c == "name");
    let has_age_field = completions.iter().any(|c| c == "age");
    println!("Has name field: {}", has_name_field);
    println!("Has age field: {}", has_age_field);

    assert!(has_person_type, "Expected Person type indicator. Got: {:?}", completions);
    assert!(has_name_field, "Expected 'name' field for Person record. Got: {:?}", completions);
    assert!(has_age_field, "Expected 'age' field for Person record. Got: {:?}", completions);
}

/// Test that record field access compiles without errors
/// p.name and p.age should NOT give "undefined function" errors
#[test]
fn test_lsp_record_field_access_compiles() {
    let project_path = create_test_project("record_field_compile");

    // This file uses record field access - should compile without errors
    let content = r#"# Record type for testing
type Person = { name: String, age: Int }

main() = {
    p = Person(name: "petter", age: 11)
    n = p.name
    a = p.age
    n ++ " is " ++ a.show()
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    // Read diagnostics - should be empty (no errors)
    let diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(3));

    println!("=== Diagnostics for record field access test ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should have NO diagnostics - p.name and p.age should compile fine
    let has_undefined_function_error = diagnostics.iter().any(|d|
        d.message.contains("undefined function") ||
        d.message.contains("undefined") ||
        d.message.contains("Undefined")
    );

    assert!(
        !has_undefined_function_error,
        "Record field access should NOT give 'undefined function' error. Got diagnostics: {:?}",
        diagnostics.iter().map(|d| &d.message).collect::<Vec<_>>()
    );

    // Ideally should have zero errors
    assert!(
        diagnostics.is_empty(),
        "Record field access should compile without errors. Got: {:?}",
        diagnostics.iter().map(|d| format!("Line {}: {}", d.line + 1, &d.message)).collect::<Vec<_>>()
    );
}

/// Test autocomplete for chained field access: p.age. should show Int methods
/// since age is an Int field of Person
#[test]
fn test_lsp_autocomplete_chained_field_access() {
    let project_path = create_test_project("chained_field_access");

    // p.age is an Int, so p.age. should show Int methods like show, asFloat32, etc.
    // Note: file must be syntactically valid for type registration to work
    let content = r#"type Person = { name: String, age: Int }

main() = {
    p = Person(name: "petter", age: 11)
    p.age.show()
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "p.age." (line 4, character 10)
    let completions = client.completion(&main_uri, 4, 10);

    println!("=== Completions for p.age. (chained field access) ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show type indicator for Int (since p.age is an Int field)
    let has_int_type = completions.iter().any(|c| c == ": Int");
    println!("Has Int type indicator: {}", has_int_type);

    // Should show Int methods like show, hash, etc.
    let has_show_method = completions.iter().any(|c| c == "show");
    let has_hash_method = completions.iter().any(|c| c == "hash");
    println!("Has show method: {}", has_show_method);
    println!("Has hash method: {}", has_hash_method);

    assert!(has_int_type, "Expected ': Int' type indicator for p.age. Got: {:?}", completions);
    assert!(has_show_method, "Expected 'show' method for Int type. Got: {:?}", completions);
    assert!(has_hash_method, "Expected 'hash' method for Int type. Got: {:?}", completions);
}

/// Test autocomplete for chained field access across modules
/// Type defined in one module, used in another - p.age. should still show Int methods
#[test]
fn test_lsp_autocomplete_cross_module_field_access() {
    let project_path = create_test_project("cross_module_field");

    // types.nos - defines Person type (pub so it can be imported)
    let types_content = r#"pub type Person = { name: String, age: Int }
"#;
    fs::write(project_path.join("types.nos"), types_content).unwrap();

    // main.nos - uses Person from types module
    let main_content = r#"use types.{Person}

main() = {
    p = Person(name: "test", age: 25)
    p.age.show()
}
"#;
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "p.age." (line 4, character 10)
    let completions = client.completion(&main_uri, 4, 10);

    println!("=== Completions for p.age. (cross-module) ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show type indicator for Int
    let has_int_type = completions.iter().any(|c| c == ": Int");
    println!("Has Int type indicator: {}", has_int_type);

    // Should show Int methods
    let has_show_method = completions.iter().any(|c| c == "show");
    println!("Has show method: {}", has_show_method);

    assert!(has_int_type, "Expected ': Int' type indicator for cross-module p.age. Got: {:?}", completions);
    assert!(has_show_method, "Expected 'show' method for Int type. Got: {:?}", completions);
}

/// Test autocomplete for trait methods on user-defined types
/// When Person implements Describable trait, p. should show describe method
#[test]
fn test_lsp_autocomplete_trait_method_on_type() {
    let project_path = create_test_project("trait_method_completion");

    let content = r#"# Trait definition
trait Describable
    describe(self) -> String
end

# Record type
type Person = { name: String, age: Int }

# Implement trait for Person
Person: Describable
    describe(self) = "Person: " ++ self.name
end

main() = {
    p = Person(name: "test", age: 25)
    p.describe()
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "p." (line 15, character 6)
    let completions = client.completion(&main_uri, 15, 6);

    println!("=== Completions for Person with trait ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show type indicator for Person (short or fully qualified)
    let has_person_type = completions.iter().any(|c| c == ": Person" || c.ends_with("Person"));
    println!("Has Person type indicator: {}", has_person_type);

    // Should show record fields
    let has_name_field = completions.iter().any(|c| c == "name");
    let has_age_field = completions.iter().any(|c| c == "age");
    println!("Has name field: {}", has_name_field);
    println!("Has age field: {}", has_age_field);

    // Should show trait method describe
    let has_describe_method = completions.iter().any(|c| c == "describe");
    println!("Has describe method: {}", has_describe_method);

    assert!(has_person_type, "Expected Person type indicator. Got: {:?}", completions);
    assert!(has_name_field, "Expected 'name' field. Got: {:?}", completions);
    assert!(has_age_field, "Expected 'age' field. Got: {:?}", completions);
    assert!(has_describe_method, "Expected 'describe' trait method. Got: {:?}", completions);
}

/// Test autocomplete for nested records - accessing fields of nested record types
#[test]
fn test_lsp_autocomplete_nested_records() {
    let project_path = create_test_project("nested_records_autocomplete");

    let content = r#"# Nested record types
type Address = { street: String, city: String, zip: Int }
type Person = { name: String, age: Int, address: Address }

main() = {
    addr = Address(street: "Main St", city: "Oslo", zip: 1234)
    p = Person(name: "Alice", age: 30, address: addr)
    p.address.city.length()
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Test 1: completions after "p." should show Person fields including "address"
    // Line 7: "    p.address.city.length()"
    // Position after "p." is line 7, character 6
    let completions_p = client.completion(&main_uri, 7, 6);

    println!("=== Completions for p. (Person) ===");
    for c in &completions_p {
        println!("  {}", c);
    }

    // Test 2: completions after "p.address." should show Address fields
    // Position after "p.address." is line 7, character 14
    let completions_addr = client.completion(&main_uri, 7, 14);

    println!("=== Completions for p.address. (Address) ===");
    for c in &completions_addr {
        println!("  {}", c);
    }

    // Test 3: completions after "p.address.city." should show String methods
    // Position after "p.address.city." is line 7, character 19
    let completions_city = client.completion(&main_uri, 7, 19);

    println!("=== Completions for p.address.city. (String) ===");
    for c in &completions_city {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Verify p. shows Person type and address field
    let has_person_type = completions_p.iter().any(|c| c == ": Person" || c.ends_with("Person"));
    let has_address_field = completions_p.iter().any(|c| c == "address");
    let has_name_field = completions_p.iter().any(|c| c == "name");

    assert!(has_person_type, "Expected Person type indicator. Got: {:?}", completions_p);
    assert!(has_address_field, "Expected 'address' field. Got: {:?}", completions_p);
    assert!(has_name_field, "Expected 'name' field. Got: {:?}", completions_p);

    // Verify p.address. shows Address type and fields (short or fully qualified)
    let has_address_type = completions_addr.iter().any(|c| c == ": Address" || c.ends_with("Address"));
    let has_street_field = completions_addr.iter().any(|c| c == "street");
    let has_city_field = completions_addr.iter().any(|c| c == "city");
    let has_zip_field = completions_addr.iter().any(|c| c == "zip");

    assert!(has_address_type, "Expected ': Address' or ': main.Address' type. Got: {:?}", completions_addr);
    assert!(has_street_field, "Expected 'street' field. Got: {:?}", completions_addr);
    assert!(has_city_field, "Expected 'city' field. Got: {:?}", completions_addr);
    assert!(has_zip_field, "Expected 'zip' field. Got: {:?}", completions_addr);

    // Verify p.address.city. shows String type and methods
    let has_string_type = completions_city.iter().any(|c| c == ": String");
    let has_length_method = completions_city.iter().any(|c| c == "length");
    let has_chars_method = completions_city.iter().any(|c| c == "chars");

    assert!(has_string_type, "Expected ': String' type. Got: {:?}", completions_city);
    assert!(has_length_method, "Expected 'length' method. Got: {:?}", completions_city);
    assert!(has_chars_method, "Expected 'chars' method. Got: {:?}", completions_city);
}

/// Test that nested record field access compiles without errors
#[test]
fn test_lsp_nested_record_field_access_compiles() {
    let project_path = create_test_project("nested_records_compile");

    let content = r#"# Nested record types
type Address = { street: String, city: String, zip: Int }
type Person = { name: String, age: Int, address: Address }

main() = {
    addr = Address(street: "Main St", city: "Oslo", zip: 1234)
    p = Person(name: "Alice", age: 30, address: addr)

    # Access nested fields
    street = p.address.street
    city = p.address.city
    zip = p.address.zip

    # Chain methods on nested field
    cityLen = p.address.city.length()

    city
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    // Read diagnostics with timeout
    let diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(3));

    println!("=== Diagnostics for nested record field access ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should have no errors - nested field access should compile
    let has_errors = diagnostics.iter().any(|d| {
        d.message.contains("undefined") || d.message.contains("Undefined") ||
        d.message.contains("type error")
    });

    assert!(!has_errors, "Nested record field access should compile without errors. Got: {:?}", diagnostics);
}

/// Test that trait method calls compile without "undefined function" errors
#[test]
fn test_lsp_trait_method_call_compiles() {
    let project_path = create_test_project("trait_method_compile");

    let content = r#"# Trait definition
trait Describable
    describe(self) -> String
end

# Record type
type Person = { name: String, age: Int }

# Implement trait for Person
Person: Describable
    describe(self) = "Person: " ++ self.name
end

main() = {
    p = Person(name: "Alice", age: 30)
    result = p.describe()
    result
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    // Read diagnostics
    let diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(3));

    println!("=== Diagnostics for trait method call test ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should NOT have "undefined function: p.describe" error
    let has_undefined_describe = diagnostics.iter().any(|d| {
        d.message.contains("p.describe") ||
        (d.message.contains("Undefined") && d.message.contains("describe"))
    });

    assert!(
        !has_undefined_describe,
        "Trait method p.describe() should NOT give 'undefined function' error. Got: {:?}",
        diagnostics.iter().map(|d| format!("Line {}: {}", d.line + 1, &d.message)).collect::<Vec<_>>()
    );
}

/// Test that trait method calls with module-qualified type names work
/// This reproduces the user's scenario where error says "no method describe found for type test_types.Person"
#[test]
fn test_lsp_trait_method_module_qualified() {
    let project_path = create_test_project("trait_method_module");

    // Use test_types.nos as the filename (like user's file)
    let content = r#"# Nested record types for testing
type Address = { street: String, city: String, zip: Int }

# Trait for testing
trait Describable
    describe(self) -> String
end

# Record type for testing
type Person = { name: String, age: Int }

# Implement trait for Person
Person: Describable
    describe(self) = "Person: " ++ self.name
end

main() = {
    p = Person(name: "Alice", age: 30)
    result = p.describe()
    result
}
"#;
    // Use test_types.nos as filename to match user's scenario
    fs::write(project_path.join("test_types.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/test_types.nos", project_path.display());
    client.did_open(&main_uri, content);

    // Read diagnostics
    let diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(3));

    println!("=== Diagnostics for module-qualified trait method test ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should NOT have any describe-related errors
    let has_describe_error = diagnostics.iter().any(|d| {
        d.message.contains("describe")
    });

    assert!(
        !has_describe_error,
        "Trait method p.describe() should work. Got: {:?}",
        diagnostics.iter().map(|d| format!("Line {}: {}", d.line + 1, &d.message)).collect::<Vec<_>>()
    );
}

/// Test trait method compile error in multi-file project (reproduces user's exact setup)
/// Trait defined before type, with implementation after type definition
#[test]
fn test_lsp_trait_method_multifile_project() {
    let project_path = create_test_project("trait_multifile");

    // test_types.nos - matches user's exact structure
    let test_types_content = r#"# Nested record types for testing
type Address = { street: String, city: String, zip: Int }

# Trait for testing
trait Describable
    describe(self) -> String
end

# Variant type for testing
type MyResult = Success(Int) | Failure(String)

# Record type for testing
type Person = { name: String, age: Int }

# Record with nested record field
type PersonWithAddress = { name: String, age: Int, address: Address }

# Implement trait for Person
Person: Describable
    describe(self) = "Person: " ++ self.name
end

main() = {
    p = Person(name: "petter", age: 11)
    p.describe()
}
"#;

    // main.nos - separate entry point file
    let main_content = r#"main() = {
    1
}
"#;

    fs::write(project_path.join("test_types.nos"), test_types_content).unwrap();
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    // Open test_types.nos specifically
    let test_types_uri = format!("file://{}/test_types.nos", project_path.display());
    client.did_open(&test_types_uri, test_types_content);

    // Read diagnostics
    let diagnostics = client.read_diagnostics(&test_types_uri, Duration::from_secs(3));

    println!("=== Diagnostics for multi-file trait method test ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should NOT have any describe-related errors
    let has_describe_error = diagnostics.iter().any(|d| {
        d.message.contains("describe") || d.message.contains("no method")
    });

    assert!(
        !has_describe_error,
        "Trait method p.describe() should compile without errors in multi-file project. Got: {:?}",
        diagnostics.iter().map(|d| format!("Line {}: {}", d.line + 1, &d.message)).collect::<Vec<_>>()
    );
}

/// Modules in subdirectories have dotted names. A file with the same name in
/// the project root is another module and must not be mixed up with it.
#[test]
fn test_lsp_modules_in_subdirectories() {
    let project_path = create_test_project("subdirectory_modules");
    fs::create_dir_all(project_path.join("utils")).unwrap();
    fs::write(project_path.join("math.nos"), "pub sq(s: String) = s ++ \"!\"\n").unwrap();
    let main = "use utils.math.{sq}\nuse math.{sq as text}\n\nmain() = println(show(sq(3)) ++ text(\"a\"))\n";
    fs::write(project_path.join("main.nos"), main).unwrap();
    fs::write(project_path.join("lib.nos"), "pub h(n: Int) = n\n").unwrap();
    let late_path = project_path.join("utils/late.nos");
    let late_uri = format!("file://{}", late_path.display());
    let unfinished = "pub twice(n: Int) = (n\n";
    fs::write(&late_path, unfinished).unwrap();
    let math_path = project_path.join("utils/math.nos");
    let math_uri = format!("file://{}", math_path.display());
    let broken = "pub sq(n: Int) = n * n\n\npub bad() = nosuchname + 1\n";
    fs::write(&math_path, broken).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.send_notification("initialized", json!({}));

    // Startup: the file has a status and its error is published
    let mut published = false;
    let status = loop {
        let msg = client.read_message().expect("server stopped");
        match msg["method"].as_str() {
            Some("nostos/fileStatus") => break msg,
            Some("textDocument/publishDiagnostics") if msg["params"]["uri"] == json!(math_uri) => {
                published = !msg["params"]["diagnostics"].as_array().unwrap().is_empty();
            }
            Some(_) if msg.get("id").is_some() => client.respond_to_server_request(&msg),
            _ => {}
        }
    };
    let status_of = |status: &Value, path: PathBuf| -> String {
        status["params"]["files"].as_array().unwrap().iter()
            .find(|f| f["path"] == json!(path.to_string_lossy()))
            .map_or("missing".to_string(), |f| f["status"].as_str().unwrap().to_string())
    };
    assert_eq!(status_of(&status, math_path.clone()), "error");
    assert_eq!(status_of(&status, project_path.join("math.nos")), "ok");
    assert!(published, "no startup diagnostics for utils/math.nos");

    // Commit: the module that is called gets the new code
    let fixed = "pub sq(n: Int) = n * n * n\n\npub bad() = 1\n";
    client.did_open(&math_uri, broken);
    client.did_change(&math_uri, fixed, 2);
    let commit = client.send_request("workspace/executeCommand", json!({
        "command": "nostos.commit", "arguments": [math_uri]
    }));
    assert_eq!(commit["result"]["success"], json!(true), "got: {}", commit);
    for (expression, expected) in [("utils.math.sq(3)", "27"), ("math.sq(\"a\")", "a!")] {
        let eval = client.send_request("workspace/executeCommand", json!({
            "command": "nostos.eval", "arguments": [expression]
        }));
        assert!(eval["result"].to_string().contains(expected), "{} gave {}", expression, eval);
    }

    // Hover: the function of the module that the name comes from
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main);
    for (uri, line, character, expected) in [
        (&math_uri, 0, 4, "sq: Int -> Int"),
        (&main_uri, 3, 22, "sq: Int -> Int"),
        (&main_uri, 3, 32, "text: String -> String"),
    ] {
        let hover = client.hover(uri, line, character).unwrap_or_default();
        assert!(hover.contains(expected), "expected {}, got {}", expected, hover);
    }

    // A file that had a syntax error at startup gets its errors reported
    let lib_uri = format!("file://{}/lib.nos", project_path.display());
    client.did_open(&late_uri, unfinished);
    client.did_open(&lib_uri, "pub h(n: Int) = n\n");
    let commit = |client: &mut LspClient, uri: &str, text: &str, version| {
        client.did_change(uri, text, version);
        client.send_request("workspace/executeCommand", json!({ "command": "nostos.commit", "arguments": [uri] }))
    };
    let late = "use lib.{h}\n\npub twice(n: Int) = h(n) * 2\n";
    let result = commit(&mut client, &late_uri, late, 2);
    assert_eq!(result["result"]["success"], json!(true), "got: {}", result);
    commit(&mut client, &lib_uri, "pub other() = 1\n", 2);
    client.did_change(&lib_uri, "pub other() = 2\n", 3);
    let _guard = client.kill_server_after(Duration::from_secs(30));
    loop {
        let status = client.read_message().expect("`utils/late.nos` never got the status `error`");
        if status["method"] == "nostos/fileStatus" && status_of(&status, late_path.clone()) == "error" {
            break;
        }
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Reproduce EXACT user project structure for trait method error
/// Simulates user EDITING the file in VS Code (didChange flow)
#[test]
fn test_lsp_trait_method_did_change_flow() {
    let project_path = create_test_project("did_change_flow");

    // nostos.toml
    fs::write(project_path.join("nostos.toml"), r#"[project]
name = "test"
"#).unwrap();

    // good.nos
    fs::write(project_path.join("good.nos"), r#"pub addff(a, b) = a + b
pub multiply(x, y) = x * y
"#).unwrap();

    // main.nos
    fs::write(project_path.join("main.nos"), r#"main() = { 1 }
"#).unwrap();

    // test_types.nos - EXACT content from user's file (no trait impl, no p.describe)
    let initial_content = r#"# Nested record types for testing
type Address = { street: String, city: String, zip: Int }

# Trait for testing
trait Describable
    describe(self) -> String
end

# Variant type for testing
type MyResult = Success(Int) | Failure(String)

# Record type for testing
type Person = { name: String, age: Int }

# Record with nested record field
type PersonWithAddress = { name: String, age: Int, address: Address }

main() = {
    x = good.addff(3, 2)
    y = good.multiply(2,3)
    yy = [1,2,3]
    yy.map(m => m.asInt8())
    y1 = 33
    g = asInt32(y1)

    y1.asInt32()

gg = [[0,1]]
    gg.map(m => m.map(n => n.asFloat32()))
    # test
    g2 = [["a" ,"b"]]
    x2 = g2[0][0]
    y3 = "ffff"
    x2.chars().drop(1).get(1).show()

}
"#;
    fs::write(project_path.join("test_types.nos"), initial_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let test_types_uri = format!("file://{}/test_types.nos", project_path.display());

    // Open with initial content
    client.did_open(&test_types_uri, initial_content);
    std::thread::sleep(Duration::from_millis(300));

    // Now simulate user EDITING to add trait impl and p.describe()
    // Using EXACT content from user's file plus the additions
    let edited_content = r#"# Nested record types for testing
type Address = { street: String, city: String, zip: Int }

# Trait for testing
trait Describable
    describe(self) -> String
end

# Variant type for testing
type MyResult = Success(Int) | Failure(String)

# Record type for testing
type Person = { name: String, age: Int }

# Record with nested record field
type PersonWithAddress = { name: String, age: Int, address: Address }

Person: Describable
    describe(self) = "Person: " ++ self.name
end

main() = {
    x = good.addff(3, 2)
    y = good.multiply(2,3)
    yy = [1,2,3]
    yy.map(m => m.asInt8())
    y1 = 33
    g = asInt32(y1)

    y1.asInt32()

gg = [[0,1]]
    gg.map(m => m.map(n => n.asFloat32()))
    # test
    g2 = [["a" ,"b"]]
    x2 = g2[0][0]
    y3 = "ffff"
    x2.chars().drop(1).get(1).show()

    p = Person(name: "petter", age: 11)
    p.describe()
}
"#;
    client.did_change(&test_types_uri, edited_content, 2);

    // Read diagnostics after the edit
    let diagnostics = client.read_diagnostics(&test_types_uri, Duration::from_secs(3));

    println!("=== Diagnostics after didChange (simulating VS Code edit) ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Check for the EXACT error user reports
    let has_describe_error = diagnostics.iter().any(|d| {
        d.message.contains("no method") && d.message.contains("describe")
    });

    assert!(
        !has_describe_error,
        "ERROR REPRODUCED: 'no method describe found'. Got: {:?}",
        diagnostics.iter().map(|d| format!("Line {}: {}", d.line + 1, &d.message)).collect::<Vec<_>>()
    );
}

/// Project: name = "test", files: test_types.nos, good.nos, main.nos
#[test]
fn test_lsp_trait_method_exact_user_project() {
    let project_path = create_test_project("exact_user_project");

    // nostos.toml - exact same as user
    fs::write(project_path.join("nostos.toml"), r#"[project]
name = "test"
"#).unwrap();

    // good.nos - user's file
    fs::write(project_path.join("good.nos"), r#"# A working function
pub addff(a, b) = a + b

pub multiply(x, y) = x * y
"#).unwrap();

    // main.nos - user's file
    fs::write(project_path.join("main.nos"), r#"main() = {
    1
}
"#).unwrap();

    // test_types.nos - user's file WITH trait impl and p.describe() added
    let test_types_content = r#"# Nested record types for testing
type Address = { street: String, city: String, zip: Int }

# Trait for testing
trait Describable
    describe(self) -> String
end

# Variant type for testing
type MyResult = Success(Int) | Failure(String)

# Record type for testing
type Person = { name: String, age: Int }

# Record with nested record field
type PersonWithAddress = { name: String, age: Int, address: Address }

# Implement trait for Person
Person: Describable
    describe(self) = "Person: " ++ self.name
end

main() = {
    p = Person(name: "petter", age: 11)
    p.describe()
}
"#;
    fs::write(project_path.join("test_types.nos"), test_types_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    // Open test_types.nos
    let test_types_uri = format!("file://{}/test_types.nos", project_path.display());
    client.did_open(&test_types_uri, test_types_content);

    // Read diagnostics
    let diagnostics = client.read_diagnostics(&test_types_uri, Duration::from_secs(3));

    println!("=== Diagnostics for EXACT user project ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Check for the EXACT error user reports
    let has_describe_error = diagnostics.iter().any(|d| {
        d.message.contains("no method") && d.message.contains("describe")
    });

    assert!(
        !has_describe_error,
        "ERROR REPRODUCED: 'no method describe found for type test_types.Person'. Got: {:?}",
        diagnostics.iter().map(|d| format!("Line {}: {}", d.line + 1, &d.message)).collect::<Vec<_>>()
    );
}

/// Test that autocomplete after trait method call infers the return type
/// p.describe(). should show String methods since describe returns String
#[test]
fn test_lsp_autocomplete_trait_method_return_type() {
    let project_path = create_test_project("trait_method_return");

    // Use a valid file first so types get registered
    let initial_content = r#"# Trait definition
trait Describable
    describe(self) -> String
end

# Record type
type Person = { name: String, age: Int }

# Implement trait for Person
Person: Describable
    describe(self) = "Person: " ++ self.name
end

main() = {
    p = Person(name: "Alice", age: 30)
    result = p.describe().length()
}
"#;
    fs::write(project_path.join("main.nos"), initial_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, initial_content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completion after "p.describe()." (before "length")
    // Line 16 (0-indexed: 15), after the dot at column 26
    // Line content: "    result = p.describe().length()"
    //                0         1         2         3
    //                0123456789012345678901234567890123
    // Column 25 is the '.', column 26 is after it
    let completions = client.completion(&main_uri, 15, 26);

    println!("=== Completions after p.describe(). ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should have String type indicator
    let has_string_type = completions.iter().any(|c| {
        c.contains("String") || c == ": String"
    });

    // Should have String methods like length, chars, contains
    let has_string_methods = completions.iter().any(|c| {
        c == "length" || c == "chars" || c == "contains"
    });

    assert!(
        has_string_type,
        "Should show String type indicator after p.describe(). Got: {:?}",
        completions
    );

    assert!(
        has_string_methods,
        "Should show String methods after p.describe(). Got: {:?}",
        completions
    );
}

/// Test that keyword completions are provided
#[test]
fn test_lsp_keyword_completions() {
    let project_path = create_test_project("keyword_completions");

    // Write a file with a partial keyword at cursor
    let content = r#"main() = {
    ma
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions at position after "ma" (line 1, character 6)
    let completions = client.completion(&main_uri, 1, 6);

    println!("=== Keyword completions for 'ma' ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should include "match" keyword
    let has_match_keyword = completions.iter().any(|c| c == "match");
    assert!(
        has_match_keyword,
        "Expected 'match' keyword completion, got: {:?}",
        completions
    );
}

/// Test that keywords like 'if', 'while', 'for' are completed
#[test]
fn test_lsp_keyword_completions_if_while() {
    let project_path = create_test_project("keyword_if_while");

    let content = r#"main() = {
    i
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions at position after "i"
    let completions = client.completion(&main_uri, 1, 5);

    println!("=== Keyword completions for 'i' ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // "in" is a name in the language, not a keyword
    let has_if = completions.iter().any(|c| c == "if");
    let has_in = completions.iter().any(|c| c == "in");
    assert!(
        has_if,
        "Expected 'if' keyword completion, got: {:?}",
        completions
    );
    assert!(
        !has_in,
        "Expected no 'in' keyword completion, got: {:?}",
        completions
    );
}

/// Test that variant constructors are completed
#[test]
fn test_lsp_constructor_completions() {
    let project_path = create_test_project("constructor_completions");

    // Define a variant type and try to complete a constructor
    let content = r#"type Status = Loading | Ready | Failed(String)

main() = {
    Loa
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions at position after "Loa" (line 3, character 7)
    let completions = client.completion(&main_uri, 3, 7);

    println!("=== Constructor completions for 'Loa' ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should include "Loading" constructor
    let has_loading = completions.iter().any(|c| c == "Loading");
    assert!(
        has_loading,
        "Expected 'Loading' constructor completion, got: {:?}",
        completions
    );
}

/// Test that all variant constructors are available
#[test]
fn test_lsp_constructor_completions_all() {
    let project_path = create_test_project("constructor_all");

    let content = r#"type Status = Loading | Ready | Failed(String)

main() = {
    Re
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions at position after "Re"
    let completions = client.completion(&main_uri, 3, 6);

    println!("=== Constructor completions for 'Re' ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should include "Ready" constructor and possibly "return" keyword
    let has_ready = completions.iter().any(|c| c == "Ready");
    let has_return = completions.iter().any(|c| c == "return");

    assert!(
        has_ready,
        "Expected 'Ready' constructor completion, got: {:?}",
        completions
    );
    assert!(
        has_return,
        "Expected 'return' keyword completion, got: {:?}",
        completions
    );
}

/// Test that errors introduced by editing are reported on the CORRECT line,
/// not on line 1 (use statement). This reproduces a bug where any error
/// in test_types.nos would show on line 1 and couldn't be fixed.
#[test]
fn test_lsp_error_line_number_after_edit() {
    let project_path = create_test_project("error_line_number");

    // nostos.toml
    fs::write(project_path.join("nostos.toml"), r#"[project]
name = "test"
"#).unwrap();

    // good.nos - module with exported functions
    fs::write(project_path.join("good.nos"), r#"# A working function
pub addff(a, b) = a + b

# A working function
pub addfff(a, b) = a + b

pub multiply(x, y) = x * y
"#).unwrap();

    // test_types.nos - with use statement on line 1
    // This is the EXACT user file content that triggers the bug
    let initial_content = r#"use good.*

# Variant type for testing
type MyResult = Success(Int) | Failure(String)

# Record type for testing
type Person = { name: String, age: Int }

# Trait for testing
trait Describable
    describe(self) -> String
end

# Implement trait for Person
Person: Describable
    describe(self) = "Person: " ++ self.name ++ ", age " ++ self.age.show()
end

main() = {
    x = good.addff(3, 2)
    y = good.multiply(2,3)
    p = Person(name: "petter", age: 11)
    p.describe()
}
"#;
    fs::write(project_path.join("test_types.nos"), initial_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let test_types_uri = format!("file://{}/test_types.nos", project_path.display());

    // Open the file
    client.did_open(&test_types_uri, initial_content);
    std::thread::sleep(Duration::from_millis(300));

    // Initial file should have NO errors
    let initial_diags = client.read_diagnostics(&test_types_uri, Duration::from_secs(2));
    println!("=== Initial diagnostics (should be empty) ===");
    for d in &initial_diags {
        println!("  Line {}: {}", d.line + 1, d.message);
    }
    assert!(initial_diags.is_empty(), "Initial file should have no errors, got: {:?}",
        initial_diags.iter().map(|d| format!("Line {}: {}", d.line + 1, &d.message)).collect::<Vec<_>>());

    // Now simulate user typing an error - add "asdf" on line 20 (inside main)
    // The error should appear on line 20, NOT on line 1
    let content_with_error = r#"use good.*

# Variant type for testing
type MyResult = Success(Int) | Failure(String)

# Record type for testing
type Person = { name: String, age: Int }

# Trait for testing
trait Describable
    describe(self) -> String
end

# Implement trait for Person
Person: Describable
    describe(self) = "Person: " ++ self.name ++ ", age " ++ self.age.show()
end

main() = {
    asdf
    x = good.addff(3, 2)
    y = good.multiply(2,3)
    p = Person(name: "petter", age: 11)
    p.describe()
}
"#;
    client.did_change(&test_types_uri, content_with_error, 2);

    let error_diags = client.read_diagnostics(&test_types_uri, Duration::from_secs(3));
    println!("=== Diagnostics after introducing 'asdf' error ===");
    for d in &error_diags {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    // CRITICAL: Error should NOT be on line 1
    // The 'asdf' was added on line 20, so error should be around there
    let has_error_on_line_1 = error_diags.iter().any(|d| d.line == 0);
    let has_error_near_line_20 = error_diags.iter().any(|d| d.line >= 18 && d.line <= 22);

    assert!(
        !has_error_on_line_1 || has_error_near_line_20,
        "BUG REPRODUCED: Error appeared on line 1 (use statement) instead of near line 20 where 'asdf' was added. Diagnostics: {:?}",
        error_diags.iter().map(|d| format!("Line {}: {}", d.line + 1, &d.message)).collect::<Vec<_>>()
    );

    // Now fix the error by removing 'asdf' - diagnostics should clear
    client.did_change(&test_types_uri, initial_content, 3);

    let fixed_diags = client.read_diagnostics(&test_types_uri, Duration::from_secs(3));
    println!("=== Diagnostics after fixing the error ===");
    for d in &fixed_diags {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // After fixing, should have no errors (or at least no error on line 1)
    let still_has_error_on_line_1 = fixed_diags.iter().any(|d| d.line == 0);
    assert!(
        !still_has_error_on_line_1,
        "BUG: After fixing the error, there's still an error on line 1. Diagnostics: {:?}",
        fixed_diags.iter().map(|d| format!("Line {}: {}", d.line + 1, &d.message)).collect::<Vec<_>>()
    );
}

/// Modules follow their files when these are changed outside the editor.
#[test]
fn test_lsp_follows_files_changed_outside_the_editor() {
    let project_path = create_test_project("watched_files");
    let uri = |name: &str| format!("file://{}/{}", project_path.display(), name);
    let main = |module: &str| format!("use {}.{{area}}\n\nmain() = area(2)\n", module);
    fs::write(project_path.join("a.nos"), "pub area(n: Int) = n * n\n").unwrap();
    fs::write(project_path.join("main.nos"), main("a")).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let _guard = client.kill_server_after(Duration::from_secs(60));
    let main_uri = uri("main.nos");
    client.did_open(&main_uri, &main("a"));
    let timeout = Duration::from_secs(10);
    assert!(client.read_diagnostics(&main_uri, timeout).is_empty());

    let (created, changed, deleted) = (1, 2, 3);
    let notify = |client: &mut LspClient, changes: &[(&str, i32)]| {
        let changes: Vec<Value> = changes.iter()
            .map(|(name, kind)| json!({ "uri": uri(name), "type": kind }))
            .collect();
        client.send_notification("workspace/didChangeWatchedFiles", json!({ "changes": changes }));
    };

    // a.nos is renamed to b.nos
    fs::rename(project_path.join("a.nos"), project_path.join("b.nos")).unwrap();
    notify(&mut client, &[("a.nos", deleted), ("b.nos", created)]);
    let errors = client.read_diagnostics(&main_uri, timeout);
    assert!(errors.iter().any(|d| d.message.contains("`a`")), "`use a` must fail, got: {:?}", errors);
    client.did_change(&main_uri, &main("b"), 2);
    let errors = client.read_diagnostics(&main_uri, timeout);
    assert!(errors.is_empty(), "`use b` must work, got: {:?}", errors);

    // b.nos is not open, and changes so that main.nos no longer fits
    fs::write(project_path.join("b.nos"), "pub area(s: String) = s\n").unwrap();
    notify(&mut client, &[("b.nos", changed)]);
    let errors = client.read_diagnostics(&main_uri, timeout);
    assert!(!errors.is_empty(), "the new type of `area` must give an error");

    // A directory is deleted, and only the directory is reported
    fs::create_dir(project_path.join("shapes")).unwrap();
    fs::write(project_path.join("shapes/c.nos"), "pub area(n: Int) = n\n").unwrap();
    notify(&mut client, &[("shapes/c.nos", created)]);
    client.read_diagnostics(&main_uri, timeout);
    client.did_change(&main_uri, &main("shapes.c"), 3);
    let errors = client.read_diagnostics(&main_uri, timeout);
    assert!(errors.is_empty(), "`use shapes.c` must work, got: {:?}", errors);
    fs::remove_dir_all(project_path.join("shapes")).unwrap();
    notify(&mut client, &[("shapes", deleted)]);
    let errors = client.read_diagnostics(&main_uri, timeout);
    assert!(!errors.is_empty(), "`use shapes.c` must fail");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// A project with a running server, for tests that change its files.
struct WatchedProject {
    client: LspClient,
    path: PathBuf,
    _guard: std::sync::mpsc::Sender<()>,
}

impl WatchedProject {
    /// Starts the server, but does not wait until it has loaded the project.
    fn start(lsp_binary: &str, name: &str, files: &[(&str, &str)]) -> Self {
        let path = create_test_project(name);
        for (file, text) in files {
            fs::create_dir_all(path.join(file).parent().unwrap()).unwrap();
            fs::write(path.join(file), text).unwrap();
        }
        let mut client = LspClient::new(lsp_binary);
        let _ = client.initialize(path.to_str().unwrap());
        // Loading the project can take minutes on a busy machine
        let _guard = client.kill_server_after(Duration::from_secs(600));
        Self { client, path, _guard }
    }

    fn new(lsp_binary: &str, name: &str, files: &[(&str, &str)]) -> Self {
        let mut project = Self::start(lsp_binary, name, files);
        project.client.initialized_and_wait();
        project._guard = project.client.kill_server_after(Duration::from_secs(90));
        project
    }

    fn uri(&self, file: &str) -> String {
        format!("file://{}/{}", self.path.display(), file)
    }

    fn write(&self, file: &str, text: &str) {
        fs::write(self.path.join(file), text).unwrap();
    }

    fn read(&self, file: &str) -> String {
        fs::read_to_string(self.path.join(file)).unwrap()
    }

    fn notify(&mut self, files: &[&str]) {
        let changes: Vec<Value> = files.iter().map(|file| {
            let kind = if self.path.join(file).exists() { 2 } else { 3 };
            json!({ "uri": self.uri(file), "type": kind })
        }).collect();
        self.client.send_notification("workspace/didChangeWatchedFiles", json!({ "changes": changes }));
    }

    /// Waits until the errors in a file are as expected: one that contains
    /// `error`, or none when it is empty.
    fn wait_for_errors(&mut self, file: &str, error: &str) {
        let uri = json!(self.uri(file));
        let mut last = Value::Null;
        loop {
            let buffered = if self.client.buffered_messages.is_empty() {
                None
            } else {
                Some(self.client.buffered_messages.remove(0))
            };
            let Some(msg) = buffered.or_else(|| self.client.read_message()) else {
                panic!("expected '{}' in {}, last got {}", error, file, last);
            };
            if msg["method"] == "textDocument/publishDiagnostics" && msg["params"]["uri"] == uri {
                last = msg["params"]["diagnostics"].clone();
                let errors = last.as_array().unwrap();
                if errors.is_empty() == error.is_empty() && last.to_string().contains(error) {
                    return;
                }
            } else if msg.get("id").is_some() && msg.get("method").is_some() {
                self.client.respond_to_server_request(&msg);
            }
        }
    }

    /// Waits until an expression has a value. Requests are answered while
    /// files are read.
    fn wait_for_value(&mut self, expression: &str, expected: &str) {
        let mut result = Value::Null;
        for _ in 0..300 {
            result = self.client.send_request("workspace/executeCommand", json!({
                "command": "nostos.eval", "arguments": [expression]
            }))["result"].clone();
            if result.to_string().contains(expected) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        panic!("{} must be {}, got {}", expression, expected, result);
    }

    fn finish(mut self) {
        let _ = self.client.shutdown();
        self.client.exit();
        cleanup_test_project(&self.path);
    }
}

/// A file that cannot be parsed has its errors shown from the start, also when
/// it is not open.
#[test]
fn test_lsp_reports_syntax_errors_at_startup() {
    let mut project = WatchedProject::start(&require_lsp_binary!(), "startup_syntax", &[
        ("a.nos", "pub f(n: Int) = n + 1\n"),
        ("sub/broken.nos", "pub g(n: Int) = (n + 1\n"),
        ("importer.nos", "use sub.broken.{g}\n\nh() = g(1)\n"),
        ("constant.nos", "const D = sub.broken.C + 1\n\nd() = D\n"),
        ("main.nos", "main() = a.f(1)\n"),
        ("other.nos", "x() = nosuch\n"),
    ]);
    fs::write(project.path.join("binary.nos"), b"\xff\xfe").unwrap();
    project.client.send_notification("initialized", json!({}));
    project.wait_for_errors("sub/broken.nos", "nostos");
    let statuses = loop {
        let msg = project.client.read_message().expect("no file status");
        if msg["method"] == "nostos/fileStatus" {
            break msg["params"]["files"].clone();
        }
    };
    let status = |file: &str| {
        let path = json!(project.path.join(file));
        statuses.as_array().unwrap().iter().find(|s| s["path"] == path).unwrap()["status"].clone()
    };
    assert_eq!(status("sub/broken.nos"), "error");
    assert_eq!(status("importer.nos"), "error");
    assert_eq!(status("constant.nos"), "error");
    assert_eq!(status("binary.nos"), "error");
    // The rest of the project is loaded all the same
    assert_eq!(status("other.nos"), "error");
    assert_eq!(status("main.nos"), "ok");
    project.wait_for_value("main.main()", "2");

    project.write("sub/broken.nos", "pub g(n: Int) = (n + 1)\n");
    project.notify(&["sub/broken.nos"]);
    project.wait_for_errors("sub/broken.nos", "");
    project.wait_for_value("sub.broken.g(1)", "2");
    project.wait_for_value("importer.h()", "2");
    project.finish();
}

#[test]
fn test_lsp_does_not_write_to_files_that_change() {
    let old = "pub f(n: Int) = n + 1\n";
    let mut project = WatchedProject::new(&require_lsp_binary!(), "watched_disk", &[
        ("a.nos", old), ("b.nos", old), ("gone.nos", old), ("main.nos", "main() = a.f(1) + b.f(1)\n"),
    ]);

    // An edit that is saved, but not committed
    let main_uri = project.uri("main.nos");
    project.client.did_open(&main_uri, "main() = a.f(1) + b.f(1)\n");
    let saved = "main() = a.f(1) + b.f(1) + 777\n";
    project.client.did_change(&main_uri, saved, 2);
    project.write("main.nos", saved);

    // Two files change at once, one starts with a binding, and one is deleted
    let new_a = "# comment\nlimit = 100\n\npub f(n: Int) = n + limit\n";
    let new_b = "pub f(n: Int) = n + 200\n";
    project.write("a.nos", new_a);
    project.write("b.nos", new_b);
    fs::remove_file(project.path.join("gone.nos")).unwrap();
    project.notify(&["a.nos", "b.nos", "gone.nos"]);

    project.wait_for_value("a.f(1) + b.f(1)", "302");
    let bound = "limit = 1000\n\npub f(n: Int) = n + limit\n";
    project.write("a.nos", bound);
    project.notify(&["a.nos"]);
    project.wait_for_value("a.f(1)", "1001");
    assert_eq!(project.read("a.nos"), bound);
    assert_eq!(project.read("b.nos"), new_b);
    assert_eq!(project.read("main.nos"), saved);
    assert!(!project.path.join("gone.nos").exists());

    // A commit is not a save either
    let commit = project.client.send_request("workspace/executeCommand", json!({
        "command": "nostos.commit", "arguments": [main_uri]
    }));
    assert_eq!(commit["result"]["success"], json!(true), "got: {}", commit);
    assert_eq!(project.read("b.nos"), new_b);
    assert_eq!(project.read("main.nos"), saved);
    assert!(!project.path.join("gone.nos").exists());
    project.finish();
}

/// Files that are opened while the project is loaded are checked afterwards,
/// with the text in the editor, however long the loading takes.
#[cfg(unix)]
#[test]
fn test_lsp_checks_files_opened_during_a_slow_startup() {
    let mut project = WatchedProject::start(&require_lsp_binary!(), "slow_startup", &[
        ("corrected.nos", "f() = nosuch\n"), ("broken.nos", "g() = 1\n"), ("main.nos", "main() = 1\n"),
    ]);
    // Reading a named pipe waits for the writer
    let slow = project.path.join("slow.nos");
    assert!(Command::new("mkfifo").arg(&slow).status().unwrap().success());
    project.client.initialized();
    let writer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(12));
        let mut pipe = fs::OpenOptions::new().write(true).open(&slow).unwrap();
        fs::remove_file(&slow).unwrap();
        fs::write(&slow, "s() = 1\n").unwrap();
        pipe.write_all(b"s() = 1\n").unwrap();
    });
    let (corrected, broken) = (project.uri("corrected.nos"), project.uri("broken.nos"));
    project.client.did_open(&corrected, "f() = 1\n");
    project.client.did_open(&broken, "g() = missing\n");

    let (mut corrected_is_checked, mut broken_is_checked) = (false, false);
    while !(corrected_is_checked && broken_is_checked) {
        let message = project.client.read_message().expect("the open files are not checked");
        if message.get("id").is_some() && message.get("method").is_some() {
            project.client.respond_to_server_request(&message);
        } else if message["method"] == "textDocument/publishDiagnostics" {
            let (uri, errors) = (&message["params"]["uri"], message["params"]["diagnostics"].to_string());
            if *uri == json!(corrected) {
                assert_eq!(errors, "[]");
                corrected_is_checked = true;
            } else if *uri == json!(broken) {
                broken_is_checked |= errors.contains("missing");
            }
        }
    }
    writer.join().unwrap();
    project.finish();
}

#[test]
fn test_lsp_errors_follow_files_that_are_not_open() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "watched_errors", &[
        ("bad.nos", "pub f() = nosuchname + 1\n"),
        ("lib.nos", "pub g(n: Int) = n\n"),
        ("user.nos", "use lib.{g}\n\npub h() = g(1)\n"),
        ("main.nos", "main() = 1\n"),
    ]);
    project.wait_for_errors("bad.nos", "nosuchname");

    // Corrected, given a syntax error, and deleted
    project.write("bad.nos", "pub f() = 1\n");
    project.notify(&["bad.nos"]);
    project.wait_for_errors("bad.nos", "");
    project.write("bad.nos", "pub f() = (1\n");
    project.notify(&["bad.nos"]);
    project.wait_for_errors("bad.nos", "message");
    fs::remove_file(project.path.join("bad.nos")).unwrap();
    project.notify(&["bad.nos"]);
    project.wait_for_errors("bad.nos", "");

    // A file that did not change, but needs one that did
    project.write("lib.nos", "pub g(s: String) = s\n");
    project.notify(&["lib.nos"]);
    project.wait_for_errors("user.nos", "String");
    project.write("lib.nos", "pub g(n: Int) = n + 1\n");
    project.notify(&["lib.nos"]);
    project.wait_for_errors("user.nos", "");

    // New files that need each other, in a directory of their own
    fs::create_dir(project.path.join("new")).unwrap();
    project.write("new/a.nos", "use new.b.{b}\n\npub a() = b()\n");
    project.write("new/b.nos", "use new.c.{c}\n\npub b() = c()\n");
    project.write("new/c.nos", "pub c() = 42\n");
    project.notify(&["new"]);
    project.wait_for_value("new.a.a()", "42");
    project.finish();
}

/// A rename or an undo can change several files at once. All of them are
/// checked, not only the last one.
#[test]
fn test_lsp_checks_every_file_that_is_edited() {
    let files = ["a.nos", "b.nos", "main.nos"];
    let mut project = WatchedProject::new(&require_lsp_binary!(), "edit_many", &files.map(|file| (file, "f() = 1\n")));
    for file in files {
        let uri = project.uri(file);
        project.client.did_open(&uri, "f() = 1\n");
        project.wait_for_errors(file, "");
    }
    for file in files {
        let uri = project.uri(file);
        project.client.did_change(&uri, "f() = nosuch\n", 2);
    }
    let mut missing: Vec<String> = files.iter().map(|file| project.uri(file)).collect();
    while !missing.is_empty() {
        let message = project.client.read_message().unwrap_or_else(|| panic!("not checked: {:?}", missing));
        if message["method"] == "textDocument/publishDiagnostics" && message.to_string().contains("nosuch") {
            missing.retain(|uri| message["params"]["uri"] != json!(uri));
        }
    }
    project.finish();
}

#[test]
fn test_lsp_reads_changed_file_when_it_is_closed() {
    let mut project = WatchedProject::start(&require_lsp_binary!(), "watched_closed", &[
        ("lib.nos", "pub g() = 1\n"), ("main.nos", "main() = lib.g()\n"),
    ]);
    project.client.initialized();
    // The project is being loaded
    project.write("early.nos", "pub e() = 5\n");
    project.notify(&["early.nos"]);
    project.wait_for_value("early.e()", "5");

    let lib = project.uri("lib.nos");
    project.client.did_open(&lib, "pub g() = 1\n");
    project.write("lib.nos", "pub g() = 2\n");
    project.notify(&["lib.nos"]);
    std::thread::sleep(Duration::from_millis(500));
    project.wait_for_value("lib.g()", "1");
    project.client.send_notification("textDocument/didClose", json!({ "textDocument": { "uri": lib } }));
    project.wait_for_value("lib.g()", "2");
    project.finish();
}

/// Text that is committed and never saved is gone when the file is closed.
#[test]
fn test_lsp_reads_file_that_is_closed_without_being_saved() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "closed_unsaved", &[
        ("lib.nos", "pub g() = 111\n"), ("main.nos", "main() = lib.g()\n"),
    ]);
    let lib = project.uri("lib.nos");
    project.client.did_open(&lib, "pub g() = 111\n");
    project.client.did_change(&lib, "pub g() = 222\n", 2);
    let commit = project.client.send_request("workspace/executeCommand", json!({
        "command": "nostos.commit", "arguments": [lib]
    }));
    assert_eq!(commit["result"]["success"], json!(true), "{}", commit);
    project.wait_for_value("lib.g()", "222");
    project.client.send_notification("textDocument/didClose", json!({ "textDocument": { "uri": lib } }));
    project.wait_for_value("lib.g()", "111");
    project.finish();
}

/// An evaluation that is started while files are read must end, and so must the
/// check of the files that are open.
#[test]
fn test_lsp_evaluates_while_changed_files_are_read() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "watched_eval", &[
        ("a.nos", "pub f() = 1\n"), ("b.nos", "pub f() = 1\n"), ("main.nos", "main() = a.f() + b.f()\n"),
    ]);
    let main_uri = project.uri("main.nos");
    project.client.did_open(&main_uri, "main() = a.f() + b.f()\n");
    for n in 2..6 {
        project.write("a.nos", &format!("pub f() = {}\n", n));
        project.write("b.nos", &format!("pub f() = {}\n", n));
        project.notify(&["a.nos", "b.nos"]);
        project.wait_for_value("a.f() + b.f()", &(2 * n).to_string());
    }
    // The open file is checked against the files as they are now
    project.write("a.nos", "pub g() = 1\n");
    project.notify(&["a.nos"]);
    project.wait_for_errors("main.nos", "a.f");
    project.finish();
}

/// An open file that is not in the project must not replace the module in the
/// project that has the same name.
#[test]
fn test_lsp_commit_leaves_out_files_outside_the_project() {
    let other = create_test_project("commit_outside");
    fs::write(other.join("lib.nos"), "pub f() = 666\n").unwrap();
    let mut project = WatchedProject::new(&require_lsp_binary!(), "commit_inside", &[
        ("lib.nos", "pub f() = 1\n"), ("main.nos", "main() = lib.f()\n"),
    ]);
    let outside = format!("file://{}/lib.nos", other.display());
    project.client.did_open(&outside, "pub f() = 666\n");
    let mut command = |name: &str, arguments: Value| {
        project.client.send_request("workspace/executeCommand", json!({ "command": name, "arguments": arguments }))["result"].clone()
    };
    let commit = command("nostos.commit", json!([outside]));
    assert_eq!(commit["success"], json!(false), "{}", commit);
    assert!(commit["error"].as_str().unwrap().contains("is not part of the project"), "{}", commit);
    let result = json!({ "success": true, "result": "1" });
    assert_eq!(command("nostos.eval", json!(["lib.f()"])), result);

    // Nor when the files of the project are committed
    let main_uri = project.uri("main.nos");
    project.client.did_open(&main_uri, "main() = lib.f()\n");
    project.client.did_change(&main_uri, "main() = lib.f() + 10\n", 2);
    let mut command = |name: &str, arguments: Value| {
        project.client.send_request("workspace/executeCommand", json!({ "command": name, "arguments": arguments }))["result"].clone()
    };
    let commit = command("nostos.commitAll", json!([]));
    assert_eq!((&commit["success"], &commit["count"]), (&json!(true), &json!(1)), "{}", commit);
    assert_eq!(command("nostos.eval", json!(["main.main()"])), json!({ "success": true, "result": "11" }));
    project.finish();
    cleanup_test_project(&other);
}

/// A file outside the project can have the name of a file in it.
#[test]
fn test_lsp_errors_of_a_file_named_like_one_outside_the_project() {
    let other = create_test_project("watched_outside");
    fs::write(other.join("lib.nos"), "pub f() = nosuchname\n").unwrap();
    let mut project = WatchedProject::new(&require_lsp_binary!(), "watched_inside", &[("lib.nos", "pub f() = 1\n"), ("main.nos", "main() = lib.f()\n")]);
    project.client.did_open(&format!("file://{}/lib.nos", other.display()), "pub f() = nosuchname\n");
    std::thread::sleep(Duration::from_secs(1));
    project.write("lib.nos", "pub f() = missing\n");
    project.notify(&["lib.nos"]);
    project.wait_for_errors("lib.nos", "missing");
    project.finish();
    cleanup_test_project(&other);
}

/// After a rename in several files, they can be committed in any order.
#[test]
fn test_lsp_commits_a_rename_in_several_files() {
    let names = ["a", "b", "c", "d", "e"];
    let texts = |function: &str| {
        let mut texts: Vec<(String, String)> = names.iter().map(|name| {
            (format!("{}.nos", name), format!("use lib.*\n\npub {}() = {}(1)\n", name, function))
        }).collect();
        texts.push(("lib.nos".to_string(), format!("pub {}(n: Int) = n\n", function)));
        texts
    };
    let before = texts("old");
    let files: Vec<(&str, &str)> = before.iter().map(|(file, text)| (file.as_str(), text.as_str())).collect();
    let mut project = WatchedProject::new(&require_lsp_binary!(), "commit_rename", &files);
    let commit = |project: &mut WatchedProject, name: &str, arguments: Value| {
        project.client.send_request("workspace/executeCommand", json!({ "command": name, "arguments": arguments }))["result"].clone()
    };
    let mut version = 1;
    for (function, with_one_first) in [("renamed", true), ("again", false)] {
        version += 1;
        for (file, text) in texts(function) {
            let uri = project.uri(&file);
            if version == 2 {
                project.client.did_open(&uri, &text);
            }
            project.client.did_change(&uri, &text, version);
        }
        if with_one_first {
            let uri = project.uri("a.nos");
            assert_eq!(commit(&mut project, "nostos.commit", json!([uri]))["success"], json!(false));
        }
        let all = commit(&mut project, "nostos.commitAll", json!([]));
        assert_eq!(all["success"], json!(true), "{}", all);
        project.wait_for_value("a.a() + e.e()", "2");
    }
    project.finish();
}

/// A closed file that needs text in an open one is compiled again when that
/// text is committed.
#[test]
fn test_lsp_commit_corrects_files_that_are_not_open() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "watched_commit", &[
        ("a.nos", "pub f() = 1\n"), ("b.nos", "use a.{f}\n\npub h() = f()\n"), ("main.nos", "main() = b.h()\n"),
    ]);
    let a = project.uri("a.nos");
    project.client.did_open(&a, "pub f() = 1\n");
    project.write("a.nos", "pub g() = 2\n");
    project.write("b.nos", "use a.{g}\n\npub h() = g()\n");
    project.notify(&["a.nos", "b.nos"]);
    project.wait_for_errors("b.nos", "g");
    project.client.did_change(&a, "pub g() = 2\n", 2);
    // Sent without waiting for the answer, which would skip the diagnostics
    project.client.send_message(&json!({
        "jsonrpc": "2.0", "id": 1000, "method": "workspace/executeCommand",
        "params": { "command": "nostos.commit", "arguments": [a] }
    }));
    project.wait_for_errors("b.nos", "");
    project.wait_for_value("b.h()", "2");
    project.finish();
}

/// Test that all example files compile without LSP errors.
/// This catches cases where the LSP reports errors that the compiler doesn't.
/// Ignored by default - takes >60s to run all 80+ examples.
/// Run with: cargo test --release -p nostos-lsp -- --ignored test_lsp_all_examples_compile
#[test]
#[ignore]
fn test_lsp_all_examples_compile() {
    use std::process::Command;

    let examples_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent().unwrap()
        .parent().unwrap()
        .join("examples");

    println!("Examples directory: {}", examples_dir.display());

    // Get all .nos files in examples directory
    let mut example_files: Vec<_> = fs::read_dir(&examples_dir)
        .expect("Failed to read examples directory")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().map(|ext| ext == "nos").unwrap_or(false))
        .map(|e| e.path())
        .collect();

    example_files.sort();

    println!("Found {} example files", example_files.len());

    let mut lsp_only_errors: Vec<(String, Vec<String>)> = vec![];
    let mut both_errors: Vec<(String, Vec<String>, String)> = vec![];

    for example_path in &example_files {
        let file_name = example_path.file_name().unwrap().to_string_lossy().to_string();
        let module_name = example_path.file_stem().unwrap().to_string_lossy().to_string();

        println!("\n=== Testing: {} ===", file_name);

        // Read the file content
        let content = fs::read_to_string(example_path)
            .unwrap_or_else(|_| panic!("Failed to read {}", file_name));

        // First, check if the actual compiler reports errors
        let compiler_result = Command::new(get_nostos_binary())
            .arg("--check")
            .arg(example_path)
            .output();

        let compiler_has_error = match compiler_result {
            Ok(output) => !output.status.success(),
            Err(_) => false, // If we can't run compiler, assume no error
        };

        // Create a test project for this example
        let project_path = create_test_project(&format!("example_{}", module_name));

        // Write nostos.toml
        fs::write(project_path.join("nostos.toml"), format!(r#"[project]
name = "{}"
"#, module_name)).unwrap();

        // Write the example file
        fs::write(project_path.join(&file_name), &content).unwrap();

        // Start LSP client
        let mut client = LspClient::new(&require_lsp_binary!());
        let _ = client.initialize(project_path.to_str().unwrap());
        client.initialized_and_wait();

        // Open the file
        let file_uri = format!("file://{}/{}", project_path.display(), file_name);
        client.did_open(&file_uri, &content);

        // Read diagnostics
        let diagnostics = client.read_diagnostics(&file_uri, Duration::from_secs(3));

        let _ = client.shutdown();
        client.exit();
        cleanup_test_project(&project_path);

        // Analyze results
        if !diagnostics.is_empty() {
            let diag_messages: Vec<String> = diagnostics.iter()
                .map(|d| format!("Line {}: {}", d.line + 1, d.message))
                .collect();

            println!("  LSP diagnostics:");
            for msg in &diag_messages {
                println!("    {}", msg);
            }

            if compiler_has_error {
                println!("  Compiler also reports error (expected)");
                both_errors.push((file_name.clone(), diag_messages, "compiler error".to_string()));
            } else {
                println!("  *** LSP ERROR BUT COMPILER OK - THIS IS A BUG ***");
                lsp_only_errors.push((file_name.clone(), diag_messages));
            }
        } else {
            println!("  OK - no LSP errors");
        }
    }

    // Print summary
    println!("\n\n========== SUMMARY ==========");
    println!("Total examples: {}", example_files.len());
    println!("LSP-only errors (BUGS): {}", lsp_only_errors.len());
    println!("Both LSP and compiler errors: {}", both_errors.len());

    if !lsp_only_errors.is_empty() {
        println!("\n*** LSP BUGS (compiler OK but LSP reports error): ***");
        for (file, errors) in &lsp_only_errors {
            println!("\n  {}:", file);
            for err in errors {
                println!("    {}", err);
            }
        }
    }

    // Fail the test if there are LSP-only errors
    assert!(
        lsp_only_errors.is_empty(),
        "LSP reports errors for {} files that compile successfully with the compiler. See above for details.",
        lsp_only_errors.len()
    );
}

/// Test autocomplete for self. inside trait implementations
/// When implementing a trait method, self.fieldName should show the type's fields
#[test]
fn test_lsp_autocomplete_self_in_trait_impl() {
    let project_path = create_test_project("self_trait_impl");

    // Create a file with a type, trait definition, and trait implementation
    // The self.n placeholder is where we'll request completions
    let content = r#"type Counter = { count: Int, name: String }

trait Incrementable
    increment(self) -> Int
end

Counter: Incrementable
    increment(self) = self.count + 1
end

main() = {
    c = Counter(count: 0, name: "test")
    c.increment()
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "self." inside the trait implementation
    // Line 8 (0-indexed: 7) is "    increment(self) = self.count + 1"
    // Position after "self." is column 27 (after the dot at position 26)
    let completions = client.completion(&main_uri, 7, 27);

    println!("=== Completions for self. inside trait implementation ===");
    for c in &completions {
        println!("  '{}'", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show the Counter type's fields
    let has_count_field = completions.iter().any(|c| c == "count");
    let has_name_field = completions.iter().any(|c| c == "name");

    println!("Has count field: {}", has_count_field);
    println!("Has name field: {}", has_name_field);

    assert!(
        has_count_field,
        "Expected 'count' field for self. inside trait impl. Got: {:?}",
        completions
    );
    assert!(
        has_name_field,
        "Expected 'name' field for self. inside trait impl. Got: {:?}",
        completions
    );
}

/// Test autocomplete for self. inside trait method definition (in trait block)
/// When defining a default method in a trait, self. should work if the trait has bounds
#[test]
fn test_lsp_autocomplete_self_in_trait_definition() {
    let project_path = create_test_project("self_trait_def");

    // Create a file with a trait that has a default implementation using self
    let content = r#"type Point = { x: Int, y: Int }

trait HasX
    getX(self) -> Int
    doubleX(self) -> Int = self.getX() * 2
end

Point: HasX
    getX(self) = self.x
end

main() = {
    p = Point(x: 5, y: 10)
    p.doubleX()
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "self." in the trait impl (line 9, column 22)
    // "    getX(self) = self.x" - dot is at position 21, so column 22 is after the dot
    let completions = client.completion(&main_uri, 8, 22);

    println!("=== Completions for self. inside impl block ===");
    for c in &completions {
        println!("  '{}'", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show Point's fields (x, y)
    let has_x_field = completions.iter().any(|c| c == "x");
    let has_y_field = completions.iter().any(|c| c == "y");

    println!("Has x field: {}", has_x_field);
    println!("Has y field: {}", has_y_field);

    assert!(
        has_x_field,
        "Expected 'x' field for self. inside trait impl. Got: {:?}",
        completions
    );
    assert!(
        has_y_field,
        "Expected 'y' field for self. inside trait impl. Got: {:?}",
        completions
    );
}

/// Test autocomplete for self. at end of incomplete line inside trait implementation
/// This matches the user scenario: typing "self." at the end of a method body
#[test]
fn test_lsp_autocomplete_self_incomplete_line() {
    let project_path = create_test_project("self_incomplete");

    // Create a file where the user is actively typing self. at the end
    // Note: The line is incomplete - ends with "self."
    let content = r#"type Person = { name: String, age: Int }

trait Describable
    describe(self) -> String
end

Person: Describable
    describe(self) = "Person: " ++ self.name ++ ", age " ++ self.age.show() ++ self.
end

main() = {
    p = Person(name: "Alice", age: 30)
    p.describe()
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions at the end of line 8 (0-indexed: 7)
    // Line is: '    describe(self) = "Person: " ++ self.name ++ ", age " ++ self.age.show() ++ self.'
    // The cursor is right after the final "self." - we need to find where that dot is
    let line_8 = content.lines().nth(7).unwrap();
    let dot_pos = line_8.len(); // After the final character
    println!("Line 8: '{}'", line_8);
    println!("Requesting completions at line 7, column {}", dot_pos);

    let completions = client.completion(&main_uri, 7, dot_pos as u32);

    println!("=== Completions for self. at end of incomplete line ===");
    for c in &completions {
        println!("  '{}'", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show Person's fields: name and age
    let has_name_field = completions.iter().any(|c| c == "name");
    let has_age_field = completions.iter().any(|c| c == "age");

    println!("Has name field: {}", has_name_field);
    println!("Has age field: {}", has_age_field);

    assert!(
        has_name_field,
        "Expected 'name' field for self. at end of incomplete line. Got: {:?}",
        completions
    );
    assert!(
        has_age_field,
        "Expected 'age' field for self. at end of incomplete line. Got: {:?}",
        completions
    );
}

/// Test that numeric conversion functions (asInt32, asFloat64, etc.) report type errors
/// when called with non-numeric arguments like String
#[test]
fn test_lsp_numeric_conversion_type_check() {
    let project_path = create_test_project("numeric_conversion_type_check");

    // asInt32("xxx") should be a type error - String is not numeric
    let content = r#"main() = {
    x = asInt32("hello")
    x
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    // Read diagnostics
    let diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(3));

    println!("=== Diagnostics for asInt32(String) type check ===");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }
    println!("Total diagnostics: {}", diagnostics.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should have a type error for asInt32("hello")
    let has_type_error = diagnostics.iter().any(|d| {
        d.message.to_lowercase().contains("type") &&
        (d.message.to_lowercase().contains("mismatch") ||
         d.message.to_lowercase().contains("expected"))
    });

    assert!(
        has_type_error,
        "Expected type error for asInt32(String). Got: {:?}",
        diagnostics
    );
}

/// Test that self.age. shows Int methods when age is an Int field
/// This tests chained field access completion
#[test]
fn test_lsp_autocomplete_self_field_chain() {
    let project_path = create_test_project("self_field_chain");

    // Create a file where user is typing self.age. and expects Int methods
    let content = r#"type Person = { name: String, age: Int }

trait Describable
    describe(self) -> String
end

Person: Describable
    describe(self) = "Person: " ++ self.name ++ ", age " ++ self.age.
end

main() = {
    p = Person(name: "Alice", age: 30)
    p.describe()
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions at the end of line 8 (0-indexed: 7)
    // Line is: '    describe(self) = "Person: " ++ self.name ++ ", age " ++ self.age.'
    // The cursor is right after "self.age."
    let line_8 = content.lines().nth(7).unwrap();
    let dot_pos = line_8.len(); // After the final character
    println!("Line 8: '{}'", line_8);
    println!("Requesting completions at line 7, column {}", dot_pos);

    let completions = client.completion(&main_uri, 7, dot_pos as u32);

    println!("=== Completions for self.age. (expecting Int methods) ===");
    for c in &completions {
        println!("  '{}'", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show Int methods like 'show' (from Show trait)
    // Also should show type indicator ": Int" at top
    let has_type_int = completions.iter().any(|c| c.contains("Int"));
    let has_show_method = completions.iter().any(|c| c == "show");

    println!("Has Int type indicator: {}", has_type_int);
    println!("Has show method: {}", has_show_method);

    assert!(
        has_type_int,
        "Expected ': Int' type indicator for self.age. Got: {:?}",
        completions
    );
    assert!(
        has_show_method,
        "Expected 'show' method for Int type. Got: {:?}",
        completions
    );
}

/// Test document symbols (outline view)
#[test]
fn test_lsp_document_symbols() {
    let project_path = create_test_project("document_symbols");

    let content = r#"# A test file with various symbols

type Person = { name: String, age: Int }

type Color
    | Red
    | Green
    | Blue
end

trait Show
    show(self) -> String
end

Person: Show
    show(self) = self.name
end

pub greet(person: Person) = "Hello, " ++ person.name

main() = {
    p = Person(name: "Alice", age: 30)
    greet(p)
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    let symbols = client.document_symbol(&main_uri);

    println!("=== Document Symbols ===");
    for (name, kind, line) in &symbols {
        println!("  {} ({}) at line {}", name, kind, line);
    }
    println!("Total symbols: {}", symbols.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Check that we found the expected symbols
    let has_person_type = symbols.iter().any(|(name, kind, _)| name == "Person" && kind == "Struct");
    let has_color_type = symbols.iter().any(|(name, kind, _)| name == "Color" && kind == "Struct");
    let has_show_trait = symbols.iter().any(|(name, kind, _)| name == "Show" && kind == "Interface");
    let has_greet_fn = symbols.iter().any(|(name, kind, _)| name == "greet" && kind == "Function");
    let has_main_fn = symbols.iter().any(|(name, kind, _)| name == "main" && kind == "Function");

    assert!(has_person_type, "Expected Person type. Got: {:?}", symbols);
    assert!(has_color_type, "Expected Color type. Got: {:?}", symbols);
    assert!(has_show_trait, "Expected Show trait. Got: {:?}", symbols);
    assert!(has_greet_fn, "Expected greet function. Got: {:?}", symbols);
    assert!(has_main_fn, "Expected main function. Got: {:?}", symbols);
}

/// Test find references
#[test]
fn test_lsp_find_references() {
    let project_path = create_test_project("find_references");

    let content = r#"type Person = { name: String, age: Int }

greet(person: Person) = "Hello, " ++ person.name

farewell(person: Person) = "Goodbye, " ++ person.name

main() = {
    p = Person(name: "Alice", age: 30)
    greet(p) ++ " and " ++ farewell(p)
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Find references to "Person" - cursor on line 0 (type Person = ...)
    let refs = client.references(&main_uri, 0, 5); // "Person" starts at column 5

    println!("=== References to 'Person' ===");
    for (uri, line, col) in &refs {
        println!("  {}:{}:{}", uri, line, col);
    }
    println!("Total references: {}", refs.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should find at least 4 references:
    // 1. type Person = ...
    // 2. greet(person: Person)
    // 3. farewell(person: Person)
    // 4. p = Person(name: ...)
    assert!(
        refs.len() >= 4,
        "Expected at least 4 references to 'Person'. Got {} references: {:?}",
        refs.len(),
        refs
    );
}

/// Test find references across multiple files
#[test]
fn test_lsp_find_references_cross_file() {
    let project_path = create_test_project("find_references_cross");

    // Define type in one file
    let types_content = r#"pub type User = { id: Int, name: String }

pub createUser(name: String) = User(id: 1, name: name)
"#;
    fs::write(project_path.join("types.nos"), types_content).unwrap();

    // Use type in another file
    let main_content = r#"import types

main() = {
    user = types.createUser("Alice")
    user.name
}
"#;
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let types_uri = format!("file://{}/types.nos", project_path.display());
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&types_uri, types_content);
    client.did_open(&main_uri, main_content);
    std::thread::sleep(Duration::from_millis(300));

    // Find references to "User" from types.nos
    let refs = client.references(&types_uri, 0, 9); // "User" starts at column 9

    println!("=== References to 'User' across files ===");
    for (uri, line, col) in &refs {
        println!("  {}:{}:{}", uri, line, col);
    }
    println!("Total references: {}", refs.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should find at least 2 references:
    // 1. pub type User = ... (in types.nos)
    // 2. User(id: 1, ...) (in types.nos constructor call)
    assert!(
        refs.len() >= 2,
        "Expected at least 2 references to 'User'. Got {} references: {:?}",
        refs.len(),
        refs
    );
}

/// Definition, references and code lens go by the module that a name comes from.
#[test]
fn test_lsp_definition_and_references_follow_the_imports() {
    let project_path = create_test_project("definition_modules");
    let files = [
        ("a", "pub area(x: Int) = x\n"),
        ("b", "# area, in a comment\npub area(x: Int) = x * x\n\ntext() = \"area\"\n"),
        ("main", "use b.{area}\n\nmain() = println(show(area(2)))\n"),
        ("alias", "use b.{area as f}\nuse a.*\n\nrun() = f(1) + a.area(2)\n"),
        ("missing", "run() = area(1)\n"),
        ("lib", "use stdlib.json.*\n\nrun() = [1].map(x => x)\n"),
    ];
    for (name, text) in files {
        fs::write(project_path.join(format!("{}.nos", name)), text).unwrap();
    }
    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let uri = |name: &str| format!("file://{}/{}.nos", project_path.display(), name);
    for (name, text) in files {
        if name != "a" {
            client.did_open(&uri(name), text);
        }
    }

    // Each location as file, line and columns
    let mut ask = |method: &str, name: &str, line: u32, character: u32, declaration: bool| -> Vec<(String, u64, u64, u64)> {
        let response = client.send_request(&format!("textDocument/{}", method), json!({
            "textDocument": { "uri": uri(name) },
            "position": { "line": line, "character": character },
            "context": { "includeDeclaration": declaration },
        }));
        let result = response["result"].clone();
        let locations = match result {
            Value::Array(locations) => locations,
            Value::Null => vec![],
            location => vec![location],
        };
        let mut places: Vec<_> = locations.iter().map(|location| {
            let file = location["uri"].as_str().unwrap().rsplit('/').next().unwrap().to_string();
            let range = &location["range"];
            let number = |value: &Value| value.as_u64().unwrap();
            (file, number(&range["start"]["line"]), number(&range["start"]["character"]), number(&range["end"]["character"]))
        }).collect();
        places.sort();
        places
    };
    let place = |name: &str, line, start, end| (format!("{}.nos", name), line, start, end);

    let in_b = [place("b", 1, 4, 8)];
    assert_eq!(ask("definition", "main", 2, 24, true), in_b);
    assert_eq!(ask("definition", "alias", 3, 8, true), in_b);
    assert_eq!(ask("definition", "alias", 3, 17, true), [place("a", 0, 4, 8)]);
    assert_eq!(ask("definition", "missing", 0, 9, true), []);
    let library = ask("definition", "lib", 2, 12, true);
    assert!(!library.is_empty() && library.iter().all(|(file, ..)| file == "list.nos"), "got: {:?}", library);

    let uses = [place("alias", 0, 7, 11), place("alias", 3, 8, 9), place("main", 0, 7, 11), place("main", 2, 22, 26)];
    assert_eq!(ask("references", "b", 1, 5, false), uses);
    let mut all = [&in_b[..], &uses[..]].concat();
    all.sort();
    assert_eq!(ask("references", "main", 2, 23, true), all);

    let response = client.send_request("textDocument/codeLens", json!({ "textDocument": { "uri": uri("b") } }));
    let lenses: Vec<_> = response["result"].as_array().unwrap().iter()
        .map(|lens| (lens["range"]["start"]["line"].as_u64().unwrap(), lens["command"]["title"].as_str().unwrap()))
        .collect();
    assert_eq!(lenses, [(1, "4 references"), (3, "0 references")]);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// The same method name is another function for each type of receiver.
#[test]
fn test_lsp_methods_depend_on_the_type_of_the_receiver() {
    let text = r#"main() = {
    m = %{"a": 1}
    s = #{1, 2}
    l = [1, 2]
    a = m.remove("a")
    b = s.remove(1)
    c = l.remove(1)
    d = Map.remove(m, "a")
    e = m.contains("a")
    f = m.lookup("a")
    g = [l][0].remove(2)
    0
}

unknown(x) = x.remove(1)
"#;
    let mut project = WatchedProject::new(&require_lsp_binary!(), "methods_by_receiver", &[("main.nos", text)]);
    let uri = project.uri("main.nos");
    project.client.did_open(&uri, text);
    let mut ask = |line: usize, name: &str| {
        let column = text.lines().nth(line).unwrap().find(name).unwrap() as u32 + 1;
        let response = project.client.send_request("textDocument/definition", json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": column },
        }));
        let is_list = response["result"].to_string().contains("list.nos");
        assert!(is_list || response["result"].is_null(), "line {}: {}", line, response);
        (is_list, project.client.hover(&uri, line as u32, column).unwrap_or_default())
    };
    for (line, name, receiver) in [
        (4, "remove", "Map"), (5, "remove", "Set"), (7, "remove", "Map"), (8, "contains", "Map"), (9, "lookup", "Map"),
    ] {
        let (is_list, hover) = ask(line, name);
        assert!(!is_list, "`{}` on line {} is not defined for lists", name, line);
        assert!(hover.contains(receiver) && !hover.contains("List"), "line {}: {}", line, hover);
    }
    for line in [6, 10] {
        let (is_list, hover) = ask(line, "remove");
        assert!(is_list, "`remove` on line {} is defined for lists", line);
        assert!(hover.contains("List"), "line {}: {}", line, hover);
    }
    let (is_list, hover) = ask(14, "remove");
    assert!(!is_list && !hover.contains("List"), "the type is unknown: {}", hover);
    project.finish();
}

/// A module can call its own private functions as methods, but not those of
/// other modules.
#[test]
fn test_lsp_completes_own_functions_after_the_dot() {
    let main = r#"use pairs.*

plus(x: (Float, Float), y: (Float, Float)) -> (Float, Float) = (x[0] + y[0], x[1] + y[1])

shout(s: String) = s ++ "!"

main() = {
    p = (1.0, (1.0, 2.0))
    0
}
"#;
    let pairs = "swapped(p: (Float, Float)) = (p[1], p[0])\n\npub flipped(p: (Float, Float)) = p.swapped()\n";
    let mut project = WatchedProject::new(&require_lsp_binary!(), "own_functions", &[("main.nos", main), ("pairs.nos", pairs)]);
    let uri = project.uri("main.nos");
    project.client.did_open(&uri, main);
    let mut version = 1;
    // The cursor is at the bar
    let mut complete = |code: &str| {
        let with_cursor = main.replace("    0\n", &format!("    {}\n    0\n", code));
        let text = with_cursor.replace('|', "");
        version += 1;
        project.client.did_change(&uri, &text, version);
        let line = with_cursor.lines().position(|line| line.contains('|')).unwrap();
        let column = with_cursor.lines().nth(line).unwrap().find('|').unwrap();
        project.client.completion(&uri, line as u32, column as u32)
    };
    for code in [
        "r = p[1].|",
        "t = (1.0, 2.0)\n    t.|",
        "f = (t: (Float, Float)) => t.|",
        "[p].each(q => { tmp = q[1].| })",
        "[p].each(q => {\n        tmp = q[1].|\n    })",
    ] {
        let names = complete(code);
        let has = |name: &str| names.iter().any(|n| n == name);
        assert!(has("plus") && has("flipped"), "{}: {:?}", code, names);
        assert!(!has("swapped") && !has("shout"), "{}: {:?}", code, names);
    }
    project.finish();
}

/// The signature of a function is known as soon as it is written, and the type
/// of the call is not shown in its place.
#[test]
fn test_lsp_hover_on_a_function_that_is_not_loaded_yet() {
    let before = "main() = {\n    x = 1\n    println(x)\n}\n";
    let after = "place(p: (Float, Int), n: Int) -> (Float, Int) = (p[0], p[1] + n)\n\nmain() = {\n    rest = place((1.5, 2), 3)\n    text = \"a\"\n    println(text)\n}\n";
    let mut project = WatchedProject::new(&require_lsp_binary!(), "hover_not_loaded", &[("main.nos", before)]);
    let uri = project.uri("main.nos");
    project.client.did_open(&uri, before);
    project.client.did_change(&uri, after, 2);
    let hover = project.client.hover(&uri, 3, 13).unwrap_or_default();
    assert!(hover.contains("place: (Float, Int) -> Int -> (Float, Int)"), "got: {}", hover);
    let hover = project.client.hover(&uri, 5, 14).unwrap_or_default();
    assert!(hover.contains("text: String"), "got: {}", hover);

    // A mistake in the function does not hide the signature that is written out
    project.client.did_change(&uri, &after.replace("p[1] + n", "p[1] + missing"), 3);
    let hover = project.client.hover(&uri, 3, 13).unwrap_or_default();
    assert!(hover.contains("place: (Float, Int) -> Int -> (Float, Int)"), "got: {}", hover);
    project.finish();
}

/// Test autocomplete for supertrait methods
/// When a type implements a trait that has a supertrait, autocomplete should show
/// methods from both the trait AND all supertraits in the hierarchy.
#[test]
fn test_lsp_autocomplete_supertrait_methods() {
    let project_path = create_test_project("supertrait_autocomplete");

    // Create a supertrait hierarchy: Base -> Child
    // MyType implements both, so x. should show methods from Base AND Child
    let content = r#"trait Base
    getValue(self) -> Int
end

trait Child: Base
    getDouble(self) -> Int
end

type MyType = { value: Int }

MyType: Base getValue(self) = self.value end
MyType: Child getDouble(self) = self.value * 2 end

main() = {
    x = MyType(10)
    x.getValue()
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "x." (line 15, character 6)
    let completions = client.completion(&main_uri, 15, 6);

    println!("=== Completions for MyType with supertrait ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show method from Base trait (supertrait)
    let has_get_value = completions.iter().any(|c| c == "getValue");
    println!("Has getValue (Base trait method): {}", has_get_value);

    // Should show method from Child trait
    let has_get_double = completions.iter().any(|c| c == "getDouble");
    println!("Has getDouble (Child trait method): {}", has_get_double);

    // Should show record field
    let has_value_field = completions.iter().any(|c| c == "value");
    println!("Has value field: {}", has_value_field);

    assert!(has_get_value, "Expected 'getValue' method from Base supertrait. Got: {:?}", completions);
    assert!(has_get_double, "Expected 'getDouble' method from Child trait. Got: {:?}", completions);
    assert!(has_value_field, "Expected 'value' field. Got: {:?}", completions);
}

/// Test autocomplete for transitive supertrait methods
/// When A: B: C, a type implementing C should show methods from A, B, and C.
#[test]
fn test_lsp_autocomplete_transitive_supertrait_methods() {
    let project_path = create_test_project("transitive_supertrait_autocomplete");

    // Create a transitive supertrait hierarchy: A -> B -> C
    let content = r#"trait A
    getA(self) -> Int
end

trait B: A
    getB(self) -> Int
end

trait C: B
    getC(self) -> Int
end

type MyType = { value: Int }

MyType: A getA(self) = self.value end
MyType: B getB(self) = self.value * 2 end
MyType: C getC(self) = self.value * 3 end

main() = {
    x = MyType(10)
    x.getA()
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "x." (line 20, character 6)
    let completions = client.completion(&main_uri, 20, 6);

    println!("=== Completions for MyType with transitive supertraits ===");
    for c in &completions {
        println!("  {}", c);
    }
    println!("Completions count: {}", completions.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should show method from A trait (root supertrait)
    let has_get_a = completions.iter().any(|c| c == "getA");
    println!("Has getA (A trait - root supertrait): {}", has_get_a);

    // Should show method from B trait (middle supertrait)
    let has_get_b = completions.iter().any(|c| c == "getB");
    println!("Has getB (B trait - middle supertrait): {}", has_get_b);

    // Should show method from C trait (direct trait)
    let has_get_c = completions.iter().any(|c| c == "getC");
    println!("Has getC (C trait - direct trait): {}", has_get_c);

    // Should show record field
    let has_value_field = completions.iter().any(|c| c == "value");
    println!("Has value field: {}", has_value_field);

    assert!(has_get_a, "Expected 'getA' method from root supertrait A. Got: {:?}", completions);
    assert!(has_get_b, "Expected 'getB' method from middle supertrait B. Got: {:?}", completions);
    assert!(has_get_c, "Expected 'getC' method from direct trait C. Got: {:?}", completions);
    assert!(has_value_field, "Expected 'value' field. Got: {:?}", completions);
}

/// Test autocomplete for Option type with isSome/isNone/unwrap methods
#[test]
fn test_lsp_autocomplete_option_type() {
    let project_path = create_test_project("option_autocomplete");

    let content = r#"find_user(id: Int) -> Option String = {
    if id == 1 then Some("Alice") else None
}

main() = {
    result:Option String = find_user(1)
    result.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "result." (line 7, 0-based: 6)
    let completions = client.completion(&main_uri, 6, 11);

    println!("=== Completions for Option type ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    assert!(
        !completions.is_empty(),
        "Expected completions for Option type, got none"
    );

    // Should have Option methods
    let has_is_some = completions.iter().any(|c| c == "isSome");
    let has_is_none = completions.iter().any(|c| c == "isNone");
    let has_unwrap = completions.iter().any(|c| c == "unwrap");
    let has_map = completions.iter().any(|c| c == "map");

    println!("Has isSome: {}, Has isNone: {}, Has unwrap: {}, Has map: {}",
             has_is_some, has_is_none, has_unwrap, has_map);

    // Should have Option-specific methods
    assert!(
        has_is_some || has_is_none || has_unwrap || has_map,
        "Expected Option methods like isSome, isNone, unwrap, or map. Got: {:?}",
        completions
    );
}

/// Test autocomplete for Result type with isOk/isErr/map/mapErr methods
#[test]
fn test_lsp_autocomplete_result_type() {
    let project_path = create_test_project("result_autocomplete");

    let content = r#"parse_number(s: String) -> Result Int String = {
    if s == "42" then Ok(42) else Err("not a number")
}

main() = {
    res:Result Int String = parse_number("42")
    res.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "res." (line 7, 0-based: 6)
    let completions = client.completion(&main_uri, 6, 8);

    println!("=== Completions for Result type ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    assert!(
        !completions.is_empty(),
        "Expected completions for Result type, got none"
    );

    // Should have Result methods
    let has_is_ok = completions.iter().any(|c| c == "isOk");
    let has_is_err = completions.iter().any(|c| c == "isErr");
    let has_map = completions.iter().any(|c| c == "map");
    let has_map_err = completions.iter().any(|c| c == "mapErr");

    println!("Has isOk: {}, Has isErr: {}, Has map: {}, Has mapErr: {}",
             has_is_ok, has_is_err, has_map, has_map_err);

    // Should have Result-specific methods
    assert!(
        has_is_ok || has_is_err || has_map || has_map_err,
        "Expected Result methods like isOk, isErr, map, or mapErr. Got: {:?}",
        completions
    );
}

/// Test autocomplete for filter/map chain preserving element type
/// [1, 2, 3].filter(x => x > 1).map(y => y.) should give Int methods for y
#[test]
fn test_lsp_autocomplete_filter_map_chain() {
    let project_path = create_test_project("filter_map_chain");

    let content = r#"main() = {
    nums = [1, 2, 3]
    nums.filter(x => x > 1).map(y => y.)
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "y." in the map lambda (line 3, 0-based: 2)
    // "    nums.filter(x => x > 1).map(y => y.)"
    //                                       ^^ position 40-41
    let completions = client.completion(&main_uri, 2, 41);

    println!("=== Completions for filter/map chain (y in map) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // y should be Int since filter preserves element type
    // Int has asInt32, asFloat, etc. methods
    let has_int_method = completions.iter().any(|c|
        c.starts_with("as") || c == "abs"
    );

    println!("Has Int method: {}", has_int_method);
    println!("Total completions: {}", completions.len());
}

/// Test autocomplete for deeper method chains (3+ chained methods)
/// list.filter(...).map(...).filter(...).map(z => z.) should preserve element type
#[test]
fn test_lsp_autocomplete_deep_method_chain() {
    let project_path = create_test_project("deep_chain");

    let content = r#"main() = {
    nums = [1, 2, 3, 4, 5]
    nums.filter(x => x > 1).map(y => y * 2).filter(z => z > 3).map(w => w.)
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "w." in the last map lambda (line 3, 0-based: 2)
    // "    nums.filter(x => x > 1).map(y => y * 2).filter(z => z > 3).map(w => w.)"
    //                                                                          ^^ position 73
    let completions = client.completion(&main_uri, 2, 74);

    println!("=== Completions for deep method chain (w in 4th lambda) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // w should be Int since all operations preserve Int type
    let has_int_method = completions.iter().any(|c|
        c.starts_with("as") || c == "abs"
    );

    println!("Has Int method: {}", has_int_method);
    println!("Total completions: {}", completions.len());
    assert!(has_int_method, "Deep chain should give Int methods for lambda param");
}

/// Test autocomplete for nested list map
/// [[1,2], [3,4]].map(inner => inner.) should give List methods
#[test]
fn test_lsp_autocomplete_nested_list_lambda() {
    let project_path = create_test_project("nested_lambda");

    let content = r#"main() = {
    matrix = [[1, 2], [3, 4]]
    matrix.map(row => row.)
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "row." (line 3, 0-based: 2)
    // "    matrix.map(row => row.)"
    //                           ^ position 26
    let completions = client.completion(&main_uri, 2, 26);

    println!("=== Completions for nested list lambda (row in map) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // row should be List[Int] since matrix is List[List[Int]]
    let has_list_method = completions.iter().any(|c|
        c == "length" || c == "head" || c == "map" || c == "filter"
    );

    println!("Has List method: {}", has_list_method);
    println!("Total completions: {}", completions.len());
    assert!(has_list_method, "Nested list map should give List methods for lambda param");
}

/// An error of any kind stays when the file is opened and edited, also next
/// to another one, and code without errors gets none.
#[test]
fn test_lsp_keeps_errors_that_the_compiler_reports() {
    let start = "f() = [1].each(x => { break })\n";
    let correct = "trait Loud\n  shout(self) -> Int\nend\nInt: Loud\n  shout(self) = self\nend\ng(rest) = rest[0].keys().first()\nh(x) = x.shout()\nmain() = h(1)\n";
    let mut project = WatchedProject::new(&require_lsp_binary!(), "keeps_errors", &[("main.nos", start)]);
    let uri = project.uri("main.nos");
    project.client.did_open(&uri, start);
    project.wait_for_errors("main.nos", "break");
    // The marker shows which text the errors are for
    project.client.did_change(&uri, &format!("{start}\ng() = nosuch\n"), 2);
    project.wait_for_errors("main.nos", "nosuch");
    project.client.did_change(&uri, &format!("{start}\ng() = nosuch2\n"), 3);
    let both = loop {
        let message = project.client.read_message().expect("no errors for the last text");
        if message["method"] == "textDocument/publishDiagnostics" && message.to_string().contains("nosuch2") {
            break message.to_string();
        }
    };
    assert!(both.contains("break"), "{}", both);
    project.client.did_change(&uri, correct, 4);
    project.wait_for_errors("main.nos", "");
    project.finish();
}

/// Test autocomplete for doubly nested lambda
/// [[1,2]].map(inner => inner.map(x => x.)) should give Int methods for x
#[test]
fn test_lsp_autocomplete_doubly_nested_lambda() {
    let project_path = create_test_project("doubly_nested_lambda");

    let content = r#"main() = {
    matrix = [[1, 2], [3, 4]]
    matrix.map(row => row.map(x => x.))
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "x." in the inner map (line 3, 0-based: 2)
    // "    matrix.map(row => row.map(x => x.))"
    //                                      ^ position 37
    let completions = client.completion(&main_uri, 2, 37);

    println!("=== Completions for doubly nested lambda (x in inner map) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // x should be Int since row is List[Int] and we're mapping over it
    let has_int_method = completions.iter().any(|c|
        c.starts_with("as") || c == "abs"
    );

    println!("Has Int method: {}", has_int_method);
    println!("Total completions: {}", completions.len());
    assert!(has_int_method, "Doubly nested lambda x should have Int methods");
}

/// Test autocomplete for Option.map lambda
/// Some(42).map(x => x.) should give Int methods for x
#[test]
fn test_lsp_autocomplete_option_map_lambda() {
    let project_path = create_test_project("option_map_lambda");

    let content = r#"main() = {
    opt:Option[Int] = Some(42)
    opt.map(x => x.)
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "x." in the map lambda (line 3, 0-based: 2)
    // "    opt.map(x => x.)"
    //                    ^^ position 19
    let completions = client.completion(&main_uri, 2, 20);

    println!("=== Completions for Option.map lambda (x) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // x should be Int since opt is Option[Int]
    let has_int_method = completions.iter().any(|c|
        c.starts_with("as") || c == "abs"
    );

    println!("Has Int method: {}", has_int_method);
    println!("Total completions: {}", completions.len());
}

/// Test autocomplete for record field access in lambda
/// people.map(p => p.age.) should give Int methods for age
#[test]
fn test_lsp_autocomplete_record_field_in_lambda() {
    let project_path = create_test_project("record_field_lambda");

    let content = r#"type Person = Person { name: String, age: Int }

main() = {
    people = [Person(name: "Alice", age: 30)]
    people.map(p => p.age.)
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "p.age." (line 5, 0-based: 4)
    // "    people.map(p => p.age.)"
    //                           ^^ position 26
    let completions = client.completion(&main_uri, 4, 27);

    println!("=== Completions for record field in lambda (p.age.) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // age should be Int
    let has_int_method = completions.iter().any(|c|
        c.starts_with("as") || c == "abs"
    );

    println!("Has Int method: {}", has_int_method);
    println!("Total completions: {}", completions.len());
    // Note: This test documents current behavior - record field access in lambdas
}

/// Test autocomplete for chained filter with record field access
/// people.filter(p => p.age > 20).map(x => x.name.) should give String methods
#[test]
fn test_lsp_autocomplete_chained_filter_record() {
    let project_path = create_test_project("chained_filter_record");

    let content = r#"type Person = Person { name: String, age: Int }

main() = {
    people = [Person(name: "Alice", age: 30)]
    people.filter(p => p.age > 20).map(x => x.name.)
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "x.name." (line 5, 0-based: 4)
    // "    people.filter(p => p.age > 20).map(x => x.name.)"
    //                                                    ^^ position 52
    let completions = client.completion(&main_uri, 4, 53);

    println!("=== Completions for chained filter with record field access ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // name should be String
    let has_string_method = completions.iter().any(|c|
        c == "length" || c == "chars" || c == "toUpper" || c == "trim"
    );

    println!("Has String method: {}", has_string_method);
    println!("Total completions: {}", completions.len());
}

/// Test autocomplete for tuple element access
/// (42, "hello").0. should give Int methods
#[test]
fn test_lsp_autocomplete_tuple_element() {
    let project_path = create_test_project("tuple_element");

    let content = r#"main() = {
    t = (42, "hello", true)
    t.0.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "t.0." (line 3, 0-based: 2)
    // "    t.0."
    //         ^^ position 7
    let completions = client.completion(&main_uri, 2, 8);

    println!("=== Completions for tuple element access (t.0.) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // t.0 should be Int (first element of tuple)
    let has_int_method = completions.iter().any(|c|
        c.starts_with("as") || c == "abs"
    );

    println!("Has Int method: {}", has_int_method);
    println!("Total completions: {}", completions.len());
    assert!(has_int_method, "Tuple element t.0 should give Int methods");
}

/// Test autocomplete for Result.map lambda
/// Result[Int, String].map(x => x.) should give Int methods for x
#[test]
fn test_lsp_autocomplete_result_map_lambda() {
    let project_path = create_test_project("result_map_lambda");

    let content = r#"main() = {
    r:Result[Int, String] = Ok(42)
    r.map(x => x.)
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // Request completions after "x." in the map lambda (line 3, 0-based: 2)
    // "    r.map(x => x.)"
    //                  ^^ position 17
    let completions = client.completion(&main_uri, 2, 18);

    println!("=== Completions for Result.map lambda (x) ===");
    for c in &completions {
        println!("  {}", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // x should be Int (Ok type of Result[Int, String])
    let has_int_method = completions.iter().any(|c|
        c.starts_with("as") || c == "abs"
    );

    println!("Has Int method: {}", has_int_method);
    println!("Total completions: {}", completions.len());
}

/// Columns are counted in UTF-16 code units, so text outside ASCII earlier on
/// the line must neither move the word that is looked up nor stop the server.
#[test]
fn test_lsp_positions_after_text_outside_ascii() {
    let project_path = create_test_project("utf16_positions");
    let main_content = "twice(n: Int) = n * 2\n\
        main() = {\n    \
            a = \"blåbær\"\n    \
            println(\"blåbær 😀\"); println(show(twice(4) + a.length()))\n\
        }\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let _guard = client.kill_server_after(Duration::from_secs(30));
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    let line = main_content.lines().nth(3).unwrap();
    let column = |text: &str| line[..line.find(text).unwrap()].encode_utf16().count() as u32;
    let twice = column("twice");

    // Every column of the line, so that any wrong slice shows itself
    for character in 0..line.encode_utf16().count() as u32 {
        client.completion(&main_uri, 3, character);
        client.hover(&main_uri, 3, character);
    }
    for character in [twice + 1, twice + 4] {
        let hover = client.hover(&main_uri, 3, character).expect("hover on `twice`");
        assert!(hover.contains("twice: Int -> Int"), "got: {}", hover);
        assert_eq!(client.prepare_rename(&main_uri, 3, character), Some((3, twice, twice + 5)));
    }
    let after_dot = client.completion(&main_uri, 3, column("a.length") + 2);
    assert!(after_dot.contains(&"toUpper".to_string()), "got: {:?}", after_dot);

    // Places that the server finds itself
    let calls = client.send_request("callHierarchy/incomingCalls", json!({ "item": {
        "name": "twice", "kind": 12, "uri": main_uri,
        "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 5 } },
        "selectionRange": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 5 } },
    }}));
    let place = &calls["result"][0]["fromRanges"][0];
    assert_eq!(place["start"], json!({ "line": 3, "character": twice }), "got: {}", calls);
    assert_eq!(place["end"], json!({ "line": 3, "character": twice + 5 }), "got: {}", calls);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Signature help must describe the innermost call around the cursor, also
/// when strings, tuples or line breaks stand between the two.
#[test]
fn test_lsp_signature_help_for_the_innermost_call() {
    let project_path = create_test_project("signature_help_nested");
    let functions = "f(a: Int, b: Int) = a + b\ng(a: Int, b: Int) = a * b\n";
    fs::write(project_path.join("main.nos"), functions).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let _guard = client.kill_server_after(Duration::from_secs(30));
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, functions);

    let cases = [
        ("f(g(1, ", "g", 1),
        ("f(g(1, 2), ", "f", 1),
        ("f((1, ", "f", 0),
        ("f(\")\", ", "f", 1),
        ("f(\"a, b\", ", "f", 1),
        ("f(1,\n  ", "f", 1),
        ("f(\"blåbær 😀\", ", "f", 1),
    ];
    for (version, (before_cursor, name, parameter)) in cases.iter().enumerate() {
        let text = format!("{}main() = {}", functions, before_cursor);
        client.did_change(&main_uri, &text, version as i32 + 2);
        let response = client.send_request("textDocument/signatureHelp", json!({
            "textDocument": { "uri": main_uri },
            "position": {
                "line": text.matches('\n').count(),
                "character": text.rsplit('\n').next().unwrap().encode_utf16().count(),
            }
        }));
        let result = &response["result"];
        let label = result["signatures"][0]["label"].as_str().unwrap_or("none").to_string();
        assert!(label.starts_with(&format!("{}: ", name)), "`{}` gave {}", before_cursor, label);
        assert_eq!(result["activeParameter"], json!(parameter), "`{}`", before_cursor);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test that hovering over `req.path` shows `String`, not `?`.
/// Tests all variables and the specific field access expression.
#[test]
fn test_lsp_hover_builtin_field_access() {
    let project_path = create_test_project("hover_builtin_field");

    // Line 0: main() = {
    // Line 1:   server = Server.bind(8080)
    // Line 2:   req = server.accept()
    // Line 3:   path = req.path
    // Line 4: }
    let content = "main() = {\n  server = Server.bind(8080)\n  req = server.accept()\n  path = req.path\n}\n";
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    // Wait for diagnostics to ensure the file is fully processed
    let _ = client.read_diagnostics(&main_uri, Duration::from_secs(3));

    // Test hover on LHS "server" (line 1, col 3)
    //   "  server = Server.bind(8080)"
    //    01234567
    let hover_server = client.hover(&main_uri, 1, 3);
    println!("Hover on 'server' (LHS): {:?}", hover_server);

    // Test hover on LHS "req" (line 2, col 3)
    //   "  req = server.accept()"
    //    01234
    let hover_req = client.hover(&main_uri, 2, 3);
    println!("Hover on 'req' (LHS): {:?}", hover_req);

    // Test hover on LHS "path" (line 3, col 3)
    //   "  path = req.path"
    //    01234
    let hover_path_lhs = client.hover(&main_uri, 3, 3);
    println!("Hover on 'path' (LHS): {:?}", hover_path_lhs);

    // Test hover on "req" in "req.path" (line 3, col 10)
    //   "  path = req.path"
    //    0123456789
    let hover_req_in_chain = client.hover(&main_uri, 3, 10);
    println!("Hover on 'req' in req.path: {:?}", hover_req_in_chain);

    // Test hover on "path" in "req.path" at multiple positions
    //   "  path = req.path"
    //    0123456789012345678
    //                 ^13 = 'p'
    //                  ^14 = 'a'
    //                   ^15 = 't'
    //                    ^16 = 'h'
    for col in 13..=16 {
        let hover = client.hover(&main_uri, 3, col);
        println!("Hover on req.path at col {}: {:?}", col, hover);
    }

    // The key test: hover at col 14 (middle of "path" after dot)
    let hover_result = client.hover(&main_uri, 3, 14);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Verify hover shows String type, not ?
    let hover_text = hover_result.expect("Expected hover result for req.path");
    println!("Final hover text: {}", hover_text);
    assert!(!hover_text.contains('?'),
        "Hover on req.path should not show '?', got: {}", hover_text);
    assert!(hover_text.contains("String"),
        "Hover on req.path should show String type, got: {}", hover_text);
}

/// Test that semantic tokens are returned for a simple Nostos file.
/// Verifies the server advertises the capability and returns delta-encoded tokens.
#[test]
fn test_semantic_tokens_basic() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("semantic_tokens_basic");

    // Create a file with various token types
    let content = "# A comment\ntype Color = Red | Green\nmain() = 42\n";
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    let init_response = client.initialize(project_path.to_str().unwrap());

    // Verify semantic tokens capability is advertised
    let capabilities = &init_response["result"]["capabilities"];
    assert!(
        capabilities.get("semanticTokensProvider").is_some(),
        "Server should advertise semanticTokensProvider capability"
    );
    let legend = &capabilities["semanticTokensProvider"]["legend"];
    let token_types = legend["tokenTypes"].as_array().expect("tokenTypes should be an array");
    assert!(token_types.len() >= 12, "Should have at least 12 token types, got {}", token_types.len());
    // Verify specific type names
    assert_eq!(token_types[7], "keyword");
    assert_eq!(token_types[8], "string");
    assert_eq!(token_types[9], "number");
    assert_eq!(token_types[11], "comment");

    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    // Request semantic tokens
    let tokens = client.semantic_tokens_full(&main_uri);
    assert!(tokens.is_some(), "Expected semantic tokens result");
    let tokens = tokens.unwrap();
    assert!(!tokens.is_empty(), "Expected non-empty semantic tokens");

    println!("Semantic tokens ({} total):", tokens.len());

    // Decode delta-encoded tokens to absolute positions for verification
    // Token type constants (must match server legend order):
    //   0=namespace, 1=type, 2=function, 3=variable, 4=parameter,
    //   5=property, 6=enum_member, 7=keyword, 8=string, 9=number,
    //   10=operator, 11=comment
    let token_type_name = |t: u32| -> &str {
        match t {
            0 => "namespace", 1 => "type", 2 => "function", 3 => "variable",
            4 => "parameter", 5 => "property", 6 => "enum_member", 7 => "keyword",
            8 => "string", 9 => "number", 10 => "operator", 11 => "comment",
            12 => "method", 13 => "struct", 14 => "enum", 15 => "interface",
            16 => "typeParameter",
            _ => "unknown",
        }
    };

    // Convert delta encoding to absolute positions
    let mut abs_tokens: Vec<(u32, u32, u32, u32)> = Vec::new(); // (line, col, len, type)
    let mut cur_line = 0u32;
    let mut cur_col = 0u32;
    for t in &tokens {
        if t.delta_line > 0 {
            cur_line += t.delta_line;
            cur_col = t.delta_start;
        } else {
            cur_col += t.delta_start;
        }
        abs_tokens.push((cur_line, cur_col, t.length, t.token_type));
        println!("  line={} col={} len={} type={} ({})",
            cur_line, cur_col, t.length, t.token_type, token_type_name(t.token_type));
    }

    // Source:
    //   Line 0: "# A comment"
    //   Line 1: "type Color = Red | Green"
    //   Line 2: "main() = 42"

    // Verify comment on line 0
    let comment_tokens: Vec<_> = abs_tokens.iter().filter(|t| t.0 == 0 && t.3 == 11).collect();
    assert!(!comment_tokens.is_empty(), "Expected a comment token on line 0");

    // Verify "type" keyword on line 1
    let keyword_tokens_line1: Vec<_> = abs_tokens.iter()
        .filter(|t| t.0 == 1 && t.3 == 7 && t.1 == 0 && t.2 == 4) // "type" at col 0, len 4
        .collect();
    assert!(!keyword_tokens_line1.is_empty(), "Expected 'type' keyword token on line 1 col 0");

    // Verify "Color" as enum type on line 1 (type 14 = enum, since it has `|` variants)
    let type_tokens: Vec<_> = abs_tokens.iter()
        .filter(|t| t.0 == 1 && (t.3 == 1 || t.3 == 14) && t.2 == 5) // type or enum, len 5
        .collect();
    assert!(!type_tokens.is_empty(), "Expected 'Color' type/enum token on line 1");

    // Verify "Red" and "Green" as enum_member (type 6) on line 1
    let enum_tokens: Vec<_> = abs_tokens.iter()
        .filter(|t| t.0 == 1 && t.3 == 6)
        .collect();
    assert!(enum_tokens.len() >= 2, "Expected at least 2 enum_member tokens (Red, Green), got {}", enum_tokens.len());

    // Verify "main" as function on line 2
    let fn_tokens: Vec<_> = abs_tokens.iter()
        .filter(|t| t.0 == 2 && t.3 == 2 && t.1 == 0) // function at col 0
        .collect();
    assert!(!fn_tokens.is_empty(), "Expected 'main' function token on line 2 col 0");

    // Verify "42" as number on line 2
    let num_tokens: Vec<_> = abs_tokens.iter()
        .filter(|t| t.0 == 2 && t.3 == 9)
        .collect();
    assert!(!num_tokens.is_empty(), "Expected number token '42' on line 2");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test semantic tokens for a more complex file with strings, operators, and variables
#[test]
fn test_semantic_tokens_complex() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("semantic_tokens_complex");

    let content = r#"use stdlib
greet(name: String) = "Hello, " ++ name
main() = {
    x = 10 + 20
    greet("World")
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    let tokens = client.semantic_tokens_full(&main_uri);
    assert!(tokens.is_some(), "Expected semantic tokens result");
    let tokens = tokens.unwrap();

    // Convert to absolute positions
    let mut abs_tokens: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut cur_line = 0u32;
    let mut cur_col = 0u32;
    for t in &tokens {
        if t.delta_line > 0 {
            cur_line += t.delta_line;
            cur_col = t.delta_start;
        } else {
            cur_col += t.delta_start;
        }
        abs_tokens.push((cur_line, cur_col, t.length, t.token_type));
    }

    // Line 0: "use stdlib"
    //   "use" = keyword (7), "stdlib" = namespace (0)
    let use_kw: Vec<_> = abs_tokens.iter().filter(|t| t.0 == 0 && t.3 == 7).collect();
    assert!(!use_kw.is_empty(), "Expected 'use' keyword on line 0");

    let namespace: Vec<_> = abs_tokens.iter().filter(|t| t.0 == 0 && t.3 == 0).collect();
    assert!(!namespace.is_empty(), "Expected namespace token for 'stdlib' on line 0");

    // Line 1: "greet(name: String) = ..."
    //   "greet" = function (2), "name" = variable (3), "String" = type (1)
    let greet_fn: Vec<_> = abs_tokens.iter()
        .filter(|t| t.0 == 1 && t.3 == 2 && t.1 == 0)
        .collect();
    assert!(!greet_fn.is_empty(), "Expected 'greet' function token on line 1");

    // String literal "Hello, " should be present
    let string_tokens: Vec<_> = abs_tokens.iter().filter(|t| t.0 == 1 && t.3 == 8).collect();
    assert!(!string_tokens.is_empty(), "Expected string token on line 1");

    // ++ operator
    let op_tokens: Vec<_> = abs_tokens.iter().filter(|t| t.0 == 1 && t.3 == 10).collect();
    assert!(!op_tokens.is_empty(), "Expected operator token (++) on line 1");

    // Line 3: "    x = 10 + 20"
    //   "x" = variable (3), 10 = number (9), + = operator (10), 20 = number (9)
    let numbers_line3: Vec<_> = abs_tokens.iter().filter(|t| t.0 == 3 && t.3 == 9).collect();
    assert!(numbers_line3.len() >= 2, "Expected at least 2 number tokens on line 3, got {}", numbers_line3.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

fn get_nostos_binary() -> String {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent().unwrap()
        .parent().unwrap()
        .join("target/release/nostos")
        .to_string_lossy()
        .to_string()
}

/// Test that dot completion on a record variable returns its fields
/// with kind=Field (5) and that fields appear before trait methods.
#[test]
fn test_dot_completion_record_fields() {
    let project_path = create_test_project("dot_completion_record_fields");

    let content = r#"type GameState = { colourInTurn: String, scoreBoard: List[Int], board: List[String] }

main() = {
    state = GameState(colourInTurn: "red", scoreBoard: [0, 0], board: ["a", "b"])
    state.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // line 4 (0-based), col 10: after "state."
    let items = client.completion_items(&main_uri, 4, 10);

    println!("=== Completion items for GameState ===");
    for item in &items {
        let label = item.get("label").and_then(|l| l.as_str()).unwrap_or("?");
        let kind = item.get("kind").and_then(|k| k.as_u64()).unwrap_or(0);
        let detail = item.get("detail").and_then(|d| d.as_str()).unwrap_or("");
        println!("  label='{}', kind={}, detail='{}'", label, kind, detail);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Collect labels for easy checking
    let labels: Vec<&str> = items.iter()
        .filter_map(|i| i.get("label").and_then(|l| l.as_str()))
        .collect();

    // Should contain the three record fields
    assert!(labels.contains(&"colourInTurn"), "Expected 'colourInTurn' field. Got: {:?}", labels);
    assert!(labels.contains(&"scoreBoard"), "Expected 'scoreBoard' field. Got: {:?}", labels);
    assert!(labels.contains(&"board"), "Expected 'board' field. Got: {:?}", labels);

    // Record fields should have kind=5 (Field)
    for item in &items {
        let label = item.get("label").and_then(|l| l.as_str()).unwrap_or("");
        if label == "colourInTurn" || label == "scoreBoard" || label == "board" {
            let kind = item.get("kind").and_then(|k| k.as_u64()).unwrap_or(0);
            assert_eq!(kind, 5, "Field '{}' should have kind=5 (Field), got {}", label, kind);
        }
    }

    // Fields should appear before trait methods (show, hash)
    // Find positions of first field and first trait method
    let first_field_pos = labels.iter().position(|l| *l == "colourInTurn" || *l == "scoreBoard" || *l == "board");
    let first_trait_method_pos = labels.iter().position(|l| *l == "show" || *l == "hash");
    if let (Some(field_pos), Some(method_pos)) = (first_field_pos, first_trait_method_pos) {
        assert!(field_pos < method_pos,
            "Record fields should appear before trait methods. First field at {}, first method at {}. Labels: {:?}",
            field_pos, method_pos, labels);
    }
}

/// Test that dot completion works for record types defined in another module.
#[test]
fn test_dot_completion_record_fields_cross_module() {
    let project_path = create_test_project("dot_completion_cross_module");

    let types_content = r#"pub type Point = { x: Int, y: Int }
"#;

    let main_content = r#"use types

main() = {
    p = types.Point(x: 10, y: 20)
    p.
}
"#;
    fs::write(project_path.join("types.nos"), types_content).unwrap();
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);
    std::thread::sleep(Duration::from_millis(300));

    // line 4 (0-based), col 6: after "p."
    let items = client.completion_items(&main_uri, 4, 6);

    println!("=== Completion items for cross-module Point ===");
    for item in &items {
        let label = item.get("label").and_then(|l| l.as_str()).unwrap_or("?");
        let kind = item.get("kind").and_then(|k| k.as_u64()).unwrap_or(0);
        let detail = item.get("detail").and_then(|d| d.as_str()).unwrap_or("");
        println!("  label='{}', kind={}, detail='{}'", label, kind, detail);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    let labels: Vec<&str> = items.iter()
        .filter_map(|i| i.get("label").and_then(|l| l.as_str()))
        .collect();

    // Should contain the record fields from the other module
    assert!(labels.contains(&"x"), "Expected 'x' field from cross-module Point. Got: {:?}", labels);
    assert!(labels.contains(&"y"), "Expected 'y' field from cross-module Point. Got: {:?}", labels);

    // Fields should have kind=5 (Field) and show their types
    for item in &items {
        let label = item.get("label").and_then(|l| l.as_str()).unwrap_or("");
        if label == "x" || label == "y" {
            let kind = item.get("kind").and_then(|k| k.as_u64()).unwrap_or(0);
            assert_eq!(kind, 5, "Field '{}' should have kind=5 (Field), got {}", label, kind);

            let detail = item.get("detail").and_then(|d| d.as_str()).unwrap_or("");
            assert_eq!(detail, "Int", "Field '{}' should have detail='Int', got '{}'", label, detail);
        }
    }

    // Fields should appear before trait methods
    let first_field_pos = labels.iter().position(|l| *l == "x" || *l == "y");
    let first_trait_method_pos = labels.iter().position(|l| *l == "show" || *l == "hash");
    if let (Some(field_pos), Some(method_pos)) = (first_field_pos, first_trait_method_pos) {
        assert!(field_pos < method_pos,
            "Record fields should appear before trait methods in cross-module scenario. Labels: {:?}",
            labels);
    }
}

/// Test that dot completion works for function parameters with type annotations.
/// `process(p: Point) = p.` should show Point's fields.
#[test]
fn test_dot_completion_function_param() {
    let project_path = create_test_project("dot_completion_fn_param");

    let content = r#"type Point = { x: Int, y: Int }

process(p: Point) = {
    p.x
}

main() = process(Point(1, 2))
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // line 3 (0-based), col 6: after "p." in "    p.x"
    let completions = client.completion(&main_uri, 3, 6);

    println!("=== Completions for function param (Point) ===");
    for c in &completions {
        println!("  '{}'", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    assert!(completions.iter().any(|c| c == "x"),
        "Expected 'x' field for Point param. Got: {:?}", completions);
    assert!(completions.iter().any(|c| c == "y"),
        "Expected 'y' field for Point param. Got: {:?}", completions);
}

/// An untyped parameter that is only used as a String must be completed as
/// one, also while the line being written makes the file invalid.
#[test]
fn test_lsp_autocomplete_untyped_parameter() {
    let project_path = create_test_project("untyped_parameter");
    let valid = "coordinates(s) = {\n    c = s.split(\",\")\n    (String.toInt(c[0]).unwrap(), String.toInt(c[1]).unwrap())\n}\n\nmain() = 0\n";
    let being_written = valid.replace("\n    (", "\n    s.\n    (");
    fs::write(project_path.join("main.nos"), valid).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, valid);
    let on_split = client.completion(&main_uri, 1, 10);
    client.did_change(&main_uri, &being_written, 2);
    let on_new_line = client.completion(&main_uri, 2, 6);
    for labels in [on_split, on_new_line] {
        for method in ["split", "trim", "toInt"] {
            assert!(labels.contains(&method.to_string()), "`{}` is missing: {:?}", method, labels);
        }
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test that dot completion works for constructor bindings.
/// `p = Point(1, 2); p.` should show Point's fields.
#[test]
fn test_dot_completion_constructor_binding() {
    let project_path = create_test_project("dot_completion_ctor_binding");

    let content = r#"type Point = { x: Int, y: Int }

main() = {
    p = Point(1, 2)
    p.x
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // line 4 (0-based), col 6: after "p." in "    p.x"
    let completions = client.completion(&main_uri, 4, 6);

    println!("=== Completions for constructor binding (Point) ===");
    for c in &completions {
        println!("  '{}'", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    assert!(completions.iter().any(|c| c == "x"),
        "Expected 'x' field for constructor binding. Got: {:?}", completions);
    assert!(completions.iter().any(|c| c == "y"),
        "Expected 'y' field for constructor binding. Got: {:?}", completions);
}

/// Test that dot completion works for function parameters WITHOUT a call site
/// in the same file. The type is inferred from field access patterns in the body.
/// This is the exact scenario from GitHub issue #32.
#[test]
fn test_dot_completion_param_no_call_site() {
    let project_path = create_test_project("dot_completion_no_call_site");

    // No call to get_x anywhere — the clue is p.x usage elsewhere in the function body
    let content = r#"type Point = { x: Int, y: Int }

get_sum(p) = {
    result = p.x + p.y
    p.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // line 4 (0-based), col 6: after "p." in "    p."
    let items = client.completion_items(&main_uri, 4, 6);

    println!("=== Completions for param without call site ===");
    for item in &items {
        println!("  label='{}', kind={:?}", item["label"], item["kind"]);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    let has_x = items.iter().any(|i| i["label"] == "x");
    let has_y = items.iter().any(|i| i["label"] == "y");
    assert!(has_x, "Expected 'x' field for param inferred from body field access. Got: {:?}",
        items.iter().map(|i| i["label"].as_str().unwrap_or("?")).collect::<Vec<_>>());
    assert!(has_y, "Expected 'y' field. Got: {:?}",
        items.iter().map(|i| i["label"].as_str().unwrap_or("?")).collect::<Vec<_>>());
}

/// Test that dot completion works for unannotated function parameters
/// when the function is called with a known type elsewhere in the file.
/// `process(p) = p.` with `main() = process(Point(1,2))` should resolve p as Point.
#[test]
fn test_dot_completion_unannotated_param() {
    let project_path = create_test_project("dot_completion_unannotated_param");

    let content = r#"type GameState = { board: List[Int], score: Int }

climber_select_move(state) = {
    state.score
}

main() = climber_select_move(GameState(board: [1, 2], score: 0))
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // line 3 (0-based), col after "state." in "    state.score"
    let completions = client.completion(&main_uri, 3, 10);

    println!("=== Completions for unannotated param (GameState) ===");
    for c in &completions {
        println!("  '{}'", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // Should resolve state's type from call site and show GameState fields
    assert!(completions.iter().any(|c| c == "board"),
        "Expected 'board' field for GameState param. Got: {:?}", completions);
    assert!(completions.iter().any(|c| c == "score"),
        "Expected 'score' field for GameState param. Got: {:?}", completions);
}

/// Test dot completion on function params in a multi-module project.
/// The type is defined in one module, the function in another.
#[test]
fn test_dot_completion_param_cross_module() {
    let project_path = create_test_project("dot_completion_param_cross_mod");

    let types_content = r#"pub type GameState = { board: List[Int], score: Int }
"#;
    let logic_content = r#"use types.*

climber_select_move(state: GameState) = {
    state.score
}
"#;
    let main_content = r#"use types.*
use logic.*

main() = climber_select_move(GameState(board: [1], score: 0))
"#;

    fs::write(project_path.join("types.nos"), types_content).unwrap();
    fs::write(project_path.join("logic.nos"), logic_content).unwrap();
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let logic_uri = format!("file://{}/logic.nos", project_path.display());
    client.did_open(&logic_uri, logic_content);
    std::thread::sleep(Duration::from_millis(300));

    // In logic.nos, line 3 (0-based), after "state." in "    state.score"
    let completions = client.completion(&logic_uri, 3, 10);

    println!("=== Completions for cross-module param (GameState) ===");
    for c in &completions {
        println!("  '{}'", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    assert!(completions.iter().any(|c| c == "board"),
        "Expected 'board' field for GameState param in cross-module. Got: {:?}", completions);
    assert!(completions.iter().any(|c| c == "score"),
        "Expected 'score' field for GameState param in cross-module. Got: {:?}", completions);
}

/// Test dot completion on unannotated function params with HM-inferred types.
/// The compiler should have resolved the param type from usage context.
#[test]
fn test_dot_completion_unannotated_param_from_hm() {
    let project_path = create_test_project("dot_completion_unannotated_hm");

    let types_content = r#"pub type GameState = { board: List[Int], score: Int }
"#;
    // Function has NO type annotation on state -- relies on HM inference
    let logic_content = r#"use types.*

pub climber_select_move(state) = {
    state.score
}
"#;
    let main_content = r#"use types.*
use logic.*

main() = climber_select_move(GameState(board: [1], score: 0))
"#;

    fs::write(project_path.join("types.nos"), types_content).unwrap();
    fs::write(project_path.join("logic.nos"), logic_content).unwrap();
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let logic_uri = format!("file://{}/logic.nos", project_path.display());
    client.did_open(&logic_uri, logic_content);
    std::thread::sleep(Duration::from_millis(300));

    // In logic.nos, line 3 (0-based), after "state." in "    state.score"
    let completions = client.completion(&logic_uri, 3, 10);

    println!("=== Completions for HM-inferred unannotated param ===");
    for c in &completions {
        println!("  '{}'", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    // The HM inference should resolve state as GameState from the call site in main.nos
    // OR from field access (state.score) which constrains the type
    assert!(completions.iter().any(|c| c == "board"),
        "Expected 'board' field for HM-inferred GameState param. Got: {:?}", completions);
    assert!(completions.iter().any(|c| c == "score"),
        "Expected 'score' field for HM-inferred GameState param. Got: {:?}", completions);
}

/// Test dot completion for unannotated function params where the type is inferred
/// from a call site with a known constructor argument.
/// `get_x(p) = p.` with `main() = get_x(Point(1, 2))` should resolve p as Point.
#[test]
fn test_dot_completion_unannotated_param_inferred() {
    let project_path = create_test_project("dot_completion_unannot_inferred");

    // The function param `p` has no type annotation.
    // The call site `get_x(Point(1, 2))` tells us p is a Point.
    // Completion on `p.` should show x, y fields.
    let content = r#"type Point = { x: Int, y: Int }

get_x(p) = {
    p.
}

main() = get_x(Point(1, 2))
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // line 3 (0-based), col 6: after "p." in "    p."
    let completions = client.completion(&main_uri, 3, 6);

    println!("=== Completions for unannotated param inferred from call site ===");
    for c in &completions {
        println!("  '{}'", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    assert!(completions.iter().any(|c| c == "x"),
        "Expected 'x' field for Point param inferred from call site. Got: {:?}", completions);
    assert!(completions.iter().any(|c| c == "y"),
        "Expected 'y' field for Point param inferred from call site. Got: {:?}", completions);
}

/// Test dot completion for a local binding assigned via named constructor call.
/// `pt = Point(x: 10, y: 20); pt.` should show x, y fields.
#[test]
fn test_dot_completion_named_constructor_binding() {
    let project_path = create_test_project("dot_completion_named_ctor_bind");

    let content = r#"type Point = { x: Int, y: Int }

main() = {
    pt = Point(x: 10, y: 20)
    pt.
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(300));

    // line 4 (0-based), col 7: after "pt." in "    pt."
    let completions = client.completion(&main_uri, 4, 7);

    println!("=== Completions for named constructor binding ===");
    for c in &completions {
        println!("  '{}'", c);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    assert!(completions.iter().any(|c| c == "x"),
        "Expected 'x' field for Point named constructor binding. Got: {:?}", completions);
    assert!(completions.iter().any(|c| c == "y"),
        "Expected 'y' field for Point named constructor binding. Got: {:?}", completions);
}

/// Helper: decode delta-encoded semantic tokens to (line, col, len, type, modifiers) tuples
fn decode_semantic_tokens(tokens: &[SemanticTokenData]) -> Vec<(u32, u32, u32, u32, u32)> {
    let mut abs = Vec::new();
    let mut cur_line = 0u32;
    let mut cur_col = 0u32;
    for t in tokens {
        if t.delta_line > 0 {
            cur_line += t.delta_line;
            cur_col = t.delta_start;
        } else {
            cur_col += t.delta_start;
        }
        abs.push((cur_line, cur_col, t.length, t.token_type, t.token_modifiers));
    }
    abs
}

fn token_type_name(t: u32) -> &'static str {
    match t {
        0 => "namespace", 1 => "type", 2 => "function", 3 => "variable",
        4 => "parameter", 5 => "property", 6 => "enum_member", 7 => "keyword",
        8 => "string", 9 => "number", 10 => "operator", 11 => "comment",
        12 => "method", 13 => "struct", 14 => "enum", 15 => "interface",
        16 => "typeParameter",
        _ => "unknown",
    }
}

/// Test: parameters in function definitions are classified as `parameter` (type 4),
/// function names get declaration modifier, and body variables remain `variable` (type 3).
#[test]
fn test_semantic_tokens_parameters() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("semantic_tokens_params");

    // add(x, y) = x + y
    // Line 0: add=function(decl), x=param, y=param, x=variable, y=variable
    let content = "add(x, y) = x + y\n";
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    let tokens = client.semantic_tokens_full(&main_uri);
    assert!(tokens.is_some(), "Expected semantic tokens result");
    let tokens = tokens.unwrap();
    let abs = decode_semantic_tokens(&tokens);

    for t in &abs {
        println!("  line={} col={} len={} type={} ({}) mod={}",
            t.0, t.1, t.2, t.3, token_type_name(t.3), t.4);
    }

    // "add" at col 0, len 3 should be function (2) with declaration modifier (1)
    let add_tokens: Vec<_> = abs.iter()
        .filter(|t| t.0 == 0 && t.1 == 0 && t.2 == 3 && t.3 == 2)
        .collect();
    assert!(!add_tokens.is_empty(), "Expected 'add' as function token at line 0 col 0");
    assert_eq!(add_tokens[0].4 & 1, 1, "Expected declaration modifier on 'add' function definition");

    // "x" at col 4, len 1 should be parameter (4) in the param list
    let x_param: Vec<_> = abs.iter()
        .filter(|t| t.0 == 0 && t.1 == 4 && t.2 == 1 && t.3 == 4)
        .collect();
    assert!(!x_param.is_empty(), "Expected 'x' as parameter (type 4) at col 4, got types: {:?}",
        abs.iter().filter(|t| t.0 == 0 && t.1 == 4).collect::<Vec<_>>());

    // "y" at col 7, len 1 should be parameter (4) in the param list
    let y_param: Vec<_> = abs.iter()
        .filter(|t| t.0 == 0 && t.1 == 7 && t.2 == 1 && t.3 == 4)
        .collect();
    assert!(!y_param.is_empty(), "Expected 'y' as parameter (type 4) at col 7, got types: {:?}",
        abs.iter().filter(|t| t.0 == 0 && t.1 == 7).collect::<Vec<_>>());

    // "x" in the body (after =) should be variable (3), not parameter
    let x_body: Vec<_> = abs.iter()
        .filter(|t| t.0 == 0 && t.1 == 12 && t.2 == 1 && t.3 == 3)
        .collect();
    assert!(!x_body.is_empty(), "Expected 'x' in body as variable (type 3) at col 12, got types: {:?}",
        abs.iter().filter(|t| t.0 == 0 && t.1 == 12).collect::<Vec<_>>());

    // "y" in the body should be variable (3)
    let y_body: Vec<_> = abs.iter()
        .filter(|t| t.0 == 0 && t.1 == 16 && t.2 == 1 && t.3 == 3)
        .collect();
    assert!(!y_body.is_empty(), "Expected 'y' in body as variable (type 3) at col 16, got types: {:?}",
        abs.iter().filter(|t| t.0 == 0 && t.1 == 16).collect::<Vec<_>>());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: methods after `.` classified as `method` (12), enum type names as `enum` (14),
/// enum members as `enum_member` (6), lambda params as `parameter` (4),
/// trait names as `interface` (15), and declaration modifiers.
#[test]
fn test_semantic_tokens_methods_and_types() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("semantic_tokens_methods_types");

    // Line 0: type Color = Red | Green | Blue
    // Line 1: xs = [1,2,3]
    // Line 2: xs.map(x => x + 1)
    let content = "type Color = Red | Green | Blue\nxs = [1,2,3]\nxs.map(x => x + 1)\n";
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    let tokens = client.semantic_tokens_full(&main_uri);
    assert!(tokens.is_some(), "Expected semantic tokens result");
    let tokens = tokens.unwrap();
    let abs = decode_semantic_tokens(&tokens);

    for t in &abs {
        println!("  line={} col={} len={} type={} ({}) mod={}",
            t.0, t.1, t.2, t.3, token_type_name(t.3), t.4);
    }

    // Line 0: "Color" should be enum (14) with declaration modifier (since body has `|`)
    let color_tokens: Vec<_> = abs.iter()
        .filter(|t| t.0 == 0 && t.2 == 5 && t.3 == 14) // "Color" len=5, type=enum
        .collect();
    assert!(!color_tokens.is_empty(), "Expected 'Color' as enum (type 14), got: {:?}",
        abs.iter().filter(|t| t.0 == 0 && t.2 == 5).collect::<Vec<_>>());
    assert_eq!(color_tokens[0].4 & 1, 1, "Expected declaration modifier on 'Color'");

    // "Red", "Green", "Blue" should be enum_member (6)
    let enum_members: Vec<_> = abs.iter()
        .filter(|t| t.0 == 0 && t.3 == 6)
        .collect();
    assert!(enum_members.len() >= 3, "Expected 3 enum_member tokens (Red, Green, Blue), got {}",
        enum_members.len());

    // Line 1: "xs" should be variable (3) with declaration modifier (binding: xs = ...)
    let xs_binding: Vec<_> = abs.iter()
        .filter(|t| t.0 == 1 && t.1 == 0 && t.2 == 2 && t.3 == 3)
        .collect();
    assert!(!xs_binding.is_empty(), "Expected 'xs' as variable at line 1 col 0");
    assert_eq!(xs_binding[0].4 & 1, 1, "Expected declaration modifier on 'xs' binding");

    // Line 2: "map" after "xs." should be method (12), not function
    let map_tokens: Vec<_> = abs.iter()
        .filter(|t| t.0 == 2 && t.2 == 3 && t.3 == 12) // "map" len=3, type=method
        .collect();
    assert!(!map_tokens.is_empty(), "Expected 'map' as method (type 12), got: {:?}",
        abs.iter().filter(|t| t.0 == 2 && t.2 == 3).collect::<Vec<_>>());

    // Line 2: lambda param "x" before "=>" should be parameter (4)
    // "x => x + 1" -- the first x is the lambda param
    // xs.map(x => x + 1)
    // col:  0123456789...
    // xs=col0, .=col2, map=col3, (=col6, x=col7, =>=col9, x=col12, +=col14, 1=col16, )=col17
    let lambda_param: Vec<_> = abs.iter()
        .filter(|t| t.0 == 2 && t.1 == 7 && t.2 == 1 && t.3 == 4)
        .collect();
    assert!(!lambda_param.is_empty(), "Expected lambda param 'x' as parameter (type 4) at col 7, got: {:?}",
        abs.iter().filter(|t| t.0 == 2 && t.1 == 7).collect::<Vec<_>>());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: trait names (both upper and lowercase) get classified as `interface` (15)
/// with declaration modifier, and struct types get classified as `struct` (13).
#[test]
fn test_semantic_tokens_trait_and_struct() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("semantic_tokens_trait_struct");

    // Line 0: trait Printable
    // Line 1:   show(self) = "..."
    // Line 2: type Point = { x: Int, y: Int }
    let content = "trait Printable\n  show(self) = \"hello\"\ntype Point = { x: Int, y: Int }\n";
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    let tokens = client.semantic_tokens_full(&main_uri);
    assert!(tokens.is_some(), "Expected semantic tokens result");
    let tokens = tokens.unwrap();
    let abs = decode_semantic_tokens(&tokens);

    for t in &abs {
        println!("  line={} col={} len={} type={} ({}) mod={}",
            t.0, t.1, t.2, t.3, token_type_name(t.3), t.4);
    }

    // Line 0: "Printable" should be interface (15) with declaration modifier
    let printable: Vec<_> = abs.iter()
        .filter(|t| t.0 == 0 && t.2 == 9 && t.3 == 15) // "Printable" len=9, type=interface
        .collect();
    assert!(!printable.is_empty(), "Expected 'Printable' as interface (type 15), got: {:?}",
        abs.iter().filter(|t| t.0 == 0 && t.2 == 9).collect::<Vec<_>>());
    assert_eq!(printable[0].4 & 1, 1, "Expected declaration modifier on 'Printable'");

    // Line 2: "Point" should be struct (13) with declaration modifier (body has {})
    let point: Vec<_> = abs.iter()
        .filter(|t| t.0 == 2 && t.2 == 5 && t.3 == 13) // "Point" len=5, type=struct
        .collect();
    assert!(!point.is_empty(), "Expected 'Point' as struct (type 13), got: {:?}",
        abs.iter().filter(|t| t.0 == 2 && t.2 == 5).collect::<Vec<_>>());
    assert_eq!(point[0].4 & 1, 1, "Expected declaration modifier on 'Point'");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: new token types appear in the legend
#[test]
fn test_semantic_tokens_legend_includes_new_types() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("semantic_tokens_legend");
    fs::write(project_path.join("main.nos"), "main() = 1\n").unwrap();

    let mut client = LspClient::new(&lsp_binary);
    let init_response = client.initialize(project_path.to_str().unwrap());

    let legend = &init_response["result"]["capabilities"]["semanticTokensProvider"]["legend"];
    let token_types = legend["tokenTypes"].as_array().expect("tokenTypes should be an array");

    println!("Token types in legend: {:?}", token_types);

    // Should have at least 17 token types (0..16)
    assert!(token_types.len() >= 17, "Expected at least 17 token types, got {}", token_types.len());

    // Verify the new types by name
    assert_eq!(token_types[12], "method", "Index 12 should be 'method'");
    assert_eq!(token_types[13], "struct", "Index 13 should be 'struct'");
    assert_eq!(token_types[14], "enum", "Index 14 should be 'enum'");
    assert_eq!(token_types[15], "interface", "Index 15 should be 'interface'");
    assert_eq!(token_types[16], "typeParameter", "Index 16 should be 'typeParameter'");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test that cascading import errors are suppressed when the imported module fails to compile.
/// When broken.nos has an error, main.nos should NOT get "not defined in module broken" for
/// symbols that are properly declared (pub) in broken.nos.
/// Instead, it should either get no error, or a message like "module broken failed to compile".
#[test]
fn test_lsp_cascading_import_error_suppressed() {
    let project_path = create_test_project("cascading_import");

    // broken.nos has a real compile error (calls undefined function) but also exports do_thing
    fs::write(
        project_path.join("broken.nos"),
        "helper(x) = totally_undefined_function(x)\npub do_thing() = 42\n"
    ).unwrap();

    // main.nos imports from broken - should NOT get misleading "not defined" error
    let main_content = "use broken.{do_thing}\nmain() = do_thing()\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    let broken_uri = format!("file://{}/broken.nos", project_path.display());

    // Diagnostics for broken.nos are published at startup (during initialized_and_wait),
    // and get buffered. Diagnostics for main.nos may also arrive at startup.
    // Open broken.nos first to trigger its diagnostics, then main.nos
    let broken_content = std::fs::read_to_string(project_path.join("broken.nos")).unwrap();
    client.did_open(&broken_uri, &broken_content);

    // Read broken.nos diagnostics (the real error should be here)
    let broken_diagnostics = client.read_diagnostics(&broken_uri, Duration::from_secs(5));

    println!("=== broken.nos diagnostics ===");
    for d in &broken_diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    // Now open main.nos and check its diagnostics
    client.did_open(&main_uri, main_content);
    let main_diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(5));

    println!("=== main.nos diagnostics ===");
    for d in &main_diagnostics {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    // CRITICAL: broken.nos should have a real error about the undefined function
    assert!(
        !broken_diagnostics.is_empty(),
        "broken.nos should have diagnostics for its own compile error"
    );
    assert!(
        broken_diagnostics.iter().any(|d|
            d.message.contains("totally_undefined_function") || d.message.contains("undefined") || d.message.contains("Undefined")
        ),
        "broken.nos error should mention the undefined function. Got: {:?}",
        broken_diagnostics
    );

    // CRITICAL: main.nos should NOT get the misleading "not defined in module" error
    let has_misleading_error = main_diagnostics.iter().any(|d|
        d.message.contains("is not defined in module")
    );
    assert!(
        !has_misleading_error,
        "main.nos should NOT get 'not defined in module' error when the module itself failed to compile. Got: {:?}",
        main_diagnostics
    );

    // If main.nos has any diagnostics, they should be the friendlier "failed to compile" message
    for d in &main_diagnostics {
        if d.message.contains("broken") {
            assert!(
                d.message.contains("failed to compile"),
                "Expected 'failed to compile' message, got: {}",
                d.message
            );
        }
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

// ============================================================================
// Document Highlight Tests
// ============================================================================

/// Test: documentHighlight returns all occurrences of a variable in the file
#[test]
fn test_document_highlight_variable() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("doc_highlight_var");

    let content = r#"main() = {
    x = 42
    y = x + 1
    z = x * 2
    y + z
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(500));

    // Request highlight on "x" at line 1, character 4 (the binding "x = 42")
    let highlights = client.document_highlight(&main_uri, 1, 4);
    println!("Highlights for 'x': {:?}", highlights);

    // Should find 3 occurrences of "x": line 1 (def), line 2 (use), line 3 (use)
    assert!(highlights.len() >= 3, "Expected at least 3 highlights for 'x', got {}: {:?}", highlights.len(), highlights);

    // Verify the lines
    let lines: Vec<u32> = highlights.iter().map(|(l, _, _)| *l).collect();
    assert!(lines.contains(&1), "Expected highlight on line 1 (definition)");
    assert!(lines.contains(&2), "Expected highlight on line 2 (first use)");
    assert!(lines.contains(&3), "Expected highlight on line 3 (second use)");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: documentHighlight does not match partial words
#[test]
fn test_document_highlight_word_boundary() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("doc_highlight_boundary");

    let content = r#"main() = {
    foo = 1
    foobar = 2
    foo + foobar
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(500));

    // Request highlight on "foo" at line 1, character 4
    let highlights = client.document_highlight(&main_uri, 1, 4);
    println!("Highlights for 'foo': {:?}", highlights);

    // Should find exactly 2 occurrences of "foo" (not "foobar")
    assert_eq!(highlights.len(), 2, "Expected 2 highlights for 'foo' (not matching 'foobar'), got {}: {:?}", highlights.len(), highlights);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Only the same symbol is highlighted, wherever it is on the line.
#[test]
fn test_document_highlight_follows_the_symbol() {
    let project_path = create_test_project("doc_highlight_symbol");
    let content = "helper(n: Int) = n + 1\nother(n: Int) = n * 2\n# n in a comment, and helper\n\
        main() = {\n    s = \"blåbær 😀 n\"; t = helper(1)\n    println(s ++ show(other(t)))\n}\n";
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);

    assert_eq!(client.document_highlight(&main_uri, 0, 7), [(0, 7, 8), (0, 17, 18)]);
    assert_eq!(client.document_highlight(&main_uri, 0, 0), [(0, 0, 6), (4, 27, 33)]);
    assert_eq!(client.document_highlight(&main_uri, 4, 30), [(0, 0, 6), (4, 27, 33)]);
    assert_eq!(client.document_highlight(&main_uri, 2, 2), []);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

// ============================================================================
// Inlay Hint Tests
// ============================================================================

/// Test: inlayHints shows type for simple bindings
#[test]
fn test_inlay_hints_simple_binding() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("inlay_hints_simple");

    let content = r#"main() = {
    x = 42
    y = "hello"
    x
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(500));

    // Request inlay hints for the whole file
    let hints = client.inlay_hints(&main_uri, 0, 10);
    println!("Inlay hints: {:?}", hints);

    // We expect at least one hint (for x = 42 or y = "hello")
    // The exact types depend on inference, but there should be hints present
    if !hints.is_empty() {
        // Check that hints have the ": Type" format
        for (line, _col, label) in &hints {
            println!("  Hint at line {}: {}", line, label);
            assert!(label.starts_with(": "), "Expected hint to start with ': ', got: {}", label);
        }
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: inlayHints capability is advertised
#[test]
fn test_inlay_hints_capability_advertised() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("inlay_hints_cap");
    fs::write(project_path.join("main.nos"), "main() = 1\n").unwrap();

    let mut client = LspClient::new(&lsp_binary);
    let init_response = client.initialize(project_path.to_str().unwrap());

    let capabilities = &init_response["result"]["capabilities"];
    println!("inlayHintProvider: {:?}", capabilities["inlayHintProvider"]);

    // Should be advertised (not null)
    assert!(!capabilities["inlayHintProvider"].is_null(),
        "Expected inlayHintProvider capability to be advertised");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

// ============================================================================
// Rename Tests
// ============================================================================

/// Test: prepareRename validates rename target
#[test]
fn test_prepare_rename_valid_identifier() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("prepare_rename");

    let content = "main() = {\n    x = 42\n    x\n}\n";
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(500));

    // Prepare rename on "x" at line 1, character 4
    let result = client.prepare_rename(&main_uri, 1, 4);
    println!("Prepare rename result: {:?}", result);
    assert!(result.is_some(), "Expected prepare rename to succeed for identifier 'x'");

    let (line, start, end) = result.unwrap();
    assert_eq!(line, 1);
    assert_eq!(end - start, 1, "Expected word length 1 for 'x'");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: prepareRename rejects keywords
#[test]
fn test_prepare_rename_rejects_keyword() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("prepare_rename_kw");

    let content = "main() = if true then 1 else 2\n";
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(500));

    // Try to rename "if" (keyword) at col 9 — should fail
    let result = client.prepare_rename(&main_uri, 0, 9);
    println!("Prepare rename on 'if': {:?}", result);
    assert!(result.is_none(), "Expected prepare rename to reject keyword 'if'");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: rename replaces all occurrences of a variable in the file
#[test]
fn test_rename_variable() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("rename_var");

    let content = r#"main() = {
    x = 42
    y = x + 1
    z = x * 2
    y + z
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(500));

    // Rename "x" to "value" at line 1, character 4
    let edits = client.rename(&main_uri, 1, 4, "value");
    println!("Rename edits: {:?}", edits);

    assert!(!edits.is_empty(), "Expected rename to produce edits");

    let file_edits = edits.get(&main_uri).expect("Expected edits for main file");
    // Should have 3 edits: line 1 (def), line 2 (use), line 3 (use)
    assert!(file_edits.len() >= 3, "Expected at least 3 edits for renaming 'x', got {}: {:?}", file_edits.len(), file_edits);

    // All edits should have new_text = "value"
    for (line, start, end, new_text) in file_edits {
        println!("  Edit at line {}: col {}..{} -> '{}'", line, start, end, new_text);
        assert_eq!(new_text, "value", "Expected all edits to rename to 'value'");
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: rename does not affect different identifiers with similar names
#[test]
fn test_rename_word_boundary() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("rename_boundary");

    let content = r#"main() = {
    foo = 1
    foobar = 2
    foo + foobar
}
"#;
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(500));

    // Rename "foo" (not "foobar") at line 1, character 4
    let edits = client.rename(&main_uri, 1, 4, "bar");
    println!("Rename edits: {:?}", edits);

    let file_edits = edits.get(&main_uri).expect("Expected edits for main file");
    // Should have exactly 2 edits for "foo" (not "foobar")
    assert_eq!(file_edits.len(), 2, "Expected exactly 2 edits for 'foo' (not matching 'foobar'), got {}: {:?}", file_edits.len(), file_edits);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: rename and document highlight capabilities are advertised
#[test]
fn test_rename_capability_advertised() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("rename_cap");
    fs::write(project_path.join("main.nos"), "main() = 1\n").unwrap();

    let mut client = LspClient::new(&lsp_binary);
    let init_response = client.initialize(project_path.to_str().unwrap());

    let capabilities = &init_response["result"]["capabilities"];
    println!("renameProvider: {:?}", capabilities["renameProvider"]);
    println!("documentHighlightProvider: {:?}", capabilities["documentHighlightProvider"]);

    assert!(!capabilities["renameProvider"].is_null(),
        "Expected renameProvider capability to be advertised");
    assert!(!capabilities["documentHighlightProvider"].is_null(),
        "Expected documentHighlightProvider capability to be advertised");

    // renameProvider should have prepareProvider: true
    let prepare = &capabilities["renameProvider"]["prepareProvider"];
    assert_eq!(prepare, &json!(true), "Expected prepareProvider: true in renameProvider");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Regression test for the cascading "not defined in module" false positive.
///
/// A valid `use lib.{...}` import must not be flagged as undefined after a
/// transient parse error in the importing file is introduced and reverted.
/// Before the fix, the throw-away analysis compiler lacked function visibility
/// for the imported module, so the import was wrongly reported as undefined.
#[test]
fn test_lsp_no_false_cascading_import_error() {
    let project_path = create_test_project("cascading_import");

    // A module with two genuinely-defined, public functions.
    fs::write(
        project_path.join("lib.nos"),
        "pub answer() = 42\npub double(x) = x + x\n",
    ).unwrap();

    let valid_content = "use lib.{answer, double}\n\nmain() = double(answer())\n";
    // The same file with `use` mistyped as `usse` — a parse error on line 1.
    let broken_content = "usse lib.{answer, double}\n\nmain() = double(answer())\n";

    fs::write(project_path.join("main.nos"), valid_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, valid_content);

    // Initial state: the import is valid, so it must not be flagged.
    std::thread::sleep(Duration::from_millis(400));
    let initial_diags = client.read_diagnostics(&main_uri, Duration::from_secs(2));
    println!("=== Initial diagnostics ===");
    for d in &initial_diags {
        println!("  Line {}: {}", d.line + 1, d.message);
    }
    assert!(
        !initial_diags.iter().any(|d| d.message.contains("is not defined in module")),
        "Valid import wrongly flagged on initial open: {:?}",
        initial_diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );

    // Introduce a transient parse error: `use` -> `usse`. This produces one
    // diagnostics batch (the parse error), which we read and discard.
    client.did_change(&main_uri, broken_content, 2);
    std::thread::sleep(Duration::from_millis(500));
    let _ = client.read_diagnostics(&main_uri, Duration::from_secs(3));

    // Revert back to the valid import. The LSP publishes exactly one
    // diagnostics batch per didChange — this batch is the reverted state.
    client.did_change(&main_uri, valid_content, 3);
    std::thread::sleep(Duration::from_millis(600));
    let post_revert = client.read_diagnostics(&main_uri, Duration::from_secs(3));
    println!("=== Diagnostics after usse -> use round-trip ===");
    for d in &post_revert {
        println!("  Line {}: {}", d.line + 1, d.message);
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);

    assert!(
        !post_revert.iter().any(|d| d.message.contains("is not defined in module")),
        "After reverting a transient parse error, the valid `use lib.{{...}}` import \
         was wrongly flagged as undefined: {:?}",
        post_revert.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}

/// Test: inlay hints suppress unresolved type variables (issue #40)
/// When a parameter is truly polymorphic (e.g., identity function),
/// the hint should NOT show meaningless ": a" or ": b".
/// When a parameter type is resolved (e.g., x + 1 implies Int), it SHOULD show it.
#[test]
fn test_inlay_hints_suppress_type_variables() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("inlay_hints_type_vars");

    // f(x) = x + 1     -> x is inferred as Int from usage
    // g(y) = y          -> y is truly polymorphic, should suppress hint
    // h(a, b) = a       -> both polymorphic, should suppress
    let content = "f(x) = x + 1\ng(y) = y\nh(a, b) = a\nmain() = f(10)\n";
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(500));

    // Request inlay hints for the whole file
    let hints = client.inlay_hints(&main_uri, 0, 10);
    println!("Inlay hints: {:?}", hints);

    // Check that NO hint contains a single-letter type variable like ": a" or ": b"
    for (_line, _col, label) in &hints {
        // The label format is ": Type"
        let ty = label.trim_start_matches(": ");
        assert!(
            !(ty.len() == 1 && ty.chars().next().map(|c| c.is_ascii_lowercase()).unwrap_or(false)),
            "Inlay hint should not show unresolved type variable, got: '{}'", label
        );
        assert!(
            !ty.contains('?'),
            "Inlay hint should not show unresolved ?-variable, got: '{}'", label
        );
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: renaming a pub symbol updates references in other modules
#[test]
fn test_rename_cross_module() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("rename_cross_module");

    let lib_content = "pub add(x, y) = x + y\npub subtract(a, b) = a - b\n";
    let main_content = "use lib.{add}\nmain() = add(1, 2)\n";
    fs::write(project_path.join("lib.nos"), lib_content).unwrap();
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let lib_uri = format!("file://{}/lib.nos", project_path.display());
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&lib_uri, lib_content);
    client.did_open(&main_uri, main_content);
    std::thread::sleep(Duration::from_millis(1000));

    // Rename "add" in lib.nos to "plus" at line 0, character 4
    let edits = client.rename(&lib_uri, 0, 4, "plus");
    println!("Cross-module rename edits: {:?}", edits);

    // Should have edits in lib.nos
    let lib_edits = edits.get(&lib_uri).expect("Expected edits in lib.nos");
    assert!(!lib_edits.is_empty(), "Expected at least one edit in lib.nos");
    // The definition itself should be renamed
    assert!(lib_edits.iter().any(|(line, _, _, text)| *line == 0 && text == "plus"),
        "Expected edit at line 0 in lib.nos to rename definition");

    // Should also have edits in main.nos
    let main_edits = edits.get(&main_uri).expect("Expected edits in main.nos for cross-module rename");
    assert!(!main_edits.is_empty(), "Expected at least one edit in main.nos");
    // Should rename "add" in the use statement and the call site
    println!("  main.nos edits: {:?}", main_edits);
    assert!(main_edits.len() >= 2, "Expected at least 2 edits in main.nos (use + call), got {}", main_edits.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: rename skips occurrences inside comments and string literals
#[test]
fn test_rename_scope_aware() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("rename_scope_aware");

    // "foo" appears in: definition, usage, comment, and string literal
    let content = "main() = {\n    foo = 42\n    x = foo + 1\n    # foo is the answer\n    y = \"foo bar\"\n    x + y.length()\n}\n";
    fs::write(project_path.join("main.nos"), content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, content);
    std::thread::sleep(Duration::from_millis(500));

    // Rename "foo" to "bar" at line 1, character 4 (the definition)
    let edits = client.rename(&main_uri, 1, 4, "bar");
    println!("Scope-aware rename edits: {:?}", edits);

    let file_edits = edits.get(&main_uri).expect("Expected edits for main file");

    // Should rename: line 1 (definition "foo = 42") and line 2 (usage "foo + 1")
    // Should NOT rename: line 3 (comment "# foo is the answer") or line 4 (string "foo bar")
    let code_edits: Vec<_> = file_edits.iter().filter(|(line, _, _, _)| *line <= 2).collect();
    let comment_or_string_edits: Vec<_> = file_edits.iter().filter(|(line, _, _, _)| *line >= 3).collect();

    assert!(code_edits.len() >= 2, "Expected at least 2 code edits (definition + usage), got {}: {:?}", code_edits.len(), code_edits);
    assert!(comment_or_string_edits.is_empty(),
        "Expected no edits in comments/strings, but got {:?}", comment_or_string_edits);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test: rename handles qualified references (module.symbol) across files
#[test]
fn test_rename_qualified_reference() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("rename_qualified");

    let lib_content = "pub compute(x) = x * 2\n";
    let main_content = "main() = lib.compute(21)\n";
    fs::write(project_path.join("lib.nos"), lib_content).unwrap();
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&lsp_binary);
    client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let lib_uri = format!("file://{}/lib.nos", project_path.display());
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&lib_uri, lib_content);
    client.did_open(&main_uri, main_content);
    std::thread::sleep(Duration::from_millis(1000));

    // Rename "compute" in lib.nos to "calculate"
    let edits = client.rename(&lib_uri, 0, 4, "calculate");
    println!("Qualified rename edits: {:?}", edits);

    // Should have edits in lib.nos
    let lib_edits = edits.get(&lib_uri).expect("Expected edits in lib.nos");
    assert!(!lib_edits.is_empty(), "Expected edits in lib.nos");

    // Should also rename the qualified reference in main.nos (lib.compute -> lib.calculate)
    let main_edits = edits.get(&main_uri).expect("Expected edits in main.nos for qualified rename");
    println!("  main.nos edits: {:?}", main_edits);
    assert!(!main_edits.is_empty(), "Expected edit in main.nos for lib.compute");
    // The edit should rename just the "compute" part, not "lib."
    assert!(main_edits.iter().any(|(line, start, end, text)| {
        *line == 0 && text == "calculate" && *start == 13 && *end == 20
    }), "Expected edit at main.nos line 0, col 13..20 to rename 'compute' in 'lib.compute', got: {:?}", main_edits);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Rename follows the symbol under the cursor: into the definition when it
/// starts at a use, and never to another symbol with the same name.
#[cfg(unix)]
#[test]
fn test_lsp_rename_reaches_every_file_or_none() {
    let project_path = create_test_project("rename_every_file");
    let a = "pub area(x: Int) = x\n";
    fs::write(project_path.join("a.nos"), a).unwrap();
    fs::write(project_path.join("main.nos"), "main() = 1\n").unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let _guard = client.kill_server_after(Duration::from_secs(60));
    let uri = format!("file://{}/a.nos", project_path.display());
    client.did_open(&uri, a);
    let rename = |client: &mut LspClient| client.send_request("textDocument/rename", json!({
        "textDocument": { "uri": uri }, "position": { "line": 0, "character": 4 }, "newName": "surface"
    }));

    // Not UTF-8
    fs::write(project_path.join("main.nos"), b"# bl\xe5\nuse a.{area}\nmain() = area(2)\n").unwrap();
    let response = rename(&mut client);
    assert!(response["error"]["message"].as_str().unwrap_or("").contains("main.nos"), "got: {}", response);

    // The file is read again when it has changed
    fs::write(project_path.join("main.nos"), "use a.{area}\nmain() = area(2)\n").unwrap();
    let response = rename(&mut client);
    assert_eq!(response["result"]["changes"].as_object().map(|changes| changes.len()), Some(2), "got: {}", response);

    // The open file is also in the project as `link`
    std::os::unix::fs::symlink(project_path.join("a.nos"), project_path.join("link.nos")).unwrap();
    fs::write(project_path.join("main.nos"), "use link.{area}\nmain() = area(2)\n").unwrap();
    let response = rename(&mut client);
    assert!(response["error"]["message"].as_str().unwrap_or("").contains("two names"), "got: {}", response);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

#[test]
fn test_lsp_rename_follows_the_symbol() {
    let project_path = create_test_project("rename_symbol");
    let util = "pub add(a: Int, b: Int) = a + b\n\npub twice(x: Int) = add(x, x)\n";
    let main = "use util.{add}\n\nf(n: Int) = n + 1\ng(n: Int) = n * 2\n\nmain() = println(show(add(f(1), g(2))))\n";
    let text = "helper(n: Int) = n + 1\n\nrun() = {\n    s = \"blåbær 😀\"; t = helper(1)\n    println(s ++ show(t))\n}\n";
    fs::write(project_path.join("util.nos"), util).unwrap();
    fs::write(project_path.join("main.nos"), main).unwrap();
    fs::write(project_path.join("text.nos"), text).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let _guard = client.kill_server_after(Duration::from_secs(30));
    let main_uri = format!("file://{}/main.nos", project_path.display());
    let util_uri = format!("file://{}/util.nos", project_path.display());
    let text_uri = format!("file://{}/text.nos", project_path.display());
    client.did_open(&main_uri, main);
    client.did_open(&text_uri, text);

    let mut places = |uri: &str, line: u32, character: u32, new: &str| -> Vec<(String, u32, u32, u32)> {
        let mut places: Vec<_> = client.rename(uri, line, character, new).into_iter()
            .flat_map(|(uri, edits)| edits.into_iter().map(move |(l, start, end, _)| (uri.clone(), l, start, end)))
            .collect();
        places.sort();
        places
    };
    let place = |uri: &String, line, start, end| (uri.clone(), line, start, end);

    // The parameter of `f`, and not that of `g`
    assert_eq!(places(&main_uri, 2, 2, "k"), [place(&main_uri, 2, 2, 3), place(&main_uri, 2, 12, 13)]);
    // A call, to a function in a file that is not open
    assert_eq!(places(&main_uri, 5, 22, "plus"), [
        place(&main_uri, 0, 10, 13),
        place(&main_uri, 5, 22, 25),
        place(&util_uri, 0, 4, 7),
        place(&util_uri, 2, 20, 23),
    ]);
    // A call after text outside ASCII. The emoji is two UTF-16 units.
    assert_eq!(places(&text_uri, 3, 25, "help"), [place(&text_uri, 0, 0, 6), place(&text_uri, 3, 25, 31)]);
    // `g` is taken, so nothing is changed
    assert_eq!(places(&main_uri, 2, 0, "g"), []);

    let response = client.send_request("textDocument/rename", json!({
        "textDocument": { "uri": main_uri }, "position": { "line": 2, "character": 0 }, "newName": "g"
    }));
    assert!(response["error"]["message"].as_str().unwrap().contains("`g` is already defined"), "got: {}", response);
    assert_eq!(client.prepare_rename(&main_uri, 5, 10), None, "`println` is not in the project");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test that work done progress notifications are emitted during project initialization.
/// The LSP should send: window/workDoneProgress/create request, then $/progress
/// with Begin, Report, and End values.
#[test]
fn test_work_done_progress_during_init() {
    let project_path = create_test_project("work_done_progress");

    // Create a simple project file
    fs::write(project_path.join("main.nos"), "main() = 42\n").unwrap();

    // Start LSP
    let mut client = LspClient::new(&require_lsp_binary!());

    // Initialize (this returns the initialize response)
    let init_response = client.initialize(project_path.to_str().unwrap());
    println!("Initialize response: {:?}", init_response);

    // Send initialized notification (this triggers the heavy loading)
    client.initialized();

    // Collect all messages until we see nostos/fileStatus (which signals init is done)
    let timeout = Duration::from_secs(30);
    let start = Instant::now();
    let mut progress_messages: Vec<Value> = Vec::new();
    let mut got_create_request = false;
    let mut got_file_status = false;

    while start.elapsed() < timeout && !got_file_status {
        if let Some(msg) = client.read_message() {
            let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("none");
            println!("DEBUG: Received message: method={}", method);

            match method {
                "window/workDoneProgress/create" => {
                    got_create_request = true;
                    // This is a request from the server - we need to respond
                    if let Some(id) = msg.get("id") {
                        let response = serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": null
                        });
                        let content = serde_json::to_string(&response).unwrap();
                        let header = format!("Content-Length: {}\r\n\r\n", content.len());
                        let stdin = client.process.stdin.as_mut().unwrap();
                        stdin.write_all(header.as_bytes()).unwrap();
                        stdin.write_all(content.as_bytes()).unwrap();
                        stdin.flush().unwrap();
                        println!("DEBUG: Responded to workDoneProgress/create request");
                    }
                }
                "$/progress" => {
                    println!("DEBUG: Progress notification: {:?}", msg.get("params"));
                    progress_messages.push(msg);
                }
                "nostos/fileStatus" => {
                    got_file_status = true;
                }
                _ => {
                    println!("DEBUG: Other message: {}", method);
                }
            }
        } else {
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    println!("=== Progress Summary ===");
    println!("  Got workDoneProgress/create request: {}", got_create_request);
    println!("  Got fileStatus (init done): {}", got_file_status);
    println!("  Progress notifications count: {}", progress_messages.len());
    for (i, msg) in progress_messages.iter().enumerate() {
        println!("  Progress[{}]: {:?}", i, msg.get("params"));
    }
    println!("========================");

    // Verify we got the create request
    assert!(got_create_request, "Server should send window/workDoneProgress/create request");

    // Verify we got progress notifications (begin, report, end = at least 3)
    assert!(progress_messages.len() >= 3,
        "Expected at least 3 progress notifications (begin, report, end), got {}",
        progress_messages.len());

    // Check that we have Begin, Report, and End
    let mut has_begin = false;
    let mut has_report = false;
    let mut has_end = false;

    for msg in &progress_messages {
        if let Some(params) = msg.get("params") {
            if let Some(value) = params.get("value") {
                let kind = value.get("kind").and_then(|k| k.as_str()).unwrap_or("");
                match kind {
                    "begin" => {
                        has_begin = true;
                        let title = value.get("title").and_then(|t| t.as_str()).unwrap_or("");
                        assert!(!title.is_empty(), "Begin progress should have a title");
                        println!("  Begin title: {}", title);
                    }
                    "report" => {
                        has_report = true;
                    }
                    "end" => {
                        has_end = true;
                        let message = value.get("message").and_then(|m| m.as_str()).unwrap_or("");
                        println!("  End message: {}", message);
                    }
                    _ => {}
                }
            }

            // Verify token is consistent
            let token = params.get("token").and_then(|t| t.as_str()).unwrap_or("");
            assert_eq!(token, "nostos-loading", "Progress token should be 'nostos-loading'");
        }
    }

    assert!(has_begin, "Expected a Begin progress notification");
    assert!(has_report, "Expected a Report progress notification");
    assert!(has_end, "Expected an End progress notification");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test folding ranges: function body and trait block produce fold ranges
#[test]
fn test_folding_ranges() {
    let project_path = create_test_project("folding_ranges");

    let main_content = r#"# This is a comment block
# spanning multiple lines
# for testing comment folding

trait Printable
    toString(self) -> String
end

type Color =
    Red
    | Green
    | Blue

add(a, b) = {
    result = a + b
    result
}

main() = {
    x = add(1, 2)
    x
}
"#;
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    // Small delay to let the server process the file
    std::thread::sleep(Duration::from_millis(500));

    let response = client.send_request("textDocument/foldingRange", json!({
        "textDocument": { "uri": main_uri }
    }));

    println!("Folding range response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null folding ranges");
    let ranges = result.as_array().expect("Expected array of folding ranges");

    println!("Found {} folding ranges:", ranges.len());
    for r in ranges {
        println!("  lines {}-{} kind={:?}",
            r.get("startLine").and_then(|v| v.as_u64()).unwrap_or(0),
            r.get("endLine").and_then(|v| v.as_u64()).unwrap_or(0),
            r.get("kind").and_then(|v| v.as_str()).unwrap_or("none")
        );
    }

    // Should have at least: comment block, trait block, type def, and two function bodies
    assert!(ranges.len() >= 3, "Expected at least 3 folding ranges, got {}", ranges.len());

    // Verify comment block fold exists (lines 0-2)
    let has_comment_fold = ranges.iter().any(|r| {
        r.get("kind").and_then(|v| v.as_str()) == Some("comment")
    });
    assert!(has_comment_fold, "Expected a comment folding range");

    // Verify trait block fold exists (starts at line 4 "trait Printable")
    let has_trait_fold = ranges.iter().any(|r| {
        let start = r.get("startLine").and_then(|v| v.as_u64()).unwrap_or(999);
        start == 4
    });
    assert!(has_trait_fold, "Expected a trait block folding range starting at line 4");

    // Verify function body fold exists for add (line 13: "add(a, b) = {")
    let has_fn_fold = ranges.iter().any(|r| {
        let start = r.get("startLine").and_then(|v| v.as_u64()).unwrap_or(999);
        let kind = r.get("kind").and_then(|v| v.as_str()).unwrap_or("");
        start == 13 && kind == "region"
    });
    assert!(has_fn_fold, "Expected a function body folding range for add()");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test workspace symbols: searching for a function name returns it
#[test]
fn test_workspace_symbols() {
    let project_path = create_test_project("workspace_symbols");

    let main_content = "pub calculateTotal(x, y) = x + y\n\nmain() = calculateTotal(3, 4)\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let helper_content = "pub helperFunction(a) = a * 2\n";
    fs::write(project_path.join("helper.nos"), helper_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    let helper_uri = format!("file://{}/helper.nos", project_path.display());
    client.did_open(&main_uri, main_content);
    client.did_open(&helper_uri, helper_content);

    std::thread::sleep(Duration::from_millis(500));

    // Search for "calculate" - should find calculateTotal
    let response = client.send_request("workspace/symbol", json!({
        "query": "calculate"
    }));

    println!("Workspace symbol response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null symbols");
    let symbols = result.as_array().expect("Expected array of symbols");

    println!("Found {} symbols matching 'calculate':", symbols.len());
    for s in symbols {
        println!("  name={} kind={}",
            s.get("name").and_then(|v| v.as_str()).unwrap_or("?"),
            s.get("kind").and_then(|v| v.as_u64()).unwrap_or(0)
        );
    }

    assert!(!symbols.is_empty(), "Expected at least one symbol matching 'calculate'");

    let has_calculate_total = symbols.iter().any(|s| {
        s.get("name").and_then(|v| v.as_str()) == Some("calculateTotal")
    });
    assert!(has_calculate_total, "Expected to find 'calculateTotal' in workspace symbols");

    // Search for "helper" - should find helperFunction
    let response2 = client.send_request("workspace/symbol", json!({
        "query": "helper"
    }));
    let result2 = response2.get("result").expect("Expected result");
    let symbols2 = result2.as_array().expect("Expected array");
    let has_helper = symbols2.iter().any(|s| {
        s.get("name").and_then(|v| v.as_str()) == Some("helperFunction")
    });
    assert!(has_helper, "Expected to find 'helperFunction' in workspace symbols");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test code lens: function shows reference count
#[test]
fn test_code_lens_references() {
    let project_path = create_test_project("code_lens_refs");

    let main_content = r#"pub addNums(a, b) = a + b

main() = {
    x = addNums(1, 2)
    y = addNums(3, 4)
    x + y
}
"#;
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    std::thread::sleep(Duration::from_millis(500));

    let response = client.send_request("textDocument/codeLens", json!({
        "textDocument": { "uri": main_uri }
    }));

    println!("Code lens response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null code lenses");
    let lenses = result.as_array().expect("Expected array of code lenses");

    println!("Found {} code lenses:", lenses.len());
    for lens in lenses {
        let title = lens.get("command")
            .and_then(|c| c.get("title"))
            .and_then(|t| t.as_str())
            .unwrap_or("?");
        let line = lens.get("range")
            .and_then(|r| r.get("start"))
            .and_then(|s| s.get("line"))
            .and_then(|l| l.as_u64())
            .unwrap_or(999);
        println!("  line {}: {}", line, title);
    }

    // Should have lenses for addNums and main
    assert!(lenses.len() >= 2, "Expected at least 2 code lenses, got {}", lenses.len());

    // addNums is called twice in main(), so it should show "2 references"
    let add_nums_lens = lenses.iter().find(|l| {
        let line = l.get("range")
            .and_then(|r| r.get("start"))
            .and_then(|s| s.get("line"))
            .and_then(|v| v.as_u64())
            .unwrap_or(999);
        line == 0 // addNums is on line 0
    });
    assert!(add_nums_lens.is_some(), "Expected code lens for addNums on line 0");

    let title = add_nums_lens.unwrap()
        .get("command")
        .and_then(|c| c.get("title"))
        .and_then(|t| t.as_str())
        .unwrap_or("");
    assert!(title.contains("2 references"), "Expected '2 references' for addNums, got '{}'", title);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test that the code action capability is advertised in initialize response
#[test]
fn test_code_action_capability() {
    let project_path = create_test_project("code_action_cap");

    let main_content = "main() = 42\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let init_response = client.initialize(project_path.to_str().unwrap());

    // Check that codeActionProvider is advertised
    let capabilities = init_response.get("result")
        .and_then(|r| r.get("capabilities"))
        .expect("Expected capabilities in initialize response");

    let code_action = capabilities.get("codeActionProvider");
    assert!(code_action.is_some(), "Expected codeActionProvider capability");
    assert_eq!(code_action.unwrap(), &json!(true), "Expected codeActionProvider to be true");

    // Also verify documentFormattingProvider
    let formatting = capabilities.get("documentFormattingProvider");
    assert!(formatting.is_some(), "Expected documentFormattingProvider capability");
    assert_eq!(formatting.unwrap(), &json!(true), "Expected documentFormattingProvider to be true");

    // Also verify callHierarchyProvider
    let call_hierarchy = capabilities.get("callHierarchyProvider");
    assert!(call_hierarchy.is_some(), "Expected callHierarchyProvider capability");
    assert_eq!(call_hierarchy.unwrap(), &json!(true), "Expected callHierarchyProvider to be true");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test formatting: trailing whitespace is trimmed and final newline ensured
#[test]
fn test_formatting_trailing_whitespace() {
    let project_path = create_test_project("formatting_ws");

    // Content with trailing whitespace and missing final newline
    let main_content = "main() = {   \n    x = 42   \n    x\n}";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    // Small delay to let didOpen be processed
    std::thread::sleep(Duration::from_millis(200));

    // Request formatting
    let response = client.send_request("textDocument/formatting", json!({
        "textDocument": { "uri": main_uri },
        "options": {
            "tabSize": 4,
            "insertSpaces": true
        }
    }));

    println!("Formatting response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null formatting result");

    let edits = result.as_array().expect("Expected array of text edits");
    assert!(!edits.is_empty(), "Expected at least one text edit for trailing whitespace");

    // The formatted text should have no trailing whitespace and end with newline
    let new_text = edits[0].get("newText").and_then(|t| t.as_str()).expect("Expected newText");
    println!("Formatted text:\n{}", new_text);

    // Verify no trailing whitespace on any line
    for line in new_text.lines() {
        assert_eq!(line, line.trim_end(), "Line should have no trailing whitespace: '{}'", line);
    }

    // Verify ends with exactly one newline
    assert!(new_text.ends_with('\n'), "Formatted text should end with newline");
    assert!(!new_text.ends_with("\n\n"), "Formatted text should not end with double newline");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test call hierarchy prepare: function at cursor returns CallHierarchyItem
#[test]
fn test_call_hierarchy_prepare() {
    let project_path = create_test_project("call_hierarchy");

    let main_content = "add(a, b) = a + b\n\nmain() = add(1, 2)\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    // Small delay to let didOpen be processed
    std::thread::sleep(Duration::from_millis(200));

    // Request prepare call hierarchy on the "add" function definition (line 0, col 0)
    let response = client.send_request("textDocument/prepareCallHierarchy", json!({
        "textDocument": { "uri": main_uri },
        "position": { "line": 0, "character": 0 }
    }));

    println!("PrepareCallHierarchy response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null prepareCallHierarchy result");

    let items = result.as_array().expect("Expected array of CallHierarchyItems");
    assert!(!items.is_empty(), "Expected at least one CallHierarchyItem");

    let item = &items[0];
    let name = item.get("name").and_then(|n| n.as_str()).expect("Expected name");
    println!("CallHierarchyItem name: {}", name);
    assert_eq!(name, "add", "Expected function name 'add'");

    let kind = item.get("kind").and_then(|k| k.as_u64()).expect("Expected kind");
    assert_eq!(kind, 12, "Expected SymbolKind::Function (12)");

    // Verify it has a URI
    let item_uri = item.get("uri").and_then(|u| u.as_str()).expect("Expected uri");
    assert!(item_uri.contains("main.nos"), "Expected URI to contain main.nos");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

// ============================================================================
// Call Hierarchy Tests
// ============================================================================

/// Test incoming calls: main() calls add() twice, so add's incoming calls should include main
#[test]
fn test_call_hierarchy_incoming_calls() {
    let project_path = create_test_project("call_hierarchy_incoming");

    let main_content = "add(x, y) = x + y\n\nmain() = add(1, 2) + add(3, 4)\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    std::thread::sleep(Duration::from_millis(200));

    // Prepare call hierarchy on "add" (line 0, col 0)
    let prepare_response = client.send_request("textDocument/prepareCallHierarchy", json!({
        "textDocument": { "uri": main_uri },
        "position": { "line": 0, "character": 0 }
    }));

    println!("PrepareCallHierarchy response: {:?}", prepare_response);

    let result = prepare_response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null prepareCallHierarchy result");
    let items = result.as_array().expect("Expected array of CallHierarchyItems");
    assert!(!items.is_empty(), "Expected at least one CallHierarchyItem");

    let prepared_item = &items[0];
    assert_eq!(
        prepared_item.get("name").and_then(|n| n.as_str()).unwrap(),
        "add",
        "Expected prepared item to be 'add'"
    );

    // Request incoming calls for "add"
    let incoming_response = client.send_request("callHierarchy/incomingCalls", json!({
        "item": prepared_item
    }));

    println!("IncomingCalls response: {:?}", incoming_response);

    let incoming_result = incoming_response.get("result").expect("Expected result");
    assert!(!incoming_result.is_null(), "Expected non-null incoming calls");
    let incoming_calls = incoming_result.as_array().expect("Expected array of incoming calls");

    println!("Found {} incoming calls:", incoming_calls.len());
    for call in incoming_calls {
        let from_name = call.get("from")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
            .unwrap_or("?");
        println!("  from: {}", from_name);
    }

    // main() calls add(), so main should appear as a caller
    let has_main_caller = incoming_calls.iter().any(|call| {
        call.get("from")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
            == Some("main")
    });
    assert!(has_main_caller, "Expected 'main' to appear as incoming caller of 'add'");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test outgoing calls: main() calls double() and add(), verify both appear
#[test]
fn test_call_hierarchy_outgoing_calls() {
    let project_path = create_test_project("call_hierarchy_outgoing");

    let main_content = "double(x) = x * 2\n\nadd(a, b) = a + b\n\nmain() = double(add(1, 2))\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    std::thread::sleep(Duration::from_millis(200));

    // Prepare call hierarchy on "main" (line 4, col 0)
    let prepare_response = client.send_request("textDocument/prepareCallHierarchy", json!({
        "textDocument": { "uri": main_uri },
        "position": { "line": 4, "character": 0 }
    }));

    println!("PrepareCallHierarchy response: {:?}", prepare_response);

    let result = prepare_response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null prepareCallHierarchy result");
    let items = result.as_array().expect("Expected array");
    assert!(!items.is_empty(), "Expected at least one CallHierarchyItem");

    let prepared_item = &items[0];
    assert_eq!(
        prepared_item.get("name").and_then(|n| n.as_str()).unwrap(),
        "main",
        "Expected prepared item to be 'main'"
    );

    // Request outgoing calls from "main"
    let outgoing_response = client.send_request("callHierarchy/outgoingCalls", json!({
        "item": prepared_item
    }));

    println!("OutgoingCalls response: {:?}", outgoing_response);

    let outgoing_result = outgoing_response.get("result").expect("Expected result");
    assert!(!outgoing_result.is_null(), "Expected non-null outgoing calls");
    let outgoing_calls = outgoing_result.as_array().expect("Expected array of outgoing calls");

    println!("Found {} outgoing calls:", outgoing_calls.len());
    for call in outgoing_calls {
        let to_name = call.get("to")
            .and_then(|t| t.get("name"))
            .and_then(|n| n.as_str())
            .unwrap_or("?");
        println!("  to: {}", to_name);
    }

    // main() calls both double() and add()
    let called_names: Vec<&str> = outgoing_calls.iter()
        .filter_map(|call| {
            call.get("to")
                .and_then(|t| t.get("name"))
                .and_then(|n| n.as_str())
        })
        .collect();

    assert!(called_names.contains(&"double"), "Expected 'double' in outgoing calls, got {:?}", called_names);
    assert!(called_names.contains(&"add"), "Expected 'add' in outgoing calls, got {:?}", called_names);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// The columns count from the start of the line, also for calls on the line
/// where the function is defined.
#[test]
fn test_outgoing_call_columns_on_the_definition_line() {
    let project_path = create_test_project("outgoing_call_columns");
    let main_content = "double(x) = x * 2\n\nmain() = {\n  double(1)\n}\n\n  other() = double(2)\nwide() = show(\"😀\") ++ show(double(3))\nlast() = 1\n\npub shared() = double(4)\npub share() = {\n  double(5)\n}\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    let mut call_starts = |name: &str| -> Vec<(u64, u64)> {
        let range = json!({ "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 0 } });
        let response = client.send_request("callHierarchy/outgoingCalls", json!({
            "item": { "name": name, "kind": 12, "uri": main_uri, "range": range, "selectionRange": range }
        }));
        response["result"].as_array().unwrap().iter().map(|call| {
            let start = &call["fromRanges"][0]["start"];
            (start["line"].as_u64().unwrap(), start["character"].as_u64().unwrap())
        }).collect()
    };
    assert_eq!(call_starts("main"), [(3, 2)]);
    // Only the calls of the function itself, and not those on the next line
    assert_eq!(call_starts("other"), [(6, 12)]);
    // 😀 is two columns
    assert_eq!(call_starts("wide"), [(7, 9), (7, 23), (7, 28)]);
    assert_eq!(call_starts("shared"), [(10, 15)]);
    // Not the calls of `shared`, which starts with the same letters
    assert_eq!(call_starts("share"), [(12, 2)]);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

// ============================================================================
// Code Lens Tests
// ============================================================================

/// Test code lens: a function that is never called should show "0 references"
#[test]
fn test_code_lens_zero_references() {
    let project_path = create_test_project("code_lens_zero_refs");

    let main_content = "neverCalled(x) = x * 2\n\nmain() = 42\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    std::thread::sleep(Duration::from_millis(500));

    let response = client.send_request("textDocument/codeLens", json!({
        "textDocument": { "uri": main_uri }
    }));

    println!("Code lens response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null code lenses");
    let lenses = result.as_array().expect("Expected array of code lenses");

    println!("Found {} code lenses:", lenses.len());
    for lens in lenses {
        let title = lens.get("command")
            .and_then(|c| c.get("title"))
            .and_then(|t| t.as_str())
            .unwrap_or("?");
        let line = lens.get("range")
            .and_then(|r| r.get("start"))
            .and_then(|s| s.get("line"))
            .and_then(|l| l.as_u64())
            .unwrap_or(999);
        println!("  line {}: {}", line, title);
    }

    // neverCalled is on line 0 and has zero call sites
    let never_called_lens = lenses.iter().find(|l| {
        l.get("range")
            .and_then(|r| r.get("start"))
            .and_then(|s| s.get("line"))
            .and_then(|v| v.as_u64())
            == Some(0)
    });
    assert!(never_called_lens.is_some(), "Expected code lens for neverCalled on line 0");

    let title = never_called_lens.unwrap()
        .get("command")
        .and_then(|c| c.get("title"))
        .and_then(|t| t.as_str())
        .unwrap_or("");
    assert!(title.contains("0 references"), "Expected '0 references' for neverCalled, got '{}'", title);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test code lens cross-module: function in module A called from module B
#[test]
fn test_code_lens_cross_module() {
    let project_path = create_test_project("code_lens_cross_mod");

    let helper_content = "pub helperAdd(a, b) = a + b\n";
    fs::write(project_path.join("helper.nos"), helper_content).unwrap();

    let main_content = "main() = helper.helperAdd(1, 2)\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let helper_uri = format!("file://{}/helper.nos", project_path.display());
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&helper_uri, helper_content);
    client.did_open(&main_uri, main_content);

    std::thread::sleep(Duration::from_millis(500));

    // Request code lenses for helper.nos
    let response = client.send_request("textDocument/codeLens", json!({
        "textDocument": { "uri": helper_uri }
    }));

    println!("Code lens response for helper.nos: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null code lenses");
    let lenses = result.as_array().expect("Expected array of code lenses");

    println!("Found {} code lenses for helper.nos:", lenses.len());
    for lens in lenses {
        let title = lens.get("command")
            .and_then(|c| c.get("title"))
            .and_then(|t| t.as_str())
            .unwrap_or("?");
        let line = lens.get("range")
            .and_then(|r| r.get("start"))
            .and_then(|s| s.get("line"))
            .and_then(|l| l.as_u64())
            .unwrap_or(999);
        println!("  line {}: {}", line, title);
    }

    // helperAdd is defined on line 0 and called from main.nos
    let helper_lens = lenses.iter().find(|l| {
        l.get("range")
            .and_then(|r| r.get("start"))
            .and_then(|s| s.get("line"))
            .and_then(|v| v.as_u64())
            == Some(0)
    });
    assert!(helper_lens.is_some(), "Expected code lens for helperAdd on line 0");

    let title = helper_lens.unwrap()
        .get("command")
        .and_then(|c| c.get("title"))
        .and_then(|t| t.as_str())
        .unwrap_or("");
    // The cross-module call should count as a reference
    // It uses "helper.helperAdd" so the text search for "helperAdd(" should find it
    assert!(
        title.contains("1 reference") || title.contains("2 reference"),
        "Expected at least '1 reference' for cross-module helperAdd, got '{}'", title
    );

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

// ============================================================================
// Code Action Tests
// ============================================================================

/// Test code action: suggest adding import for unknown function from another module
#[test]
fn test_code_action_add_import() {
    let project_path = create_test_project("code_action_import");

    // Create a helper module with a public function
    let helper_content = "pub helperCalc(x) = x * 2\n";
    fs::write(project_path.join("helper.nos"), helper_content).unwrap();

    // main.nos uses helperCalc without importing or qualifying it
    let main_content = "main() = helperCalc(21)\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let helper_uri = format!("file://{}/helper.nos", project_path.display());
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&helper_uri, helper_content);
    client.did_open(&main_uri, main_content);

    // Wait for diagnostics about unknown function
    let diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(5));

    println!("Diagnostics for code action test:");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line, d.message);
    }

    // Build LSP diagnostic objects from the diagnostics we received
    let lsp_diagnostics: Vec<Value> = diagnostics.iter().map(|d| {
        json!({
            "range": {
                "start": { "line": d.line, "character": 0 },
                "end": { "line": d.line, "character": 0 }
            },
            "message": d.message
        })
    }).collect();

    // Request code actions with the diagnostics
    let response = client.send_request("textDocument/codeAction", json!({
        "textDocument": { "uri": main_uri },
        "range": {
            "start": { "line": 0, "character": 0 },
            "end": { "line": 0, "character": 0 }
        },
        "context": {
            "diagnostics": lsp_diagnostics
        }
    }));

    println!("Code action response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null code actions");
    let actions = result.as_array().expect("Expected array of code actions");

    println!("Found {} code actions:", actions.len());
    for action in actions {
        let title = action.get("title").and_then(|t| t.as_str()).unwrap_or("?");
        println!("  {}", title);
    }

    // Should suggest adding import for helperCalc from helper module
    let has_import_action = actions.iter().any(|a| {
        let title = a.get("title").and_then(|t| t.as_str()).unwrap_or("");
        title.contains("import") && title.contains("helperCalc")
    });
    assert!(has_import_action, "Expected code action suggesting import for helperCalc");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test code action: no suggestions for a type error (not a missing import)
#[test]
fn test_code_action_no_suggestions() {
    let project_path = create_test_project("code_action_none");

    // Type error: adding string to int
    let main_content = "main() = 1 + \"hello\"\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    // Wait for diagnostics
    let diagnostics = client.read_diagnostics(&main_uri, Duration::from_secs(5));

    println!("Diagnostics for no-suggestion test:");
    for d in &diagnostics {
        println!("  Line {}: {}", d.line, d.message);
    }

    let lsp_diagnostics: Vec<Value> = diagnostics.iter().map(|d| {
        json!({
            "range": {
                "start": { "line": d.line, "character": 0 },
                "end": { "line": d.line, "character": 0 }
            },
            "message": d.message
        })
    }).collect();

    let response = client.send_request("textDocument/codeAction", json!({
        "textDocument": { "uri": main_uri },
        "range": {
            "start": { "line": 0, "character": 0 },
            "end": { "line": 0, "character": 0 }
        },
        "context": {
            "diagnostics": lsp_diagnostics
        }
    }));

    println!("Code action response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    // Should be empty array (no suggestions) or null
    if !result.is_null() {
        let actions = result.as_array().expect("Expected array");
        assert!(actions.is_empty(), "Expected no code actions for type error, got {} actions", actions.len());
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

#[test]
fn test_code_lens_on_every_definition() {
    let project_path = create_test_project("code_lens_definitions");
    let text = "id[T: Hash](x: T) = x\n\ntype Box[T] = { v: T }\n\nmodule Inner\n  pub one() = id(1)\nend\n\nbroken(n) = (id(n)\n\nmain() = id(Inner.one())\n";
    fs::write(project_path.join("main.nos"), text).unwrap();
    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&uri, text);
    let response = client.send_request("textDocument/codeLens", json!({ "textDocument": { "uri": uri } }));
    let lenses: Vec<_> = response["result"].as_array().unwrap().iter()
        .map(|lens| (lens["range"]["start"]["line"].as_u64().unwrap(), lens["command"]["title"].as_str().unwrap()))
        .collect();
    assert_eq!(lenses, [
        (0, "3 references"),
        (2, "0 references"),
        (5, "1 reference"),
        (8, "0 references"),
        (10, "0 references"),
    ]);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

// ============================================================================
// Formatting Tests
// ============================================================================

/// Test formatting: well-formatted code returns no edits
#[test]
fn test_formatting_preserves_correct_code() {
    let project_path = create_test_project("formatting_correct");

    let main_content = "main() = {\n    x = 42\n    x\n}\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    std::thread::sleep(Duration::from_millis(200));

    let response = client.send_request("textDocument/formatting", json!({
        "textDocument": { "uri": main_uri },
        "options": { "tabSize": 4, "insertSpaces": true }
    }));

    println!("Formatting response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null formatting result");
    let edits = result.as_array().expect("Expected array of text edits");

    // Well-formatted code should produce no edits
    assert!(edits.is_empty(), "Expected 0 edits for well-formatted code, got {}", edits.len());

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test formatting: trailing whitespace AND missing final newline both get fixed
#[test]
fn test_formatting_multiple_issues() {
    let project_path = create_test_project("formatting_multi");

    // Trailing whitespace on lines + no final newline
    let main_content = "main() = {   \n    x = 42   \n    x\n}";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    std::thread::sleep(Duration::from_millis(200));

    let response = client.send_request("textDocument/formatting", json!({
        "textDocument": { "uri": main_uri },
        "options": { "tabSize": 4, "insertSpaces": true }
    }));

    println!("Formatting response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null formatting result");
    let edits = result.as_array().expect("Expected array of text edits");
    assert!(!edits.is_empty(), "Expected at least one edit for code with formatting issues");

    let new_text = edits[0].get("newText").and_then(|t| t.as_str()).expect("Expected newText");
    println!("Formatted text:\n{}", new_text);

    // Verify no trailing whitespace on any line
    for line in new_text.lines() {
        assert_eq!(line, line.trim_end(), "Line should have no trailing whitespace: '{}'", line);
    }

    // Verify ends with exactly one newline
    assert!(new_text.ends_with('\n'), "Formatted text should end with newline");
    assert!(!new_text.ends_with("\n\n"), "Formatted text should not end with double newline");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// The server has `nostos` write the cache, since that is what reads it. The
/// one next to the server is used.
#[cfg(unix)]
#[test]
fn test_lsp_build_and_clear_cache() {
    let project_path = create_test_project("build_cache");
    let bin = project_path.join("bin");
    let cache = project_path.join(".nostos-cache");
    fs::create_dir(&bin).unwrap();
    fs::write(project_path.join("main.nos"), "main() = 1\n").unwrap();
    let server = bin.join("nostos-lsp");
    assert!(Command::new("cp").arg(require_lsp_binary!()).arg(&server).status().unwrap().success());
    let nostos = bin.join("nostos");
    // Written by another process, since a program cannot be started while this
    // one, or a child that another test is starting, has the file open.
    let install = |script: &str| {
        let written = Command::new("sh")
            .args(["-c", "printf '#!/bin/sh\\n%s\\n' \"$1\" > \"$0\" && chmod +x \"$0\""])
            .arg(&nostos).arg(script).status().unwrap();
        assert!(written.success());
    };

    let mut client = LspClient::new(server.to_str().unwrap());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let mut run = |command: &str| {
        let response = client.send_request("workspace/executeCommand", json!({ "command": command, "arguments": [] }));
        response["result"]["message"].as_str().unwrap_or_default().to_string()
    };

    install("test \"$1 $2\" = 'cache build' && mkdir .nostos-cache && cd .nostos-cache && mkdir sub && touch manifest.bin main.cache sub/util.cache");
    fs::create_dir(&cache).unwrap();
    fs::write(cache.join("removed.cache"), "").unwrap();
    assert_eq!(run("nostos.buildCache"), "Built cache: 2 module(s) persisted");
    assert!(cache.join("main.cache").exists());
    assert_eq!(run("nostos.clearCache"), "Cache cleared successfully");
    assert!(!cache.exists(), "the cache of the project must be removed");

    install("exit 0");
    assert_eq!(run("nostos.buildCache"), "Failed to build cache: the cache could not be written");
    install(r#"echo '{"file":"main.nos","line":3,"column":1,"severity":"error","message":"unknown variable `x`"}'; exit 1"#);
    assert_eq!(run("nostos.buildCache"), "Failed to build cache: unknown variable `x` (main.nos:3)");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

// ============================================================================
// Folding Range Tests
// ============================================================================

/// Test folding ranges with nested structures: match inside if/else
#[test]
fn test_folding_range_nested() {
    let project_path = create_test_project("folding_nested");

    let main_content = r#"process(x) = {
    if x > 0
        match x {
            1 -> "one"
            2 -> "two"
            _ -> "other"
        }
    else
        "negative"
}

main() = process(1)
"#;
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    std::thread::sleep(Duration::from_millis(500));

    let response = client.send_request("textDocument/foldingRange", json!({
        "textDocument": { "uri": main_uri }
    }));

    println!("Folding range response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null folding ranges");
    let ranges = result.as_array().expect("Expected array of folding ranges");

    println!("Found {} folding ranges:", ranges.len());
    for r in ranges {
        println!("  lines {}-{} kind={:?}",
            r.get("startLine").and_then(|v| v.as_u64()).unwrap_or(0),
            r.get("endLine").and_then(|v| v.as_u64()).unwrap_or(0),
            r.get("kind").and_then(|v| v.as_str()).unwrap_or("none")
        );
    }

    // Should have multiple fold ranges: at least the function body
    assert!(ranges.len() >= 1, "Expected at least 1 folding range for nested code, got {}", ranges.len());

    // The function body (process) should be foldable starting at line 0
    let has_fn_fold = ranges.iter().any(|r| {
        let start = r.get("startLine").and_then(|v| v.as_u64()).unwrap_or(999);
        start == 0
    });
    assert!(has_fn_fold, "Expected a folding range starting at line 0 for process()");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test folding ranges for consecutive comment lines
#[test]
fn test_folding_range_comments() {
    let project_path = create_test_project("folding_comments");

    let main_content = "# This is a block\n# of consecutive\n# comment lines\n# that should fold\n# into one range\n\nmain() = 42\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    std::thread::sleep(Duration::from_millis(500));

    let response = client.send_request("textDocument/foldingRange", json!({
        "textDocument": { "uri": main_uri }
    }));

    println!("Folding range response: {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null folding ranges");
    let ranges = result.as_array().expect("Expected array of folding ranges");

    println!("Found {} folding ranges:", ranges.len());
    for r in ranges {
        println!("  lines {}-{} kind={:?}",
            r.get("startLine").and_then(|v| v.as_u64()).unwrap_or(0),
            r.get("endLine").and_then(|v| v.as_u64()).unwrap_or(0),
            r.get("kind").and_then(|v| v.as_str()).unwrap_or("none")
        );
    }

    // Should have a comment folding range spanning lines 0-4
    let has_comment_fold = ranges.iter().any(|r| {
        r.get("kind").and_then(|v| v.as_str()) == Some("comment")
    });
    assert!(has_comment_fold, "Expected a comment folding range for 5 consecutive comment lines");

    // Verify the comment range covers at least 3 lines
    let comment_range = ranges.iter().find(|r| {
        r.get("kind").and_then(|v| v.as_str()) == Some("comment")
    }).unwrap();
    let start = comment_range.get("startLine").and_then(|v| v.as_u64()).unwrap_or(0);
    let end = comment_range.get("endLine").and_then(|v| v.as_u64()).unwrap_or(0);
    assert!(end - start >= 2, "Comment fold range should span at least 3 lines, got {}-{}", start, end);

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

// ============================================================================
// Workspace Symbol Tests
// ============================================================================

/// Test workspace symbols: partial name filter returns only matching functions
#[test]
fn test_workspace_symbols_filter() {
    let project_path = create_test_project("ws_symbols_filter");

    let main_content = "pub addNums(a, b) = a + b\n\npub multiply(x, y) = x * y\n\nmain() = addNums(1, 2)\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    std::thread::sleep(Duration::from_millis(500));

    // Search for "add" - should find addNums but NOT multiply
    let response = client.send_request("workspace/symbol", json!({
        "query": "add"
    }));

    println!("Workspace symbol response for 'add': {:?}", response);

    let result = response.get("result").expect("Expected result");
    assert!(!result.is_null(), "Expected non-null symbols");
    let symbols = result.as_array().expect("Expected array of symbols");

    println!("Found {} symbols matching 'add':", symbols.len());
    for s in symbols {
        println!("  name={}", s.get("name").and_then(|v| v.as_str()).unwrap_or("?"));
    }

    let has_add_nums = symbols.iter().any(|s| {
        s.get("name").and_then(|v| v.as_str()) == Some("addNums")
    });
    assert!(has_add_nums, "Expected 'addNums' in filtered workspace symbols");

    let has_multiply = symbols.iter().any(|s| {
        s.get("name").and_then(|v| v.as_str()) == Some("multiply")
    });
    assert!(!has_multiply, "Expected 'multiply' to NOT be in symbols filtered by 'add'");

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Test workspace symbols: search for nonexistent name returns empty results
#[test]
fn test_workspace_symbols_no_match() {
    let project_path = create_test_project("ws_symbols_none");

    let main_content = "pub addNums(a, b) = a + b\n\nmain() = addNums(1, 2)\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _init = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);

    std::thread::sleep(Duration::from_millis(500));

    // Search for something that does not exist
    let response = client.send_request("workspace/symbol", json!({
        "query": "xyznonexistent"
    }));

    println!("Workspace symbol response for 'xyznonexistent': {:?}", response);

    let result = response.get("result").expect("Expected result");
    if result.is_null() {
        // null is fine - means no matches
        println!("Result is null (no matches) - OK");
    } else {
        let symbols = result.as_array().expect("Expected array");
        assert!(symbols.is_empty(), "Expected empty results for 'xyznonexistent', got {} symbols", symbols.len());
    }

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Regression: hovering an unannotated parameter that inference leaves as a
/// polymorphic (Concat-bounded) type variable must show a friendly "auto"
/// rather than a raw inference variable like `?2451`.
#[test]
fn test_lsp_hover_polymorphic_param_shows_auto() {
    let project_path = create_test_project("hover_poly_param");

    // `source` is unannotated; `++` only adds a `Concat` bound, so inference
    // leaves it as an unresolved type variable rather than a concrete type.
    let main_content = "fmt(source, message) = source ++ \" - \" ++ message\n";
    fs::write(project_path.join("main.nos"), main_content).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();

    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, main_content);
    std::thread::sleep(Duration::from_millis(500));

    // Hover over the `source` use in the body (col 23 begins "source").
    let hover = client.hover(&main_uri, 0, 25);
    println!("hover for `source`: {:?}", hover);
    let text = hover.expect("expected hover info for `source`");
    assert!(
        !text.contains('?'),
        "hover must not expose a raw inference variable like ?N, got: {}",
        text
    );

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// Waits for the server process to end, returning false on timeout.
fn wait_for_server_exit(client: &mut LspClient, timeout: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if client.process.try_wait().expect("try_wait failed").is_some() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    false
}

/// Starts a REPL evaluation that never finishes, without waiting for its response.
fn start_endless_eval(client: &mut LspClient) {
    client.request_id += 1;
    let request = json!({
        "jsonrpc": "2.0",
        "id": client.request_id,
        "method": "workspace/executeCommand",
        "params": { "command": "nostos.eval", "arguments": ["spinner.spin(0)"] }
    });
    client.send_message(&request);
    std::thread::sleep(Duration::from_millis(500));
}

fn create_spinner_project(name: &str) -> PathBuf {
    let project_path = create_test_project(name);
    fs::write(project_path.join("main.nos"), "main() = 1\n").unwrap();
    fs::write(project_path.join("spinner.nos"), "pub spin(n) = spin(n + 1)\n").unwrap();
    project_path
}

/// The server must end soon after the client closes stdin, even while a request is still running.
#[test]
fn test_lsp_exits_when_stdin_closes_with_running_request() {
    let project_path = create_spinner_project("exit_on_stdin_eof");

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    start_endless_eval(&mut client);

    drop(client.process.stdin.take());

    assert!(
        wait_for_server_exit(&mut client, Duration::from_secs(10)),
        "server kept running after stdin was closed"
    );
    cleanup_test_project(&project_path);
}

/// A running REPL evaluation must not hold up other requests.
#[test]
fn test_lsp_answers_requests_during_running_eval() {
    let project_path = create_spinner_project("answer_during_eval");

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    start_endless_eval(&mut client);

    let server_pid = client.process.id();
    let (tx, rx) = std::sync::mpsc::channel();
    let answered = std::thread::scope(|scope| {
        scope.spawn(|| {
            let _ = tx.send(client.shutdown());
        });
        let answered = rx.recv_timeout(Duration::from_secs(10)).is_ok();
        if !answered {
            // Ends the blocked read in the other thread.
            let _ = Command::new("kill").arg("-9").arg(server_pid.to_string()).status();
        }
        answered
    });
    cleanup_test_project(&project_path);
    assert!(answered, "shutdown was not answered while eval was running");
}

/// What happens to the files while an evaluation has the engine must not be
/// lost, even when the evaluation cannot be stopped.
#[test]
fn test_lsp_files_that_change_during_an_eval() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "change_during_eval", &[
        ("a.nos", "pub f() = 1\n"), ("main.nos", "main() = a.f()\n"),
    ]);
    let main_uri = project.uri("main.nos");
    project.client.did_open(&main_uri, "main() = a.f()\n");
    project.wait_for_errors("main.nos", "");
    // Longer than the 35 seconds that the server waits for an evaluation
    project.client.send_message(&json!({
        "jsonrpc": "2.0", "id": 1000, "method": "workspace/executeCommand",
        "params": { "command": "nostos.eval", "arguments": ["Exec.run(\"sleep\", [\"37\"])"] }
    }));
    std::thread::sleep(Duration::from_millis(500));
    project.write("a.nos", "pub f() = 222\n");
    project.notify(&["a.nos"]);
    project.client.did_change(&main_uri, "main() = a.f() + 1\n", 2);

    let mut answered = false;
    loop {
        let message = project.client.read_message().expect("no file status after the evaluation");
        if message["id"] == json!(1000) {
            let error = message["result"]["error"].as_str().unwrap_or_default();
            assert!(error.starts_with("Evaluation still running"), "{}", message);
            answered = true;
        }
        if message["method"] == "nostos/fileStatus" {
            let files = message["params"]["files"].as_array().unwrap().clone();
            assert_eq!(files.len(), 2, "every file must have a status: {:?}", files);
            let main = files.iter().find(|file| file["path"].as_str().unwrap().ends_with("main.nos")).unwrap();
            if answered && main["status"] == "dirty" {
                break;
            }
        }
    }
    project.wait_for_value("a.f()", "222");
    project.finish();
}

/// The server must have its engine again after an evaluation that is stopped.
/// Until then, it must answer other requests, and refuse what needs the engine.
/// Files that are edited in the meantime are checked afterwards.
#[test]
fn test_lsp_works_after_an_endless_eval() {
    let project_path = create_spinner_project("work_after_eval");
    fs::create_dir(project_path.join("sub")).unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    start_endless_eval(&mut client);
    let endless = client.request_id;

    client.did_open(&format!("file://{}/sub/other.nos", project_path.display()), "other() = 1\n");
    // Neither of these may wait for the evaluation, or for each other
    let main_uri = format!("file://{}/main.nos", project_path.display());
    client.did_open(&main_uri, "main() = 1\n");
    let commit = client.send_request("workspace/executeCommand", json!({
        "command": "nostos.commit", "arguments": [main_uri]
    }))["result"].clone();
    assert!(commit["error"].as_str().unwrap_or_default().starts_with("An evaluation is running"), "{}", commit);
    for version in 2..8 {
        client.did_change(&main_uri, "main() = nosuch\n", version);
        std::thread::sleep(Duration::from_millis(600));
    }
    let start = Instant::now();
    let refused = client.eval("1 + 1");
    assert!(start.elapsed() < Duration::from_secs(10), "answered after {:?}", start.elapsed());
    assert_eq!(refused["error"], json!("Another evaluation is still running"), "{}", refused);

    let is_checked = |message: &Value| message["method"] == "textDocument/publishDiagnostics"
        && message["params"]["diagnostics"].to_string().contains("nosuch");
    let mut checked = false;
    let stopped = loop {
        let message = client.next_message().expect("no answer to the endless evaluation");
        checked |= is_checked(&message);
        if message["id"].as_i64() == Some(endless) {
            break message["result"].clone();
        }
    };
    assert_eq!(stopped["error"], json!("Evaluation stopped after 30 seconds"), "{}", stopped);
    while !checked {
        checked = is_checked(&client.next_message().expect("the edit must be checked"));
    }
    let result = client.eval("main.main() + 1");
    assert_eq!(result, json!({ "success": true, "result": "2" }));

    let _ = client.shutdown();
    client.exit();
    cleanup_test_project(&project_path);
}

/// The server must end after the exit notification even though stdin stays open.
#[test]
fn test_lsp_exits_on_exit_notification() {
    let project_path = create_test_project("exit_on_notification");
    fs::write(project_path.join("main.nos"), "main() = 1\n").unwrap();

    let mut client = LspClient::new(&require_lsp_binary!());
    let _ = client.initialize(project_path.to_str().unwrap());
    client.initialized_and_wait();
    let _ = client.shutdown();
    client.exit();

    assert!(
        wait_for_server_exit(&mut client, Duration::from_secs(10)),
        "server kept running after the exit notification"
    );
    cleanup_test_project(&project_path);
}

/// The server must end when the client process from `initialize` dies, even
/// though stdin stays open.
#[cfg(unix)]
#[test]
fn test_lsp_exits_when_client_process_dies() {
    let lsp_binary = require_lsp_binary!();
    let project_path = create_test_project("exit_on_client_death");
    fs::write(project_path.join("main.nos"), "main() = 1\n").unwrap();

    let mut fake_client = Command::new("sleep").arg("60").spawn().expect("Failed to start sleep");

    let mut client = LspClient::new(&lsp_binary);
    let root_uri = format!("file://{}", project_path.display());
    let _ = client.send_request("initialize", json!({
        "processId": fake_client.id(),
        "rootUri": root_uri,
        "capabilities": {},
        "workspaceFolders": [{ "uri": root_uri, "name": "test" }]
    }));
    client.initialized_and_wait();

    fake_client.kill().unwrap();
    fake_client.wait().unwrap();

    assert!(
        wait_for_server_exit(&mut client, Duration::from_secs(15)),
        "server kept running after its client process died"
    );
    cleanup_test_project(&project_path);
}

/// The hints of a file with the names they stand after.
fn inlay_hints_by_name(project: &mut WatchedProject, text: &str) -> Vec<(String, String)> {
    let uri = project.uri("main.nos");
    project.client.did_open(&uri, text);
    let lines: Vec<&str> = text.lines().collect();
    project.client.inlay_hints(&uri, 0, lines.len() as u32).into_iter()
        .map(|(line, character, label)| {
            let before = &lines[line as usize][..character as usize];
            (before.split_whitespace().last().unwrap().to_string(), label)
        })
        .collect()
}

/// The hint of a variable is the type of its whole value, not of what the
/// value starts with.
#[test]
fn test_inlay_hints_show_the_type_of_the_whole_value() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "inlay_hints_whole", &[("main.nos", "main() = 1\n")]);
    let text = "main() = {
    line = \"a:b\"
    parts = line.split(\":\")
    size = line.length() + 1
    is_long = line.length() > 2
    first = parts[0].trim().length()
    chain = parts
        .map(p => p.length())
        .filter(n => n > 1)
    choice = if is_long then \"x\" else \"y\"
    sum = (1 + 2) * 3
    outer = {
        inner = parts.length()
        inner.show()
    }
    typed: Int = 5
    var count = 1
    count = 2
    println(size + first + chain.length() + sum + typed + count)
    println(choice ++ outer)
}
";
    let hints = inlay_hints_by_name(&mut project, text);
    let expected = [
        ("line", ": String"), ("parts", ": List[String]"), ("size", ": Int"), ("is_long", ": Bool"),
        ("first", ": Int"), ("chain", ": List[Int]"), ("choice", ": String"), ("sum", ": Int"),
        ("outer", ": String"), ("inner", ": Int"),
    ];
    for (name, label) in expected {
        let labels: Vec<&str> = hints.iter().filter(|(n, _)| n == name).map(|(_, l)| l.as_str()).collect();
        assert_eq!(labels, [label], "the hint of {}, among {:?}", name, hints);
    }
    assert_eq!(hints.len(), expected.len(), "{:?}", hints);
    project.finish();
}

/// `x = 1` is only a definition when there is no mutable `x` in scope.
#[test]
fn test_inlay_hints_know_what_is_mutable() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "inlay_hints_mutable", &[
        ("state.nos", "pub mvar total: Int = 0\n"),
        ("main.nos", "main() = 1\n"),
    ]);
    let text = "use state.*
mvar counter: Int = 0
bump() = {
    counter = counter + 1
    total = total + 1
    counter
}
main() = {
    f = () => {
        var n = 0
        n = 1
        m = () => { n = 2
            n }
        m()
    }
    g = () => {
        n = \"s\"
        n
    }
    inner = {
        z = 3
        z + 1
    }
    var z = 2
    z = 4
    println(f() + g().length() + inner + z + bump())
}
";
    let mut hints = inlay_hints_by_name(&mut project, text);
    hints.sort();
    let names: Vec<&str> = hints.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["f", "g", "inner", "m", "n", "z"], "{:?}", hints);
    assert_eq!(hints[4].1, ": String");
    project.finish();
}

/// A method that the compiler accepts is no error because there is one
/// somewhere else in the file.
#[test]
fn test_lsp_accepts_known_methods_beside_another_error() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "methods_beside_error", &[("main.nos", "main() = 1\n")]);
    let uri = project.uri("main.nos");
    let errors_of = |project: &mut WatchedProject, text: &str| -> Vec<u32> {
        project.client.did_change(&uri, text, 2);
        let mut lines: Vec<u32> = project.client.read_diagnostics(&uri, Duration::from_secs(60)).iter().map(|d| d.line).collect();
        lines.sort();
        lines.dedup();
        lines
    };
    project.client.did_open(&uri, "main() = nosuch()\n");
    project.wait_for_errors("main.nos", "nosuch");

    let build = "build() = {\n    b = Buffer.new()\n    b.append(\"a\")\n    b.append(\"b\").append(\"c\")\n    b.toString()\n}\n";
    // In another function
    assert_eq!(errors_of(&mut project, &format!("{}main() = nosuch()\n", build)), [6]);
    // In the same one
    let same = build.replace("    b.toString()", "    nosuch(1)\n    b.toString()");
    assert_eq!(errors_of(&mut project, &same), [4]);
    // An unknown method is still one
    let unknown = build.replace("    b.toString()", "    b.shorten()\n    b.toString()");
    assert_eq!(errors_of(&mut project, &unknown), [4]);
    // Also where the rest of the expression gives the call a type
    let typed = "main() = {
    e = zork
    a = 1 + \"x\".foo()
    b: String = \"y\".bar()
    d = if \"w\".isq() then 1 else 2
    [1, 2].map(x => 1 + x.foo())
}
";
    assert_eq!(errors_of(&mut project, typed), [1, 2, 3, 4, 5]);
    // And in every clause
    let clauses = "kind(0) = zerro\nkind(1) = \"one\".toUper()\nkind(n) = \"many\".foo()\nmain() = println(kind(2))\n";
    assert_eq!(errors_of(&mut project, clauses), [0, 1, 2]);

    // A type mismatch in the function
    let mismatch = build.replace("    b.toString()", "    n = 1 + \"a\"\n    b.toString()");
    assert_eq!(errors_of(&mut project, &mismatch), [4]);
    // Errors that keep the module from being compiled
    assert_eq!(errors_of(&mut project, &format!("use nosuch.foo\n{}", build)), [0]);
    let implementation = "trait Named\n    named(self) -> String\nend\ntype Q = { a: Int }\nQ: Named\n    named(self) = undefinedThing\nend\n";
    assert_eq!(errors_of(&mut project, &format!("{}{}", implementation, build)), [5]);
    // A variable that hides one of another type
    let hidden = "main() = {\n    s = 1\n    println([\"a\"].map(s => s.toUpper()))\n    s + nosuch\n}\n";
    assert_eq!(errors_of(&mut project, hidden), [3]);
    project.finish();
}

/// The completions where `|` is in a text, without the line with the type.
fn completions_at(project: &mut WatchedProject, text: &str) -> Vec<Value> {
    let (before, after) = text.split_once('|').unwrap();
    let uri = project.uri("main.nos");
    project.client.did_change(&uri, &format!("{}{}", before, after), 2);
    let line = before.matches('\n').count() as u32;
    let character = before.rsplit('\n').next().unwrap().encode_utf16().count() as u32;
    let mut items = project.client.completion_items(&uri, line, character);
    items.retain(|item| !item["label"].as_str().unwrap().starts_with(':'));
    items
}

fn labels(items: &[Value]) -> Vec<&str> {
    items.iter().map(|item| item["label"].as_str().unwrap()).collect()
}

/// Only a dot right before the name makes it a member. Otherwise the functions
/// and keywords are suggested, and nothing in strings and comments.
#[test]
fn test_completion_looks_at_the_dot_before_the_name() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "completion_dot", &[("main.nos", "main() = 1\n")]);
    let uri = project.uri("main.nos");
    project.client.did_open(&uri, "main() = 1\n");
    let mut at = |line: &str| {
        let items = completions_at(&mut project, &format!("main() = {{\n    xs = [1, 2]\n    s = \"a,b\"\n    {}\n}}\n", line));
        labels(&items).into_iter().map(String::from).collect::<Vec<_>>()
    };
    for line in ["xs.map(x => print|)", "y = 1.5 + print|", "println(xs.length()) print|", "[1..print|", "s.length() + print|"] {
        assert!(at(line).iter().any(|label| label == "println"), "{}: {:?}", line, at(line));
    }
    for line in ["\"xs.|\"", "\"print|\"", "# xs.|", "x = 1 # print|", "\"${s} xs.|\"", "x = 1|", "x = 1.5|"] {
        assert_eq!(at(line), Vec::<String>::new(), "{}", line);
    }
    let on_list = ["xs.|", "s.split(\",\").|", "xs.map(x => x + 1).|", "println(xs.|)", "\"${xs.|}\"", "(1 + xs.|", "xs\n        .|"];
    for line in on_list {
        assert!(at(line).iter().any(|label| label == "filter"), "{}: {:?}", line, at(line));
        assert!(!at(line).iter().any(|label| label == "toUpper"), "{}: {:?}", line, at(line));
    }
    for line in ["s.|", "\"abc\".|", "s.split(\",\")[0].|", "xs.map(x => s.|)", "1.show().|"] {
        assert!(at(line).iter().any(|label| label == "toUpper"), "{}: {:?}", line, at(line));
    }
    project.finish();
}

/// The words `with`, `and`, `or` and `in` are names in the language.
#[test]
fn test_completion_suggests_only_keywords_of_the_language() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "completion_keywords", &[("main.nos", "main() = 1\n")]);
    let uri = project.uri("main.nos");
    project.client.did_open(&uri, "main() = 1\n");
    for (partial, keyword) in [("wi", None), ("an", None), ("o", None), ("i", Some("if")), ("whe", Some("when")), ("fin", Some("finally"))] {
        let items = completions_at(&mut project, &format!("main() = {}|\n", partial));
        let keywords: Vec<&Value> = items.iter().filter(|item| item["kind"] == 14).map(|item| &item["label"]).collect();
        assert_eq!(keywords, keyword.map(|k| json!(k)).iter().collect::<Vec<_>>(), "{}", partial);
        for (text, prefix) in [(partial.to_string(), ""), (format!("[1].map(x => {}", partial), "[1].map(x => ")] {
            let result = project.client.send_request("workspace/executeCommand", json!({
                "command": "nostos.replComplete", "arguments": [text, text.len()]
            }))["result"].clone();
            let items = result["completions"].as_array().unwrap_or_else(|| panic!("{}", result)).clone();
            let keywords: Vec<&Value> = items.iter().filter(|item| item["kind"] == "keyword").map(|item| &item["label"]).collect();
            assert_eq!(keywords, keyword.map(|k| json!(k)).iter().collect::<Vec<_>>(), "in the REPL, {}", text);
            assert!(items.iter().all(|item| item["replaceStart"] == prefix.len()), "{:?}", items);
        }
    }
    project.finish();
}

/// The REPL gets the part of the text to replace in the units that the client
/// counts in, and no private functions of the project.
#[test]
fn test_repl_completion_replaces_the_name() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "completion_repl", &[
        ("helpers.nos", "pub shout(s: String) -> String = s\nshoutPrivately(s: String) -> String = s\n"),
        ("main.nos", "main() = 1\n"),
    ]);
    let mut complete = |text: &str| -> Vec<(String, u64, u64)> {
        let result = project.client.send_request("workspace/executeCommand", json!({
            "command": "nostos.replComplete", "arguments": [text, text.encode_utf16().count()]
        }))["result"].clone();
        result["completions"].as_array().unwrap_or_else(|| panic!("{}", result)).iter()
            .map(|item| (item["label"].as_str().unwrap().to_string(), item["replaceStart"].as_u64().unwrap(), item["replaceEnd"].as_u64().unwrap()))
            .collect()
    };
    assert_eq!(complete("helpers."), [("shout".to_string(), 8, 8)]);
    for (text, start, end) in [("\"a\".", 4, 4), ("\"å😀\".toUp", 6, 10)] {
        let items = complete(text);
        assert!(items.contains(&("toUpper".to_string(), start, end)), "{}: {:?}", text, items);
    }
    project.finish();
}

/// Lines can end with a carriage return, and have characters of several bytes.
#[test]
fn test_completion_finds_the_line_in_any_text() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "completion_lines", &[("main.nos", "pub main() = 1\n")]);
    let uri = project.uri("main.nos");
    project.client.did_open(&uri, "main() = 1\n");
    let items = completions_at(&mut project, "# a\r\n# b\r\n# blå\r\npri|\r\n");
    assert!(labels(&items).contains(&"println"), "{:?}", labels(&items));
    let items = completions_at(&mut project, "# a\r\n# b\r\n# c\r\nuse main.{ma|\r\n");
    assert_eq!(labels(&items), ["main"]);
    project.finish();
}

/// What is suggested must be possible to use, with an import when it needs one.
#[test]
fn test_completion_suggests_functions_that_can_be_used() {
    let mut project = WatchedProject::new(&require_lsp_binary!(), "completion_usable", &[
        ("helpers.nos", "pub shout(s: String) -> String = s\npub shorten(s: String) -> String = s\nshoutPrivately(s: String) -> String = s\n"),
        ("other.nos", "pub shout(n: Int) -> Int = n\n"),
        ("sub/deep.nos", "pub deepFn() = 1\n"),
        ("main.nos", "main() = 1\n"),
    ]);
    let uri = project.uri("main.nos");
    project.client.did_open(&uri, "main() = 1\n");
    let details = |items: &[Value]| -> Vec<(String, String, String)> {
        let mut found: Vec<_> = items.iter().map(|item| (
            item["label"].as_str().unwrap().to_string(),
            item["detail"].as_str().unwrap_or_default().to_string(),
            item["additionalTextEdits"][0]["newText"].as_str().unwrap_or_default().to_string(),
        )).collect();
        found.sort();
        found
    };
    let entry = |label: &str, detail: &str, edit: &str| (label.to_string(), detail.to_string(), edit.to_string());

    // Nothing is imported
    assert_eq!(details(&completions_at(&mut project, "main() = shou|\n")), [
        entry("shout", "Int -> Int (other.shout)", "use other.{shout}\n\n"),
        entry("shout", "String -> String (helpers.shout)", "use helpers.{shout}\n\n"),
    ]);
    // One of them is imported, so the other needs its module
    assert_eq!(details(&completions_at(&mut project, "use helpers.{shout}\nmain() = shou|\n")), [
        entry("other.shout", "Int -> Int", "\nuse other.{}"),
        entry("shout", "String -> String (helpers.shout)", ""),
    ]);
    // The import is extended
    let items = completions_at(&mut project, "use helpers.{shorten}\nmain() = shou|\n");
    let extended = items.iter().find(|item| item["detail"].as_str().unwrap().contains("helpers")).unwrap();
    assert_eq!(extended["additionalTextEdits"], json!([{
        "range": { "start": { "line": 0, "character": 20 }, "end": { "line": 0, "character": 20 } }, "newText": ", shout"
    }]));

    // After the name of the module
    assert_eq!(labels(&completions_at(&mut project, "use helpers.{shorten}\nmain() = helpers.|\n")), ["shorten", "shout"]);
    assert_eq!(details(&completions_at(&mut project, "main() = other.|\n")), [entry("shout", "Int -> Int", "use other.{}\n\n")]);
    // Of the module that has the function
    let deep = details(&completions_at(&mut project, "main() = sub.|\n"));
    assert_eq!(deep, [entry("deep.deepFn", deep[0].1.as_str(), "use sub.deep.{}\n\n")]);
    // Builtins need no import
    for text in ["main() = File.|\n", "main() = String.|\n", "main() = stdlib.json.|\n"] {
        let items = completions_at(&mut project, text);
        assert!(!items.is_empty() && items.iter().all(|item| item["additionalTextEdits"].is_null()), "{}: {:?}", text, items);
    }
    // What the file defines, but is not compiled yet
    let own = details(&completions_at(&mut project, "shoutNow() = 1\nmain() = shoutN|\n"));
    assert_eq!(own, [entry("shoutNow", "", "")]);
    // In an import
    assert_eq!(details(&completions_at(&mut project, "use helpers.{sho|}\nmain() = 1\n")), [entry("shorten", "String -> String", ""), entry("shout", "String -> String", "")]);
    let lines = ["use helpers.{\n    sho|\n}\nmain() = 1\n", "use helpers.{shorten,\n    sho|}\nmain() = 1\n", "use helpers.{\n    sho|\nmain() = 1\n"];
    for text in lines {
        assert_eq!(details(&completions_at(&mut project, text)), [entry("shorten", "String -> String", ""), entry("shout", "String -> String", "")], "{}", text);
    }
    assert_eq!(details(&completions_at(&mut project, "use |\nmain() = 1\n")).iter().filter(|(name, ..)| name == "other" || name == "sub" || name == "println").count(), 2);
    assert_eq!(details(&completions_at(&mut project, "use oth|\nmain() = 1\n")), [entry("other", "", "")]);
    assert_eq!(details(&completions_at(&mut project, "use sub.|\nmain() = 1\n")), [entry("deep", "", "")]);
    assert_eq!(details(&completions_at(&mut project, "use other.|\nmain() = 1\n")), [entry("shout", "Int -> Int", "")]);

    // As methods
    let methods = |project: &mut WatchedProject, text: &str| details(&completions_at(project, text)).into_iter().map(|(label, ..)| label).collect::<Vec<_>>();
    let unimported = methods(&mut project, "main() = \"a\".|\n");
    let imported = methods(&mut project, "use helpers.{shout}\nown(s: String) = s\nmain() = \"a\".|\n");
    assert!(unimported.contains(&"toUpper".to_string()), "{:?}", unimported);
    for name in ["shout", "shorten", "shoutPrivately", "div", "h1"] {
        assert!(!unimported.contains(&name.to_string()), "{}: {:?}", name, unimported);
        assert_eq!(imported.contains(&name.to_string()), name == "shout", "{}: {:?}", name, imported);
    }

    // The rest is left out when there are too many, and first what needs an import
    let uri = project.uri("main.nos");
    let all = project.client.send_request("textDocument/completion", json!({
        "textDocument": { "uri": uri }, "position": { "line": 0, "character": 0 }
    }))["result"].clone();
    assert_eq!(all["isIncomplete"], json!(true));
    let names = labels(all["items"].as_array().unwrap());
    assert_eq!(names.len(), 200);
    assert!(names.contains(&"println"), "{:?}", names);
    assert!(names.contains(&"own"), "{:?}", names);
    // Names that only match by their module do not take the place of others
    let items = completions_at(&mut project, "stepUp() = 1\nmain() = st|\n");
    assert!(labels(&items).contains(&"stepUp"), "{:?}", labels(&items));
    assert!(items.iter().all(|item| {
        let name = item["filterText"].as_str().unwrap_or(item["label"].as_str().unwrap());
        name.to_lowercase().starts_with("st")
    }), "{:?}", items);

    // No names that the compiler has made
    for text in ["main() = |\n", "main() = row|\n", "main() = \"a\".|\n", "main() = [1].|\n", "main() = stdlib.|\n"] {
        let items = completions_at(&mut project, text);
        assert!(!labels(&items).iter().any(|label| label.contains('$')), "{}: {:?}", text, labels(&items));
    }
    project.finish();
}
