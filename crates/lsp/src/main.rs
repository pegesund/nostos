#![allow(
    clippy::collapsible_if,
    clippy::collapsible_else_if,
    clippy::needless_borrow,
    clippy::redundant_closure,
    clippy::unnecessary_map_or,
    clippy::type_complexity,
    clippy::ptr_arg,
    clippy::needless_lifetimes,
    clippy::needless_borrows_for_generic_args,
    clippy::clone_on_copy,
    clippy::collapsible_match,
    clippy::redundant_pattern_matching,
    clippy::manual_strip,
    clippy::match_result_ok,
    clippy::manual_pattern_char_comparison,
    clippy::writeln_empty_string,
    dead_code
)]

use tower_lsp_server::{LspService, Server};

mod lifecycle;
mod server;

mod calls;
mod position;
mod references;
mod rename;
mod symbols;

/// What the parser and the compiler need for deeply nested code, also without
/// optimisations.
const STACK_SIZE: usize = 16 * 1024 * 1024;

fn main() {
    tokio::runtime::Builder::new_multi_thread()
        .thread_stack_size(STACK_SIZE)
        .enable_all()
        .build()
        .expect("the runtime can be started")
        .block_on(run())
}

async fn run() {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info")
    )
    .target(env_logger::Target::Stderr)
    .init();

    // Set up panic handler
    std::panic::set_hook(Box::new(|panic_info| {
        log::error!("LSP PANIC: {}", panic_info);
    }));

    log::info!("Starting Nostos LSP server... PID={}", std::process::id());

    let input_ended = lifecycle::InputEnded::default();
    let stdin = lifecycle::EofSignalReader::new(tokio::io::stdin(), input_ended.clone());
    let stdout = tokio::io::stdout();

    let (service, socket) = LspService::new(server::NostosLanguageServer::new);
    let service = lifecycle::ExitWatch::new(service, input_ended.clone());

    // Run on its own task so a handler that blocks its thread cannot stall the exit timer.
    let server = tokio::spawn(Server::new(stdin, stdout, socket).serve(service));

    tokio::select! {
        _ = server => {
            log::info!("LSP server stopped");
        }
        _ = async {
            input_ended.wait().await;
            tokio::time::sleep(lifecycle::EXIT_GRACE).await;
        } => {
            log::info!("Requests still pending {:?} after input ended, exiting", lifecycle::EXIT_GRACE);
        }
    }

    // Dropping the runtime would wait for blocking tasks that may never finish.
    std::process::exit(0);
}
