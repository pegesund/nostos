//! Makes sure the server process ends when its client is gone.
//!
//! `Server::serve` only returns once every in-flight request has finished, and
//! dropping the tokio runtime waits for blocking tasks. A request stuck waiting
//! on a vanished client, or a long compilation, would otherwise keep the
//! process alive forever. Instead, once input has ended (stdin EOF or the
//! `exit` notification), the server gets a short grace period and is then
//! terminated. The client process named in `initialize` is also watched, as the
//! LSP specification asks.

use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use log::info;
use tokio::io::{AsyncRead, ReadBuf};
use tokio::sync::Notify;
use tower_lsp_server::jsonrpc::Request;
use tower_service::Service;

/// Time pending requests get to finish after input has ended.
pub const EXIT_GRACE: Duration = Duration::from_secs(2);

const CLIENT_POLL_INTERVAL: Duration = Duration::from_secs(3);

/// Fires once when the client will send no more messages.
#[derive(Clone, Default)]
pub struct InputEnded(Arc<Notify>);

impl InputEnded {
    fn signal(&self) {
        self.0.notify_one();
    }

    pub async fn wait(&self) {
        self.0.notified().await;
    }
}

/// Reader that signals [`InputEnded`] on end of file or a read error.
pub struct EofSignalReader<R> {
    inner: R,
    ended: InputEnded,
}

impl<R> EofSignalReader<R> {
    pub fn new(inner: R, ended: InputEnded) -> Self {
        Self { inner, ended }
    }
}

impl<R: AsyncRead + Unpin> AsyncRead for EofSignalReader<R> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let filled_before = buf.filled().len();
        let had_room = buf.remaining() > 0;
        let result = Pin::new(&mut self.inner).poll_read(cx, buf);
        match &result {
            Poll::Ready(Ok(())) if had_room && buf.filled().len() == filled_before => {
                info!("stdin closed by client");
                self.ended.signal();
            }
            Poll::Ready(Err(e)) => {
                info!("stdin read failed: {}", e);
                self.ended.signal();
            }
            _ => {}
        }
        result
    }
}

/// Service wrapper that signals [`InputEnded`] when the `exit` notification arrives.
pub struct ExitWatch<S> {
    inner: S,
    ended: InputEnded,
}

impl<S> ExitWatch<S> {
    pub fn new(inner: S, ended: InputEnded) -> Self {
        Self { inner, ended }
    }
}

impl<S: Service<Request>> Service<Request> for ExitWatch<S> {
    type Response = S::Response;
    type Error = S::Error;
    type Future = S::Future;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, req: Request) -> Self::Future {
        if req.method() == "exit" {
            info!("exit notification received");
            self.ended.signal();
        }
        self.inner.call(req)
    }
}

/// Terminates the server when the client process `pid` no longer exists.
pub fn watch_client_process(pid: u32) {
    if !process_alive(pid) {
        return;
    }
    info!("Watching client process {}", pid);
    let spawned = std::thread::Builder::new()
        .name("client-watch".into())
        .spawn(move || loop {
            std::thread::sleep(CLIENT_POLL_INTERVAL);
            if !process_alive(pid) {
                info!("Client process {} is gone, exiting", pid);
                std::process::exit(0);
            }
        });
    if let Err(e) = spawned {
        log::warn!("Could not start client process watch: {}", e);
    }
}

#[cfg(unix)]
fn process_alive(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return true;
    };
    // Signal 0 only checks existence; EPERM means it exists but belongs to someone else.
    let status = unsafe { libc::kill(pid, 0) };
    status == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(not(unix))]
fn process_alive(_pid: u32) -> bool {
    true
}
