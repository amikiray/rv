use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::{Arc, Mutex, mpsc};
use std::task::{Context, Poll};
use std::thread;
use std::time::{Duration, Instant};

use rv_core::{ConnectRequest, EncryptionMode};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader, ReadBuf};
use tokio::net::TcpStream;
use tokio::sync::watch;
use tokio::time::timeout;

use crate::SessionError;
use crate::apple::{self, MiscStatus};
use crate::clipboard::{ClipboardState, InboundCut};
use crate::codec::{DecoderState, RectOutcome, decode_rect};
use crate::compositor::Framebuffer;
use crate::encodings::encodings_for;
use crate::rfb::{self, Encoding, Rect};
use crate::vencrypt::{self, RfbTransport, VencryptAuth};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const TCP_KEEPALIVE_TIME: Duration = Duration::from_secs(30);
const TCP_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
const TCP_KEEPALIVE_RETRIES: u32 = 3;
/// Shortest interval between incremental update requests once the previous
/// one has been answered.
const REFRESH_EVERY: Duration = Duration::from_millis(16);
/// Fallback keepalive when a server drops an in-flight update request (for
/// example across macOS lock screen or display wake).
const REFRESH_KEEPALIVE: Duration = Duration::from_secs(2);
/// Maximum idle gap allowed while reading the body of an in-progress server
/// message after its type byte has arrived.
const MESSAGE_READ_TIMEOUT: Duration = Duration::from_secs(15);
/// If user input produces no framebuffer update within this window, escalate
/// from incremental keepalives to a full non-incremental refresh.
const INPUT_STALL_THRESHOLD: Duration = Duration::from_secs(2);
/// How long an idle session may receive zero framebuffer updates before sending
/// a 1×1 non-incremental liveness probe (RFC 6143 §7.5.3).
const IDLE_PROBE_INTERVAL: Duration = Duration::from_secs(30);
/// Maximum wait for a server to answer a non-incremental refresh or probe
/// before declaring the stream stalled.
const PROBE_TIMEOUT: Duration = Duration::from_secs(15);
/// Upper bound on flushing final key-ups / TLS `close_notify` during shutdown.
const CLOSE_DRAIN_TIMEOUT: Duration = Duration::from_millis(250);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(500);
/// Flush queued input commands at least this often during a large
/// `FramebufferUpdate` so key-ups never wait behind hundreds of rectangles.
const INPUT_DRAIN_RECT_STRIDE: u16 = 16;

#[derive(Debug, Clone, Copy)]
pub(crate) struct SessionTimeouts {
    pub(crate) refresh_every: Duration,
    pub(crate) refresh_keepalive: Duration,
    pub(crate) message_read_timeout: Duration,
    pub(crate) input_stall_threshold: Duration,
    pub(crate) idle_probe_interval: Duration,
    pub(crate) probe_timeout: Duration,
}

impl SessionTimeouts {
    const DEFAULT: Self = Self {
        refresh_every: REFRESH_EVERY,
        refresh_keepalive: REFRESH_KEEPALIVE,
        message_read_timeout: MESSAGE_READ_TIMEOUT,
        input_stall_threshold: INPUT_STALL_THRESHOLD,
        idle_probe_interval: IDLE_PROBE_INTERVAL,
        probe_timeout: PROBE_TIMEOUT,
    };
}

#[derive(Debug, Clone)]
pub enum SessionEvent {
    Status(String),
    RemoteApple,
    Connected { width: u16, height: u16 },
    FrameReady { generation: u64 },
    Clipboard(String),
    Bell,
    Error(String),
    Disconnected,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionCommand {
    Pointer { x: u16, y: u16, buttons: u8 },
    Key { keysym: u32, down: bool },
    CopyText(String),
    Refresh,
    Close,
}

pub struct SessionHandle {
    pub framebuffer: Arc<Mutex<Framebuffer>>,
    cmd_tx: tokio::sync::mpsc::UnboundedSender<SessionCommand>,
    close_tx: watch::Sender<bool>,
    event_rx: Mutex<mpsc::Receiver<SessionEvent>>,
    thread: Option<thread::JoinHandle<()>>,
}

/// In-memory peer for UI tests; no socket or worker thread is created.
#[cfg(feature = "test-support")]
pub struct SessionTestPeer {
    pub commands: tokio::sync::mpsc::UnboundedReceiver<SessionCommand>,
    pub events: mpsc::Sender<SessionEvent>,
}

impl SessionHandle {
    #[cfg(feature = "test-support")]
    pub fn test_pair() -> (Self, SessionTestPeer) {
        let (cmd_tx, commands) = tokio::sync::mpsc::unbounded_channel();
        let (close_tx, _close_rx) = watch::channel(false);
        let (events, event_rx) = mpsc::channel();
        (
            Self {
                framebuffer: Arc::new(Mutex::new(Framebuffer::default())),
                cmd_tx,
                close_tx,
                event_rx: Mutex::new(event_rx),
                thread: None,
            },
            SessionTestPeer { commands, events },
        )
    }

    pub fn spawn(request: ConnectRequest) -> Self {
        Self::spawn_with_timeouts(request, SessionTimeouts::DEFAULT)
    }

    pub(crate) fn spawn_with_timeouts(request: ConnectRequest, timeouts: SessionTimeouts) -> Self {
        let framebuffer = Arc::new(Mutex::new(Framebuffer::default()));
        let (cmd_tx, cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let (close_tx, close_rx) = watch::channel(false);
        let (event_tx, event_rx) = mpsc::channel();
        let fb = framebuffer.clone();
        let thread = thread::Builder::new()
            .name("rv-vnc".into())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                    .expect("tokio runtime");
                rt.block_on(run(request, fb, cmd_rx, close_rx, event_tx, timeouts));
            })
            .expect("spawn vnc thread");
        Self {
            framebuffer,
            cmd_tx,
            close_tx,
            event_rx: Mutex::new(event_rx),
            thread: Some(thread),
        }
    }

    pub fn send(&self, cmd: SessionCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn try_recv(&self) -> Option<SessionEvent> {
        self.event_rx.lock().ok()?.try_recv().ok()
    }

    /// Events since the last call.
    ///
    /// Frame notifications are collapsed to the newest generation (see
    /// [`coalesce_frames`]): pixels live in `framebuffer`, so one notification
    /// per drain is all a renderer needs, no matter how many rectangles the
    /// server sent.
    pub fn drain(&self) -> Vec<SessionEvent> {
        let mut out = Vec::new();
        while let Some(e) = self.try_recv() {
            out.push(e);
        }
        coalesce_frames(&mut out);
        out
    }

    pub fn pointer(&self, x: u16, y: u16, buttons: u8) {
        self.send(SessionCommand::Pointer { x, y, buttons });
    }

    pub fn key(&self, keysym: u32, down: bool) {
        self.send(SessionCommand::Key { keysym, down });
    }

    pub fn copy_text(&self, text: String) {
        self.send(SessionCommand::CopyText(text));
    }

    pub fn refresh(&self) {
        self.send(SessionCommand::Refresh);
    }

    pub fn close(&self) {
        let _ = self.close_tx.send(true);
        self.send(SessionCommand::Close);
    }
}

/// Collapse every `FrameReady` in `events` into a single one carrying the
/// newest generation, at the position of the last frame event. Every other
/// event keeps its relative order.
pub fn coalesce_frames(events: &mut Vec<SessionEvent>) {
    let mut newest: Option<u64> = None;
    let mut last = None;
    for (i, e) in events.iter().enumerate() {
        if let SessionEvent::FrameReady { generation } = e {
            newest = Some(newest.map_or(*generation, |n| n.max(*generation)));
            last = Some(i);
        }
    }
    let (Some(generation), Some(last)) = (newest, last) else {
        return;
    };
    let mut index = 0;
    events.retain(|e| {
        let keep = !matches!(e, SessionEvent::FrameReady { .. }) || index == last;
        index += 1;
        keep
    });
    if let Some(SessionEvent::FrameReady { generation: g }) = events
        .iter_mut()
        .find(|e| matches!(e, SessionEvent::FrameReady { .. }))
    {
        *g = generation;
    }
}

impl Drop for SessionHandle {
    fn drop(&mut self) {
        // Ask the session to stop but never block the caller: this runs on the
        // UI thread when a window closes, and the worker may be mid-handshake.
        // The worker notices the closed command channel and exits on its own.
        self.close();
        drop(self.thread.take());
    }
}

async fn run(
    request: ConnectRequest,
    fb: Arc<Mutex<Framebuffer>>,
    mut cmd_rx: tokio::sync::mpsc::UnboundedReceiver<SessionCommand>,
    mut close_rx: watch::Receiver<bool>,
    event_tx: mpsc::Sender<SessionEvent>,
    timeouts: SessionTimeouts,
) {
    let host = request.host.clone();
    let port = request.port;
    let _ = event_tx.send(SessionEvent::Status(format!(
        "Connecting to {host}:{port}…"
    )));

    match connect_and_loop(request, fb, &mut cmd_rx, &mut close_rx, &event_tx, timeouts).await {
        Ok(()) => {
            tracing::info!(host = %host, port, "RFB session closed cleanly");
            let _ = event_tx.send(SessionEvent::Disconnected);
        }
        Err(e) => {
            tracing::warn!(host = %host, port, error = %e, "RFB session ended with error");
            let _ = event_tx.send(SessionEvent::Error(e.to_string()));
            let _ = event_tx.send(SessionEvent::Disconnected);
        }
    }
}

async fn connect_and_loop(
    request: ConnectRequest,
    fb: Arc<Mutex<Framebuffer>>,
    cmd_rx: &mut tokio::sync::mpsc::UnboundedReceiver<SessionCommand>,
    close_rx: &mut watch::Receiver<bool>,
    event_tx: &mpsc::Sender<SessionEvent>,
    timeouts: SessionTimeouts,
) -> Result<(), SessionError> {
    let send = |e: SessionEvent| {
        let _ = event_tx.send(e);
    };
    // A close request (window closed, handle dropped) must interrupt the
    // handshake too, not just the running session; otherwise a server that
    // never answers keeps the worker alive for the whole connect timeout.
    let established = tokio::select! {
        result = connect(&request, &send) => result?,
        _ = wait_for_close(cmd_rx) => return Ok(()),
        _ = wait_closed(close_rx) => return Ok(()),
    };
    session_loop(established, fb, cmd_rx, close_rx, &send, timeouts).await
}

/// Resolves once `SessionHandle::close` or `Drop` signals shutdown.
async fn wait_closed(close_rx: &mut watch::Receiver<bool>) {
    if *close_rx.borrow() {
        return;
    }
    while close_rx.changed().await.is_ok() {
        if *close_rx.borrow() {
            return;
        }
    }
}

/// Resolves once the UI asks to close (or drops the handle). Input queued
/// before the session exists has nothing to go to and is discarded.
async fn wait_for_close(cmd_rx: &mut tokio::sync::mpsc::UnboundedReceiver<SessionCommand>) {
    loop {
        match cmd_rx.recv().await {
            Some(SessionCommand::Close) | None => return,
            Some(_) => {}
        }
    }
}

async fn dial(addr: &str) -> Result<TcpStream, SessionError> {
    let tcp = timeout(CONNECT_TIMEOUT, TcpStream::connect(addr))
        .await
        .map_err(|_| SessionError::Timeout)?
        .map_err(|e| SessionError::msg(format!("cannot connect to {addr}: {e}")))?;
    let _ = tcp.set_nodelay(true);
    let keepalive = socket2::TcpKeepalive::new()
        .with_time(TCP_KEEPALIVE_TIME)
        .with_interval(TCP_KEEPALIVE_INTERVAL)
        .with_retries(TCP_KEEPALIVE_RETRIES);
    if let Err(err) = socket2::SockRef::from(&tcp).set_tcp_keepalive(&keepalive) {
        tracing::debug!(addr, error = %err, "failed to enable TCP keepalive");
    }
    Ok(tcp)
}

/// Which transport to use given what the server offers and what the user asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Transport {
    Plain,
    Ard,
    VeNCrypt,
}

fn choose_transport(
    mode: EncryptionMode,
    types: &[u8],
    has_username: bool,
) -> Result<Transport, SessionError> {
    let plain_ok = types
        .iter()
        .any(|t| matches!(*t, vencrypt::SEC_NONE | vencrypt::SEC_VNC_AUTH));
    let ard_ok = types.contains(&crate::ard::SECURITY_TYPE);
    let vencrypt_ok = types.contains(&vencrypt::VENCRYPT_SECURITY_TYPE);
    let offered = || {
        types
            .iter()
            .map(|t| vencrypt::security_type_name(*t))
            .collect::<Vec<_>>()
            .join(", ")
    };
    match mode {
        EncryptionMode::Always if vencrypt_ok => Ok(Transport::VeNCrypt),
        EncryptionMode::Always => Err(SessionError::msg(format!(
            "server does not offer VeNCrypt (offers: {}); set Encryption to Let server choose to connect unencrypted",
            offered()
        ))),
        EncryptionMode::PreferOn if vencrypt_ok => Ok(Transport::VeNCrypt),
        EncryptionMode::LetServerChoose if vencrypt_ok && !plain_ok => Ok(Transport::VeNCrypt),
        _ if ard_ok && (has_username || !plain_ok) => Ok(Transport::Ard),
        _ if plain_ok => Ok(Transport::Plain),
        EncryptionMode::Off if vencrypt_ok => Err(SessionError::msg(format!(
            "server requires encryption (offers: {}); set Encryption to Let server choose",
            offered()
        ))),
        _ => Err(SessionError::msg(format!(
            "no supported security type (server offers: {}; RV supports None, VncAuth, ARD, VeNCrypt)",
            offered()
        ))),
    }
}

struct Established {
    transport: RfbTransport,
    width: u16,
    height: u16,
    /// `true` when the server greeted with `RFB 003.889\n` (macOS Screen Sharing).
    is_apple_server: bool,
    /// `true` when we echoed `RFB 003.889\n` to Apple Screen Sharing (so
    /// pointer button bits 1/2 are swapped and Apple aux frames may arrive).
    apple_wire: bool,
    /// `true` when connected over RFB 003.889 + ARD with `ClientInit 0x81`,
    /// enabling single-connection `ViewerInfo` / `AutoPasteboard` / `0x1f`
    /// bidirectional clipboard exchange.
    apple_enhanced: bool,
}

async fn connect(
    request: &ConnectRequest,
    send: &impl Fn(SessionEvent),
) -> Result<Established, SessionError> {
    let addr = format!("{}:{}", request.host, request.port);
    tracing::info!(
        host = %request.host,
        port = request.port,
        encryption = ?request.encryption,
        quality = ?request.quality,
        shared = request.shared,
        "connecting to RFB server"
    );
    let mut tcp = dial(&addr).await?;
    let banner = timeout(CONNECT_TIMEOUT, vencrypt::read_banner(&mut tcp))
        .await
        .map_err(|_| SessionError::Timeout)??;
    let password = request.password.as_deref().unwrap_or_default();
    let has_username = request.username.as_ref().is_some_and(|u| !u.is_empty());
    let is_apple_banner = banner == *rfb::RFB_VERSION_ARD;
    // Echo 003.889 to Apple Screen Sharing when using Mac login (ARD) so its
    // extended pasteboard messages are available on this connection. Legacy
    // VncAuth without a username stays on plain RFB 3.8.
    let apple_wire =
        is_apple_banner && has_username && request.encryption != EncryptionMode::Always;
    let client_version = if apple_wire {
        rfb::RFB_VERSION_ARD
    } else {
        rfb::RFB_VERSION_38
    };
    let types = timeout(
        CONNECT_TIMEOUT,
        vencrypt::exchange_version_and_read_types(&mut tcp, client_version),
    )
    .await
    .map_err(|_| SessionError::Timeout)??;

    let chosen = choose_transport(request.encryption, &types, has_username)?;
    let (mut transport, apple_enhanced) = match chosen {
        Transport::Plain => {
            let has_none = types.contains(&vencrypt::SEC_NONE);
            let has_vnc = types.contains(&vencrypt::SEC_VNC_AUTH);
            let use_vnc = has_vnc && (!has_none || !password.is_empty());
            let sec = if use_vnc {
                vencrypt::SEC_VNC_AUTH
            } else {
                vencrypt::SEC_NONE
            };
            tcp.write_all(&[sec]).await.map_err(SessionError::from_io)?;
            tcp.flush().await.map_err(SessionError::from_io)?;
            let mut t = RfbTransport::Plain(tcp);
            timeout(CONNECT_TIMEOUT, async {
                if use_vnc {
                    rfb::vnc_auth_handshake(&mut t, password).await
                } else {
                    rfb::read_security_result(&mut t).await
                }
            })
            .await
            .map_err(|_| SessionError::Timeout)??;
            (t, false)
        }
        Transport::Ard => {
            send(SessionEvent::Status(
                "Authenticating with Mac login…".into(),
            ));
            timeout(
                CONNECT_TIMEOUT,
                crate::ard::handshake(
                    &mut tcp,
                    request.username.as_deref(),
                    request.password.as_deref(),
                ),
            )
            .await
            .map_err(|_| SessionError::Timeout)??;
            (RfbTransport::Plain(tcp), is_apple_banner)
        }
        Transport::VeNCrypt => {
            send(SessionEvent::Status("Negotiating VeNCrypt…".into()));
            let (mut t, auth) = timeout(CONNECT_TIMEOUT, vencrypt::handshake(tcp, &request.host))
                .await
                .map_err(|_| SessionError::Timeout)??;
            timeout(CONNECT_TIMEOUT, async {
                match auth {
                    VencryptAuth::None => rfb::read_security_result(&mut t).await,
                    VencryptAuth::Vnc => rfb::vnc_auth_handshake(&mut t, password).await,
                }
            })
            .await
            .map_err(|_| SessionError::Timeout)??;
            (t, false)
        }
    };

    // ClientInit + ServerInit
    let client_init = if apple_enhanced {
        if request.shared {
            apple::CLIENT_INIT_SHARED
        } else {
            apple::CLIENT_INIT_EXCLUSIVE
        }
    } else {
        u8::from(request.shared)
    };
    let (width, height) = timeout(CONNECT_TIMEOUT, async {
        transport
            .write_all(&[client_init])
            .await
            .map_err(SessionError::from_io)?;
        transport.flush().await.map_err(SessionError::from_io)?;

        let mut init = [0u8; 24];
        transport
            .read_exact(&mut init)
            .await
            .map_err(SessionError::from_io)?;
        let width = u16::from_be_bytes([init[0], init[1]]);
        let height = u16::from_be_bytes([init[2], init[3]]);
        crate::codec::check_dimensions(width, height)?;
        let name_len = u32::from_be_bytes([init[20], init[21], init[22], init[23]]) as usize;
        if name_len > 0 {
            rfb::skip_bytes(&mut transport, name_len).await?;
        }

        if apple_enhanced {
            transport
                .write_all(&apple::viewer_info())
                .await
                .map_err(SessionError::from_io)?;
            transport
                .write_all(&apple::auto_pasteboard(true))
                .await
                .map_err(SessionError::from_io)?;
        }

        transport
            .write_all(&rfb::set_pixel_format_bgra())
            .await
            .map_err(SessionError::from_io)?;
        let mut encs = encodings_for(request.quality);
        if !apple_enhanced {
            encs.push(Encoding::ExtendedClipboard);
        }
        transport
            .write_all(&rfb::set_encodings(&encs))
            .await
            .map_err(SessionError::from_io)?;
        transport
            .write_all(&rfb::framebuffer_update_request(false, width, height))
            .await
            .map_err(SessionError::from_io)?;
        transport.flush().await.map_err(SessionError::from_io)?;
        Ok::<_, SessionError>((width, height))
    })
    .await
    .map_err(|_| SessionError::Timeout)??;

    tracing::info!(
        host = %request.host,
        port = request.port,
        width,
        height,
        transport = ?chosen,
        apple_server = is_apple_banner,
        apple_wire,
        apple_enhanced,
        "RFB session established"
    );

    Ok(Established {
        transport,
        width,
        height,
        is_apple_server: is_apple_banner,
        apple_wire,
        apple_enhanced,
    })
}

/// Wraps a reader for the body of a single server message and fails with
/// `TimedOut` if no bytes arrive for `limit` while a read is pending.
///
/// Resetting on every non-empty read ensures large streaming updates never
/// falsely time out while a wedged peer mid-message still disconnects cleanly.
struct IdleTimeoutReader<'a, R> {
    inner: &'a mut R,
    limit: Duration,
    sleep: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl<'a, R> IdleTimeoutReader<'a, R> {
    fn new(inner: &'a mut R, limit: Duration) -> Self {
        Self {
            inner,
            limit,
            sleep: None,
        }
    }
}

impl<R: AsyncRead + Unpin> AsyncRead for IdleTimeoutReader<'_, R> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let before = buf.filled().len();
        match Pin::new(&mut *self.inner).poll_read(cx, buf) {
            Poll::Ready(res) => {
                if res.is_ok() && buf.filled().len() > before {
                    self.sleep = None;
                }
                Poll::Ready(res)
            }
            Poll::Pending => {
                let limit = self.limit;
                let sleep = self
                    .sleep
                    .get_or_insert_with(|| Box::pin(tokio::time::sleep(limit)));
                if sleep.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "server stopped responding mid-message",
                    )));
                }
                Poll::Pending
            }
        }
    }
}

/// Wraps the session writer so a blocked TCP send buffer or stalled TLS write
/// times out instead of hanging the session loop forever.
///
/// Allocates no timer on the fast path when writes complete immediately.
struct IdleTimeoutWriter<W> {
    inner: W,
    limit: Duration,
    sleep: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl<W> IdleTimeoutWriter<W> {
    fn new(inner: W, limit: Duration) -> Self {
        Self {
            inner,
            limit,
            sleep: None,
        }
    }

    fn poll_idle_timeout(
        &mut self,
        cx: &mut Context<'_>,
        message: &'static str,
    ) -> Poll<io::Result<()>> {
        let limit = self.limit;
        let sleep = self
            .sleep
            .get_or_insert_with(|| Box::pin(tokio::time::sleep(limit)));
        if sleep.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Err(io::Error::new(io::ErrorKind::TimedOut, message)));
        }
        Poll::Pending
    }
}

impl<W: AsyncWrite + Unpin> AsyncWrite for IdleTimeoutWriter<W> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match Pin::new(&mut self.inner).poll_write(cx, buf) {
            Poll::Ready(res) => {
                if matches!(res, Ok(n) if n > 0) {
                    self.sleep = None;
                }
                Poll::Ready(res)
            }
            Poll::Pending => match self.poll_idle_timeout(cx, "timed out writing to server") {
                Poll::Ready(Err(err)) => Poll::Ready(Err(err)),
                _ => Poll::Pending,
            },
        }
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match Pin::new(&mut self.inner).poll_flush(cx) {
            Poll::Ready(res) => {
                if res.is_ok() {
                    self.sleep = None;
                }
                Poll::Ready(res)
            }
            Poll::Pending => self.poll_idle_timeout(cx, "timed out flushing to server"),
        }
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match Pin::new(&mut self.inner).poll_shutdown(cx) {
            Poll::Ready(res) => {
                if res.is_ok() {
                    self.sleep = None;
                }
                Poll::Ready(res)
            }
            Poll::Pending => self.poll_idle_timeout(cx, "timed out closing connection"),
        }
    }
}

async fn shutdown_writer<W: AsyncWrite + Unpin>(writer: &mut W) {
    let _ = timeout(SHUTDOWN_TIMEOUT, writer.shutdown()).await;
}

struct LoopState {
    fb_w: u16,
    fb_h: u16,
    apple_wire: bool,
    apple_enhanced: bool,
    clipboard: ClipboardState,
    /// Last clipboard text sent to the Mac on this connection: used to fulfill
    /// `PasteboardDataNeeded` and suppress echo notifications.
    last_apple_sent: Option<String>,
    /// Whether we owe an incremental `FramebufferUpdateRequest` once
    /// `refresh_every` has elapsed since the previous request.
    refresh_due: bool,
    last_refresh: Instant,
    /// Last time a `FramebufferUpdate` completed.
    last_frame: Instant,
    /// Earliest pointer/key input sent since the last `FramebufferUpdate`.
    input_since_frame: Option<Instant>,
    /// When a non-incremental refresh or 1×1 liveness probe was sent and is
    /// still awaiting any `FramebufferUpdate` response.
    probe_sent_at: Option<Instant>,
    decoder: DecoderState,
}

#[derive(Debug, Clone, Copy)]
enum NextTimer {
    ProbeTimeout(Instant),
    InputStallRefresh(Instant),
    IdleLivenessProbe(Instant),
    IncrementalRefresh(Instant),
}

impl NextTimer {
    fn deadline(self) -> Instant {
        match self {
            Self::ProbeTimeout(t)
            | Self::InputStallRefresh(t)
            | Self::IdleLivenessProbe(t)
            | Self::IncrementalRefresh(t) => t,
        }
    }
}

fn next_timer(state: &LoopState, timeouts: SessionTimeouts) -> Option<NextTimer> {
    if state.fb_w == 0 || state.fb_h == 0 {
        return None;
    }
    if let Some(sent_at) = state.probe_sent_at {
        return Some(NextTimer::ProbeTimeout(sent_at + timeouts.probe_timeout));
    }
    let refresh_interval = if state.refresh_due {
        timeouts.refresh_every
    } else {
        timeouts.refresh_keepalive
    };
    let mut best = NextTimer::IncrementalRefresh(state.last_refresh + refresh_interval);
    let idle = NextTimer::IdleLivenessProbe(state.last_frame + timeouts.idle_probe_interval);
    if idle.deadline() <= best.deadline() {
        best = idle;
    }
    if let Some(since) = state.input_since_frame {
        let stall = NextTimer::InputStallRefresh(since + timeouts.input_stall_threshold);
        if stall.deadline() <= best.deadline() {
            best = stall;
        }
    }
    Some(best)
}

async fn session_loop(
    established: Established,
    fb: Arc<Mutex<Framebuffer>>,
    cmd_rx: &mut tokio::sync::mpsc::UnboundedReceiver<SessionCommand>,
    close_rx: &mut watch::Receiver<bool>,
    send: &impl Fn(SessionEvent),
    timeouts: SessionTimeouts,
) -> Result<(), SessionError> {
    let (read_half, write_half) = tokio::io::split(established.transport);
    let mut reader = BufReader::with_capacity(64 * 1024, read_half);
    let mut writer = IdleTimeoutWriter::new(write_half, timeouts.message_read_timeout);

    {
        let mut guard = fb.lock().expect("framebuffer lock");
        guard.resize(established.width, established.height);
    }
    if established.is_apple_server {
        send(SessionEvent::RemoteApple);
    }
    if established.width > 0 && established.height > 0 {
        send(SessionEvent::Connected {
            width: established.width,
            height: established.height,
        });
    } else {
        send(SessionEvent::Status(
            "Connected, waiting for desktop…".into(),
        ));
    }

    let now = Instant::now();
    let mut state = LoopState {
        fb_w: established.width,
        fb_h: established.height,
        apple_wire: established.apple_wire,
        apple_enhanced: established.apple_enhanced,
        clipboard: ClipboardState::new(),
        last_apple_sent: None,
        refresh_due: false,
        last_refresh: now,
        last_frame: now,
        input_since_frame: None,
        probe_sent_at: None,
        decoder: DecoderState::new(),
    };

    loop {
        if !drain_commands(cmd_rx, &mut writer, &mut state, send).await? {
            shutdown_writer(&mut writer).await;
            return Ok(());
        }

        let timer = next_timer(&state, timeouts);
        let delay = timer.map(|t| t.deadline().saturating_duration_since(Instant::now()));

        if let (Some(timer), Some(Duration::ZERO)) = (timer, delay) {
            handle_timer(timer, &mut writer, &mut state).await?;
            continue;
        }

        tokio::select! {
            biased;
            cmd = cmd_rx.recv() => {
                match cmd {
                    None => {
                        shutdown_writer(&mut writer).await;
                        return Ok(());
                    }
                    Some(cmd) => {
                        if !apply_command(cmd, &mut writer, &mut state, send).await? {
                            shutdown_writer(&mut writer).await;
                            return Ok(());
                        }
                        if !drain_commands(cmd_rx, &mut writer, &mut state, send).await? {
                            shutdown_writer(&mut writer).await;
                            return Ok(());
                        }
                        writer.flush().await.map_err(SessionError::from_io)?;
                    }
                }
            }
            _ = async {
                match delay {
                    Some(delay) => tokio::time::sleep(delay).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                if let Some(timer) = timer {
                    handle_timer(timer, &mut writer, &mut state).await?;
                }
            }
            kind = reader.read_u8() => {
                let kind = kind.map_err(SessionError::from_io)?;
                let mut msg_reader = IdleTimeoutReader::new(&mut reader, timeouts.message_read_timeout);
                let keep_going = tokio::select! {
                    biased;
                    _ = wait_closed(close_rx) => {
                        tracing::info!(
                            kind = format_args!("0x{kind:02x}"),
                            "closing session while reading server message"
                        );
                        // Flush any key-ups queued immediately before `close()`
                        // (e.g. `SessionView::disconnect`) without stalling on
                        // a dead socket.
                        let _ = timeout(
                            CLOSE_DRAIN_TIMEOUT,
                            drain_commands(cmd_rx, &mut writer, &mut state, send),
                        )
                        .await;
                        shutdown_writer(&mut writer).await;
                        return Ok(());
                    }
                    res = handle_server_message(
                        kind,
                        &mut msg_reader,
                        &mut writer,
                        &fb,
                        cmd_rx,
                        &mut state,
                        send,
                    ) => match res {
                        Ok(keep_going) => keep_going,
                        Err(err) => {
                            tracing::warn!(
                                kind = format_args!("0x{kind:02x}"),
                                error = %err,
                                "failed while handling RFB server message"
                            );
                            return Err(err);
                        }
                    },
                };
                if !keep_going {
                    shutdown_writer(&mut writer).await;
                    return Ok(());
                }
            }
        }
    }
}

async fn handle_timer<W: AsyncWrite + Unpin>(
    timer: NextTimer,
    writer: &mut W,
    state: &mut LoopState,
) -> Result<(), SessionError> {
    match timer {
        NextTimer::ProbeTimeout(_) => {
            let elapsed_ms = state
                .probe_sent_at
                .map_or(0, |t| t.elapsed().as_millis() as u64);
            tracing::warn!(
                elapsed_ms,
                "timed out waiting for non-incremental framebuffer response"
            );
            Err(SessionError::msg("Server stopped sending screen updates"))
        }
        NextTimer::InputStallRefresh(_) => {
            let elapsed_ms = state
                .input_since_frame
                .map_or(0, |t| t.elapsed().as_millis() as u64);
            tracing::warn!(
                elapsed_ms,
                width = state.fb_w,
                height = state.fb_h,
                "no framebuffer update after input; requesting full refresh"
            );
            send_full_refresh(writer, state).await?;
            writer.flush().await.map_err(SessionError::from_io)?;
            Ok(())
        }
        NextTimer::IdleLivenessProbe(_) => {
            if state.input_since_frame.is_some() {
                tracing::warn!(
                    idle_secs = state.last_frame.elapsed().as_secs(),
                    width = state.fb_w,
                    height = state.fb_h,
                    "idle probe reached with pending input; requesting full refresh"
                );
                send_full_refresh(writer, state).await?;
            } else {
                tracing::debug!(
                    idle_secs = state.last_frame.elapsed().as_secs(),
                    "sending 1x1 non-incremental liveness probe"
                );
                send_liveness_probe(writer, state).await?;
            }
            writer.flush().await.map_err(SessionError::from_io)?;
            Ok(())
        }
        NextTimer::IncrementalRefresh(_) => send_incremental_refresh(writer, state).await,
    }
}

async fn send_incremental_refresh<W: AsyncWrite + Unpin>(
    writer: &mut W,
    state: &mut LoopState,
) -> Result<(), SessionError> {
    state.refresh_due = false;
    state.last_refresh = Instant::now();
    if state.fb_w > 0 && state.fb_h > 0 {
        writer
            .write_all(&rfb::framebuffer_update_request(
                true, state.fb_w, state.fb_h,
            ))
            .await
            .map_err(SessionError::from_io)?;
        writer.flush().await.map_err(SessionError::from_io)?;
    }
    Ok(())
}

async fn send_full_refresh<W: AsyncWrite + Unpin>(
    writer: &mut W,
    state: &mut LoopState,
) -> Result<(), SessionError> {
    let now = Instant::now();
    state.refresh_due = false;
    state.last_refresh = now;
    state.input_since_frame = None;
    if state.fb_w > 0 && state.fb_h > 0 {
        state.probe_sent_at.get_or_insert(now);
        writer
            .write_all(&rfb::framebuffer_update_request(
                false, state.fb_w, state.fb_h,
            ))
            .await
            .map_err(SessionError::from_io)?;
    }
    Ok(())
}

async fn send_liveness_probe<W: AsyncWrite + Unpin>(
    writer: &mut W,
    state: &mut LoopState,
) -> Result<(), SessionError> {
    let now = Instant::now();
    state.refresh_due = false;
    state.last_refresh = now;
    if state.fb_w > 0 && state.fb_h > 0 {
        state.probe_sent_at.get_or_insert(now);
        writer
            .write_all(&rfb::framebuffer_update_request_rect(
                false,
                Rect {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                },
            ))
            .await
            .map_err(SessionError::from_io)?;
    }
    Ok(())
}

/// Drain all immediately queued commands and flush if any were written.
/// Returns `Ok(false)` once the session should close.
async fn drain_commands<W: AsyncWrite + Unpin>(
    cmd_rx: &mut tokio::sync::mpsc::UnboundedReceiver<SessionCommand>,
    writer: &mut W,
    state: &mut LoopState,
    send: &impl Fn(SessionEvent),
) -> Result<bool, SessionError> {
    use tokio::sync::mpsc::error::TryRecvError;

    let mut wrote = false;
    loop {
        match cmd_rx.try_recv() {
            Ok(cmd) => {
                if !apply_command(cmd, writer, state, send).await? {
                    return Ok(false);
                }
                wrote = true;
            }
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Disconnected) => return Ok(false),
        }
    }
    if wrote {
        writer.flush().await.map_err(SessionError::from_io)?;
    }
    Ok(true)
}

/// Write one command onto `writer` without flushing yet (caller batches flushes).
/// Returns `Ok(false)` once the session should close.
async fn apply_command<W: AsyncWrite + Unpin>(
    cmd: SessionCommand,
    writer: &mut W,
    state: &mut LoopState,
    send: &impl Fn(SessionEvent),
) -> Result<bool, SessionError> {
    match cmd {
        SessionCommand::Close => Ok(false),
        SessionCommand::Pointer { x, y, buttons } => {
            if state.fb_w > 0 && state.fb_h > 0 {
                state.input_since_frame.get_or_insert_with(Instant::now);
            }
            let wire_buttons = if state.apple_wire {
                apple::pointer_buttons(buttons)
            } else {
                buttons
            };
            writer
                .write_all(&rfb::pointer_event(x, y, wire_buttons))
                .await
                .map_err(SessionError::from_io)?;
            Ok(true)
        }
        SessionCommand::Key { keysym, down } => {
            if state.fb_w > 0 && state.fb_h > 0 {
                state.input_since_frame.get_or_insert_with(Instant::now);
            }
            writer
                .write_all(&rfb::key_event(keysym, down))
                .await
                .map_err(SessionError::from_io)?;
            Ok(true)
        }
        SessionCommand::Refresh => {
            if state.fb_w > 0 && state.fb_h > 0 {
                tracing::info!(
                    width = state.fb_w,
                    height = state.fb_h,
                    "requesting full framebuffer refresh"
                );
                send_full_refresh(writer, state).await?;
            } else {
                tracing::debug!("skipping full refresh while framebuffer is 0x0");
            }
            Ok(true)
        }
        SessionCommand::CopyText(text) => {
            if state.apple_enhanced {
                let normalized = text.replace("\r\n", "\n");
                match apple::clipboard_send_text(&normalized) {
                    Ok(frame) => {
                        state.last_apple_sent = Some(normalized);
                        writer
                            .write_all(&frame)
                            .await
                            .map_err(SessionError::from_io)?;
                    }
                    Err(error) => {
                        tracing::warn!("Mac clipboard send failed: {error}");
                        send(SessionEvent::Status(format!("Clipboard not sent: {error}")));
                    }
                }
            } else {
                match state.clipboard.encode_outgoing(&text) {
                    Ok(frames) => {
                        for frame in frames {
                            writer
                                .write_all(&frame)
                                .await
                                .map_err(SessionError::from_io)?;
                        }
                    }
                    Err(error) => {
                        tracing::warn!("Clipboard send failed: {error}");
                        send(SessionEvent::Status(format!("Clipboard not sent: {error}")));
                    }
                }
            }
            Ok(true)
        }
    }
}

/// Dispatch one server message after its message-type byte `kind`.
/// Returns `Ok(false)` if a close command arrived mid-update.
async fn handle_server_message<R, W>(
    kind: u8,
    reader: &mut R,
    writer: &mut W,
    fb: &Arc<Mutex<Framebuffer>>,
    cmd_rx: &mut tokio::sync::mpsc::UnboundedReceiver<SessionCommand>,
    state: &mut LoopState,
    send: &impl Fn(SessionEvent),
) -> Result<bool, SessionError>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    match kind {
        // FramebufferUpdate
        0 => {
            let fbu_started = Instant::now();
            let _pad = reader.read_u8().await.map_err(SessionError::from_io)?;
            let nrects = reader.read_u16().await.map_err(SessionError::from_io)?;
            let mut dirty = false;
            let mut resized = None;
            let mut generation = 0u64;

            for i in 0..nrects {
                if i > 0
                    && i % INPUT_DRAIN_RECT_STRIDE == 0
                    && !drain_commands(cmd_rx, writer, state, send).await?
                {
                    return Ok(false);
                }
                let mut hdr = [0u8; 12];
                reader
                    .read_exact(&mut hdr)
                    .await
                    .map_err(SessionError::from_io)?;
                let rect = Rect {
                    x: u16::from_be_bytes([hdr[0], hdr[1]]),
                    y: u16::from_be_bytes([hdr[2], hdr[3]]),
                    width: u16::from_be_bytes([hdr[4], hdr[5]]),
                    height: u16::from_be_bytes([hdr[6], hdr[7]]),
                };
                let encoding = i32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);

                let decoded = decode_rect(reader, rect, encoding, &mut state.decoder).await?;
                let outcome = {
                    let mut guard = fb.lock().expect("framebuffer lock");
                    let outcome = decoded.apply(&mut guard);
                    generation = guard.generation;
                    outcome
                };
                match outcome {
                    RectOutcome::Dirty => dirty = true,
                    RectOutcome::Resized { width, height } => {
                        state.fb_w = width;
                        state.fb_h = height;
                        resized = Some((width, height));
                    }
                    RectOutcome::Ignored => {}
                }
            }

            state.last_frame = Instant::now();
            // Preserve input or Refresh probes that were queued mid-update via
            // `drain_commands`: this frame started before the server saw them.
            if state.input_since_frame.is_some_and(|t| t <= fbu_started) {
                state.input_since_frame = None;
            }
            if state.probe_sent_at.is_some_and(|t| t <= fbu_started) {
                let sent_at = state.probe_sent_at.take().expect("checked above");
                tracing::info!(
                    elapsed_ms = sent_at.elapsed().as_millis() as u64,
                    nrects,
                    "framebuffer stream responded to non-incremental request"
                );
            }
            tracing::trace!(nrects, dirty, generation, "applied FramebufferUpdate");

            if let Some((width, height)) = resized {
                if width > 0 && height > 0 {
                    tracing::info!(width, height, "remote framebuffer resized");
                    send(SessionEvent::Connected { width, height });
                    send(SessionEvent::FrameReady { generation });
                    send_full_refresh(writer, state).await?;
                    writer.flush().await.map_err(SessionError::from_io)?;
                } else {
                    tracing::warn!(
                        width,
                        height,
                        "remote framebuffer resized to empty; waiting for desktop"
                    );
                    state.refresh_due = false;
                    state.probe_sent_at = None;
                    state.input_since_frame = None;
                    // Sync the 0×0 dimensions to the UI before updating status
                    // so refresh and pointer mapping stay disabled while empty.
                    send(SessionEvent::FrameReady { generation });
                    send(SessionEvent::Status("Waiting for remote desktop…".into()));
                }
            } else {
                if dirty {
                    send(SessionEvent::FrameReady { generation });
                }
                if state.probe_sent_at.is_none() {
                    state.refresh_due = true;
                }
            }
            Ok(true)
        }
        // SetColourMapEntries
        1 => {
            let _pad = reader.read_u8().await.map_err(SessionError::from_io)?;
            let _first = reader.read_u16().await.map_err(SessionError::from_io)?;
            let count = usize::from(reader.read_u16().await.map_err(SessionError::from_io)?);
            rfb::skip_bytes(reader, count * 6).await?;
            Ok(true)
        }
        // Bell
        2 => {
            send(SessionEvent::Bell);
            Ok(true)
        }
        // ServerCutText (legacy or Extended Clipboard)
        3 => {
            match state.clipboard.read_server_cut_text(reader).await? {
                InboundCut::Text(text) if !state.apple_enhanced => {
                    send(SessionEvent::Clipboard(text));
                }
                InboundCut::Reply(bytes) if !state.apple_enhanced => {
                    writer
                        .write_all(&bytes)
                        .await
                        .map_err(SessionError::from_io)?;
                    writer.flush().await.map_err(SessionError::from_io)?;
                }
                _ => {}
            }
            Ok(true)
        }
        // Apple MiscStatus
        apple::SERVER_MISC_STATUS if state.apple_wire => {
            let status = apple::read_misc_status(reader).await?;
            match status {
                MiscStatus::PasteboardChanged if state.apple_enhanced => {
                    tracing::debug!("Apple MiscStatus::PasteboardChanged; fetching pasteboard");
                    writer
                        .write_all(&apple::clipboard_fetch())
                        .await
                        .map_err(SessionError::from_io)?;
                    writer.flush().await.map_err(SessionError::from_io)?;
                }
                MiscStatus::PasteboardDataNeeded if state.apple_enhanced => {
                    tracing::debug!(
                        has_cached = state.last_apple_sent.is_some(),
                        "Apple MiscStatus::PasteboardDataNeeded"
                    );
                    if let Some(text) = &state.last_apple_sent
                        && let Ok(frame) = apple::clipboard_send_text(text)
                    {
                        writer
                            .write_all(&frame)
                            .await
                            .map_err(SessionError::from_io)?;
                        writer.flush().await.map_err(SessionError::from_io)?;
                    }
                }
                MiscStatus::SessionChanged
                    if state.apple_enhanced && state.fb_w > 0 && state.fb_h > 0 =>
                {
                    tracing::info!(
                        width = state.fb_w,
                        height = state.fb_h,
                        "Apple MiscStatus::SessionChanged; requesting full refresh"
                    );
                    send_full_refresh(writer, state).await?;
                    writer.flush().await.map_err(SessionError::from_io)?;
                }
                other => {
                    tracing::debug!(status = ?other, "ignoring Apple MiscStatus");
                }
            }
            Ok(true)
        }
        // Apple ClipboardSend
        apple::SERVER_CLIPBOARD_SEND if state.apple_wire => {
            let text = apple::read_clipboard(reader).await?;
            tracing::debug!(
                has_text = text.is_some(),
                bytes = text.as_ref().map_or(0, String::len),
                "received Apple ClipboardSend"
            );
            if let Some(text) = text
                && state.apple_enhanced
            {
                let normalized = text.replace("\r\n", "\n");
                if state.last_apple_sent.as_deref() != Some(normalized.as_str()) {
                    state.last_apple_sent = None;
                    send(SessionEvent::Clipboard(normalized));
                }
            }
            Ok(true)
        }
        other if state.apple_wire && apple::skip_aux_message(other, reader).await? => {
            tracing::debug!(
                kind = format_args!("0x{other:02x}"),
                "skipped Apple auxiliary message"
            );
            Ok(true)
        }
        other => {
            tracing::warn!(
                kind = format_args!("0x{other:02x}"),
                "unexpected RFB server message"
            );
            Err(SessionError::Vnc(format!(
                "unexpected RFB server message 0x{other:02x}"
            )))
        }
    }
}

#[cfg(test)]
mod transport_tests {
    use super::*;

    #[test]
    fn let_server_choose_prefers_plain_but_accepts_vencrypt_only() {
        assert_eq!(
            choose_transport(EncryptionMode::LetServerChoose, &[1, 2, 19], false).unwrap(),
            Transport::Plain
        );
        assert_eq!(
            choose_transport(EncryptionMode::LetServerChoose, &[19], false).unwrap(),
            Transport::VeNCrypt
        );
        assert!(choose_transport(EncryptionMode::LetServerChoose, &[16, 33], false).is_err());
    }

    #[test]
    fn prefer_on_and_always() {
        assert_eq!(
            choose_transport(EncryptionMode::PreferOn, &[2, 19], false).unwrap(),
            Transport::VeNCrypt
        );
        assert_eq!(
            choose_transport(EncryptionMode::PreferOn, &[2], false).unwrap(),
            Transport::Plain
        );
        assert!(choose_transport(EncryptionMode::Always, &[2], false).is_err());
    }

    #[test]
    fn off_never_encrypts() {
        assert_eq!(
            choose_transport(EncryptionMode::Off, &[2, 19], false).unwrap(),
            Transport::Plain
        );
        assert!(choose_transport(EncryptionMode::Off, &[19], false).is_err());
    }

    #[test]
    fn apple_security_offer_selects_ard_without_weakening_required_tls() {
        let types = [30, 33, 36, 35];
        for mode in [
            EncryptionMode::LetServerChoose,
            EncryptionMode::PreferOn,
            EncryptionMode::Off,
        ] {
            assert_eq!(
                choose_transport(mode, &types, true).unwrap(),
                Transport::Ard
            );
            assert_eq!(
                choose_transport(mode, &types, false).unwrap(),
                Transport::Ard
            );
        }
        assert!(choose_transport(EncryptionMode::Always, &types, true).is_err());
        assert_eq!(
            choose_transport(EncryptionMode::LetServerChoose, &[2, 30], true).unwrap(),
            Transport::Ard
        );
        assert_eq!(
            choose_transport(EncryptionMode::LetServerChoose, &[2, 30], false).unwrap(),
            Transport::Plain
        );
        assert_eq!(
            choose_transport(EncryptionMode::PreferOn, &[2, 19, 30], true).unwrap(),
            Transport::VeNCrypt
        );
    }
}
