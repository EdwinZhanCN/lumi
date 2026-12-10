mod download;
mod models;
mod rpc;

pub mod home_native {
    pub mod v2 {
        tonic::include_proto!("home_native.v2");
    }
}
pub mod lumi {
    pub mod control {
        pub mod v2 {
            tonic::include_proto!("lumi.control.v2");
        }
    }
}
use lumi::control::v2 as control;

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime},
};

use lumi_config::{Config, ConfiguredModel};
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;

use control::{ModelPhase, Severity, control_server::ControlServer};
use download::Downloader;
use home_native::v2::home_native_server::HomeNativeServer;
use rpc::State;

/// The DNS-SD service type of Home Native nodes.
const SERVICE_TYPE: &str = "_homenative._tcp.local.";

const MAX_IMAGE: usize = 16 * 1024 * 1024;
const MAX_TEXT: usize = 64 * 1024;

/// The file beside the configuration that holds the control token.
const TOKEN_FILE: &str = "lumid.token";
/// The shortest interval between two download progress snapshots of a model.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(250);

const USAGE: &str =
    "usage: lumid --config <path> [--port <port>] [--control-port <port>] | lumid --version";

/// Reads the command line: the configuration file and any port overrides.
fn arguments(
    mut args: impl Iterator<Item = std::ffi::OsString>,
) -> Result<(PathBuf, Config), Box<dyn std::error::Error>> {
    if args.next().as_deref() != Some("--config".as_ref()) {
        return Err(USAGE.into());
    }
    let path = PathBuf::from(args.next().ok_or(USAGE)?);
    let mut config = Config::load(&path)?;
    while let Some(flag) = args.next() {
        let port: u16 = args
            .next()
            .ok_or("missing port")?
            .to_string_lossy()
            .parse()?;
        match flag.to_str() {
            Some("--port") => config.inference_addr.set_port(port),
            Some("--control-port") => config.control_addr.set_port(port),
            _ => return Err(format!("unknown argument {}", flag.to_string_lossy()).into()),
        }
    }
    Ok((path, config))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if matches!(
        std::env::args_os()
            .nth(1)
            .as_deref()
            .and_then(|arg| arg.to_str()),
        Some("--version" | "-V")
    ) {
        println!("lumid {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let (config_path, config) = arguments(std::env::args_os().skip(1))?;
    let downloader = match &config.download {
        Some(download) => {
            // The process has no other TLS clients that could pick another
            // provider, so a failure means one is already installed.
            let _ = rustls::crypto::ring::default_provider().install_default();
            Some(Arc::new(Downloader::new(download)?))
        }
        None => None,
    };
    let inference_listener = TcpListener::bind(config.inference_addr).await?;
    let control_listener = TcpListener::bind(config.control_addr).await?;
    let endpoint = inference_listener.local_addr()?;
    let token_path = config_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(TOKEN_FILE);
    let token = write_token(&token_path);
    let discovery = config
        .node_name
        .as_deref()
        .map(|name| advertise(name, endpoint))
        .transpose()?;
    let state = Arc::new(State::new(
        uuid::Uuid::new_v4().to_string(),
        SystemTime::now().into(),
        config.node_name.clone().unwrap_or_else(|| "lumi".into()),
        config.default_embedding_model().map(str::to_owned),
        &config.models,
        token.as_ref().ok().cloned(),
    ));
    if let Err(err) = &token {
        state.log(
            Severity::Warn,
            format!(
                "cannot write {}: {err}; control calls that change the node are disabled",
                token_path.display()
            ),
        );
    }
    let (health_reporter, health) = tonic_health::server::health_reporter();
    health_reporter
        .set_not_serving::<HomeNativeServer<rpc::HomeNative>>()
        .await;
    // The node is SERVING while it lists at least one offering.
    let mut descriptors = state.descriptor.subscribe();
    tokio::spawn(async move {
        loop {
            if descriptors.borrow_and_update().offerings.is_empty() {
                health_reporter
                    .set_not_serving::<HomeNativeServer<rpc::HomeNative>>()
                    .await;
            } else {
                health_reporter
                    .set_serving::<HomeNativeServer<rpc::HomeNative>>()
                    .await;
            }
            if descriptors.changed().await.is_err() {
                break;
            }
        }
    });
    let (shutdown, shutdown_rx) = tokio::sync::watch::channel(false);
    let mut admin_shutdown = shutdown_rx.clone();
    let admin_state = state.clone();
    let admin = tokio::spawn(async move {
        Server::builder()
            .add_service(ControlServer::new(rpc::Control(admin_state)))
            .serve_with_incoming_shutdown(TcpListenerStream::new(control_listener), async move {
                let _ = admin_shutdown.wait_for(|stop| *stop).await;
            })
            .await
    });
    for model in config.models {
        tokio::spawn(prepare(state.clone(), downloader.clone(), model));
    }
    state.log(Severity::Info, format!("Inference listening on {endpoint}"));
    let serving_state = state.clone();
    let signal_shutdown = shutdown.clone();
    let mut stop_requested = state.stop_requested();
    let result = Server::builder()
        .add_service(health)
        .add_service(
            HomeNativeServer::new(rpc::HomeNative(state.clone()))
                .max_decoding_message_size(MAX_IMAGE + 4096),
        )
        .serve_with_incoming_shutdown(TcpListenerStream::new(inference_listener), async move {
            tokio::select! {
                () = shutdown_signal() => {}
                _ = stop_requested.wait_for(|stop| *stop) => {}
            }
            serving_state.stop();
            signal_shutdown.send_replace(true);
        })
        .await;
    if result.is_err() {
        state.stop();
        shutdown.send_replace(true);
    }
    admin.await??;
    if let Some((daemon, name)) = discovery {
        if let Ok(reply) = daemon.unregister(&name) {
            let _ = reply.recv_timeout(std::time::Duration::from_secs(1));
        }
        let _ = daemon.shutdown();
    }
    if let Ok(token) = &token {
        remove_token(&token_path, token);
    }
    result?;
    Ok(())
}

/// Installs, loads, warms up and starts one model, and reports each phase.
async fn prepare(state: Arc<State>, downloader: Option<Arc<Downloader>>, model: ConfiguredModel) {
    let observer = Progress {
        state: state.clone(),
        id: model.id.clone(),
        last: Mutex::new(None),
    };
    if let Err(err) = download::ensure(&model, downloader.as_deref(), &observer).await {
        if !matches!(err, download::Error::Stopped) {
            state.model_phase(&model.id, ModelPhase::Failed, Some(err.to_string()), None);
        }
        return;
    }
    state.model_phase(&model.id, ModelPhase::Loading, None, None);
    let id = model.id.clone();
    let warming = state.clone();
    let warming_id = id.clone();
    let started = models::Worker::start(model, 16, move || {
        warming.model_phase(&warming_id, ModelPhase::WarmingUp, None, None)
    });
    let result = match started {
        Ok(worker) => match worker.await {
            Ok(Ok(worker)) => Ok(worker),
            Ok(Err(err)) => Err(download::error_chain(&err)),
            Err(_) => Err("the model thread stopped".to_owned()),
        },
        Err(err) => Err(format!("cannot start the model thread: {err}")),
    };
    match result {
        Ok(worker) => state.model_phase(&id, ModelPhase::Ready, None, Some(worker)),
        Err(message) => state.model_phase(&id, ModelPhase::Failed, Some(message), None),
    }
}

/// Publishes the download progress of one model, at most once per
/// [`PROGRESS_INTERVAL`] except for the first and the final report.
struct Progress {
    state: Arc<State>,
    id: String,
    /// When the last snapshot was published, and its byte count.
    last: Mutex<Option<(Instant, u64)>>,
}

impl download::Observer for Progress {
    fn progress(&self, done: u64, total: Option<u64>) {
        let mut last = self.last.lock().unwrap();
        let now = Instant::now();
        let finished = total == Some(done);
        if last
            .is_some_and(|(at, bytes)| bytes == done || (!finished && now - at < PROGRESS_INTERVAL))
        {
            return;
        }
        *last = Some((now, done));
        self.state.model_download(&self.id, done, total);
    }

    fn warn(&self, message: String) {
        self.state
            .log(Severity::Warn, format!("{}: {message}", self.id));
    }

    fn stopping(&self) -> bool {
        self.state.stopping()
    }
}

/// Writes a new random control token that only the current user can read.
fn write_token(path: &Path) -> std::io::Result<String> {
    use std::io::Write;
    let token = format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    );
    let temporary = path.with_extension("token.tmp");
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(&temporary)?;
    file.write_all(token.as_bytes())?;
    file.sync_all()?;
    std::fs::rename(&temporary, path)?;
    Ok(token)
}

/// Removes the token file unless a newer process has replaced it.
fn remove_token(path: &Path, token: &str) {
    if std::fs::read_to_string(path).is_ok_and(|current| current == token) {
        let _ = std::fs::remove_file(path);
    }
}

async fn shutdown_signal() {
    #[cfg(unix)]
    if let Ok(mut signal) =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        tokio::select! {
            _ = signal.recv() => {},
            _ = tokio::signal::ctrl_c() => {},
        }
        return;
    }
    let _ = tokio::signal::ctrl_c().await;
}

/// Advertises the node on the LAN. The configuration has checked the name.
fn advertise(
    name: &str,
    endpoint: SocketAddr,
) -> Result<(mdns_sd::ServiceDaemon, String), Box<dyn std::error::Error>> {
    let daemon = mdns_sd::ServiceDaemon::new()?;
    let address = endpoint.ip();
    let addresses = [address];
    let mut service = mdns_sd::ServiceInfo::new(
        SERVICE_TYPE,
        name,
        &format!("{name}.local."),
        if address.is_unspecified() {
            &addresses[..0]
        } else {
            &addresses[..]
        },
        endpoint.port(),
        None,
    )?;
    if address.is_unspecified() {
        service = service.enable_addr_auto();
    }
    let fullname = service.get_fullname().to_owned();
    daemon.register(service)?;
    Ok((daemon, fullname))
}
