//! Starting and stopping lumid, and talking to its control service.

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Mutex,
    time::{Duration, Instant},
};

use tonic::{
    Code, Request,
    transport::{Channel, Endpoint},
};

use crate::{
    Error,
    control::{
        LogEntry, ShutdownRequest, StatusSnapshot, TailLogsRequest, control_client::ControlClient,
    },
    home::Home,
};

/// Overrides where lumi finds the lumid executable.
pub const BINARY_ENV: &str = "LUMID_BIN";
const CONNECT_TIMEOUT: Duration = Duration::from_millis(500);
const START_TIMEOUT: Duration = Duration::from_secs(30);
/// A log file over this size moves to `lumid.log.1` when lumid starts.
const LOG_ROTATE_BYTES: u64 = 10 * 1024 * 1024;

/// Children this process started, so that their exit can be observed and
/// reaped.
static CHILDREN: Mutex<Vec<Child>> = Mutex::new(Vec::new());
/// Where the log of each started lumid begins in the log file.
static LOG_STARTS: Mutex<Vec<(u32, u64)>> = Mutex::new(Vec::new());

pub async fn connect(addr: SocketAddr) -> Result<ControlClient<Channel>, Error> {
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .map_err(|err| Error::Daemon(err.to_string()))?
        .connect_timeout(CONNECT_TIMEOUT)
        .connect()
        .await
        .map_err(|err| Error::Daemon(format!("cannot reach lumid at {addr}: {err}")))?;
    Ok(ControlClient::new(channel))
}

/// The status of the lumid that answers at `addr`, if any.
pub async fn status(addr: SocketAddr) -> Option<StatusSnapshot> {
    let mut client = connect(addr).await.ok()?;
    let snapshot = tokio::time::timeout(Duration::from_secs(2), client.get_status(()))
        .await
        .ok()?
        .ok()?;
    Some(snapshot.into_inner())
}

pub async fn watch(addr: SocketAddr) -> Result<tonic::Streaming<StatusSnapshot>, Error> {
    let mut client = connect(addr).await?;
    Ok(client
        .watch_status(())
        .await
        .map_err(|err| Error::Daemon(err.message().to_owned()))?
        .into_inner())
}

pub async fn logs(
    addr: SocketAddr,
    backlog: u32,
    min_severity: i32,
    follow: bool,
) -> Result<tonic::Streaming<LogEntry>, Error> {
    let mut client = connect(addr).await?;
    Ok(client
        .tail_logs(TailLogsRequest {
            backlog_lines: backlog,
            min_severity,
            follow,
        })
        .await
        .map_err(|err| Error::Daemon(err.message().to_owned()))?
        .into_inner())
}

/// What runs at the control address of an installation.
#[derive(Debug)]
pub enum Probe {
    Stopped,
    /// A lumid answers. `ours` tells whether lumi started it.
    Running {
        snapshot: Box<StatusSnapshot>,
        ours: bool,
    },
    /// The process that lumi started is alive but does not answer.
    Unresponsive {
        pid: u32,
    },
}

pub async fn probe(home: &Home, addr: SocketAddr) -> Probe {
    let pid = home.read_pid();
    if let Some(snapshot) = status(addr).await {
        let ours = pid == Some(snapshot.pid);
        return Probe::Running {
            snapshot: Box::new(snapshot),
            ours,
        };
    }
    match pid {
        Some(pid) if alive(pid) => Probe::Unresponsive { pid },
        _ => Probe::Stopped,
    }
}

/// Finds lumid: `LUMID_BIN`, then beside this executable, then `PATH`.
pub fn binary() -> Result<PathBuf, Error> {
    if let Some(path) = std::env::var_os(BINARY_ENV) {
        return Ok(PathBuf::from(path));
    }
    let name = format!("lumid{}", std::env::consts::EXE_SUFFIX);
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        && dir.join(&name).is_file()
    {
        return Ok(dir.join(name));
    }
    std::env::var_os("PATH")
        .and_then(|paths| {
            std::env::split_paths(&paths)
                .map(|dir| dir.join(&name))
                .find(|path| path.is_file())
        })
        .ok_or_else(|| {
            Error::Daemon(format!(
                "cannot find {name}; install it beside lumi or set {BINARY_ENV}"
            ))
        })
}

/// Starts lumid detached from this terminal and records its process ID.
pub fn spawn(home: &Home) -> Result<u32, Error> {
    let binary = binary()?;
    let log = home.log_file();
    if let Some(dir) = log.parent() {
        std::fs::create_dir_all(dir).map_err(|source| Error::io(dir, source))?;
    }
    if std::fs::metadata(&log).is_ok_and(|metadata| metadata.len() > LOG_ROTATE_BYTES) {
        let _ = std::fs::rename(&log, log.with_extension("log.1"));
    }
    let output = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log)
        .map_err(|source| Error::io(&log, source))?;
    let log_start = output.metadata().map_or(0, |metadata| metadata.len());
    let errors = output
        .try_clone()
        .map_err(|source| Error::io(&log, source))?;
    let mut command = Command::new(&binary);
    command
        .arg("--config")
        .arg(home.lumid_config())
        .current_dir(home.root())
        .stdin(Stdio::null())
        .stdout(output)
        .stderr(errors);
    detach(&mut command);
    let child = command
        .spawn()
        .map_err(|source| Error::io(&binary, source))?;
    let pid = child.id();
    CHILDREN.lock().unwrap().push(child);
    LOG_STARTS.lock().unwrap().push((pid, log_start));
    home.write_pid(pid)?;
    Ok(pid)
}

#[cfg(unix)]
fn detach(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    // SAFETY: setsid is async-signal-safe and runs in the child before exec.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

#[cfg(windows)]
fn detach(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    const DETACHED_PROCESS: u32 = 0x0000_0008;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    command.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
}

#[cfg(not(any(unix, windows)))]
fn detach(_: &mut Command) {}

/// Whether a process is running. A child of this process that has exited is
/// reaped and counts as stopped.
pub fn alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    {
        let mut children = CHILDREN.lock().unwrap();
        if let Some(index) = children.iter().position(|child| child.id() == pid) {
            return match children[index].try_wait() {
                Ok(None) => true,
                _ => {
                    // The child has exited, so waiting only reaps it.
                    let _ = children.remove(index).wait();
                    false
                }
            };
        }
    }
    let pid = sysinfo::Pid::from_u32(pid);
    let Ok(mut system) = sysinfo::System::new() else {
        return false;
    };
    system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    system
        .process(pid)
        .is_some_and(|process| process.status() != sysinfo::ProcessStatus::Zombie)
}

fn terminate(pid: u32, force: bool) {
    // Signalling process 0 would reach the whole process group.
    if pid == 0 {
        return;
    }
    let target = sysinfo::Pid::from_u32(pid);
    let Ok(mut system) = sysinfo::System::new() else {
        return;
    };
    system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[target]), true);
    if let Some(process) = system.process(target)
        && (force || process.kill_with(sysinfo::Signal::Term).is_none())
    {
        process.kill();
    }
}

async fn wait_exit(pid: u32, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if !alive(pid) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    !alive(pid)
}

/// How a lumid was stopped.
#[derive(Debug, Eq, PartialEq)]
pub enum Stopped {
    NotRunning,
    Gracefully,
    Forced,
}

/// Stops the lumid of this installation: with the Shutdown call when it
/// answers, else with a termination signal, and by force after `timeout`.
pub async fn stop(home: &Home, addr: SocketAddr, timeout: Duration) -> Result<Stopped, Error> {
    let recorded = home.read_pid();
    let pid = match status(addr).await {
        Some(snapshot) => {
            let mut request = Request::new(ShutdownRequest {});
            if let Some(token) = home.read_token() {
                let value = format!("Bearer {token}")
                    .parse()
                    .map_err(|_| Error::Daemon("the control token is invalid".into()))?;
                request.metadata_mut().insert("authorization", value);
            }
            let mut client = connect(addr).await?;
            match client.shutdown(request).await {
                Ok(_) => {}
                Err(status) if status.code() == Code::PermissionDenied => {
                    return Err(Error::Busy(format!(
                        "the lumid at {addr} (process {}) belongs to another installation",
                        snapshot.pid
                    )));
                }
                // The node answers but cannot take the call, so fall back on
                // a signal below.
                Err(_) => terminate(snapshot.pid, false),
            }
            if snapshot.pid != 0 {
                snapshot.pid
            } else {
                // A lumid that predates the pid field.
                recorded.ok_or_else(|| {
                    Error::Daemon("lumid reports no process ID; stop it by hand".into())
                })?
            }
        }
        None => match recorded {
            Some(pid) if alive(pid) => {
                terminate(pid, false);
                pid
            }
            _ => {
                home.remove_pid();
                return Ok(Stopped::NotRunning);
            }
        },
    };
    let outcome = if wait_exit(pid, timeout).await {
        Stopped::Gracefully
    } else {
        terminate(pid, true);
        if !wait_exit(pid, Duration::from_secs(5)).await {
            return Err(Error::Daemon(format!("process {pid} does not exit")));
        }
        Stopped::Forced
    };
    if recorded == Some(pid) || recorded.is_some_and(|pid| !alive(pid)) {
        home.remove_pid();
    }
    Ok(outcome)
}

/// Starts lumid unless one already answers at `addr`.
pub async fn start(home: &Home, addr: SocketAddr) -> Result<u32, Error> {
    match probe(home, addr).await {
        Probe::Stopped => spawn(home),
        Probe::Running { snapshot, ours } => Err(Error::Busy(if ours {
            format!("lumid is already running (process {})", snapshot.pid)
        } else {
            format!("another lumid (process {}) is using {addr}", snapshot.pid)
        })),
        Probe::Unresponsive { pid } => Err(Error::Busy(format!(
            "lumid (process {pid}) is running but does not answer; run `lumi stop`"
        ))),
    }
}

/// Waits until a started lumid answers. It fails when the process exits,
/// with the end of its log.
pub async fn wait_started(
    home: &Home,
    addr: SocketAddr,
    pid: u32,
) -> Result<StatusSnapshot, Error> {
    let deadline = Instant::now() + START_TIMEOUT;
    loop {
        if !alive(pid) {
            return Err(Error::Daemon(format!(
                "lumid exited during startup:\n{}",
                run_log(home, pid, 8)
            )));
        }
        if let Some(snapshot) = status(addr).await
            && snapshot.pid == pid
        {
            return Ok(snapshot);
        }
        if Instant::now() >= deadline {
            terminate(pid, true);
            return Err(Error::Daemon(format!(
                "lumid did not answer at {addr} within {} s",
                START_TIMEOUT.as_secs()
            )));
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// The last lines of a log file.
/// The last lines that a lumid this process started wrote to the log.
pub fn run_log(home: &Home, pid: u32, lines: usize) -> String {
    let start = LOG_STARTS
        .lock()
        .unwrap()
        .iter()
        .find(|(known, _)| *known == pid)
        .map_or(0, |(_, start)| *start);
    let bytes = std::fs::read(home.log_file()).unwrap_or_default();
    let text = String::from_utf8_lossy(bytes.get(start as usize..).unwrap_or_default());
    let all: Vec<_> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

pub fn log_tail(path: &Path, lines: usize) -> String {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let all: Vec<_> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}
