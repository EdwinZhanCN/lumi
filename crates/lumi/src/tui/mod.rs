//! The full-screen interface: configure capabilities, apply, and watch lumid.

mod app;
mod hit;
mod theme;
mod view;

use std::{io, net::SocketAddr, time::Duration};

use crossterm::{
    event::{DisableMouseCapture, EnableMouseCapture, Event, EventStream, MouseEventKind},
    execute,
};
use futures_util::StreamExt;
use tokio::sync::{mpsc, watch};

use crate::{Error, cli::Context, control::Severity, daemon, home::Home};

use app::{App, DaemonState, LogLine, Update};

/// The spinner runs at 10 frames per second, and only while something moves.
const FRAME: Duration = Duration::from_millis(100);
/// How many earlier log lines a new log stream starts with.
const LOG_BACKLOG: u32 = 200;

/// Restores the terminal, mouse capture included, however the interface ends.
struct Terminal {
    mouse: bool,
}

impl Terminal {
    fn set_mouse(&mut self, enable: bool) -> io::Result<()> {
        if enable != self.mouse {
            if enable {
                execute!(io::stdout(), EnableMouseCapture)?;
            } else {
                execute!(io::stdout(), DisableMouseCapture)?;
            }
            self.mouse = enable;
        }
        Ok(())
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        if self.mouse {
            let _ = execute!(io::stdout(), DisableMouseCapture);
        }
        ratatui::restore();
    }
}

pub async fn run(context: Context) -> Result<(), Error> {
    let (updates, mut received) = mpsc::unbounded_channel();
    let (addr, addr_changes) = watch::channel(context.control_addr());
    let home = context.home.clone();
    let mut app = App::new(context, updates.clone(), addr)?;
    let status_watcher = tokio::spawn(watch_daemon(
        home.clone(),
        addr_changes.clone(),
        updates.clone(),
    ));
    let log_watcher = tokio::spawn(watch_logs(home, addr_changes, updates));

    let terminal_error = |source| Error::io("terminal", source);
    let mut terminal = ratatui::try_init().map_err(terminal_error)?;
    let mut guard = Terminal { mouse: false };
    let mut events = EventStream::new();
    let mut ticks = tokio::time::interval(FRAME);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let result = loop {
        if let Err(source) = guard.set_mouse(app.mouse_captured) {
            break Err(terminal_error(source));
        }
        if let Err(source) = terminal.draw(|frame| view::draw(frame, &mut app)) {
            break Err(terminal_error(source));
        }
        if app.quit {
            break Ok(());
        }
        // Wait for something that changes the screen.
        loop {
            tokio::select! {
                event = events.next() => {
                    match event {
                        Some(Ok(Event::Key(key))) => app.key(key),
                        Some(Ok(Event::Mouse(mouse))) if app.mouse_captured => {
                            let hovered = app.pointer.hovered.clone();
                            let pressed = app.pointer.pressed.clone();
                            app.mouse(mouse);
                            // A move redraws only when it changes a highlight.
                            if mouse.kind == MouseEventKind::Moved
                                && hovered == app.pointer.hovered
                                && pressed == app.pointer.pressed
                            {
                                continue;
                            }
                        }
                        Some(Ok(Event::Resize(..))) => {}
                        Some(Ok(_)) => continue,
                        Some(Err(_)) | None => app.quit = true,
                    }
                    break;
                }
                Some(update) = received.recv() => {
                    app.update(update);
                    break;
                }
                _ = ticks.tick() => {
                    if app.animating() {
                        app.tick();
                        break;
                    }
                }
            }
        }
    };
    drop(guard);
    status_watcher.abort();
    log_watcher.abort();
    result
}

/// Waits a second, or less if the control address changes. Returns false
/// when the interface is gone.
async fn pause(addr: &mut watch::Receiver<SocketAddr>) -> bool {
    tokio::select! {
        _ = tokio::time::sleep(Duration::from_secs(1)) => true,
        changed = addr.changed() => changed.is_ok(),
    }
}

/// Follows the lumid at the current control address and reports every change
/// of its state. It reconnects every second while lumid is unreachable.
async fn watch_daemon(
    home: Home,
    mut addr: watch::Receiver<SocketAddr>,
    updates: mpsc::UnboundedSender<Update>,
) {
    loop {
        let current = *addr.borrow_and_update();
        match daemon::watch(current).await {
            Ok(mut stream) => loop {
                tokio::select! {
                    item = stream.next() => match item {
                        Some(Ok(snapshot)) => {
                            let ours = home.read_pid() == Some(snapshot.pid);
                            let state = DaemonState::Running { snapshot: Box::new(snapshot), ours };
                            if updates.send(Update::Daemon(state)).is_err() {
                                return;
                            }
                        }
                        _ => break,
                    },
                    changed = addr.changed() => {
                        if changed.is_err() {
                            return;
                        }
                        break;
                    }
                }
            },
            Err(_) => {
                let state = match home.read_pid() {
                    Some(pid) if daemon::alive(pid) => DaemonState::Unresponsive { pid },
                    _ => DaemonState::Stopped,
                };
                if updates.send(Update::Daemon(state)).is_err() || !pause(&mut addr).await {
                    return;
                }
            }
        }
    }
}

/// Streams lumid's log. Each connection starts over with lumid's recent
/// lines; while no lumid answers, the end of the log file stands in once.
async fn watch_logs(
    home: Home,
    mut addr: watch::Receiver<SocketAddr>,
    updates: mpsc::UnboundedSender<Update>,
) {
    let mut from_file = false;
    loop {
        let current = *addr.borrow_and_update();
        match daemon::logs(current, LOG_BACKLOG, Severity::Debug as i32, true).await {
            Ok(mut stream) => {
                from_file = false;
                if updates.send(Update::LogReset).is_err() {
                    return;
                }
                loop {
                    tokio::select! {
                        item = stream.next() => match item {
                            Some(Ok(entry)) => {
                                if updates.send(Update::Log(LogLine::from_entry(&entry))).is_err() {
                                    return;
                                }
                            }
                            _ => break,
                        },
                        changed = addr.changed() => {
                            if changed.is_err() {
                                return;
                            }
                            break;
                        }
                    }
                }
            }
            Err(_) => {
                if !from_file {
                    from_file = true;
                    let tail = daemon::log_tail(&home.log_file(), LOG_BACKLOG as usize);
                    let _ = updates.send(Update::LogReset);
                    for line in tail.lines().filter(|line| !line.is_empty()) {
                        let _ = updates.send(Update::Log(LogLine::from_file(line)));
                    }
                }
                if !pause(&mut addr).await {
                    return;
                }
            }
        }
    }
}
