//! The commands of `lumi`. Without a command, lumi opens its interface.

use std::{
    io::{IsTerminal, Write},
    net::SocketAddr,
    path::PathBuf,
    time::Duration,
};

use clap::{Args, Parser, Subcommand, ValueEnum};
use futures_util::StreamExt;
use lumi_config::{Backend, Config};
use serde_json::json;

use crate::{
    Error,
    apply::{self, Check, Event, Outcome, Start},
    capability::{self, Capability},
    control::Severity,
    daemon::{self, Probe, Stopped},
    home::{self, Home},
    i18n::{self, Lang},
    prune,
    settings::{self, BIOCLIP_DATASETS, Region, SIGLIP_MODELS, Settings},
    status::{self, Speeds},
    system::{self, System},
    tui, update,
};

#[derive(Debug, Parser)]
#[command(
    name = "lumi",
    version,
    about = "Configure and run lumid, the Lumi inference node"
)]
pub struct Cli {
    /// The lumi home directory (default: $LUMI_HOME or ~/.lumi).
    #[arg(long, global = true, value_name = "DIR")]
    home: Option<PathBuf>,
    /// The interface language: zh-CN or en (default: from the locale).
    #[arg(long, global = true, value_name = "LANG")]
    lang: Option<String>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start lumid and follow it until its models are ready.
    Start {
        /// Return once lumid answers instead of following its models.
        #[arg(long)]
        no_wait: bool,
    },
    /// Stop lumid.
    Stop {
        /// Seconds to wait before stopping lumid by force.
        #[arg(long, default_value_t = 10, value_name = "SECONDS")]
        timeout: u64,
    },
    /// Stop lumid if it runs, then start it.
    Restart {
        #[arg(long)]
        no_wait: bool,
    },
    /// Show lumid and its models.
    Status {
        /// Keep showing changes until interrupted.
        #[arg(long)]
        watch: bool,
        /// Print JSON, one object per line.
        #[arg(long)]
        json: bool,
    },
    /// Show lumid's log.
    Logs {
        /// Keep showing new entries.
        #[arg(short, long)]
        follow: bool,
        /// The lowest severity to show.
        #[arg(long, value_enum, default_value_t = Level::Info)]
        level: Level,
        /// The number of earlier entries to show.
        #[arg(short = 'n', long, default_value_t = 100)]
        lines: u32,
    },
    /// Change the configuration without the interface and apply it.
    Apply(Box<ApplyArgs>),
    /// Remove the model files that the configuration no longer uses.
    Prune {
        /// Remove without asking.
        #[arg(long)]
        yes: bool,
    },
    /// Install the newest lumi and lumid, and restart lumid if it runs.
    Update {
        /// Install this release, such as v0.1.0, even if it is older.
        #[arg(long, value_name = "TAG")]
        version: Option<String>,
        /// Only show whether a newer release exists.
        #[arg(long, conflicts_with = "yes")]
        check: bool,
        /// Update without asking.
        #[arg(long, short)]
        yes: bool,
        /// Return once lumid answers instead of following its models.
        #[arg(long)]
        no_wait: bool,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

impl Level {
    fn severity(self) -> Severity {
        match self {
            Self::Debug => Severity::Debug,
            Self::Info => Severity::Info,
            Self::Warn => Severity::Warn,
            Self::Error => Severity::Error,
        }
    }
}

#[derive(Debug, Args)]
struct ApplyArgs {
    /// Capabilities to turn on: siglip, face, ocr, bioclip.
    #[arg(long, value_delimiter = ',', value_name = "IDS")]
    enable: Vec<String>,
    /// Capabilities to turn off.
    #[arg(long, value_delimiter = ',', value_name = "IDS")]
    disable: Vec<String>,
    #[arg(long, value_name = "MODEL")]
    siglip_model: Option<String>,
    #[arg(long, value_name = "DATASET")]
    bioclip_dataset: Option<String>,
    /// The download source: cn (hf-mirror.com) or other (huggingface.co).
    #[arg(long)]
    region: Option<String>,
    /// The inference runtime: cpu, metal, cuda, vulkan, or auto, the one
    /// lumi recommends for this machine.
    #[arg(long)]
    runtime: Option<String>,
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<String>,
    /// LAN discovery with mDNS: on or off.
    #[arg(long, value_name = "on|off")]
    discovery: Option<String>,
    /// The name the node advertises, or auto, derived from the host name.
    #[arg(long)]
    node_name: Option<String>,
    #[arg(long, value_name = "ADDR")]
    inference_addr: Option<SocketAddr>,
    #[arg(long, value_name = "ADDR")]
    control_addr: Option<SocketAddr>,
    /// Apply and start lumid without asking.
    #[arg(long, short)]
    yes: bool,
    /// Save the configuration without starting or restarting lumid.
    #[arg(long, conflicts_with = "no_wait")]
    no_start: bool,
    /// Return once lumid answers instead of following its models.
    #[arg(long)]
    no_wait: bool,
    /// Print JSON events, one per line.
    #[arg(long)]
    json: bool,
}

/// What every command needs to know.
pub struct Context {
    pub home: Home,
    pub lang: Lang,
    pub system: System,
}

impl Context {
    pub fn saved_settings(&self) -> Result<Option<Settings>, Error> {
        Settings::load(&self.home.settings())
    }

    /// The first-run settings for this machine.
    pub fn default_settings(&self) -> Settings {
        let runtimes = system::runtime_options(&self.system);
        Settings::defaults(
            system::default_region(),
            system::default_runtime(&runtimes),
            self.home.default_cache_dir(),
            system::node_name(self.system.host_name.as_deref()),
        )
    }

    /// Where the lumid of this installation answers: the address of the
    /// rendered configuration, which a running lumid uses.
    pub fn control_addr(&self) -> SocketAddr {
        Config::load(&self.home.lumid_config())
            .map(|config| config.control_addr)
            .ok()
            .or_else(|| {
                self.saved_settings()
                    .ok()
                    .flatten()
                    .map(|settings| settings.network.control_addr)
            })
            .unwrap_or(SocketAddr::from(([127, 0, 0, 1], settings::CONTROL_PORT)))
    }

    fn require_config(&self) -> Result<(), Error> {
        if self.home.lumid_config().is_file() {
            Ok(())
        } else {
            Err(Error::Invalid(
                "lumi is not configured yet; run `lumi` or `lumi apply` first".into(),
            ))
        }
    }
}

pub async fn run(cli: Cli) -> Result<(), Error> {
    let context = Context {
        home: Home::locate(cli.home)?,
        lang: Lang::detect(cli.lang.as_deref()),
        system: System::detect(),
    };
    match cli.command {
        None => tui::run(context).await,
        Some(Command::Start { no_wait }) => start(&context, no_wait).await,
        Some(Command::Stop { timeout }) => stop(&context, Duration::from_secs(timeout)).await,
        Some(Command::Restart { no_wait }) => {
            context.require_config()?;
            {
                let _lock = context.home.lock()?;
                daemon::stop(
                    &context.home,
                    context.control_addr(),
                    Duration::from_secs(10),
                )
                .await?;
            }
            start(&context, no_wait).await
        }
        Some(Command::Status { watch, json }) => show_status(&context, watch, json).await,
        Some(Command::Logs {
            follow,
            level,
            lines,
        }) => logs(&context, follow, level, lines).await,
        Some(Command::Apply(args)) => apply_command(&context, *args).await,
        Some(Command::Prune { yes }) => prune_command(&context, yes),
        Some(Command::Update {
            version,
            check,
            yes,
            no_wait,
        }) => update_command(&context, version.as_deref(), check, yes, no_wait).await,
    }
}

async fn start(context: &Context, no_wait: bool) -> Result<(), Error> {
    context.require_config()?;
    let addr = context.control_addr();
    let started = {
        let _lock = context.home.lock()?;
        match daemon::probe(&context.home, addr).await {
            Probe::Running {
                snapshot,
                ours: true,
            } => {
                println!("lumid is already running (process {})", snapshot.pid);
                None
            }
            _ => {
                let pid = daemon::start(&context.home, addr).await?;
                daemon::wait_started(&context.home, addr, pid).await?;
                println!("{} (pid {pid})", context.lang.text().started);
                Some(pid)
            }
        }
    };
    if !no_wait {
        follow(context, addr, false, started).await?;
    }
    Ok(())
}

async fn stop(context: &Context, timeout: Duration) -> Result<(), Error> {
    let _lock = context.home.lock()?;
    match daemon::stop(&context.home, context.control_addr(), timeout).await? {
        Stopped::NotRunning => println!("lumid is not running"),
        Stopped::Gracefully => println!("lumid stopped"),
        Stopped::Forced => println!("lumid did not stop in time and was killed"),
    }
    Ok(())
}

/// Shows the models of a running lumid until they settle. Interrupting only
/// stops following; lumid keeps running.
async fn follow(
    context: &Context,
    addr: SocketAddr,
    json: bool,
    pid: Option<u32>,
) -> Result<(), Error> {
    let mut stream = daemon::watch(addr).await?;
    let mut speeds = Speeds::default();
    let mut printer = Printer::new(json);
    let interrupt = tokio::signal::ctrl_c();
    tokio::pin!(interrupt);
    loop {
        tokio::select! {
            _ = &mut interrupt => {
                printer.finish();
                if !json {
                    println!("lumid keeps running; `lumi stop` stops it");
                }
                return Ok(());
            }
            item = stream.next() => match item {
                Some(Ok(snapshot)) => {
                    speeds.observe(&snapshot);
                    printer.show(context.lang, &snapshot, &speeds);
                    if status::settled(&snapshot) {
                        printer.finish();
                        let failed = snapshot
                            .models
                            .iter()
                            .filter(|m| !m.error.is_empty())
                            .count();
                        return if failed == 0 {
                            Ok(())
                        } else {
                            Err(Error::Daemon(format!(
                                "{failed} model(s) failed; `lumi logs` shows why"
                            )))
                        };
                    }
                }
                _ => {
                    printer.finish();
                    let tail = match pid {
                        Some(pid) => daemon::run_log(&context.home, pid, 8),
                        None => daemon::log_tail(&context.home.log_file(), 8),
                    };
                    let gone = pid.is_none_or(|pid| !daemon::alive(pid));
                    return Err(Error::Daemon(if gone {
                        format!("lumid exited:\n{tail}")
                    } else {
                        "lost the connection to lumid".into()
                    }));
                }
            }
        }
    }
}

/// Prints snapshots: redrawn in place on a terminal, as changed lines in a
/// pipe, or as JSON lines.
struct Printer {
    json: bool,
    terminal: bool,
    drawn: usize,
    last: Vec<String>,
}

impl Printer {
    fn new(json: bool) -> Self {
        Self {
            json,
            terminal: std::io::stdout().is_terminal(),
            drawn: 0,
            last: Vec::new(),
        }
    }

    fn show(&mut self, lang: Lang, snapshot: &crate::control::StatusSnapshot, speeds: &Speeds) {
        if self.json {
            println!(
                "{}",
                json!({"event": "status", "status": status::json(snapshot)})
            );
            return;
        }
        let lines = status::report(lang, snapshot, speeds, self.terminal);
        let mut stdout = std::io::stdout().lock();
        if self.terminal {
            if self.drawn > 0 {
                let _ = crossterm::queue!(
                    stdout,
                    crossterm::cursor::MoveToPreviousLine(self.drawn as u16),
                    crossterm::terminal::Clear(crossterm::terminal::ClearType::FromCursorDown)
                );
            }
            for line in &lines {
                let _ = writeln!(stdout, "{line}");
            }
            self.drawn = lines.len();
        } else {
            // Without a terminal, print the lines whose state changed, and
            // leave out the byte counts that change all the time.
            let stable: Vec<String> = lines.iter().map(|line| strip_progress(line)).collect();
            for (index, line) in stable.iter().enumerate() {
                if self.last.get(index) != Some(line) {
                    let _ = writeln!(stdout, "{}", line.trim_start());
                }
            }
            self.last = stable;
        }
        let _ = stdout.flush();
    }

    fn finish(&mut self) {
        self.drawn = 0;
    }
}

/// A status line without its byte counts, speed, and time left.
fn strip_progress(line: &str) -> String {
    line.split("  ")
        .take_while(|part| !part.contains('/'))
        .collect::<Vec<_>>()
        .join("  ")
}

async fn show_status(context: &Context, watch: bool, json: bool) -> Result<(), Error> {
    let addr = context.control_addr();
    let text = context.lang.text();
    match daemon::probe(&context.home, addr).await {
        Probe::Running { snapshot, ours } => {
            if !ours && !json {
                println!(
                    "note: this lumid (process {}) was not started by this lumi home",
                    snapshot.pid
                );
            }
            if watch {
                let mut printer = Printer::new(json);
                let mut speeds = Speeds::default();
                let mut stream = daemon::watch(addr).await?;
                let interrupt = tokio::signal::ctrl_c();
                tokio::pin!(interrupt);
                loop {
                    tokio::select! {
                        _ = &mut interrupt => return Ok(()),
                        item = stream.next() => match item {
                            Some(Ok(snapshot)) => {
                                speeds.observe(&snapshot);
                                printer.show(context.lang, &snapshot, &speeds);
                            }
                            _ => {
                                printer.finish();
                                println!("{}", text.lumid_stopped);
                                return Ok(());
                            }
                        }
                    }
                }
            }
            if json {
                println!("{}", status::json(&snapshot));
            } else {
                for line in status::report(context.lang, &snapshot, &Speeds::default(), true) {
                    println!("{line}");
                }
            }
        }
        Probe::Unresponsive { pid } => {
            if json {
                println!(
                    "{}",
                    json!({"running": true, "responding": false, "pid": pid})
                );
            } else {
                println!("✕ {} (pid {pid})", text.lumid_unresponsive);
            }
        }
        Probe::Stopped => {
            if json {
                println!("{}", json!({"running": false}));
            } else {
                println!("○ {}", text.lumid_stopped);
            }
        }
    }
    Ok(())
}

async fn logs(context: &Context, follow: bool, level: Level, lines: u32) -> Result<(), Error> {
    let addr = context.control_addr();
    match daemon::logs(addr, lines, level.severity() as i32, follow).await {
        Ok(mut stream) => {
            let interrupt = tokio::signal::ctrl_c();
            tokio::pin!(interrupt);
            loop {
                tokio::select! {
                    _ = &mut interrupt => return Ok(()),
                    item = stream.next() => match item {
                        Some(Ok(entry)) => println!("{}", status::log_line(&entry)),
                        Some(Err(status)) => return Err(Error::Daemon(status.message().to_owned())),
                        None => return Ok(()),
                    }
                }
            }
        }
        Err(_) => {
            // lumid is not running; its last output is in the log file.
            let path = context.home.log_file();
            if !path.exists() {
                return Err(Error::Daemon(
                    "lumid is not running and has no log yet".into(),
                ));
            }
            println!("{}", daemon::log_tail(&path, lines as usize));
            if follow {
                eprintln!("lumid is not running, so there is nothing to follow");
            }
            Ok(())
        }
    }
}

/// Applies the command's changes to the saved or the default settings.
fn edit_settings(context: &Context, args: &ApplyArgs) -> Result<Settings, Error> {
    let mut settings = context
        .saved_settings()?
        .unwrap_or_else(|| context.default_settings());
    let capability = |id: &str| {
        Capability::from_id(id.trim()).ok_or_else(|| {
            Error::Invalid(format!(
                "unknown capability {id}; use siglip, face, ocr, or bioclip"
            ))
        })
    };
    for id in &args.enable {
        settings.set_enabled(capability(id)?, true);
    }
    for id in &args.disable {
        settings.set_enabled(capability(id)?, false);
    }
    if let Some(model) = &args.siglip_model {
        if !SIGLIP_MODELS.contains(&model.as_str()) {
            return Err(Error::Invalid(format!(
                "unknown model {model}; use {}",
                SIGLIP_MODELS.join(" or ")
            )));
        }
        settings.capabilities.siglip.model = model.clone();
    }
    if let Some(dataset) = &args.bioclip_dataset {
        if !BIOCLIP_DATASETS.contains(&dataset.as_str()) {
            return Err(Error::Invalid(format!(
                "unknown dataset {dataset}; use {}",
                BIOCLIP_DATASETS.join(" or ")
            )));
        }
        settings.capabilities.bioclip.dataset = dataset.clone();
    }
    if let Some(region) = &args.region {
        settings.region = match region.as_str() {
            "cn" => Region::Cn,
            "other" => Region::Other,
            _ => return Err(Error::Invalid("--region must be cn or other".into())),
        };
    }
    if let Some(runtime) = &args.runtime {
        let options = system::runtime_options(&context.system);
        // auto chooses again on every apply, so a machine that gains or loses
        // a GPU driver moves to the runtime it now supports.
        let backend: Backend = if runtime == "auto" {
            system::default_runtime(&options)
        } else {
            runtime
                .parse()
                .map_err(|_| Error::Invalid(format!("unknown runtime {runtime}")))?
        };
        match options.iter().find(|option| option.backend == backend) {
            Some(option) if option.available() => settings.runtime = backend,
            Some(option) => {
                return Err(Error::Invalid(format!(
                    "{runtime} cannot run here: {}",
                    context
                        .lang
                        .text()
                        .unavailable(option.unavailable.expect("unavailable"))
                )));
            }
            None => {
                return Err(Error::Invalid(format!(
                    "{runtime} is not a runtime of {}",
                    context.system.platform_label()
                )));
            }
        }
    }
    if let Some(dir) = &args.cache_dir {
        let path = home::expand_tilde(dir);
        settings.cache_dir = if path.is_absolute() {
            path
        } else {
            std::env::current_dir()
                .map_err(|source| Error::io(".", source))?
                .join(path)
        };
    }
    if let Some(discovery) = &args.discovery {
        settings.network.discovery = match discovery.as_str() {
            "on" | "true" => true,
            "off" | "false" => false,
            _ => return Err(Error::Invalid("--discovery must be on or off".into())),
        };
    }
    if let Some(name) = &args.node_name {
        settings.network.node_name = if name == "auto" {
            system::node_name(context.system.host_name.as_deref())
        } else {
            name.clone()
        };
    }
    if let Some(addr) = args.inference_addr {
        settings.network.inference_addr = addr;
    }
    if let Some(addr) = args.control_addr {
        settings.network.control_addr = addr;
    }
    Ok(settings)
}

async fn apply_command(context: &Context, args: ApplyArgs) -> Result<(), Error> {
    let settings = edit_settings(context, &args)?;
    let plan = apply::plan(&context.home, settings, &context.system)?;
    let text = context.lang.text();
    if args.json {
        println!("{}", plan_json(&plan));
    } else {
        print_plan(context.lang, &plan);
    }
    if plan.blocked() {
        return Err(Error::Invalid(
            "the configuration does not pass its checks".into(),
        ));
    }
    let running = matches!(
        daemon::probe(&context.home, context.control_addr()).await,
        Probe::Running { ours: true, .. } | Probe::Unresponsive { .. }
    );
    if plan.unchanged() && (running || args.no_start) {
        if !args.json {
            println!("{}", text.unchanged);
        }
        return Ok(());
    }
    if !args.yes {
        if plan.changes.reindex.is_some() && !ask(&format!("{}?", text.reindex_ack), false)? {
            return Err(Error::Cancelled);
        }
        if !ask("Apply these changes?", false)? {
            return Err(Error::Cancelled);
        }
    }
    let start = if args.no_start {
        Start::Never
    } else if running || args.yes || ask("Start lumid now?", true)? {
        Start::Always
    } else {
        Start::Never
    };
    let json = args.json;
    let outcome = apply::commit(&context.home, &plan, start, |event| {
        if json {
            println!("{}", event_json(&event));
            return;
        }
        match event {
            Event::Saved => println!("{}", text.saved),
            Event::Stopping => println!("{}", text.stopping),
            Event::Starting => println!("{}", text.starting),
            Event::Started { pid } => println!("{} (pid {pid})", text.started),
            // The final error carries the reason.
            Event::RollingBack { .. } => println!("{}", text.rolling_back),
        }
    })
    .await?;
    match outcome {
        Outcome::Started { pid } if !args.no_wait => {
            follow(context, plan.config.control_addr, json, Some(pid)).await
        }
        Outcome::Unchanged if !json => {
            println!("{}", text.unchanged);
            Ok(())
        }
        _ => Ok(()),
    }
}

fn print_plan(lang: Lang, plan: &apply::Plan) {
    let text = lang.text();
    let names = |capabilities: &[Capability]| {
        capabilities
            .iter()
            .map(|capability| capability.label(lang))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let label_width = plan
        .settings
        .enabled_capabilities()
        .map(|capability| unicode_width::UnicodeWidthStr::width(capability.label(lang)))
        .max()
        .unwrap_or(0)
        + 2;
    for capability in plan.settings.enabled_capabilities() {
        let footprint = capability::footprint(&plan.settings, capability);
        println!(
            "  ● {}{}  {} · {} {}",
            status::pad(capability.label(lang), label_width),
            status::pad(
                capability::option_label(plan.settings.model_id(capability)),
                18
            ),
            i18n::bytes(footprint.disk),
            text.memory,
            i18n::memory(footprint.memory)
        );
    }
    let total = plan.changes.total;
    println!(
        "  {} {} ({} {}) · {} {} · {} {} · {} {}",
        text.disk,
        i18n::bytes(total.disk),
        text.to_download,
        i18n::bytes(total.missing),
        text.memory,
        i18n::memory(total.memory),
        text.runtime,
        i18n::backend_name(plan.settings.runtime),
        text.source,
        text.region(plan.settings.region),
    );
    if !plan.changes.added.is_empty() {
        println!("  {}: {}", text.added, names(&plan.changes.added));
    }
    if !plan.changes.removed.is_empty() {
        println!("  {}: {}", text.removed, names(&plan.changes.removed));
    }
    if let Some(reindex) = &plan.changes.reindex {
        println!(
            "  ! {}: {} → {}",
            text.reindex_title, reindex.from, reindex.to
        );
        println!("    {}", text.reindex_note);
    }
    if plan.changes.reclaimable > 0 {
        println!(
            "  {} {}",
            text.reclaimable,
            i18n::bytes(plan.changes.reclaimable)
        );
    }
    for check in &plan.checks {
        let mark = if check.blocking() { "✕" } else { "!" };
        println!("  {mark} {}", text.check(check));
    }
}

fn plan_json(plan: &apply::Plan) -> serde_json::Value {
    let ids = |capabilities: &[Capability]| capabilities.iter().map(|c| c.id()).collect::<Vec<_>>();
    let checks: Vec<_> = plan
        .checks
        .iter()
        .map(|check| {
            let (kind, detail) = match check {
                Check::UnsafeCache(path) => ("unsafe_cache", json!({"path": path})),
                Check::DiskFull { needed, free } => {
                    ("disk_full", json!({"needed": needed, "free": free}))
                }
                Check::MemoryHigh { estimate, total } => {
                    ("memory_high", json!({"estimate": estimate, "total": total}))
                }
                Check::Firewall => ("firewall", json!({})),
            };
            json!({"check": kind, "blocking": check.blocking(), "detail": detail})
        })
        .collect();
    json!({
        "event": "plan",
        "unchanged": plan.unchanged(),
        "enabled": plan.settings.enabled_capabilities().map(Capability::id).collect::<Vec<_>>(),
        "added": ids(&plan.changes.added),
        "removed": ids(&plan.changes.removed),
        "reindex": plan.changes.reindex.as_ref().map(|r| json!({"from": r.from, "to": r.to})),
        "disk_bytes": plan.changes.total.disk,
        "download_bytes": plan.changes.total.missing,
        "memory_bytes": plan.changes.total.memory,
        "reclaimable_bytes": plan.changes.reclaimable,
        "checks": checks,
    })
}

fn event_json(event: &Event) -> serde_json::Value {
    match event {
        Event::Saved => json!({"event": "saved"}),
        Event::Stopping => json!({"event": "stopping"}),
        Event::Starting => json!({"event": "starting"}),
        Event::Started { pid } => json!({"event": "started", "pid": pid}),
        Event::RollingBack { reason } => json!({"event": "rolling_back", "reason": reason}),
    }
}

fn prune_command(context: &Context, yes: bool) -> Result<(), Error> {
    let Some(settings) = context.saved_settings()? else {
        return Err(Error::Invalid("lumi is not configured yet".into()));
    };
    let config_path = context.home.lumid_config();
    let current = config_path
        .is_file()
        .then(|| Config::load(&config_path))
        .transpose()
        .map_err(|err| Error::Invalid(err.to_string()))?;
    let candidates = prune::candidates_with_config(&settings, current.as_ref());
    if candidates.is_empty() {
        println!("Nothing to remove");
        return Ok(());
    }
    for candidate in &candidates {
        println!(
            "  {:>9}  {}",
            i18n::bytes(candidate.bytes),
            home::display_path(&candidate.path)
        );
    }
    let total = prune::total(&candidates);
    println!("  {:>9}  in {} files", i18n::bytes(total), candidates.len());
    if !yes && !ask("Remove these files?", false)? {
        return Err(Error::Cancelled);
    }
    let _lock = context.home.lock()?;
    let removed = prune::remove(&settings.cache_dir, &candidates)?;
    println!("Freed {}", i18n::bytes(removed));
    Ok(())
}

/// Replaces lumi and lumid with a release. A running lumid is stopped and
/// started on the new version; if that does not start, the previous lumid
/// comes back and lumi stays as it was.
async fn update_command(
    context: &Context,
    version: Option<&str>,
    check: bool,
    yes: bool,
    no_wait: bool,
) -> Result<(), Error> {
    let text = context.lang.text();
    // The container image sets LUMI_CONTAINER. Binaries replaced inside a
    // container are lost when it is recreated, so the image is what updates.
    if !check && std::env::var_os("LUMI_CONTAINER").is_some() {
        return Err(Error::Invalid(
            "this lumi runs from a container image; pull a newer image instead".into(),
        ));
    }
    let install = update::Install::current()?;
    install.clean();
    let source = update::Source::new(update::base_url())?;
    let tag = match version {
        Some(version) => update::tag(version)?,
        None => source.latest().await?,
    };
    let release = update::parse_tag(&tag)?;
    let installed = install.installed();
    let lumid = installed
        .lumid
        .as_ref()
        .map_or_else(|| "not installed".to_owned(), ToString::to_string);
    println!("lumi   {} → {release}", installed.lumi);
    println!("lumid  {lumid} → {release}");
    if !update::needed(&installed, &release, version.is_some()) {
        println!("Up to date with {tag}");
        return Ok(());
    }
    if check {
        println!("`lumi update` installs {tag}");
        return Ok(());
    }
    if !yes && !ask(&format!("Install {tag}?"), true)? {
        return Err(Error::Cancelled);
    }
    println!("Downloading {}", update::asset_name(update::TARGET));
    let unpacked = source
        .fetch(&tag, update::TARGET, &context.home.update_dir())
        .await?;
    install.stage("lumid", &unpacked.lumid)?;
    install.stage("lumi", &unpacked.lumi)?;

    let addr = context.control_addr();
    let started = {
        let _lock = context.home.lock()?;
        let running = matches!(
            daemon::probe(&context.home, addr).await,
            Probe::Running { ours: true, .. } | Probe::Unresponsive { .. }
        );
        if running {
            println!("{}", text.stopping);
            daemon::stop(&context.home, addr, apply::STOP_TIMEOUT).await?;
        }
        install.swap("lumid")?;
        let started = if running {
            println!("{}", text.starting);
            match apply::start_and_wait(&context.home, addr).await {
                Ok(pid) => Some(pid),
                Err(err) => {
                    println!("{}", text.rolling_back);
                    install.restore("lumid")?;
                    install.clean();
                    if let Ok(pid) = apply::start_and_wait(&context.home, addr).await {
                        println!("{} (pid {pid})", text.started);
                    }
                    let _ = std::fs::remove_dir_all(&unpacked.dir);
                    return Err(Error::RolledBack(format!(
                        "lumid {release} did not start, so lumi restored lumid {lumid}: {err}"
                    )));
                }
            }
        } else {
            None
        };
        install.swap("lumi")?;
        started
    };
    install.clean();
    let _ = std::fs::remove_dir_all(&unpacked.dir);
    println!("Installed {tag} in {}", home::display_path(install.dir()));
    match started {
        Some(pid) => {
            println!("{} (pid {pid})", text.started);
            if !no_wait {
                follow(context, addr, false, Some(pid)).await?;
            }
        }
        None => println!("lumid is not running; `lumi start` starts the new version"),
    }
    Ok(())
}

/// Asks a yes-or-no question on the terminal.
fn ask(question: &str, default: bool) -> Result<bool, Error> {
    if !std::io::stdin().is_terminal() {
        return Err(Error::Invalid(format!(
            "{question} Pass --yes to answer without a terminal"
        )));
    }
    let hint = if default { "[Y/n]" } else { "[y/N]" };
    print!("{question} {hint} ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    std::io::stdin()
        .read_line(&mut answer)
        .map_err(|source| Error::io("stdin", source))?;
    Ok(match answer.trim().to_ascii_lowercase().as_str() {
        "" => default,
        "y" | "yes" => true,
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_line_parses() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
        let cli = Cli::try_parse_from([
            "lumi",
            "apply",
            "--enable",
            "siglip,bioclip",
            "--disable",
            "ocr",
            "--yes",
        ])
        .unwrap();
        let Some(Command::Apply(args)) = cli.command else {
            panic!("apply");
        };
        assert_eq!(args.enable, ["siglip", "bioclip"]);
        assert!(args.yes);

        let cli = Cli::try_parse_from(["lumi", "update", "--version", "v0.1.0", "-y"]).unwrap();
        let Some(Command::Update { version, yes, .. }) = cli.command else {
            panic!("update");
        };
        assert_eq!(version.as_deref(), Some("v0.1.0"));
        assert!(yes);
        assert!(Cli::try_parse_from(["lumi", "update", "--check", "--yes"]).is_err());
    }

    #[test]
    fn auto_runtime_is_the_recommended_one() {
        let root = std::env::temp_dir().join(format!("lumi-cli-auto-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let context = |os, arch, nvidia| Context {
            home: Home::locate(Some(root.clone())).unwrap(),
            lang: Lang::En,
            system: System {
                os,
                arch,
                memory: None,
                host_name: None,
                nvidia,
                vulkan: true,
            },
        };
        let runtime = |context: &Context, value: &str| {
            let cli = Cli::try_parse_from(["lumi", "apply", "--runtime", value]).unwrap();
            let Some(Command::Apply(args)) = cli.command else {
                panic!("apply");
            };
            edit_settings(context, &args).map(|settings| settings.runtime)
        };
        let gpu = context("linux", "x86_64", true);
        assert_eq!(runtime(&gpu, "auto").unwrap(), Backend::Cuda);
        let plain = context("linux", "x86_64", false);
        assert_eq!(runtime(&plain, "auto").unwrap(), Backend::Cpu);
        // Vulkan is experimental, so auto never picks it, but it can be named.
        assert_eq!(runtime(&plain, "vulkan").unwrap(), Backend::Vulkan);
        assert!(runtime(&plain, "cuda").is_err());
        assert!(runtime(&plain, "gpu").is_err());
        let mac = context("macos", "aarch64", false);
        assert_eq!(runtime(&mac, "auto").unwrap(), Backend::Metal);
    }

    #[test]
    fn auto_node_name_follows_the_host_name() {
        let root = std::env::temp_dir().join(format!("lumi-cli-name-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let context = Context {
            home: Home::locate(Some(root)).unwrap(),
            lang: Lang::En,
            system: System {
                os: "linux",
                arch: "x86_64",
                memory: None,
                host_name: Some("Radxa-X4.lan".into()),
                nvidia: false,
                vulkan: false,
            },
        };
        let name = |value: &str| {
            let cli = Cli::try_parse_from(["lumi", "apply", "--node-name", value]).unwrap();
            let Some(Command::Apply(args)) = cli.command else {
                panic!("apply");
            };
            edit_settings(&context, &args).unwrap().network.node_name
        };
        assert_eq!(name("auto"), "radxa-x4");
        assert_eq!(name("nas"), "nas");
    }

    #[test]
    fn pipes_see_state_changes_only() {
        let line = "  图像语义分析  siglip2-base-patch16-224   ◐ 下载中  560/789 MB  12 MB/s  20s";
        assert_eq!(
            strip_progress(line),
            "  图像语义分析  siglip2-base-patch16-224   ◐ 下载中"
        );
        assert_eq!(strip_progress("lumid  ● 就绪"), "lumid  ● 就绪");
    }
}
