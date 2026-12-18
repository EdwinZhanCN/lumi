//! Applying new settings: plan the change, check it, write both files, and
//! restart lumid, restoring the previous files if the new ones do not start.

use std::{net::SocketAddr, path::PathBuf, time::Duration};

use lumi_config::Config;

use crate::{
    Error,
    capability::{self, Capability, Footprint},
    daemon::{self, Probe},
    home::{self, Home},
    prune,
    settings::{self, Settings},
    system::{self, System},
};

/// The margin of free space that an installation leaves on the disk.
const DISK_MARGIN: u64 = 1_000_000_000;
/// The share of physical memory above which lumi warns.
const MEMORY_WARNING: f64 = 0.6;
pub const STOP_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Debug)]
pub struct Plan {
    pub settings: Settings,
    pub previous: Option<Settings>,
    pub config: Config,
    pub config_text: String,
    pub changes: Changes,
    pub checks: Vec<Check>,
}

#[derive(Clone, Debug, Default)]
pub struct Changes {
    pub added: Vec<Capability>,
    pub removed: Vec<Capability>,
    /// The semantic analysis model changes its embedding space, so Lumilio
    /// Photos must rebuild its semantic index.
    pub reindex: Option<Reindex>,
    pub total: Footprint,
    /// The bytes in the cache that the new settings no longer use.
    pub reclaimable: u64,
    /// Whether `lumid.toml` changes.
    pub config_changed: bool,
    pub settings_changed: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Reindex {
    pub from: String,
    pub to: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Check {
    /// The cache must not be a system or home directory.
    UnsafeCache(PathBuf),
    /// The download does not fit on the disk.
    DiskFull { needed: u64, free: u64 },
    /// The models may use more memory than lumi recommends.
    MemoryHigh { estimate: u64, total: u64 },
    /// The first start on a LAN address may ask for a firewall permission.
    Firewall,
}

impl Check {
    /// Whether the check prevents applying the plan.
    pub fn blocking(&self) -> bool {
        matches!(self, Self::UnsafeCache(_) | Self::DiskFull { .. })
    }
}

impl Plan {
    pub fn unchanged(&self) -> bool {
        !self.changes.config_changed && !self.changes.settings_changed
    }

    pub fn blocked(&self) -> bool {
        self.checks.iter().any(Check::blocking)
    }
}

/// Describes what applying `settings` would change.
pub fn plan(home: &Home, settings: Settings, system: &System) -> Result<Plan, Error> {
    settings.validate()?;
    let previous = Settings::load(&home.settings()).ok().flatten();
    let config = settings.render();
    let config_text = settings::render_lumid_toml(&config);
    let current_text = std::fs::read_to_string(home.lumid_config()).ok();
    let enabled = |settings: Option<&Settings>, capability| {
        settings.is_some_and(|settings| settings.enabled(capability))
    };
    let mut changes = Changes {
        config_changed: current_text.as_deref() != Some(config_text.as_str()),
        settings_changed: previous.as_ref() != Some(&settings),
        total: capability::total(&settings),
        reclaimable: prune::total(&prune::candidates(&settings)),
        ..Changes::default()
    };
    for capability in Capability::ALL {
        match (
            enabled(previous.as_ref(), capability),
            settings.enabled(capability),
        ) {
            (false, true) => changes.added.push(capability),
            (true, false) => changes.removed.push(capability),
            _ => {}
        }
    }
    if let (Some(from), Some(to)) = (
        previous.as_ref().and_then(Settings::semantic_space),
        settings.semantic_space(),
    ) && from != to
    {
        changes.reindex = Some(Reindex { from, to });
    }
    let mut checks = Vec::new();
    if system::is_dangerous_cache_dir(&settings.cache_dir) {
        checks.push(Check::UnsafeCache(settings.cache_dir.clone()));
    }
    if let Some(free) = system::free_space(&settings.cache_dir) {
        let needed = changes.total.additional;
        if needed > 0 && free < needed + DISK_MARGIN {
            checks.push(Check::DiskFull { needed, free });
        }
    }
    if let Some(total) = system.memory
        && changes.total.memory as f64 > total as f64 * MEMORY_WARNING
    {
        checks.push(Check::MemoryHigh {
            estimate: changes.total.memory,
            total,
        });
    }
    let on_lan = |settings: &Settings| !settings.network.inference_addr.ip().is_loopback();
    // A container has no host firewall prompt.
    let container = std::env::var_os("LUMI_CONTAINER").is_some();
    if !container && on_lan(&settings) && !previous.as_ref().is_some_and(on_lan) {
        checks.push(Check::Firewall);
    }
    Ok(Plan {
        settings,
        previous,
        config,
        config_text,
        changes,
        checks,
    })
}

/// When applying starts or restarts lumid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Start {
    /// Restart lumid if it runs; otherwise leave it stopped.
    IfRunning,
    /// Start or restart lumid.
    Always,
    Never,
}

/// A step of applying a plan.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Saved,
    Stopping,
    Starting,
    Started { pid: u32 },
    RollingBack { reason: String },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Outcome {
    Unchanged,
    Saved,
    Started { pid: u32 },
}

/// Writes the plan's files and starts lumid as `start` says. If the new
/// configuration does not start, the previous files come back, the previous
/// lumid restarts, and the result is [`Error::RolledBack`].
pub async fn commit(
    home: &Home,
    plan: &Plan,
    start: Start,
    mut on_event: impl FnMut(Event),
) -> Result<Outcome, Error> {
    if plan.blocked() {
        return Err(Error::Invalid("the plan does not pass its checks".into()));
    }
    let _lock = home.lock()?;
    let old_settings = read_optional(&home.settings())?;
    let old_config = read_optional(&home.lumid_config())?;
    let old_addr = old_config
        .as_deref()
        .and_then(|text| toml::from_str::<Config>(std::str::from_utf8(text).ok()?).ok())
        .map_or(plan.config.control_addr, |config| config.control_addr);
    let new_addr = plan.config.control_addr;
    let (running, foreign) = match daemon::probe(home, old_addr).await {
        Probe::Running { ours: true, .. } | Probe::Unresponsive { .. } => (true, None),
        Probe::Running {
            ours: false,
            snapshot,
        } => (false, Some(snapshot.pid)),
        Probe::Stopped => (false, None),
    };
    let should_start = match start {
        Start::Always => true,
        Start::IfRunning => running,
        Start::Never => false,
    };
    if should_start
        && old_addr == new_addr
        && let Some(pid) = foreign
    {
        return Err(Error::Busy(format!(
            "another lumid (process {pid}) is using {old_addr}"
        )));
    }
    if plan.unchanged() && (running || !should_start) {
        return Ok(Outcome::Unchanged);
    }
    std::fs::create_dir_all(&plan.settings.cache_dir)
        .map_err(|source| Error::io(&plan.settings.cache_dir, source))?;
    home::write_atomic(&home.lumid_config(), plan.config_text.as_bytes())?;
    plan.settings.save(&home.settings())?;
    on_event(Event::Saved);
    if !should_start {
        return Ok(Outcome::Saved);
    }
    if running {
        on_event(Event::Stopping);
        daemon::stop(home, old_addr, STOP_TIMEOUT).await?;
    }
    on_event(Event::Starting);
    let started = match start_and_wait(home, new_addr).await {
        Ok(pid) => pid,
        Err(err) => {
            let (Some(old_settings), Some(old_config)) = (old_settings, old_config) else {
                // A first configuration has nothing to return to.
                return Err(err);
            };
            on_event(Event::RollingBack {
                reason: err.to_string(),
            });
            home::write_atomic(&home.lumid_config(), &old_config)?;
            home::write_atomic(&home.settings(), &old_settings)?;
            if running && let Ok(pid) = start_and_wait(home, old_addr).await {
                on_event(Event::Started { pid });
            }
            return Err(Error::RolledBack(format!(
                "the new configuration did not start, so lumi restored the previous one: {err}"
            )));
        }
    };
    on_event(Event::Started { pid: started });
    Ok(Outcome::Started { pid: started })
}

pub async fn start_and_wait(home: &Home, addr: SocketAddr) -> Result<u32, Error> {
    let pid = daemon::start(home, addr).await?;
    daemon::wait_started(home, addr, pid).await?;
    Ok(pid)
}

fn read_optional(path: &std::path::Path) -> Result<Option<Vec<u8>>, Error> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(Error::io(path, source)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Region;
    use lumi_config::{Backend, catalog};

    fn home(name: &str) -> Home {
        let root = std::env::temp_dir().join(format!("lumi-apply-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        Home::locate(Some(root)).unwrap()
    }

    fn system() -> System {
        System {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            memory: Some(1_000_000_000_000),
            host_name: None,
            nvidia: false,
            vulkan: false,
        }
    }

    fn settings(home: &Home) -> Settings {
        let mut settings = Settings::defaults(
            Region::Other,
            Backend::Cpu,
            home.default_cache_dir(),
            "node".into(),
        );
        // Keep the test off the ports of any running lumid.
        settings.network.inference_addr = "0.0.0.0:59151".parse().unwrap();
        settings.network.control_addr = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        settings
    }

    #[test]
    fn plans_describe_the_change() {
        let home = home("plan");
        let first = plan(&home, settings(&home), &system()).unwrap();
        assert_eq!(
            first.changes.added,
            [Capability::Siglip, Capability::Face, Capability::Ocr]
        );
        assert!(first.changes.config_changed && first.changes.settings_changed);
        assert_eq!(first.changes.reindex, None);
        assert!(first.checks.contains(&Check::Firewall));
        assert!(first.changes.total.missing > 0);

        std::fs::create_dir_all(home.root()).unwrap();
        first.settings.save(&home.settings()).unwrap();
        std::fs::write(home.lumid_config(), &first.config_text).unwrap();
        let same = plan(&home, first.settings.clone(), &system()).unwrap();
        assert!(same.unchanged());
        assert!(!same.checks.contains(&Check::Firewall));

        let mut next = first.settings.clone();
        next.capabilities.siglip.model = catalog::SIGLIP2_SO400M.into();
        next.capabilities.ocr.enabled = false;
        let changed = plan(&home, next, &system()).unwrap();
        assert_eq!(changed.changes.removed, [Capability::Ocr]);
        assert_eq!(
            changed.changes.reindex,
            Some(Reindex {
                from: "siglip2-base-patch16-224/v1".into(),
                to: "siglip2-so400m-patch14-384/v1".into()
            })
        );
        std::fs::remove_dir_all(home.root()).unwrap();
    }

    #[test]
    fn memory_and_disk_checks() {
        let home = home("checks");
        let mut small = system();
        small.memory = Some(2_000_000_000);
        let plan = plan(&home, settings(&home), &small).unwrap();
        assert!(
            plan.checks
                .iter()
                .any(|check| matches!(check, Check::MemoryHigh { .. }))
        );
        assert!(!plan.blocked());

        let mut unsafe_cache = settings(&home);
        unsafe_cache.cache_dir = if cfg!(windows) { r"C:\Windows" } else { "/usr" }.into();
        let blocked = super::plan(&home, unsafe_cache, &system()).unwrap();
        assert!(blocked.blocked());
    }

    #[tokio::test]
    async fn saving_without_starting_writes_both_files() {
        let home = home("save");
        let plan = plan(&home, settings(&home), &system()).unwrap();
        let mut events = Vec::new();
        let outcome = commit(&home, &plan, Start::Never, |event| events.push(event))
            .await
            .unwrap();
        assert_eq!(outcome, Outcome::Saved);
        assert_eq!(events, [Event::Saved]);
        assert_eq!(
            std::fs::read_to_string(home.lumid_config()).unwrap(),
            plan.config_text
        );
        assert_eq!(
            Settings::load(&home.settings()).unwrap(),
            Some(plan.settings.clone())
        );
        let again = super::plan(&home, plan.settings.clone(), &system()).unwrap();
        assert_eq!(
            commit(&home, &again, Start::IfRunning, |_| {})
                .await
                .unwrap(),
            Outcome::Unchanged
        );
        std::fs::remove_dir_all(home.root()).unwrap();
    }
}
