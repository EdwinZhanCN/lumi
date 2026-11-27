//! What lumi learns about the machine it configures.

use std::path::{Path, PathBuf};

use lumi_config::Backend;

use crate::settings::Region;

#[derive(Clone, Debug)]
pub struct System {
    pub os: &'static str,
    pub arch: &'static str,
    /// Total physical memory in bytes.
    pub memory: Option<u64>,
    pub host_name: Option<String>,
    pub nvidia: bool,
    pub vulkan: bool,
}

impl System {
    pub fn detect() -> Self {
        let memory = sysinfo::System::new_with_specifics(
            sysinfo::RefreshKind::nothing()
                .with_memory(sysinfo::MemoryRefreshKind::nothing().with_ram()),
        )
        .map_or(0, |system| system.total_memory());
        Self {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            memory: (memory > 0).then_some(memory),
            host_name: sysinfo::System::host_name().ok(),
            nvidia: detect_nvidia(),
            vulkan: detect_vulkan(),
        }
    }

    pub fn platform_label(&self) -> String {
        let os = match self.os {
            "macos" => "macOS",
            "linux" => "Linux",
            "windows" => "Windows",
            other => other,
        };
        let arch = match self.arch {
            "aarch64" => "arm64",
            "x86_64" => "x86-64",
            other => other,
        };
        format!("{os} {arch}")
    }
}

/// Why a runtime cannot be chosen.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Unavailable {
    NoNvidiaDriver,
    NoVulkanLoader,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RuntimeOption {
    pub backend: Backend,
    pub experimental: bool,
    pub recommended: bool,
    pub unavailable: Option<Unavailable>,
}

impl RuntimeOption {
    pub fn available(&self) -> bool {
        self.unavailable.is_none()
    }
}

/// The runtimes of a platform, best first, as `docs/platform-support.md`
/// and the drivers linked into lumid allow.
pub fn runtime_options(system: &System) -> Vec<RuntimeOption> {
    let option = |backend, experimental, unavailable| RuntimeOption {
        backend,
        experimental,
        recommended: false,
        unavailable,
    };
    let nvidia = (!system.nvidia).then_some(Unavailable::NoNvidiaDriver);
    let vulkan = (!system.vulkan).then_some(Unavailable::NoVulkanLoader);
    let mut options = match (system.os, system.arch) {
        ("macos", "aarch64") => vec![
            option(Backend::Metal, false, None),
            option(Backend::Cpu, false, None),
        ],
        ("linux" | "windows", "x86_64") => vec![
            option(Backend::Cuda, false, nvidia),
            option(Backend::Vulkan, true, vulkan),
            option(Backend::Cpu, false, None),
        ],
        ("linux", "aarch64") => vec![
            option(Backend::Cpu, false, None),
            option(Backend::Cuda, true, nvidia),
            option(Backend::Vulkan, true, vulkan),
        ],
        ("windows", "aarch64") => vec![
            option(Backend::Cpu, false, None),
            option(Backend::Vulkan, true, vulkan),
            // NVIDIA RTX Spark.
            option(Backend::Cuda, true, nvidia),
        ],
        _ => vec![option(Backend::Cpu, false, None)],
    };
    if let Some(best) = options
        .iter_mut()
        .find(|option| option.available() && !option.experimental)
    {
        best.recommended = true;
    }
    options
}

/// The runtime to preselect: the recommended one.
pub fn default_runtime(options: &[RuntimeOption]) -> Backend {
    options
        .iter()
        .find(|option| option.recommended)
        .map_or(Backend::Cpu, |option| option.backend)
}

fn detect_nvidia() -> bool {
    if cfg!(target_os = "linux") {
        Path::new("/proc/driver/nvidia/version").exists() || in_path("nvidia-smi")
    } else if cfg!(windows) {
        system32().is_some_and(|dir| dir.join("nvcuda.dll").exists()) || in_path("nvidia-smi.exe")
    } else {
        false
    }
}

fn detect_vulkan() -> bool {
    if cfg!(target_os = "linux") {
        [
            "/usr/lib",
            "/usr/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
            "/lib/x86_64-linux-gnu",
            "/lib/aarch64-linux-gnu",
            "/usr/local/lib",
        ]
        .iter()
        .any(|dir| Path::new(dir).join("libvulkan.so.1").exists())
    } else if cfg!(windows) {
        system32().is_some_and(|dir| dir.join("vulkan-1.dll").exists())
    } else {
        false
    }
}

fn system32() -> Option<PathBuf> {
    std::env::var_os("SystemRoot").map(|root| PathBuf::from(root).join("System32"))
}

fn in_path(program: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(program).is_file()))
}

/// The download source to preselect: hf-mirror in mainland China time zones.
pub fn default_region() -> Region {
    let zone = time_zone().unwrap_or_default();
    if matches!(
        zone.as_str(),
        "Asia/Shanghai"
            | "Asia/Urumqi"
            | "Asia/Chongqing"
            | "Asia/Harbin"
            | "PRC"
            | "China Standard Time"
    ) {
        Region::Cn
    } else {
        Region::Other
    }
}

fn time_zone() -> Option<String> {
    if let Ok(zone) = std::env::var("TZ") {
        let zone = zone.trim_start_matches(':');
        if !zone.is_empty() {
            return Some(zone.to_owned());
        }
    }
    #[cfg(unix)]
    {
        // /etc/localtime links into the zoneinfo database, such as
        // /var/db/timezone/zoneinfo/Asia/Shanghai on macOS.
        let target = std::fs::read_link("/etc/localtime").ok()?;
        let text = target.to_string_lossy();
        let (_, zone) = text.split_once("zoneinfo/")?;
        Some(zone.to_owned())
    }
    #[cfg(windows)]
    {
        let output = std::process::Command::new("tzutil")
            .arg("/g")
            .output()
            .ok()?;
        Some(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    }
    #[cfg(not(any(unix, windows)))]
    None
}

/// A DNS label for the node, from the host name.
pub fn node_name(host_name: Option<&str>) -> String {
    let host = host_name.unwrap_or_default();
    let host = host.strip_suffix(".local").unwrap_or(host);
    let host = host.split('.').next().unwrap_or_default();
    let mut name = String::new();
    for c in host.chars() {
        if c.is_ascii_alphanumeric() {
            name.push(c.to_ascii_lowercase());
        } else if !name.ends_with('-') {
            name.push('-');
        }
    }
    let name: String = name.trim_matches('-').chars().take(50).collect();
    let name = name.trim_end_matches('-');
    if name.is_empty() {
        "lumi".into()
    } else {
        name.to_owned()
    }
}

/// The free space on the disk that holds `path`, or the nearest existing
/// parent of it.
pub fn free_space(path: &Path) -> Option<u64> {
    let mut existing = path;
    while !existing.exists() {
        existing = existing.parent()?;
    }
    let existing = existing.canonicalize().ok()?;
    let disks = sysinfo::Disks::new_with_refreshed_list().ok()?;
    disks
        .iter()
        .filter(|disk| existing.starts_with(disk.mount_point()))
        .max_by_key(|disk| disk.mount_point().as_os_str().len())
        .map(|disk| disk.available_space())
}

/// Whether a path is a system root or a home directory itself, which must
/// not hold the model cache.
pub fn is_dangerous_cache_dir(path: &Path) -> bool {
    if path.parent().is_none() {
        return true;
    }
    if std::env::home_dir().is_some_and(|home| home == path) {
        return true;
    }
    let text = path.to_string_lossy();
    if [
        "/bin", "/boot", "/dev", "/etc", "/lib", "/proc", "/sbin", "/sys", "/usr", "/System",
        "/Library", "/Users", "/home", "/var",
    ]
    .iter()
    .any(|root| text == *root)
    {
        return true;
    }
    // Windows paths compare without the drive and without case.
    let text = text.replace('\\', "/").to_ascii_lowercase();
    let text = text.trim_end_matches('/');
    let without_drive = match text.as_bytes() {
        [drive, b':', ..] if drive.is_ascii_alphabetic() => &text[2..],
        _ => return false,
    };
    [
        "/windows",
        "/program files",
        "/program files (x86)",
        "/programdata",
        "/users",
    ]
    .contains(&without_drive)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn system(os: &'static str, arch: &'static str, nvidia: bool, vulkan: bool) -> System {
        System {
            os,
            arch,
            memory: None,
            host_name: None,
            nvidia,
            vulkan,
        }
    }

    fn backends(options: &[RuntimeOption]) -> Vec<(Backend, bool, bool)> {
        options
            .iter()
            .map(|o| (o.backend, o.available(), o.recommended))
            .collect()
    }

    #[test]
    fn runtimes_follow_the_platform_matrix() {
        let mac = runtime_options(&system("macos", "aarch64", false, false));
        assert_eq!(
            backends(&mac),
            [(Backend::Metal, true, true), (Backend::Cpu, true, false)]
        );
        let nvidia = runtime_options(&system("linux", "x86_64", true, true));
        assert_eq!(default_runtime(&nvidia), Backend::Cuda);
        let plain = runtime_options(&system("windows", "x86_64", false, true));
        assert_eq!(default_runtime(&plain), Backend::Cpu);
        assert!(plain[0].unavailable == Some(Unavailable::NoNvidiaDriver));
        assert!(plain[1].experimental && plain[1].available());

        let arm = runtime_options(&system("windows", "aarch64", true, true));
        assert_eq!(
            backends(&arm),
            [
                (Backend::Cpu, true, true),
                (Backend::Vulkan, true, false),
                (Backend::Cuda, true, false)
            ]
        );
        let arm_without_nvidia = runtime_options(&system("windows", "aarch64", false, true));
        assert_eq!(
            arm_without_nvidia[2].unavailable,
            Some(Unavailable::NoNvidiaDriver)
        );
        let linux_arm = runtime_options(&system("linux", "aarch64", true, false));
        assert_eq!(linux_arm[1].backend, Backend::Cuda);
        assert!(linux_arm[1].available() && linux_arm[1].experimental);
        assert_eq!(linux_arm[2].unavailable, Some(Unavailable::NoVulkanLoader));
        let intel_mac = runtime_options(&system("macos", "x86_64", false, false));
        assert_eq!(backends(&intel_mac), [(Backend::Cpu, true, true)]);
    }

    #[test]
    fn node_names_are_dns_labels() {
        assert_eq!(node_name(Some("Studio-Mac.local")), "studio-mac");
        assert_eq!(node_name(Some("Alex's MacBook Pro")), "alex-s-macbook-pro");
        assert_eq!(node_name(Some("nas.lan")), "nas");
        assert_eq!(node_name(Some("我的电脑")), "lumi");
        assert_eq!(node_name(None), "lumi");
        let long = node_name(Some(&"a".repeat(80)));
        assert_eq!(long.len(), 50);
        assert!(lumi_config::is_node_name(&node_name(Some("--x--y--"))));
    }

    #[test]
    fn rejects_system_directories_for_the_cache() {
        assert!(is_dangerous_cache_dir(Path::new("/")));
        assert!(is_dangerous_cache_dir(Path::new("/usr")));
        assert!(is_dangerous_cache_dir(Path::new(r"C:\Windows")));
        assert!(is_dangerous_cache_dir(Path::new(r"c:\program files\")));
        assert!(!is_dangerous_cache_dir(Path::new(r"D:\lumi\models")));
        assert!(is_dangerous_cache_dir(&std::env::home_dir().unwrap()));
        assert!(!is_dangerous_cache_dir(
            &std::env::home_dir().unwrap().join(".lumi/models")
        ));
    }
}
