//! The files that lumi keeps in its home directory.

use std::{
    fs::File,
    io::Write,
    path::{Path, PathBuf},
};

use crate::Error;

/// The lumi home directory, `~/.lumi` unless `--home` or `LUMI_HOME` names
/// another.
#[derive(Clone, Debug)]
pub struct Home {
    root: PathBuf,
}

impl Home {
    pub fn locate(explicit: Option<PathBuf>) -> Result<Self, Error> {
        let root = explicit
            .or_else(|| std::env::var_os("LUMI_HOME").map(PathBuf::from))
            .or_else(|| std::env::home_dir().map(|home| home.join(".lumi")))
            .ok_or_else(|| {
                Error::Invalid("cannot find the home directory; set LUMI_HOME".into())
            })?;
        let root = if root.is_absolute() {
            root
        } else {
            std::env::current_dir()
                .map_err(|source| Error::io(".", source))?
                .join(root)
        };
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The user's choices.
    pub fn settings(&self) -> PathBuf {
        self.root.join("lumi.toml")
    }

    /// The lumid configuration that lumi renders from the settings.
    pub fn lumid_config(&self) -> PathBuf {
        self.root.join("lumid.toml")
    }

    pub fn pid_file(&self) -> PathBuf {
        self.root.join("lumid.pid")
    }

    /// The control token that lumid writes beside its configuration.
    pub fn token_file(&self) -> PathBuf {
        self.root.join("lumid.token")
    }

    pub fn log_file(&self) -> PathBuf {
        self.root.join("logs").join("lumid.log")
    }

    /// Where `lumi update` downloads and unpacks a release.
    pub fn update_dir(&self) -> PathBuf {
        self.root.join("update")
    }

    pub fn default_cache_dir(&self) -> PathBuf {
        self.root.join("models")
    }

    /// Takes the lock that serializes the commands that change lumi's files
    /// or lumid. It is released when the returned value drops.
    pub fn lock(&self) -> Result<HomeLock, Error> {
        std::fs::create_dir_all(&self.root).map_err(|source| Error::io(&self.root, source))?;
        let path = self.root.join("lumi.lock");
        let file = File::create(&path).map_err(|source| Error::io(&path, source))?;
        match file.try_lock() {
            Ok(()) => Ok(HomeLock(file)),
            Err(std::fs::TryLockError::WouldBlock) => Err(Error::Busy(
                "another lumi command is changing this installation".into(),
            )),
            Err(std::fs::TryLockError::Error(source)) => Err(Error::io(&path, source)),
        }
    }

    pub fn read_pid(&self) -> Option<u32> {
        std::fs::read_to_string(self.pid_file())
            .ok()?
            .trim()
            .parse()
            .ok()
    }

    pub fn write_pid(&self, pid: u32) -> Result<(), Error> {
        write_atomic(&self.pid_file(), pid.to_string().as_bytes())
    }

    pub fn remove_pid(&self) {
        let _ = std::fs::remove_file(self.pid_file());
    }

    pub fn read_token(&self) -> Option<String> {
        let token = std::fs::read_to_string(self.token_file()).ok()?;
        let token = token.trim();
        (!token.is_empty()).then(|| token.to_owned())
    }
}

pub struct HomeLock(#[allow(dead_code)] File);

/// Replaces a file so that readers see either the old or the new contents.
pub fn write_atomic(path: &Path, contents: &[u8]) -> Result<(), Error> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|source| Error::io(parent, source))?;
    }
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".tmp");
    let temporary = path.with_file_name(name);
    let mut file = File::create(&temporary).map_err(|source| Error::io(&temporary, source))?;
    file.write_all(contents)
        .and_then(|()| file.sync_all())
        .map_err(|source| Error::io(&temporary, source))?;
    std::fs::rename(&temporary, path).map_err(|source| Error::io(path, source))
}

/// Expands a leading `~` to the home directory.
pub fn expand_tilde(path: &str) -> PathBuf {
    let path = path.trim();
    if let Some(rest) = path.strip_prefix('~')
        && (rest.is_empty() || rest.starts_with('/') || rest.starts_with('\\'))
        && let Some(home) = std::env::home_dir()
    {
        return home.join(rest.trim_start_matches(['/', '\\']));
    }
    PathBuf::from(path)
}

/// Shortens a path under the home directory to start with `~`.
pub fn display_path(path: &Path) -> String {
    if let Some(home) = std::env::home_dir()
        && let Ok(rest) = path.strip_prefix(&home)
    {
        if rest.as_os_str().is_empty() {
            return "~".into();
        }
        return format!("~{}{}", std::path::MAIN_SEPARATOR, rest.display());
    }
    path.display().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tilde_round_trips() {
        let home = std::env::home_dir().unwrap();
        assert_eq!(expand_tilde("~/models"), home.join("models"));
        assert_eq!(expand_tilde("~"), home);
        assert_eq!(expand_tilde("/data/lumi"), PathBuf::from("/data/lumi"));
        assert_eq!(expand_tilde("~other"), PathBuf::from("~other"));
        assert_eq!(
            display_path(&home.join("models")),
            format!("~{}models", std::path::MAIN_SEPARATOR)
        );
    }

    #[test]
    fn one_command_holds_the_lock() {
        let root = std::env::temp_dir().join(format!("lumi-home-{}", std::process::id()));
        let home = Home::locate(Some(root.clone())).unwrap();
        let held = home.lock().unwrap();
        assert!(matches!(home.lock(), Err(Error::Busy(_))));
        drop(held);
        home.lock().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }
}
