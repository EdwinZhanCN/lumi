//! `lumi` configures, starts, and watches lumid, the Lumi inference node.

mod apply;
mod capability;
mod cli;
mod daemon;
mod home;
mod i18n;
mod prune;
mod settings;
mod status;
mod system;
mod tui;
mod update;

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

use std::{path::Path, process::ExitCode};

use clap::Parser;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Io {
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// An argument or a configuration is invalid.
    #[error("{0}")]
    Invalid(String),
    /// Another lumi command or lumid holds what this command needs.
    #[error("{0}")]
    Busy(String),
    #[error("{0}")]
    Daemon(String),
    /// The new configuration or version did not start, and the previous one
    /// is back.
    #[error("{0}")]
    RolledBack(String),
    /// A release cannot be downloaded or installed.
    #[error("{0}")]
    Update(String),
    #[error("cancelled")]
    Cancelled,
}

impl Error {
    pub fn io(path: impl AsRef<Path>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.as_ref().to_path_buf(),
            source,
        }
    }

    /// The process exit status, as the lumi specification lists them.
    fn exit_code(&self) -> u8 {
        match self {
            Self::Invalid(_) => 2,
            Self::RolledBack(_) => 3,
            Self::Busy(_) => 4,
            Self::Io { .. } | Self::Daemon(_) | Self::Update(_) | Self::Cancelled => 1,
        }
    }
}

fn main() -> ExitCode {
    let cli = cli::Cli::parse();
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(err) => {
            eprintln!("lumi: {err}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(cli::run(cli)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Error::Cancelled) => ExitCode::from(1),
        Err(err) => {
            eprintln!("lumi: {err}");
            ExitCode::from(err.exit_code())
        }
    }
}
