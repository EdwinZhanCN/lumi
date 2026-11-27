//! Reading lumid's status snapshots: labels, download speed, and the plain
//! and JSON forms that the commands print.

use std::{
    collections::{HashMap, VecDeque},
    time::{Duration, Instant, SystemTime},
};

use serde_json::{Value, json};

use crate::{
    capability::Capability,
    control::{LogEntry, ModelPhase, ModelStatus, Phase, Severity, StatusSnapshot},
    i18n::{self, Lang, Text},
};

/// How a state reads at a glance. Every tone comes with a symbol and words,
/// so no state depends on color alone.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tone {
    Muted,
    Busy,
    Ok,
    Error,
}

#[derive(Clone, Copy, Debug)]
pub struct Badge {
    pub symbol: &'static str,
    pub label: &'static str,
    pub tone: Tone,
}

pub fn model_badge(text: &Text, phase: i32) -> Badge {
    let (symbol, label, tone) = match ModelPhase::try_from(phase).unwrap_or_default() {
        ModelPhase::Unspecified => ("○", text.phase_waiting, Tone::Muted),
        ModelPhase::Downloading => ("◐", text.phase_downloading, Tone::Busy),
        ModelPhase::Loading => ("◐", text.phase_loading, Tone::Busy),
        ModelPhase::WarmingUp => ("◐", text.phase_warming, Tone::Busy),
        ModelPhase::Ready => ("●", text.phase_ready, Tone::Ok),
        ModelPhase::Failed => ("✕", text.phase_failed, Tone::Error),
    };
    Badge {
        symbol,
        label,
        tone,
    }
}

pub fn node_badge(text: &Text, phase: i32) -> Badge {
    let (symbol, label, tone) = match Phase::try_from(phase).unwrap_or_default() {
        Phase::Unspecified | Phase::Starting => ("◐", text.node_starting, Tone::Busy),
        Phase::Ready => ("●", text.node_ready, Tone::Ok),
        Phase::Failed => ("✕", text.node_failed, Tone::Error),
        Phase::Stopping => ("◐", text.node_stopping, Tone::Busy),
    };
    Badge {
        symbol,
        label,
        tone,
    }
}

/// Whether a model is still working toward ready.
pub fn model_busy(status: &ModelStatus) -> bool {
    !matches!(
        ModelPhase::try_from(status.phase).unwrap_or_default(),
        ModelPhase::Ready | ModelPhase::Failed
    )
}

/// Whether every model has finished starting, well or not.
pub fn settled(snapshot: &StatusSnapshot) -> bool {
    snapshot.phase != Phase::Starting as i32 && !snapshot.models.iter().any(model_busy)
}

pub fn model_id(status: &ModelStatus) -> &str {
    status.model.as_ref().map_or("", |model| model.id.as_str())
}

/// The capability name of a model, or its ID for a model lumi does not know.
pub fn model_label(lang: Lang, status: &ModelStatus) -> String {
    let id = model_id(status);
    Capability::of_model(id).map_or_else(|| id.to_owned(), |c| c.label(lang).to_owned())
}

/// The models of a snapshot in capability order.
pub fn sorted_models(snapshot: &StatusSnapshot) -> Vec<&ModelStatus> {
    let mut models: Vec<_> = snapshot.models.iter().collect();
    models.sort_by_key(|status| {
        (
            Capability::of_model(model_id(status)).map_or(usize::MAX, |c| c as usize),
            model_id(status).to_owned(),
        )
    });
    models
}

pub fn uptime(snapshot: &StatusSnapshot) -> Option<Duration> {
    let started = snapshot.started_at.as_ref()?;
    let started =
        SystemTime::UNIX_EPOCH.checked_add(Duration::new(started.seconds.try_into().ok()?, 0))?;
    SystemTime::now().duration_since(started).ok()
}

/// A short duration such as `20s`, `4m`, or `2h 5m`.
pub fn duration(value: Duration) -> String {
    let seconds = value.as_secs();
    match seconds {
        0..60 => format!("{seconds}s"),
        60..3600 => format!("{}m", seconds / 60),
        3600..86400 => format!("{}h {}m", seconds / 3600, seconds % 3600 / 60),
        _ => format!("{}d {}h", seconds / 86400, seconds % 86400 / 3600),
    }
}

/// Download speeds from consecutive snapshots.
#[derive(Default)]
pub struct Speeds {
    samples: HashMap<String, VecDeque<(Instant, u64)>>,
}

const SPEED_WINDOW: Duration = Duration::from_secs(5);

impl Speeds {
    pub fn observe(&mut self, snapshot: &StatusSnapshot) {
        let now = Instant::now();
        self.samples.retain(|id, _| {
            snapshot
                .models
                .iter()
                .any(|status| model_id(status) == id && status.download.is_some())
        });
        for status in &snapshot.models {
            let Some(download) = &status.download else {
                continue;
            };
            let samples = self.samples.entry(model_id(status).to_owned()).or_default();
            if samples
                .back()
                .is_some_and(|&(_, done)| done > download.bytes_done)
            {
                samples.clear();
            }
            samples.push_back((now, download.bytes_done));
            while samples.len() > 2 && now - samples[0].0 > SPEED_WINDOW {
                samples.pop_front();
            }
        }
    }

    /// Bytes per second over the last few seconds.
    pub fn rate(&self, id: &str) -> Option<f64> {
        let samples = self.samples.get(id)?;
        let (&(first, from), &(last, to)) = (samples.front()?, samples.back()?);
        let seconds = (last - first).as_secs_f64();
        (seconds >= 0.5 && to > from).then(|| (to - from) as f64 / seconds)
    }

    /// The speed and the time left of a download.
    pub fn describe(&self, status: &ModelStatus) -> Option<(String, Option<String>)> {
        let download = status.download.as_ref()?;
        let rate = self.rate(model_id(status))?;
        let eta = download.bytes_total.map(|total| {
            let left = total.saturating_sub(download.bytes_done) as f64 / rate;
            duration(Duration::from_secs_f64(left.min(1e7)))
        });
        Some((format!("{}/s", i18n::bytes(rate as u64)), eta))
    }
}

/// `done/total` in the unit of the total.
pub fn progress_bytes(done: u64, total: Option<u64>) -> String {
    let Some(total) = total else {
        return i18n::bytes(done);
    };
    let (scale, unit) = if total >= 1_000_000_000 {
        (1e9, "GB")
    } else {
        (1e6, "MB")
    };
    let digits = usize::from(unit == "GB") * 2;
    format!(
        "{:.digits$}/{:.digits$} {unit}",
        done as f64 / scale,
        total as f64 / scale
    )
}

/// The lines that describe a snapshot in plain text. Without `live`, the
/// lines leave out the uptime, so they change only with the state.
pub fn report(lang: Lang, snapshot: &StatusSnapshot, speeds: &Speeds, live: bool) -> Vec<String> {
    let text = lang.text();
    let node = node_badge(text, snapshot.phase);
    let mut header = format!("lumid  {} {}", node.symbol, node.label);
    if !snapshot.version.is_empty() {
        header.push_str(&format!(" · v{}", snapshot.version));
    }
    if snapshot.pid != 0 {
        header.push_str(&format!(" · pid {}", snapshot.pid));
    }
    if let Some(uptime) = uptime(snapshot).filter(|_| live) {
        header.push_str(&format!(" · {} {}", text.uptime, duration(uptime)));
    }
    let mut lines = vec![header];
    if !snapshot.error.is_empty() {
        lines.push(format!("  {}", snapshot.error));
    }
    let models = sorted_models(snapshot);
    let label_width = models
        .iter()
        .map(|status| unicode_width::UnicodeWidthStr::width(model_label(lang, status).as_str()))
        .max()
        .unwrap_or(0);
    for status in models {
        let badge = model_badge(text, status.phase);
        let label = model_label(lang, status);
        let mut line = format!(
            "  {}  {:<26} {} {}",
            pad(&label, label_width),
            model_id(status),
            badge.symbol,
            badge.label
        );
        if let Some(download) = &status.download {
            line.push_str(&format!(
                "  {}",
                progress_bytes(download.bytes_done, download.bytes_total)
            ));
            if let Some((speed, eta)) = speeds.describe(status) {
                line.push_str(&format!("  {speed}"));
                if let Some(eta) = eta {
                    line.push_str(&format!("  {eta}"));
                }
            }
        }
        lines.push(line);
        if !status.error.is_empty() {
            lines.push(format!("      {}", status.error));
        }
    }
    lines
}

/// Pads a string to a display width.
pub fn pad(value: &str, width: usize) -> String {
    let used = unicode_width::UnicodeWidthStr::width(value);
    format!("{value}{}", " ".repeat(width.saturating_sub(used)))
}

fn phase_name(phase: i32) -> &'static str {
    match Phase::try_from(phase).unwrap_or_default() {
        Phase::Unspecified => "unspecified",
        Phase::Starting => "starting",
        Phase::Ready => "ready",
        Phase::Failed => "failed",
        Phase::Stopping => "stopping",
    }
}

fn model_phase_name(phase: i32) -> &'static str {
    match ModelPhase::try_from(phase).unwrap_or_default() {
        ModelPhase::Unspecified => "waiting",
        ModelPhase::Downloading => "downloading",
        ModelPhase::Loading => "loading",
        ModelPhase::WarmingUp => "warming_up",
        ModelPhase::Ready => "ready",
        ModelPhase::Failed => "failed",
    }
}

pub fn json(snapshot: &StatusSnapshot) -> Value {
    let models: Vec<_> = sorted_models(snapshot)
        .into_iter()
        .map(|status| {
            json!({
                "id": model_id(status),
                "revision": status.model.as_ref().map(|m| m.revision.as_str()),
                "capability": Capability::of_model(model_id(status)).map(Capability::id),
                "phase": model_phase_name(status.phase),
                "backend": status.backend,
                "error": (!status.error.is_empty()).then_some(&status.error),
                "download": status.download.as_ref().map(|d| json!({
                    "bytes_done": d.bytes_done,
                    "bytes_total": d.bytes_total,
                })),
            })
        })
        .collect();
    json!({
        "running": true,
        "pid": snapshot.pid,
        "instance_id": snapshot.instance_id,
        "version": snapshot.version,
        "phase": phase_name(snapshot.phase),
        "error": (!snapshot.error.is_empty()).then_some(&snapshot.error),
        "uptime_seconds": uptime(snapshot).map(|d| d.as_secs()),
        "models": models,
    })
}

pub fn severity_name(severity: i32) -> &'static str {
    match Severity::try_from(severity).unwrap_or_default() {
        Severity::Unspecified => "",
        Severity::Debug => "DEBUG",
        Severity::Info => "INFO",
        Severity::Warn => "WARN",
        Severity::Error => "ERROR",
    }
}

/// The local time of a log entry, as `HH:MM:SS`.
pub fn log_time(entry: &LogEntry) -> String {
    entry
        .timestamp
        .as_ref()
        .and_then(|t| jiff::Timestamp::new(t.seconds, t.nanos).ok())
        .map(|t| {
            t.to_zoned(jiff::tz::TimeZone::system())
                .strftime("%H:%M:%S")
                .to_string()
        })
        .unwrap_or_default()
}

pub fn log_line(entry: &LogEntry) -> String {
    format!(
        "{} {:<5} {}",
        log_time(entry),
        severity_name(entry.severity),
        entry.message
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::DownloadProgress;
    use crate::home_native::v2::ModelRef;

    fn downloading(id: &str, done: u64) -> ModelStatus {
        ModelStatus {
            model: Some(ModelRef {
                id: id.into(),
                revision: "v1".into(),
            }),
            phase: ModelPhase::Downloading as i32,
            download: Some(DownloadProgress {
                bytes_done: done,
                bytes_total: Some(1_000_000_000),
            }),
            ..ModelStatus::default()
        }
    }

    #[test]
    fn formats_durations_and_progress() {
        assert_eq!(duration(Duration::from_secs(20)), "20s");
        assert_eq!(duration(Duration::from_secs(250)), "4m");
        assert_eq!(duration(Duration::from_secs(7500)), "2h 5m");
        assert_eq!(progress_bytes(560_000_000, Some(789_000_000)), "560/789 MB");
        assert_eq!(
            progress_bytes(1_500_000_000, Some(4_120_000_000)),
            "1.50/4.12 GB"
        );
    }

    #[test]
    fn orders_models_by_capability_and_settles() {
        let mut snapshot = StatusSnapshot {
            phase: Phase::Starting as i32,
            models: vec![
                downloading("pp-ocrv6-tiny", 0),
                downloading("siglip2-base-patch16-224", 0),
            ],
            ..StatusSnapshot::default()
        };
        let ids: Vec<_> = sorted_models(&snapshot).into_iter().map(model_id).collect();
        assert_eq!(ids, ["siglip2-base-patch16-224", "pp-ocrv6-tiny"]);
        assert!(!settled(&snapshot));
        snapshot.phase = Phase::Ready as i32;
        for model in &mut snapshot.models {
            model.phase = ModelPhase::Ready as i32;
            model.download = None;
        }
        assert!(settled(&snapshot));
        assert_eq!(json(&snapshot)["models"][0]["capability"], "siglip");
    }

    #[test]
    fn speed_needs_two_samples() {
        let mut speeds = Speeds::default();
        let id = "siglip2-base-patch16-224";
        let snapshot = |done| StatusSnapshot {
            models: vec![downloading(id, done)],
            ..StatusSnapshot::default()
        };
        speeds.observe(&snapshot(0));
        assert_eq!(speeds.rate(id), None);
        std::thread::sleep(Duration::from_millis(600));
        speeds.observe(&snapshot(6_000_000));
        let rate = speeds.rate(id).unwrap();
        assert!(rate > 5e6 && rate < 1.1e7, "{rate}");
        speeds.observe(&StatusSnapshot::default());
        assert_eq!(speeds.rate(id), None);
    }
}
