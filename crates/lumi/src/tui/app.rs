//! The state of the interface and what each key and click does to it.

use std::{collections::VecDeque, net::SocketAddr, path::PathBuf, time::Duration};

use crossterm::event::{
    KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use lumi_config::Backend;
use ratatui::layout::{Position, Rect};
use tokio::sync::{mpsc, watch};
use unicode_width::UnicodeWidthChar;

use crate::{
    Error,
    apply::{self, Outcome, Plan, Start},
    capability::{self, Capability, Footprint},
    cli::Context,
    control::{LogEntry, Phase, Severity, StatusSnapshot},
    daemon, home,
    i18n::{BusyKind, Lang, NoticeKind, ValidationError},
    settings::{BIOCLIP_DATASETS, Region, SIGLIP_MODELS, Settings},
    status::{self, Speeds, Tone},
    system::{self, RuntimeOption},
};

use super::{
    hit::{HitAction, HitMap, PointerState, Row, ScreenTab},
    theme::Theme,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConfirmFocus {
    Acknowledge,
    StartAfter,
    Cancel,
    Apply,
}

pub struct Confirm {
    pub plan: Plan,
    pub acknowledged: bool,
    pub start_after: bool,
    pub focus: ConfirmFocus,
    /// Whether this installation's lumid runs, so applying restarts it.
    pub running: bool,
}

impl Confirm {
    pub fn focusable(&self) -> Vec<ConfirmFocus> {
        let mut items = Vec::new();
        if self.plan.changes.reindex.is_some() {
            items.push(ConfirmFocus::Acknowledge);
        }
        if !self.running {
            items.push(ConfirmFocus::StartAfter);
        }
        items.extend([ConfirmFocus::Cancel, ConfirmFocus::Apply]);
        items
    }

    pub fn can_apply(&self) -> bool {
        !self.plan.blocked() && (self.plan.changes.reindex.is_none() || self.acknowledged)
    }
}

pub enum Screen {
    Config,
    Confirm(Box<Confirm>),
    Status,
}

#[derive(Clone, Debug)]
pub enum DaemonState {
    Unknown,
    Stopped,
    Unresponsive {
        pid: u32,
    },
    Running {
        snapshot: Box<StatusSnapshot>,
        ours: bool,
    },
}

/// A field being edited, with a cursor counted in characters.
pub struct EditState {
    pub row: Row,
    pub buffer: String,
    pub cursor: usize,
    pub error: Option<ValidationError>,
}

impl EditState {
    pub fn new(row: Row, buffer: String) -> Self {
        Self {
            row,
            cursor: buffer.chars().count(),
            buffer,
            error: None,
        }
    }

    fn len(&self) -> usize {
        self.buffer.chars().count()
    }

    fn byte_index(&self, index: usize) -> usize {
        self.buffer
            .char_indices()
            .nth(index)
            .map_or(self.buffer.len(), |(byte, _)| byte)
    }

    fn insert(&mut self, c: char) {
        let at = self.byte_index(self.cursor);
        self.buffer.insert(at, c);
        self.cursor += 1;
        self.error = None;
    }

    fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let start = self.byte_index(self.cursor - 1);
        let end = self.byte_index(self.cursor);
        self.buffer.replace_range(start..end, "");
        self.cursor -= 1;
        self.error = None;
    }

    fn delete(&mut self) {
        if self.cursor >= self.len() {
            return;
        }
        let start = self.byte_index(self.cursor);
        let end = self.byte_index(self.cursor + 1);
        self.buffer.replace_range(start..end, "");
        self.error = None;
    }

    /// Puts the cursor at the character drawn `column` cells into a view
    /// that starts at the character `view_start`.
    pub fn move_to_column(&mut self, view_start: usize, column: u16) {
        let target = column as usize;
        let mut cells = 0;
        let mut index = view_start;
        for c in self.buffer.chars().skip(view_start) {
            let width = c.width().unwrap_or(1);
            // A click on the right half of a character lands after it.
            if cells + width / 2 >= target || cells + width > target {
                break;
            }
            cells += width;
            index += 1;
        }
        self.cursor = index.min(self.len());
    }
}

pub struct Notice {
    pub tone: Tone,
    pub kind: NoticeKind,
}

/// The lowest severity a log filter shows.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum LogLevel {
    #[default]
    Debug,
    Info,
    Warn,
    Error,
}

impl LogLevel {
    pub const FILTERS: [Self; 4] = [Self::Debug, Self::Info, Self::Warn, Self::Error];

    pub fn tag(self) -> &'static str {
        match self {
            Self::Debug => "DEBUG",
            Self::Info => "INFO ",
            Self::Warn => "WARN ",
            Self::Error => "ERROR",
        }
    }

    pub fn filter_label(self, lang: Lang) -> &'static str {
        match self {
            Self::Debug => lang.text().filter_all,
            Self::Info => "INFO+",
            Self::Warn => "WARN+",
            Self::Error => "ERROR",
        }
    }

    fn next(self) -> Self {
        let index = Self::FILTERS.iter().position(|level| *level == self);
        Self::FILTERS[(index.unwrap_or(0) + 1) % Self::FILTERS.len()]
    }

    fn from_severity(severity: i32) -> Self {
        match Severity::try_from(severity).unwrap_or_default() {
            Severity::Unspecified | Severity::Debug => Self::Debug,
            Severity::Info => Self::Info,
            Severity::Warn => Self::Warn,
            Severity::Error => Self::Error,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LogLine {
    /// `HH:MM:SS`, or empty for a line read from the log file.
    pub time: String,
    pub level: LogLevel,
    pub message: String,
}

impl LogLine {
    pub fn from_entry(entry: &LogEntry) -> Self {
        Self {
            time: status::log_time(entry),
            level: LogLevel::from_severity(entry.severity),
            message: entry.message.clone(),
        }
    }

    /// A line of lumid's log file, with the level guessed from its words.
    pub fn from_file(line: &str) -> Self {
        let head: String = line.chars().take(48).collect();
        let level = if head.contains("ERROR") {
            LogLevel::Error
        } else if head.contains("WARN") {
            LogLevel::Warn
        } else if head.contains("DEBUG") || head.contains("TRACE") {
            LogLevel::Debug
        } else {
            LogLevel::Info
        };
        Self {
            time: String::new(),
            level,
            message: line.to_owned(),
        }
    }

    pub fn text(&self) -> String {
        if self.time.is_empty() {
            self.message.clone()
        } else {
            format!("{} {} {}", self.time, self.level.tag(), self.message)
        }
    }
}

const LOG_LINES: usize = 500;

pub struct Logs {
    pub lines: VecDeque<LogLine>,
    pub filter: LogLevel,
    /// The first shown line among the filtered ones.
    pub scroll: usize,
    /// Whether the view stays on the newest line.
    pub follow: bool,
}

impl Logs {
    fn new() -> Self {
        Self {
            lines: VecDeque::with_capacity(LOG_LINES),
            filter: LogLevel::Debug,
            scroll: 0,
            follow: true,
        }
    }

    fn push(&mut self, line: LogLine) {
        if self.lines.len() == LOG_LINES {
            self.lines.pop_front();
            self.scroll = self.scroll.saturating_sub(1);
        }
        self.lines.push_back(line);
    }

    pub fn filtered(&self) -> impl Iterator<Item = &LogLine> {
        self.lines.iter().filter(|line| line.level >= self.filter)
    }
}

/// What background tasks report to the interface.
pub enum Update {
    Daemon(DaemonState),
    /// The log source changed; the lines that follow replace the old ones.
    LogReset,
    Log(LogLine),
    Applying(apply::Event),
    Applied(Result<(Outcome, Box<Settings>), String>),
    TaskDone(Result<NoticeKind, String>),
}

pub struct App {
    pub lang: Lang,
    pub theme: Theme,
    pub context: Context,
    pub runtimes: Vec<RuntimeOption>,
    pub saved: Option<Settings>,
    pub draft: Settings,
    pub screen: Screen,
    pub focus: Row,
    pub network_open: bool,
    pub edit: Option<EditState>,
    pub daemon: DaemonState,
    pub speeds: Speeds,
    pub logs_open: bool,
    pub logs: Logs,
    pub notice: Option<Notice>,
    pub busy: Option<BusyKind>,
    pub quitting: bool,
    pub quit: bool,
    pub mouse_captured: bool,
    pub frame: usize,
    pub footprints: Vec<(Capability, Footprint)>,
    pub total: Footprint,
    pub free: Option<u64>,
    free_for: PathBuf,
    /// The first shown line of the compact configuration list.
    pub config_scroll: usize,
    pub pointer: PointerState,
    pub hit_map: HitMap,
    updates: mpsc::UnboundedSender<Update>,
    addr: watch::Sender<SocketAddr>,
}

impl App {
    pub fn new(
        context: Context,
        updates: mpsc::UnboundedSender<Update>,
        addr: watch::Sender<SocketAddr>,
    ) -> Result<Self, Error> {
        let saved = context.saved_settings()?;
        let draft = saved.clone().unwrap_or_else(|| context.default_settings());
        let runtimes = system::runtime_options(&context.system);
        let screen = if saved.is_some() {
            Screen::Status
        } else {
            Screen::Config
        };
        let mut app = Self {
            lang: context.lang,
            theme: Theme::detect(),
            runtimes,
            saved,
            draft,
            screen,
            focus: Row::Capability(Capability::Siglip),
            network_open: false,
            edit: None,
            daemon: DaemonState::Unknown,
            speeds: Speeds::default(),
            logs_open: true,
            logs: Logs::new(),
            notice: None,
            busy: None,
            quitting: false,
            quit: false,
            mouse_captured: true,
            frame: 0,
            footprints: Vec::new(),
            total: Footprint::default(),
            free: None,
            free_for: PathBuf::new(),
            config_scroll: 0,
            pointer: PointerState::default(),
            hit_map: HitMap::default(),
            updates,
            addr,
            context,
        };
        app.refresh();
        Ok(app)
    }

    pub fn dirty(&self) -> bool {
        self.saved.as_ref() != Some(&self.draft)
    }

    /// Whether this installation's lumid is running, answering or not.
    pub fn running(&self) -> bool {
        matches!(
            self.daemon,
            DaemonState::Running { ours: true, .. } | DaemonState::Unresponsive { .. }
        )
    }

    pub fn snapshot(&self) -> Option<&StatusSnapshot> {
        match &self.daemon {
            DaemonState::Running { snapshot, .. } => Some(snapshot),
            _ => None,
        }
    }

    /// Whether something moves on screen, so the spinner needs frames.
    pub fn animating(&self) -> bool {
        self.busy.is_some()
            || self.snapshot().is_some_and(|snapshot| {
                snapshot.phase == Phase::Starting as i32
                    || snapshot.models.iter().any(status::model_busy)
            })
    }

    pub fn spinner(&self) -> &'static str {
        ["◐", "◓", "◑", "◒"][self.frame / 2 % 4]
    }

    pub fn tick(&mut self) {
        self.frame = self.frame.wrapping_add(1);
    }

    /// Recomputes what depends on the draft.
    fn refresh(&mut self) {
        self.footprints = Capability::ALL
            .into_iter()
            .map(|capability| (capability, capability::footprint(&self.draft, capability)))
            .collect();
        self.total = capability::total(&self.draft);
        if self.free_for != self.draft.cache_dir {
            self.free_for = self.draft.cache_dir.clone();
            self.free = system::free_space(&self.draft.cache_dir);
        }
    }

    pub fn footprint(&self, capability: Capability) -> Footprint {
        self.footprints
            .iter()
            .find(|(c, _)| *c == capability)
            .map(|(_, footprint)| *footprint)
            .unwrap_or_default()
    }

    pub fn run_rows(&self) -> Vec<Row> {
        let mut rows = vec![Row::Region, Row::Runtime, Row::Cache, Row::Network];
        if self.network_open {
            rows.extend([
                Row::Discovery,
                Row::NodeName,
                Row::InferenceAddr,
                Row::ControlAddr,
            ]);
        }
        rows
    }

    pub fn rows(&self) -> Vec<Row> {
        let mut rows: Vec<Row> = Capability::ALL.into_iter().map(Row::Capability).collect();
        rows.extend(self.run_rows());
        rows
    }

    pub fn runtime_option(&self) -> Option<&RuntimeOption> {
        self.runtimes
            .iter()
            .find(|option| option.backend == self.draft.runtime)
    }

    /// Whether the apply button has something to do.
    pub fn can_open_confirm(&self) -> bool {
        self.busy.is_none() && (self.saved.is_none() || self.dirty() || !self.running())
    }

    pub fn update(&mut self, update: Update) {
        match update {
            Update::Daemon(state) => {
                if let DaemonState::Running { snapshot, .. } = &state {
                    self.speeds.observe(snapshot);
                }
                self.daemon = state;
            }
            Update::LogReset => {
                self.logs.lines.clear();
                self.logs.scroll = 0;
            }
            Update::Log(line) => self.logs.push(line),
            Update::Applying(event) => {
                self.busy = Some(match event {
                    apply::Event::Saved => BusyKind::Saving,
                    apply::Event::Starting | apply::Event::Started { .. } => BusyKind::Starting,
                    apply::Event::Stopping => BusyKind::Stopping,
                    apply::Event::RollingBack { .. } => BusyKind::RollingBack,
                });
            }
            Update::Applied(result) => {
                self.busy = None;
                match result {
                    Ok((outcome, settings)) => {
                        let _ = self.addr.send(settings.network.control_addr);
                        self.saved = Some(*settings);
                        self.notify(
                            Tone::Ok,
                            match outcome {
                                Outcome::Unchanged => NoticeKind::Unchanged,
                                Outcome::Saved => NoticeKind::Saved,
                                Outcome::Started { .. } => NoticeKind::Started,
                            },
                        );
                    }
                    Err(err) => {
                        // A rollback restores the previous files.
                        self.saved = self.context.saved_settings().ok().flatten();
                        if let Some(saved) = &self.saved {
                            let _ = self.addr.send(saved.network.control_addr);
                        }
                        self.notify(Tone::Error, NoticeKind::Failed(err));
                    }
                }
            }
            Update::TaskDone(result) => {
                self.busy = None;
                match result {
                    Ok(kind) => self.notify(Tone::Ok, kind),
                    Err(err) => self.notify(Tone::Error, NoticeKind::Failed(err)),
                }
            }
        }
    }

    fn notify(&mut self, tone: Tone, kind: NoticeKind) {
        self.notice = Some(Notice { tone, kind });
    }

    pub fn key(&mut self, key: KeyEvent) {
        if key.kind == KeyEventKind::Release {
            return;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.quit = true;
            return;
        }
        if self.quitting {
            self.quitting = false;
            if matches!(key.code, KeyCode::Char('y' | 'Y')) {
                self.quit = true;
            }
            return;
        }
        if self.edit.is_some() {
            self.edit_key(key);
            return;
        }
        match key.code {
            KeyCode::Char('L') => {
                self.lang = self.lang.other();
                return;
            }
            KeyCode::Char('m') => {
                self.toggle_mouse_capture();
                return;
            }
            _ => {}
        }
        self.notice = None;
        match self.screen {
            Screen::Config => self.config_key(key),
            Screen::Confirm(_) => self.confirm_key(key),
            Screen::Status => self.status_key(key),
        }
    }

    pub fn mouse(&mut self, mouse: MouseEvent) {
        let position = Position::new(mouse.column, mouse.row);
        self.pointer.position = Some(position);
        match mouse.kind {
            MouseEventKind::Moved => self.pointer.update_hover(&self.hit_map),
            MouseEventKind::Drag(MouseButton::Left) => match self.pointer.dragging_scrollbar {
                Some(track) => self.scroll_logs_to(track, position.y),
                None => self.pointer.update_hover(&self.hit_map),
            },
            MouseEventKind::Down(MouseButton::Left) => {
                self.pointer.update_hover(&self.hit_map);
                let Some(region) = self.hit_map.hit(position).cloned() else {
                    return;
                };
                match region.action {
                    HitAction::LogScrollbar => {
                        if let Some(track) = self.hit_map.log_scrollbar {
                            self.pointer.dragging_scrollbar = Some(track);
                            self.scroll_logs_to(track, position.y);
                        }
                    }
                    HitAction::EditTextBox { view_start } => {
                        if let Some(edit) = &mut self.edit {
                            edit.move_to_column(view_start, position.x - region.rect.x);
                        }
                    }
                    HitAction::FocusRow(row) => {
                        if self.edit.is_none() {
                            self.notice = None;
                            self.focus = row;
                            if row.editable() && self.pointer.record_row_click(row) {
                                self.start_edit(row);
                                return;
                            }
                        }
                        self.pointer.pressed = Some(region.action);
                    }
                    action => self.pointer.pressed = Some(action),
                }
            }
            MouseEventKind::Up(MouseButton::Left) => {
                self.pointer.dragging_scrollbar = None;
                self.pointer.update_hover(&self.hit_map);
                let pressed = self.pointer.pressed.take();
                if let (Some(pressed), Some(region)) = (pressed, self.hit_map.hit(position))
                    && pressed == region.action
                {
                    self.click(pressed);
                }
            }
            MouseEventKind::ScrollUp => {
                self.pointer.update_hover(&self.hit_map);
                self.wheel(true);
            }
            MouseEventKind::ScrollDown => {
                self.pointer.update_hover(&self.hit_map);
                self.wheel(false);
            }
            _ => {}
        }
    }

    fn wheel(&mut self, up: bool) {
        if self.edit.is_some() || self.quitting {
            return;
        }
        match self.screen {
            Screen::Confirm(_) => self.move_confirm_focus(up),
            Screen::Status => self.scroll_logs(if up { -3 } else { 3 }),
            Screen::Config => self.move_focus(up),
        }
    }

    fn move_focus(&mut self, up: bool) {
        let rows = self.rows();
        let index = rows.iter().position(|row| *row == self.focus).unwrap_or(0);
        self.focus = if up {
            rows[(index + rows.len() - 1) % rows.len()]
        } else {
            rows[(index + 1) % rows.len()]
        };
    }

    fn log_max_scroll(&self) -> usize {
        let viewport = self.hit_map.log_viewport_rows.max(1);
        self.hit_map.log_total_lines.saturating_sub(viewport)
    }

    /// Moves the log view by `lines`; reaching the end follows again.
    fn scroll_logs(&mut self, lines: isize) {
        if !self.logs_open {
            return;
        }
        let max = self.log_max_scroll();
        let current = if self.logs.follow {
            max
        } else {
            self.logs.scroll.min(max)
        };
        let next = current.saturating_add_signed(lines).min(max);
        self.logs.scroll = next;
        self.logs.follow = next >= max;
    }

    fn scroll_logs_to(&mut self, track: Rect, y: u16) {
        let max = self.log_max_scroll();
        if max == 0 || track.height <= 1 {
            self.logs.scroll = max;
            self.logs.follow = true;
            return;
        }
        let share = f64::from(y.saturating_sub(track.y).min(track.height - 1))
            / f64::from(track.height - 1);
        self.logs.scroll = (share * max as f64).round() as usize;
        self.logs.follow = self.logs.scroll >= max;
    }

    fn click(&mut self, action: HitAction) {
        self.notice = None;
        match action {
            HitAction::SwitchTab(tab) => {
                self.edit = None;
                self.screen = match tab {
                    ScreenTab::Config => Screen::Config,
                    ScreenTab::Status => Screen::Status,
                };
            }
            HitAction::SetLang(lang) => self.lang = lang,
            HitAction::ToggleMouseCapture => self.toggle_mouse_capture(),
            HitAction::QuitApp => self.request_quit(),
            HitAction::FocusRow(_) | HitAction::EditTextBox { .. } | HitAction::ModalCard => {}
            HitAction::ToggleCapability(capability) => {
                let enabled = self.draft.enabled(capability);
                self.draft.set_enabled(capability, !enabled);
                self.refresh();
            }
            HitAction::SelectSiglipModel(index) => {
                self.focus = Row::Capability(Capability::Siglip);
                if let Some(model) = SIGLIP_MODELS.get(index) {
                    self.draft.capabilities.siglip.model = (*model).into();
                    self.refresh();
                }
            }
            HitAction::SelectBioclipDataset(index) => {
                self.focus = Row::Capability(Capability::Bioclip);
                if let Some(dataset) = BIOCLIP_DATASETS.get(index) {
                    self.draft.capabilities.bioclip.dataset = (*dataset).into();
                    self.refresh();
                }
            }
            HitAction::SelectRegion(region) => {
                self.focus = Row::Region;
                self.draft.region = region;
            }
            HitAction::SelectRuntime(backend) => {
                self.focus = Row::Runtime;
                self.select_runtime(backend);
            }
            HitAction::CyclePrev(row) => {
                self.focus = row;
                self.cycle(false);
            }
            HitAction::CycleNext(row) => {
                self.focus = row;
                self.cycle(true);
            }
            HitAction::ToggleNetwork => {
                self.focus = Row::Network;
                self.network_open = !self.network_open;
            }
            HitAction::ToggleDiscovery => {
                self.focus = Row::Discovery;
                self.draft.network.discovery = !self.draft.network.discovery;
            }
            HitAction::StartEdit(row) => {
                self.focus = row;
                self.start_edit(row);
            }
            HitAction::EditSave => self.commit_edit(),
            HitAction::EditCancel => self.edit = None,
            HitAction::ResetDraft => {
                self.draft = self
                    .saved
                    .clone()
                    .unwrap_or_else(|| self.context.default_settings());
                self.refresh();
                self.notify(Tone::Muted, NoticeKind::ResetDraft);
            }
            HitAction::OpenConfirm => self.open_confirm(),
            HitAction::ModalBackdrop | HitAction::ConfirmCancel => self.screen = Screen::Config,
            HitAction::ConfirmAck => {
                if let Screen::Confirm(confirm) = &mut self.screen {
                    confirm.focus = ConfirmFocus::Acknowledge;
                    confirm.acknowledged = !confirm.acknowledged;
                }
            }
            HitAction::ConfirmStartAfter => {
                if let Screen::Confirm(confirm) = &mut self.screen {
                    confirm.focus = ConfirmFocus::StartAfter;
                    confirm.start_after = !confirm.start_after;
                }
            }
            HitAction::ConfirmApply => {
                if matches!(&self.screen, Screen::Confirm(confirm) if confirm.can_apply()) {
                    self.apply();
                } else {
                    self.notify(Tone::Error, NoticeKind::BlockedByChecks);
                }
            }
            HitAction::DiscardYes => self.quit = true,
            HitAction::DiscardNo => self.quitting = false,
            HitAction::DaemonRestart => self.restart(),
            HitAction::DaemonStop => self.stop(),
            HitAction::ToggleLogs => self.logs_open = !self.logs_open,
            HitAction::LogFilter(level) => {
                self.logs.filter = level;
                self.logs.follow = true;
            }
            HitAction::LogFilterNext => {
                self.logs.filter = self.logs.filter.next();
                self.logs.follow = true;
            }
            HitAction::LogToggleFollow => self.logs.follow = !self.logs.follow,
            HitAction::LogClear => {
                self.logs.lines.clear();
                self.logs.scroll = 0;
                self.logs.follow = true;
            }
            HitAction::LogArea | HitAction::LogScrollbar => {}
        }
    }

    fn toggle_mouse_capture(&mut self) {
        self.mouse_captured = !self.mouse_captured;
        if self.mouse_captured {
            self.notify(Tone::Ok, NoticeKind::MouseResumed);
        } else {
            self.pointer.forget();
            self.notify(Tone::Busy, NoticeKind::MousePaused);
        }
    }

    fn request_quit(&mut self) {
        if self.dirty() {
            self.quitting = true;
        } else {
            self.quit = true;
        }
    }

    fn config_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Up | KeyCode::Char('k') | KeyCode::BackTab => self.move_focus(true),
            KeyCode::Down | KeyCode::Char('j') | KeyCode::Tab => self.move_focus(false),
            KeyCode::Left | KeyCode::Char('h') => self.cycle(false),
            KeyCode::Right | KeyCode::Char('l') => self.cycle(true),
            KeyCode::Char(' ') => self.toggle(),
            KeyCode::Enter => match self.focus {
                Row::Region | Row::Runtime => self.cycle(true),
                row if row.editable() => self.start_edit(row),
                _ => self.toggle(),
            },
            KeyCode::Char('a') => self.open_confirm(),
            KeyCode::Char('s') => self.screen = Screen::Status,
            KeyCode::Char('q') | KeyCode::Esc => self.request_quit(),
            _ => {}
        }
    }

    fn toggle(&mut self) {
        match self.focus {
            Row::Capability(capability) => {
                let enabled = self.draft.enabled(capability);
                self.draft.set_enabled(capability, !enabled);
                self.refresh();
            }
            Row::Network => self.network_open = !self.network_open,
            Row::Discovery => self.draft.network.discovery = !self.draft.network.discovery,
            Row::Region | Row::Runtime => self.cycle(true),
            _ => {}
        }
    }

    fn select_runtime(&mut self, backend: Backend) {
        if self
            .runtimes
            .iter()
            .any(|option| option.backend == backend && option.available())
        {
            self.draft.runtime = backend;
            self.refresh();
        }
    }

    fn cycle(&mut self, forward: bool) {
        fn next<'a>(options: &[&'a str], current: &str, forward: bool) -> &'a str {
            let index = options.iter().position(|o| *o == current).unwrap_or(0);
            let step = if forward { 1 } else { options.len() - 1 };
            options[(index + step) % options.len()]
        }
        match self.focus {
            Row::Capability(Capability::Siglip) => {
                let siglip = &mut self.draft.capabilities.siglip;
                siglip.model = next(&SIGLIP_MODELS, &siglip.model, forward).into();
            }
            Row::Capability(Capability::Bioclip) => {
                let bioclip = &mut self.draft.capabilities.bioclip;
                bioclip.dataset = next(&BIOCLIP_DATASETS, &bioclip.dataset, forward).into();
            }
            Row::Region => {
                self.draft.region = match self.draft.region {
                    Region::Cn => Region::Other,
                    Region::Other => Region::Cn,
                };
            }
            Row::Runtime => {
                let available: Vec<_> = self
                    .runtimes
                    .iter()
                    .filter(|option| option.available())
                    .map(|option| option.backend)
                    .collect();
                if available.is_empty() {
                    return;
                }
                let index = available
                    .iter()
                    .position(|backend| *backend == self.draft.runtime)
                    .unwrap_or(0);
                let step = if forward { 1 } else { available.len() - 1 };
                self.draft.runtime = available[(index + step) % available.len()];
            }
            Row::Discovery => self.draft.network.discovery = !self.draft.network.discovery,
            Row::Network => {
                self.network_open = forward;
                return;
            }
            _ => return,
        }
        self.refresh();
    }

    fn start_edit(&mut self, row: Row) {
        let network = &self.draft.network;
        let buffer = match row {
            Row::Cache => home::display_path(&self.draft.cache_dir),
            Row::NodeName => network.node_name.clone(),
            Row::InferenceAddr => network.inference_addr.to_string(),
            Row::ControlAddr => network.control_addr.to_string(),
            _ => return,
        };
        self.edit = Some(EditState::new(row, buffer));
    }

    fn edit_key(&mut self, key: KeyEvent) {
        let Some(edit) = &mut self.edit else {
            return;
        };
        match key.code {
            KeyCode::Esc => self.edit = None,
            KeyCode::Enter => self.commit_edit(),
            KeyCode::Left => edit.cursor = edit.cursor.saturating_sub(1),
            KeyCode::Right => edit.cursor = (edit.cursor + 1).min(edit.len()),
            KeyCode::Home => edit.cursor = 0,
            KeyCode::End => edit.cursor = edit.len(),
            KeyCode::Backspace => edit.backspace(),
            KeyCode::Delete => edit.delete(),
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                edit.buffer.clear();
                edit.cursor = 0;
                edit.error = None;
            }
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => edit.insert(c),
            _ => {}
        }
    }

    fn commit_edit(&mut self) {
        let Some(edit) = &mut self.edit else {
            return;
        };
        let value = edit.buffer.trim();
        let network = &mut self.draft.network;
        let result = match edit.row {
            Row::Cache => {
                let path = home::expand_tilde(value);
                if value.is_empty() {
                    Err(ValidationError::EmptyPath)
                } else if !path.is_absolute() {
                    Err(ValidationError::NotAbsolutePath)
                } else if system::is_dangerous_cache_dir(&path) {
                    Err(ValidationError::UnsafeCache(path.display().to_string()))
                } else {
                    self.draft.cache_dir = path;
                    Ok(())
                }
            }
            Row::NodeName if lumi_config::is_node_name(value) => {
                network.node_name = value.to_owned();
                Ok(())
            }
            Row::NodeName => Err(ValidationError::InvalidNodeName),
            Row::InferenceAddr => match value.parse::<SocketAddr>() {
                Ok(addr) => {
                    network.inference_addr = addr;
                    Ok(())
                }
                Err(_) => Err(ValidationError::InvalidAddr),
            },
            Row::ControlAddr => match value.parse::<SocketAddr>() {
                Ok(addr) if addr.ip().is_loopback() => {
                    network.control_addr = addr;
                    Ok(())
                }
                Ok(_) => Err(ValidationError::ControlMustBeLoopback),
                Err(_) => Err(ValidationError::InvalidAddr),
            },
            _ => Ok(()),
        };
        match result {
            Ok(()) => {
                self.edit = None;
                self.refresh();
            }
            Err(error) => edit.error = Some(error),
        }
    }

    fn open_confirm(&mut self) {
        if self.busy.is_some() {
            return;
        }
        if self.draft.enabled_capabilities().next().is_none() {
            self.notify(
                Tone::Error,
                NoticeKind::Validation(ValidationError::EnableAtLeastOne),
            );
            return;
        }
        let plan = match apply::plan(&self.context.home, self.draft.clone(), &self.context.system) {
            Ok(plan) => plan,
            Err(err) => {
                self.notify(Tone::Error, NoticeKind::Failed(err.to_string()));
                return;
            }
        };
        let running = self.running();
        if plan.unchanged() && running {
            self.notify(Tone::Muted, NoticeKind::Unchanged);
            return;
        }
        self.screen = Screen::Confirm(Box::new(Confirm {
            plan,
            acknowledged: false,
            start_after: true,
            focus: ConfirmFocus::Cancel,
            running,
        }));
    }

    fn move_confirm_focus(&mut self, up: bool) {
        let Screen::Confirm(confirm) = &mut self.screen else {
            return;
        };
        let items = confirm.focusable();
        let index = items
            .iter()
            .position(|item| *item == confirm.focus)
            .unwrap_or(0);
        confirm.focus = if up {
            items[(index + items.len() - 1) % items.len()]
        } else {
            items[(index + 1) % items.len()]
        };
    }

    fn confirm_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => self.screen = Screen::Config,
            KeyCode::Up | KeyCode::BackTab | KeyCode::Char('k') => self.move_confirm_focus(true),
            KeyCode::Down | KeyCode::Tab | KeyCode::Char('j') => self.move_confirm_focus(false),
            KeyCode::Left | KeyCode::Char('h') | KeyCode::Right | KeyCode::Char('l') => {
                if let Screen::Confirm(confirm) = &mut self.screen {
                    confirm.focus = if matches!(key.code, KeyCode::Left | KeyCode::Char('h')) {
                        ConfirmFocus::Cancel
                    } else {
                        ConfirmFocus::Apply
                    };
                }
            }
            KeyCode::Char(' ') | KeyCode::Enter => {
                let Screen::Confirm(confirm) = &mut self.screen else {
                    return;
                };
                match confirm.focus {
                    ConfirmFocus::Acknowledge => confirm.acknowledged = !confirm.acknowledged,
                    ConfirmFocus::StartAfter => confirm.start_after = !confirm.start_after,
                    ConfirmFocus::Cancel => self.screen = Screen::Config,
                    ConfirmFocus::Apply if confirm.can_apply() => self.apply(),
                    ConfirmFocus::Apply => {}
                }
            }
            _ => {}
        }
    }

    fn apply(&mut self) {
        let Screen::Confirm(confirm) = std::mem::replace(&mut self.screen, Screen::Status) else {
            return;
        };
        let start = if confirm.running {
            Start::IfRunning
        } else if confirm.start_after {
            Start::Always
        } else {
            Start::Never
        };
        self.busy = Some(BusyKind::Saving);
        let home = self.context.home.clone();
        let updates = self.updates.clone();
        let plan = confirm.plan;
        // The watchers follow the address of the new configuration.
        let _ = self.addr.send(plan.settings.network.control_addr);
        tokio::spawn(async move {
            let events = updates.clone();
            let result = apply::commit(&home, &plan, start, |event| {
                let _ = events.send(Update::Applying(event));
            })
            .await
            .map(|outcome| (outcome, Box::new(plan.settings.clone())))
            .map_err(|err| err.to_string());
            let _ = updates.send(Update::Applied(result));
        });
    }

    fn status_key(&mut self, key: KeyEvent) {
        let page = self.hit_map.log_viewport_rows.max(1) as isize;
        match key.code {
            KeyCode::Char('l') => self.logs_open = !self.logs_open,
            KeyCode::Char('r') => self.restart(),
            KeyCode::Char('x') => self.stop(),
            KeyCode::Char('f') => self.click(HitAction::LogFilterNext),
            KeyCode::Up | KeyCode::Char('k') => self.scroll_logs(-1),
            KeyCode::Down | KeyCode::Char('j') => self.scroll_logs(1),
            KeyCode::PageUp => self.scroll_logs(-page),
            KeyCode::PageDown => self.scroll_logs(page),
            KeyCode::Home => self.scroll_logs(isize::MIN / 2),
            KeyCode::End | KeyCode::Char('G') => self.logs.follow = true,
            KeyCode::Char('c') | KeyCode::Esc => self.screen = Screen::Config,
            KeyCode::Char('q') => self.request_quit(),
            _ => {}
        }
    }

    fn restart(&mut self) {
        if self.busy.is_some() {
            return;
        }
        if !self.context.home.lumid_config().is_file() {
            self.screen = Screen::Config;
            self.notify(Tone::Muted, NoticeKind::ApplyFirst);
            return;
        }
        let running = self.running();
        self.busy = Some(if running {
            BusyKind::Stopping
        } else {
            BusyKind::Starting
        });
        let home = self.context.home.clone();
        let addr = self.context.control_addr();
        let updates = self.updates.clone();
        tokio::spawn(async move {
            let result = async {
                let _lock = home.lock()?;
                daemon::stop(&home, addr, Duration::from_secs(10)).await?;
                let pid = daemon::start(&home, addr).await?;
                daemon::wait_started(&home, addr, pid).await?;
                Ok::<_, Error>(if running {
                    NoticeKind::Restarted
                } else {
                    NoticeKind::Started
                })
            }
            .await
            .map_err(|err| err.to_string());
            let _ = updates.send(Update::TaskDone(result));
        });
    }

    fn stop(&mut self) {
        if self.busy.is_some() || !self.running() {
            return;
        }
        self.busy = Some(BusyKind::Stopping);
        let home = self.context.home.clone();
        let addr = self.context.control_addr();
        let updates = self.updates.clone();
        tokio::spawn(async move {
            let result = async {
                let _lock = home.lock()?;
                daemon::stop(&home, addr, Duration::from_secs(10)).await?;
                Ok::<_, Error>(NoticeKind::Stopped)
            }
            .await
            .map_err(|err| err.to_string());
            let _ = updates.send(Update::TaskDone(result));
        });
    }

    /// The symbol, words, and tone of lumid's state, such as `● lumid Ready`.
    pub fn daemon_badge(&self) -> (&'static str, String, Tone) {
        let text = self.lang.text();
        let (symbol, label, tone) = match &self.daemon {
            DaemonState::Unknown => ("…", "lumid".to_owned(), Tone::Muted),
            DaemonState::Stopped => ("○", text.lumid_stopped.to_owned(), Tone::Muted),
            DaemonState::Unresponsive { .. } if self.busy.is_some() => {
                ("◐", text.lumid_starting.to_owned(), Tone::Busy)
            }
            DaemonState::Unresponsive { .. } => {
                ("✕", text.lumid_unresponsive.to_owned(), Tone::Error)
            }
            DaemonState::Running { ours: false, .. } => {
                ("✕", text.lumid_foreign.to_owned(), Tone::Error)
            }
            DaemonState::Running { snapshot, .. } => {
                let badge = status::node_badge(text, snapshot.phase);
                (badge.symbol, format!("lumid {}", badge.label), badge.tone)
            }
        };
        let symbol = if tone == Tone::Busy {
            self.spinner()
        } else {
            symbol
        };
        (symbol, label, tone)
    }

    /// The facts of a running lumid: version, pid, uptime, and backend.
    pub fn daemon_facts(&self) -> Vec<String> {
        let Some(snapshot) = self.snapshot() else {
            return Vec::new();
        };
        let mut facts = Vec::new();
        if !snapshot.version.is_empty() {
            facts.push(format!("v{}", snapshot.version));
        }
        if snapshot.pid != 0 {
            facts.push(format!("pid {}", snapshot.pid));
        }
        if let Some(uptime) = status::uptime(snapshot) {
            facts.push(format!(
                "{} {}",
                self.lang.text().uptime,
                status::duration(uptime)
            ));
        }
        if let Some(model) = snapshot.models.first()
            && !model.backend.is_empty()
        {
            facts.push(model.backend.clone());
        }
        facts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_at_the_cursor() {
        let mut edit = EditState::new(Row::NodeName, "nas".into());
        edit.cursor = 1;
        edit.insert('x');
        assert_eq!(edit.buffer, "nxas");
        edit.backspace();
        edit.delete();
        assert_eq!(edit.buffer, "ns");
        let mut wide = EditState::new(Row::Cache, "~/模型/x".into());
        // `~/` takes two cells and `模` two more.
        wide.move_to_column(0, 4);
        assert_eq!(wide.cursor, 3);
        wide.move_to_column(0, 0);
        assert_eq!(wide.cursor, 0);
    }

    #[test]
    fn reads_levels_from_log_files() {
        let line = LogLine::from_file("2026-11-27T05:12:17Z  WARN lumid: slow");
        assert_eq!(line.level, LogLevel::Warn);
        assert_eq!(line.text(), "2026-11-27T05:12:17Z  WARN lumid: slow");
        assert_eq!(LogLevel::Error.next(), LogLevel::Debug);
    }
}
