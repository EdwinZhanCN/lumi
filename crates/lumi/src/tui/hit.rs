//! Where the clickable controls of the last frame are, and the state of the
//! pointer over them.

use std::time::{Duration, Instant};

use lumi_config::Backend;
use ratatui::layout::{Position, Rect};

use crate::{
    capability::Capability,
    i18n::{Lang, TipKind},
    settings::Region,
};

use super::app::LogLevel;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScreenTab {
    Config,
    Status,
}

/// A focusable row of the configuration view.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Row {
    Capability(Capability),
    Region,
    Runtime,
    Cache,
    Network,
    Discovery,
    NodeName,
    InferenceAddr,
    ControlAddr,
}

impl Row {
    pub fn editable(self) -> bool {
        matches!(
            self,
            Self::Cache | Self::NodeName | Self::InferenceAddr | Self::ControlAddr
        )
    }
}

/// What a click on a region does.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HitAction {
    // The header.
    SwitchTab(ScreenTab),
    SetLang(Lang),
    ToggleMouseCapture,
    QuitApp,

    // The configuration view.
    FocusRow(Row),
    ToggleCapability(Capability),
    SelectSiglipModel(usize),
    SelectBioclipDataset(usize),
    SelectRegion(Region),
    SelectRuntime(Backend),
    CyclePrev(Row),
    CycleNext(Row),
    ToggleNetwork,
    ToggleDiscovery,
    StartEdit(Row),
    /// The text of the field being edited, which shows the buffer from the
    /// character `view_start` on.
    EditTextBox {
        view_start: usize,
    },
    EditSave,
    EditCancel,
    ResetDraft,
    OpenConfirm,

    // The confirmation.
    ModalBackdrop,
    ModalCard,
    ConfirmAck,
    ConfirmStartAfter,
    ConfirmCancel,
    ConfirmApply,

    // The question before quitting with unapplied changes.
    DiscardYes,
    DiscardNo,

    // The status view.
    DaemonRestart,
    DaemonStop,
    ToggleLogs,
    LogFilter(LogLevel),
    LogFilterNext,
    LogToggleFollow,
    LogClear,
    LogArea,
    LogScrollbar,
}

#[derive(Clone, Debug)]
pub struct HitRegion {
    pub rect: Rect,
    pub action: HitAction,
    pub tip: Option<TipKind>,
}

/// The regions of the last frame in drawing order, so later ones are on top.
#[derive(Default)]
pub struct HitMap {
    regions: Vec<HitRegion>,
    pub log_viewport_rows: usize,
    pub log_scrollbar: Option<Rect>,
    pub log_total_lines: usize,
}

impl HitMap {
    pub fn clear(&mut self) {
        self.regions.clear();
        self.log_viewport_rows = 0;
        self.log_scrollbar = None;
        self.log_total_lines = 0;
    }

    pub fn push(&mut self, rect: Rect, action: HitAction, tip: Option<TipKind>) {
        if rect.width == 0 || rect.height == 0 {
            return;
        }
        self.regions.push(HitRegion { rect, action, tip });
    }

    /// The top region at `position`.
    pub fn hit(&self, position: Position) -> Option<&HitRegion> {
        self.regions
            .iter()
            .rev()
            .find(|region| region.rect.contains(position))
    }
}

const DOUBLE_CLICK: Duration = Duration::from_millis(400);

#[derive(Default)]
pub struct PointerState {
    pub position: Option<Position>,
    pub hovered: Option<HitAction>,
    pub hovered_tip: Option<TipKind>,
    /// The control the button went down on; a click needs the up there too.
    pub pressed: Option<HitAction>,
    pub dragging_scrollbar: Option<Rect>,
    last_click: Option<(Instant, Row)>,
}

impl PointerState {
    pub fn update_hover(&mut self, hit_map: &HitMap) {
        let region = self.position.and_then(|position| hit_map.hit(position));
        self.hovered = region.map(|region| region.action.clone());
        self.hovered_tip = region.and_then(|region| region.tip);
    }

    pub fn is_hovered(&self, action: &HitAction) -> bool {
        self.hovered.as_ref() == Some(action)
    }

    pub fn is_pressed(&self, action: &HitAction) -> bool {
        self.pressed.as_ref() == Some(action) && self.is_hovered(action)
    }

    pub fn forget(&mut self) {
        self.hovered = None;
        self.hovered_tip = None;
        self.pressed = None;
        self.dragging_scrollbar = None;
    }

    /// Records a click on a row and tells whether it completes a double click.
    pub fn record_row_click(&mut self, row: Row) -> bool {
        let now = Instant::now();
        let double = self
            .last_click
            .is_some_and(|(at, previous)| previous == row && now - at <= DOUBLE_CLICK);
        self.last_click = if double { None } else { Some((now, row)) };
        double
    }
}
