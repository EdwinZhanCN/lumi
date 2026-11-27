//! Drawing the views and recording where their controls are.
//!
//! A terminal of 80×24 or more gets the layout of section 7 of
//! `docs/lumi-cli-spec.md`, with a detail panel from 110 columns. A smaller
//! one, down to 40×12, gets a compact layout: one scrolling column for the
//! configuration, borderless panels, and shorter bars.

use ratatui::{
    Frame,
    layout::{Constraint, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{
        Block, BorderType, Clear, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState, Wrap,
    },
};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::{
    capability::{self, Capability},
    control::ModelStatus,
    home,
    i18n::{self, Text, TipKind},
    settings::{self, BIOCLIP_DATASETS, Region, SIGLIP_MODELS},
    status::{self, Tone},
};

use super::{
    app::{App, Confirm, ConfirmFocus, DaemonState, EditState, LogLevel, Screen},
    hit::{HitAction, HitMap, Row, ScreenTab},
};

const MIN_WIDTH: u16 = 40;
const MIN_HEIGHT: u16 = 12;
const FULL_WIDTH: u16 = 80;
const FULL_HEIGHT: u16 = 24;
const WIDE: u16 = 110;
const DETAIL_WIDTH: u16 = 44;
const PARTIAL: [&str; 8] = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"];

pub fn draw(frame: &mut Frame, app: &mut App) {
    app.hit_map.clear();
    let area = frame.area();
    if area.width < MIN_WIDTH || area.height < MIN_HEIGHT {
        too_small(frame, area, app);
        app.pointer.update_hover(&app.hit_map);
        return;
    }
    let compact = area.width < FULL_WIDTH || area.height < FULL_HEIGHT;
    let on_status = matches!(app.screen, Screen::Status);
    let footer_rows = match (on_status, compact) {
        (true, false) => 2,
        (true, true) => 1,
        (false, false) => 3,
        (false, true) if area.height >= 16 => 2,
        (false, true) => 1,
    };
    let [header, body, footer] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(0),
        Constraint::Length(footer_rows),
    ])
    .areas(area);

    draw_header(frame, header, app, compact);
    if on_status {
        draw_status(frame, body, app, compact);
        draw_status_footer(frame, footer, app, compact);
    } else {
        if compact {
            draw_config_compact(frame, body, app);
        } else {
            draw_config(frame, body, app);
        }
        draw_config_footer(frame, footer, app, compact);
        if matches!(app.screen, Screen::Confirm(_)) {
            // Nothing behind the dialog can be hovered or clicked.
            app.hit_map.clear();
            draw_confirm(frame, area, app, compact);
        }
    }
    if app.quitting {
        app.hit_map.clear();
        draw_discard(frame, area, app);
    }
    app.pointer.update_hover(&app.hit_map);
}

fn too_small(frame: &mut Frame, area: Rect, app: &App) {
    let message = Paragraph::new(vec![
        Line::from(app.lang.text().too_small),
        Line::default(),
        Line::styled(format!("{}×{}", area.width, area.height), app.theme.muted()),
    ])
    .centered()
    .wrap(Wrap { trim: true });
    let height = 4.min(area.height);
    let middle = Rect {
        y: area.y + area.height.saturating_sub(height) / 2,
        height,
        ..area
    };
    frame.render_widget(message, middle);
}

fn width(value: &str) -> usize {
    UnicodeWidthStr::width(value)
}

fn pad(value: &str, cells: usize) -> String {
    format!("{value}{}", " ".repeat(cells.saturating_sub(width(value))))
}

/// Cuts a string to a display width with an ellipsis.
fn truncate(value: &str, max: usize) -> String {
    if width(value) <= max {
        return value.to_owned();
    }
    if max == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut used = 0;
    for c in value.chars() {
        let w = c.width().unwrap_or(0);
        if used + w + 1 > max {
            break;
        }
        out.push(c);
        used += w;
    }
    out.push('…');
    out
}

fn block<'a>(title: &'a str, style: Style) -> Block<'a> {
    Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(style)
        .title(Span::styled(format!(" {title} "), Style::default()))
}

/// A titled panel: a rounded box, or in the compact layout a rule over the
/// content. Returns the area for the content.
fn panel(
    frame: &mut Frame,
    area: Rect,
    title: &str,
    border: Style,
    right: Option<String>,
    compact: bool,
) -> Rect {
    if area.height == 0 {
        return area;
    }
    if compact {
        rule(frame, Rect { height: 1, ..area }, title, right, border);
        return Rect {
            y: area.y + 1,
            height: area.height - 1,
            ..area
        };
    }
    let mut outer = block(title, border);
    if let Some(right) = right {
        outer = outer.title_top(Line::styled(format!(" {right} "), border).right_aligned());
    }
    let inner = outer.inner(area);
    frame.render_widget(outer, area);
    inner
}

/// `─ title ─────── right ─`
fn rule(frame: &mut Frame, rect: Rect, title: &str, right: Option<String>, border: Style) {
    let total = rect.width as usize;
    let title = truncate(title, total.saturating_sub(4));
    let used = 2 + width(&title) + 1;
    let right = right.filter(|right| used + width(right) + 3 <= total);
    let right_cells = right.as_ref().map_or(0, |right| width(right) + 2);
    let mut spans = vec![
        Span::styled("─ ", border),
        Span::styled(
            format!("{title} "),
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::styled("─".repeat(total.saturating_sub(used + right_cells)), border),
    ];
    if let Some(right) = right {
        spans.push(Span::styled(format!(" {right} "), border));
    }
    frame.render_widget(Line::from(spans), rect);
}

fn pill(app: &App, active: bool, enabled: bool, action: &HitAction) -> Style {
    app.theme.pill(
        active,
        app.pointer.is_hovered(action),
        app.pointer.is_pressed(action),
        enabled,
    )
}

fn button(app: &App, primary: bool, focused: bool, enabled: bool, action: &HitAction) -> Style {
    app.theme.button(
        primary,
        focused,
        app.pointer.is_hovered(action),
        app.pointer.is_pressed(action),
        enabled,
    )
}

fn switch(app: &App, on: bool, action: &HitAction) -> Style {
    app.theme.switch(
        on,
        app.pointer.is_hovered(action),
        app.pointer.is_pressed(action),
    )
}

/// Builds a line from left to right and records its clickable spans, cut
/// at the right edge so no region reaches past what shows.
struct LineBuilder<'a, 'h> {
    spans: Vec<Span<'a>>,
    x: u16,
    y: u16,
    limit: u16,
    hit_map: &'h mut HitMap,
}

impl<'a, 'h> LineBuilder<'a, 'h> {
    fn new(rect: Rect, hit_map: &'h mut HitMap) -> Self {
        Self {
            spans: Vec::new(),
            x: rect.x,
            y: rect.y,
            limit: rect.x + rect.width,
            hit_map,
        }
    }

    fn room(&self) -> usize {
        self.limit.saturating_sub(self.x) as usize
    }

    fn push_hit(&mut self, label: String, style: Style, action: HitAction, tip: Option<TipKind>) {
        let cells = width(&label) as u16;
        let shown = cells.min(self.limit.saturating_sub(self.x));
        self.hit_map
            .push(Rect::new(self.x, self.y, shown, 1), action, tip);
        self.spans.push(Span::styled(label, style));
        self.x += cells;
    }

    fn push(&mut self, text: impl Into<String>, style: Style) {
        let text = text.into();
        self.x += width(&text) as u16;
        self.spans.push(Span::styled(text, style));
    }

    fn pad_to(&mut self, x: u16) {
        if x > self.x {
            self.push(" ".repeat((x - self.x) as usize), Style::default());
        }
    }

    fn finish(self) -> Line<'a> {
        Line::from(self.spans)
    }
}

// The header.

fn draw_header(frame: &mut Frame, area: Rect, app: &mut App, compact: bool) {
    let text = app.lang.text();
    let config_tab = HitAction::SwitchTab(ScreenTab::Config);
    let config_style = pill(
        app,
        !matches!(app.screen, Screen::Status),
        true,
        &config_tab,
    );
    let status_tab = HitAction::SwitchTab(ScreenTab::Status);
    let status_style = pill(app, matches!(app.screen, Screen::Status), true, &status_tab);
    let mouse = HitAction::ToggleMouseCapture;
    let mouse_style = pill(app, !app.mouse_captured, true, &mouse);
    let zh = HitAction::SetLang(crate::i18n::Lang::Zh);
    let zh_style = pill(app, app.lang == crate::i18n::Lang::Zh, true, &zh);
    let en = HitAction::SetLang(crate::i18n::Lang::En);
    let en_style = pill(app, app.lang == crate::i18n::Lang::En, true, &en);
    let theme = app.theme;
    let (symbol, label, tone) = app.daemon_badge();

    let title = " ◐ lumi  ";
    let config_label = format!(" {} ", text.tab_config);
    let status_label = format!(" {} ", text.tab_status);
    let node = (area.width >= 96).then(|| format!("  {}", app.draft.network.node_name));
    let unsaved = app.dirty().then(|| {
        if compact {
            " ●".to_owned()
        } else {
            format!(" · ● {}", text.unsaved)
        }
    });
    let left = width(title)
        + width(&config_label)
        + 1
        + width(&status_label)
        + node.as_deref().map_or(0, width)
        + unsaved.as_deref().map_or(0, width);

    let mouse_label = format!(
        " {} ",
        if app.mouse_captured {
            text.mouse_on
        } else {
            text.mouse_paused_badge
        }
    );
    let badge = format!("{symbol} {label} ");
    let short_badge = format!("{symbol} ");
    let languages = width(" 中文 ") + width(" EN ") + 2;
    let room = (area.width as usize).saturating_sub(left + 1);
    // Lower priorities go first when the header runs out of room.
    let (show_mouse, show_languages, badge) =
        if width(&mouse_label) + 1 + languages + width(&badge) <= room && !compact {
            (true, true, badge)
        } else if languages + width(&badge) <= room {
            (false, true, badge)
        } else if width(&badge) <= room {
            (false, false, badge)
        } else {
            (false, false, short_badge)
        };
    let right = usize::from(show_mouse) * (width(&mouse_label) + 1)
        + usize::from(show_languages) * languages
        + width(&badge);

    let mut line = LineBuilder::new(area, &mut app.hit_map);
    line.push(title, theme.primary().add_modifier(Modifier::BOLD));
    line.push_hit(
        config_label,
        config_style,
        config_tab,
        Some(TipKind::SwitchToConfig),
    );
    line.push(" ", Style::default());
    line.push_hit(
        status_label,
        status_style,
        status_tab,
        Some(TipKind::SwitchToStatus),
    );
    if let Some(node) = node {
        line.push(node, theme.muted());
    }
    if let Some(unsaved) = unsaved {
        line.push(unsaved, theme.accent());
    }
    line.pad_to((area.x + area.width).saturating_sub(right as u16));
    if show_mouse {
        line.push_hit(
            mouse_label,
            mouse_style,
            mouse,
            Some(TipKind::ToggleMouseCapture),
        );
        line.push(" ", Style::default());
    }
    if show_languages {
        line.push_hit(" 中文 ".into(), zh_style, zh, Some(TipKind::SwitchLang));
        line.push_hit(" EN ".into(), en_style, en, Some(TipKind::SwitchLang));
        line.push("  ", Style::default());
    }
    line.push(badge, theme.tone(tone));
    frame.render_widget(line.finish(), area);
}

// The configuration view.

fn draw_config(frame: &mut Frame, body: Rect, app: &mut App) {
    let wide = body.width >= WIDE;
    let (main, detail) = if wide {
        let [main, detail] =
            Layout::horizontal([Constraint::Min(0), Constraint::Length(DETAIL_WIDTH)]).areas(body);
        (main, Some(detail))
    } else {
        (body, None)
    };
    let in_run = !matches!(app.focus, Row::Capability(_));
    let run_rows = if app.network_open { 4 } else { 2 } + u16::from(!wide && in_run);
    let [capabilities, run] =
        Layout::vertical([Constraint::Min(0), Constraint::Length(run_rows + 2)]).areas(main);
    draw_capabilities(frame, capabilities, app, wide);
    draw_run_panel(frame, run, app, wide);
    if let Some(detail) = detail {
        draw_detail(frame, detail, app);
    }
}

fn capability_summary(app: &App) -> String {
    let text = app.lang.text();
    let mut summary = format!("{} {}", text.total, i18n::bytes(app.total.disk));
    if app.total.missing > 0 {
        summary.push_str(&format!(
            " · {} {}",
            text.to_download,
            i18n::bytes(app.total.missing)
        ));
    }
    summary
}

/// The warnings under the capabilities.
fn capability_notes(app: &App) -> Vec<(String, Style)> {
    let text = app.lang.text();
    let mut notes = Vec::new();
    if app.draft.enabled_capabilities().next().is_none() {
        notes.push((format!("! {}", text.enable_one), app.theme.error()));
    }
    let saved_space = app.saved.as_ref().and_then(|saved| saved.semantic_space());
    if let (Some(from), Some(to)) = (saved_space, app.draft.semantic_space())
        && from != to
    {
        notes.push((format!("! {}", text.reindex_note), app.theme.accent()));
    }
    notes
}

fn option_value(app: &App, capability: Capability) -> Option<&str> {
    match capability {
        Capability::Siglip => Some(capability::option_label(
            &app.draft.capabilities.siglip.model,
        )),
        Capability::Bioclip => Some(app.draft.capabilities.bioclip.dataset.as_str()),
        _ => None,
    }
}

fn switch_label(text: &Text, on: bool) -> String {
    format!(" {} ", if on { text.switch_on } else { text.switch_off })
}

fn footprint_label(app: &App, capability: Capability) -> String {
    let footprint = app.footprint(capability);
    format!(
        "{} · {}",
        i18n::bytes(footprint.disk),
        i18n::memory(footprint.memory)
    )
}

/// The chips that pick a model or a dataset, as label, action, and style.
fn option_chips(app: &App, capability: Capability) -> Vec<(String, HitAction, Style)> {
    let chip = |active: bool, label: &str, action: HitAction| {
        let mark = if active { "●" } else { "○" };
        let style = pill(app, active, true, &action);
        (format!(" {mark} {label} "), action, style)
    };
    match capability {
        Capability::Siglip => SIGLIP_MODELS
            .iter()
            .enumerate()
            .map(|(index, model)| {
                chip(
                    app.draft.capabilities.siglip.model == *model,
                    capability::option_label(model),
                    HitAction::SelectSiglipModel(index),
                )
            })
            .collect(),
        Capability::Bioclip => BIOCLIP_DATASETS
            .iter()
            .enumerate()
            .map(|(index, dataset)| {
                chip(
                    app.draft.capabilities.bioclip.dataset == *dataset,
                    dataset,
                    HitAction::SelectBioclipDataset(index),
                )
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// The model or dataset of a capability: chips when they fit, otherwise
/// `‹ value ›`.
fn draw_options(frame: &mut Frame, rect: Rect, app: &mut App, capability: Capability) {
    let text = app.lang.text();
    let prefix = match capability {
        Capability::Siglip => format!("{} ", text.model),
        _ => format!("{} ", text.dataset),
    };
    let chips = option_chips(app, capability);
    let chips_width: usize = chips.iter().map(|(label, ..)| width(label) + 1).sum();
    let row = Row::Capability(capability);
    let previous = HitAction::CyclePrev(row);
    let previous_style = pill(app, false, true, &previous);
    let next = HitAction::CycleNext(row);
    let next_style = pill(app, false, true, &next);
    let value = option_value(app, capability).unwrap_or_default().to_owned();
    let muted = app.theme.muted();
    let selected = app.theme.primary().add_modifier(Modifier::BOLD);

    let mut line = LineBuilder::new(rect, &mut app.hit_map);
    line.push(prefix.clone(), muted);
    if width(&prefix) + chips_width <= rect.width as usize {
        for (label, action, style) in chips {
            line.push_hit(label, style, action, Some(TipKind::SelectChip));
            line.push(" ", Style::default());
        }
    } else {
        line.push_hit(
            " ‹ ".into(),
            previous_style,
            previous,
            Some(TipKind::CycleOption),
        );
        let room = line.room().saturating_sub(5);
        line.push(format!(" {} ", truncate(&value, room)), selected);
        line.push_hit(" › ".into(), next_style, next, Some(TipKind::CycleOption));
    }
    frame.render_widget(line.finish(), rect);
}

fn draw_capabilities(frame: &mut Frame, area: Rect, app: &mut App, wide: bool) {
    let text = app.lang.text();
    let inner = panel(
        frame,
        area,
        text.capabilities,
        app.theme.muted(),
        Some(capability_summary(app)),
        false,
    );
    let label_width = Capability::ALL
        .iter()
        .map(|capability| width(capability.label(app.lang)))
        .max()
        .unwrap_or(0)
        + 2;
    let mut y = inner.y;
    let bottom = inner.y + inner.height;
    for capability in Capability::ALL {
        if y >= bottom {
            break;
        }
        let row = Row::Capability(capability);
        if app.focus != row {
            let rect = Rect::new(inner.x + 1, y, inner.width.saturating_sub(2), 1);
            draw_capability_line(frame, rect, app, capability, label_width);
            y += 1;
            continue;
        }

        // The focused capability is a card.
        let has_options = option_value(app, capability).is_some();
        let lines = 1 + u16::from(has_options) + u16::from(!wide);
        let card = Rect::new(inner.x, y, inner.width, (lines + 2).min(bottom - y));
        let card_block = Block::bordered()
            .border_type(BorderType::Rounded)
            .border_style(app.theme.primary());
        let card_inner = card_block.inner(card);
        frame.render_widget(card_block, card);
        app.hit_map.push(card, HitAction::FocusRow(row), None);
        let content = Rect {
            x: card_inner.x + 1,
            width: card_inner.width.saturating_sub(2),
            ..card_inner
        };
        let mut cy = content.y;
        if cy < content.bottom() {
            draw_card_title(
                frame,
                Rect {
                    y: cy,
                    height: 1,
                    ..content
                },
                app,
                capability,
            );
            cy += 1;
        }
        if has_options && cy < content.bottom() {
            draw_options(
                frame,
                Rect {
                    y: cy,
                    height: 1,
                    ..content
                },
                app,
                capability,
            );
            cy += 1;
        }
        if !wide && cy < content.bottom() {
            frame.render_widget(
                Line::styled(
                    truncate(capability.description(app.lang), content.width as usize),
                    app.theme.muted(),
                ),
                Rect {
                    y: cy,
                    height: 1,
                    ..content
                },
            );
        }
        y += card.height;
    }
    let notes = capability_notes(app);
    if !notes.is_empty() && y + 1 < bottom {
        let lines: Vec<Line> = notes
            .into_iter()
            .map(|(note, style)| Line::styled(note, style))
            .collect();
        frame.render_widget(
            Paragraph::new(lines).wrap(Wrap { trim: true }),
            Rect::new(
                inner.x + 2,
                y + 1,
                inner.width.saturating_sub(3),
                bottom - y - 1,
            ),
        );
    }
}

/// An unfocused capability of the full layout:
/// `● ON  Name  ‹ option ›            790 MB · 1.5 GB`.
fn draw_capability_line(
    frame: &mut Frame,
    rect: Rect,
    app: &mut App,
    capability: Capability,
    label_width: usize,
) {
    let text = app.lang.text();
    let row = HitAction::FocusRow(Row::Capability(capability));
    let hovered = app.pointer.is_hovered(&row);
    let enabled = app.draft.enabled(capability);
    let toggle = HitAction::ToggleCapability(capability);
    let toggle_style = switch(app, enabled, &toggle);
    let previous = HitAction::CyclePrev(Row::Capability(capability));
    let previous_style = pill(app, false, true, &previous);
    let next = HitAction::CycleNext(Row::Capability(capability));
    let next_style = pill(app, false, true, &next);
    let option = option_value(app, capability).map(str::to_owned);
    let size = footprint_label(app, capability);
    let theme = app.theme;
    let name_style = match (enabled, hovered) {
        (false, _) => theme.muted(),
        (true, true) => theme.primary(),
        (true, false) => Style::default(),
    };
    let label = capability.label(app.lang);
    let name_width = if option.is_some() {
        width(label) + 2
    } else {
        label_width
    };

    app.hit_map.push(rect, row, None);
    let mut line = LineBuilder::new(rect, &mut app.hit_map);
    line.push(" ", Style::default());
    line.push_hit(
        switch_label(text, enabled),
        toggle_style,
        toggle,
        Some(TipKind::ToggleCapability),
    );
    line.push(" ", Style::default());
    line.push(pad(label, name_width), name_style);
    if let Some(option) = option {
        line.push_hit(
            "‹".into(),
            previous_style,
            previous,
            Some(TipKind::CycleOption),
        );
        let style = if enabled {
            Style::default()
        } else {
            theme.muted()
        };
        line.push(format!(" {option} "), style);
        line.push_hit("›".into(), next_style, next, Some(TipKind::CycleOption));
    }
    let size_width = width(&size) as u16;
    let right = rect.x + rect.width;
    if right > line.x + size_width + 1 {
        line.pad_to(right - size_width - 1);
        line.push(size, theme.muted());
    }
    let mut line = line.finish();
    if hovered {
        line = line.style(theme.hover_bg());
    }
    frame.render_widget(line, rect);
}

/// The first line of the focused capability's card.
fn draw_card_title(frame: &mut Frame, rect: Rect, app: &mut App, capability: Capability) {
    let text = app.lang.text();
    let enabled = app.draft.enabled(capability);
    let footprint = app.footprint(capability);
    let toggle = HitAction::ToggleCapability(capability);
    let toggle_style = switch(app, enabled, &toggle);
    let theme = app.theme;
    let downloads = footprint.missing > 0 && enabled;
    let mut size = footprint_label(app, capability);
    if downloads {
        size.push_str(&format!(" (↓ {})", i18n::bytes(footprint.missing)));
    }
    let mut line = LineBuilder::new(rect, &mut app.hit_map);
    line.push_hit(
        switch_label(text, enabled),
        toggle_style,
        toggle,
        Some(TipKind::ToggleCapability),
    );
    line.push(
        format!(" {} ", capability.label(app.lang)),
        Style::default().add_modifier(Modifier::BOLD),
    );
    let size_width = width(&size) as u16;
    let right = rect.x + rect.width;
    if right > line.x + size_width + 1 {
        line.pad_to(right - size_width);
        line.push(
            size,
            if downloads {
                theme.accent()
            } else {
                theme.muted()
            },
        );
    }
    frame.render_widget(line.finish(), rect);
}

fn row_label(text: &Text, row: Row) -> &'static str {
    match row {
        Row::Region => text.source,
        Row::Runtime => text.runtime,
        Row::Cache => text.cache,
        Row::Network => text.network,
        Row::Discovery => text.discovery,
        Row::NodeName => text.node_name,
        Row::InferenceAddr => text.inference_addr,
        Row::ControlAddr => text.control_addr,
        Row::Capability(_) => "",
    }
}

fn draw_run_panel(frame: &mut Frame, area: Rect, app: &mut App, wide: bool) {
    let text = app.lang.text();
    let in_run = !matches!(app.focus, Row::Capability(_));
    let border = if in_run {
        app.theme.primary()
    } else {
        app.theme.muted()
    };
    let inner = panel(frame, area, text.run_title, border, None, false);
    let pairs: &[[Row; 2]] = if app.network_open {
        &[
            [Row::Region, Row::Runtime],
            [Row::Cache, Row::Network],
            [Row::Discovery, Row::NodeName],
            [Row::InferenceAddr, Row::ControlAddr],
        ]
    } else {
        &[[Row::Region, Row::Runtime], [Row::Cache, Row::Network]]
    };
    let column = inner.width / 2;
    let labels = |pick: usize| {
        pairs
            .iter()
            .map(|pair| width(row_label(text, pair[pick])))
            .max()
            .unwrap_or(0)
            + 2
    };
    let (left_label, right_label) = (labels(0), labels(1));
    for (index, [left, right]) in pairs.iter().enumerate() {
        let y = inner.y + index as u16;
        if y >= inner.bottom() {
            break;
        }
        let left_rect = Rect::new(inner.x + 1, y, column.saturating_sub(2), 1);
        let right_rect = Rect::new(
            inner.x + column,
            y,
            inner.width.saturating_sub(column + 1),
            1,
        );
        draw_run_cell(frame, left_rect, *left, left_label, app);
        draw_run_cell(frame, right_rect, *right, right_label, app);
    }
    if !wide && in_run {
        let y = inner.y + pairs.len() as u16;
        if y < inner.bottom() {
            let rect = Rect::new(inner.x + 1, y, inner.width.saturating_sub(2), 1);
            draw_run_hint(frame, rect, app);
        }
    }
}

fn draw_run_cell(frame: &mut Frame, rect: Rect, row: Row, label_width: usize, app: &mut App) {
    if rect.width == 0 {
        return;
    }
    let text = app.lang.text();
    let focused = app.focus == row;
    let focus = HitAction::FocusRow(row);
    let hovered = app.pointer.is_hovered(&focus);
    // A click focuses the row; a double click edits it.
    app.hit_map
        .push(rect, focus, row.editable().then_some(TipKind::EditField));
    let theme = app.theme;
    let label_style = if focused {
        theme.primary().add_modifier(Modifier::BOLD)
    } else if hovered {
        theme.primary()
    } else {
        theme.muted()
    };
    let label = pad(row_label(text, row), label_width);
    let room = (rect.width as usize).saturating_sub(width(&label));

    if let Some(edit) = app.edit.as_ref().filter(|edit| edit.row == row) {
        let cells = room.saturating_sub(1).max(4);
        let (shown, view_start) = edit_window(edit, cells);
        let box_x = rect.x + width(&label) as u16;
        let mut spans = vec![Span::styled(label, label_style)];
        let mut cursor_shown = false;
        for (index, c) in shown.chars().enumerate() {
            let style = if view_start + index == edit.cursor {
                cursor_shown = true;
                theme.cursor()
            } else {
                theme.primary()
            };
            spans.push(Span::styled(c.to_string(), style));
        }
        if !cursor_shown {
            spans.push(Span::styled(" ", theme.cursor()));
        }
        app.hit_map.push(
            Rect::new(box_x, rect.y, (cells as u16).min(rect.right() - box_x), 1),
            HitAction::EditTextBox { view_start },
            None,
        );
        frame.render_widget(Line::from(spans), rect);
        return;
    }

    let previous = HitAction::CyclePrev(row);
    let previous_style = pill(app, false, true, &previous);
    let next = HitAction::CycleNext(row);
    let next_style = pill(app, false, true, &next);
    let network = HitAction::ToggleNetwork;
    let network_style = pill(app, app.network_open, true, &network);
    let discovery = HitAction::ToggleDiscovery;
    let discovery_style = switch(app, app.draft.network.discovery, &discovery);
    let edit = HitAction::StartEdit(row);
    let edit_style = pill(app, false, true, &edit);
    let settings = &app.draft;
    let runtime = app.runtime_option().map_or_else(
        || i18n::backend_name(settings.runtime).to_owned(),
        |option| text.runtime_label(option),
    );
    let field = match row {
        Row::Cache => home::display_path(&settings.cache_dir),
        Row::NodeName => settings.network.node_name.clone(),
        Row::InferenceAddr => settings.network.inference_addr.to_string(),
        Row::ControlAddr => settings.network.control_addr.to_string(),
        _ => String::new(),
    };
    let network_label = {
        let arrow = if app.network_open { "▾" } else { "▸" };
        let toggle = if settings.network.discovery {
            "●"
        } else {
            "○"
        };
        truncate(
            &format!(
                " {arrow} {toggle} mDNS · {} ",
                settings.network.inference_addr
            ),
            room,
        )
    };
    let discovery_label = switch_label(text, settings.network.discovery);
    let region = text.region_short(settings.region);
    let edit_label = format!(" {} ", text.edit_btn);

    let mut line = LineBuilder::new(rect, &mut app.hit_map);
    line.push(label, label_style);
    match row {
        Row::Region | Row::Runtime => {
            let value = if row == Row::Region { region } else { &runtime };
            line.push_hit(
                "‹".into(),
                previous_style,
                previous,
                Some(TipKind::CycleOption),
            );
            line.push(
                format!(" {} ", truncate(value, room.saturating_sub(4))),
                Style::default(),
            );
            line.push_hit("›".into(), next_style, next, Some(TipKind::CycleOption));
        }
        Row::Network => {
            line.push_hit(
                network_label,
                network_style,
                network,
                Some(TipKind::ToggleNetwork),
            );
        }
        Row::Discovery => line.push_hit(
            discovery_label,
            discovery_style,
            discovery,
            Some(TipKind::ToggleDiscovery),
        ),
        _ => {
            let button = width(&edit_label) + 1;
            line.push(
                format!("{} ", truncate(&field, room.saturating_sub(button))),
                Style::default(),
            );
            line.push_hit(edit_label, edit_style, edit, Some(TipKind::EditField));
        }
    }
    let mut line = line.finish();
    if hovered && !focused {
        line = line.style(theme.hover_bg());
    }
    frame.render_widget(line, rect);
}

/// The part of an edited value that fits `cells`, starting so that the
/// cursor shows, and the index of its first character.
fn edit_window(edit: &EditState, cells: usize) -> (String, usize) {
    let chars: Vec<char> = edit.buffer.chars().collect();
    let cursor = edit.cursor.min(chars.len());
    let mut start = 0;
    let mut before: usize = chars[..cursor].iter().map(|c| c.width().unwrap_or(1)).sum();
    while before >= cells.saturating_sub(1) && start < cursor {
        before -= chars[start].width().unwrap_or(1);
        start += 1;
    }
    let mut shown = String::new();
    let mut used = 0;
    for &c in &chars[start..] {
        let w = c.width().unwrap_or(1);
        if used + w > cells {
            break;
        }
        shown.push(c);
        used += w;
    }
    (shown, start)
}

/// The detail of the focused setting in one line: clickable runtimes and
/// sources, or a sentence.
fn draw_run_hint(frame: &mut Frame, rect: Rect, app: &mut App) {
    let text = app.lang.text();
    let muted = app.theme.muted();
    let chips: Vec<(String, Option<HitAction>, Style)> = match app.focus {
        Row::Runtime => app
            .runtimes
            .iter()
            .map(|option| {
                let name = i18n::backend_name(option.backend);
                match option.unavailable {
                    Some(reason) => (
                        format!("✕ {name} {}", text.unavailable(reason)),
                        None,
                        muted,
                    ),
                    None => {
                        let selected = option.backend == app.draft.runtime;
                        let action = HitAction::SelectRuntime(option.backend);
                        let style = pill(app, selected, true, &action);
                        let mark = if selected { "●" } else { "○" };
                        (format!(" {mark} {name} "), Some(action), style)
                    }
                }
            })
            .collect(),
        Row::Region => [Region::Cn, Region::Other]
            .into_iter()
            .map(|region| {
                let selected = region == app.draft.region;
                let action = HitAction::SelectRegion(region);
                let style = pill(app, selected, true, &action);
                let mark = if selected { "●" } else { "○" };
                (
                    format!(" {mark} {} ", text.region_short(region)),
                    Some(action),
                    style,
                )
            })
            .collect(),
        row => {
            let sentence = match row {
                Row::Cache => match app.free {
                    Some(free) => format!(
                        "{} {} · {}",
                        text.free,
                        i18n::bytes(free),
                        text.double_click_hint
                    ),
                    None => text.detail_cache.to_owned(),
                },
                Row::NodeName => text.detail_node_name.to_owned(),
                Row::ControlAddr => text.detail_control.to_owned(),
                _ => text.detail_network.to_owned(),
            };
            vec![(truncate(&sentence, rect.width as usize), None, muted)]
        }
    };
    let mut line = LineBuilder::new(rect, &mut app.hit_map);
    for (label, action, style) in chips {
        if width(&label) > line.room() {
            break;
        }
        match action {
            Some(action) => line.push_hit(label, style, action, Some(TipKind::SelectChip)),
            None => line.push(label, style),
        }
        line.push(" ", Style::default());
    }
    frame.render_widget(line.finish(), rect);
}

fn draw_detail(frame: &mut Frame, area: Rect, app: &mut App) {
    let text = app.lang.text();
    let theme = app.theme;
    let title = match app.focus {
        Row::Capability(capability) => capability.label(app.lang),
        row => row_label(text, row),
    };
    let inner = panel(frame, area, title, theme.muted(), None, false);
    let content = Rect {
        x: inner.x + 1,
        width: inner.width.saturating_sub(2),
        ..inner
    };
    let key = |label: &str| Span::styled(pad(label, 8), theme.muted());
    let wrapped = |lines: &[Line]| -> u16 {
        lines
            .iter()
            .map(|line| line.width().max(1).div_ceil(content.width.max(1) as usize) as u16)
            .sum()
    };
    let mut y = content.y;
    let bottom = content.bottom();
    let paragraph = |frame: &mut Frame, lines: Vec<Line<'static>>, y: u16| -> u16 {
        let height = wrapped(&lines).min(bottom.saturating_sub(y));
        frame.render_widget(
            Paragraph::new(lines).wrap(Wrap { trim: false }),
            Rect {
                y,
                height,
                ..content
            },
        );
        height
    };

    match app.focus {
        Row::Capability(capability) => {
            let footprint = app.footprint(capability);
            let id = app.draft.model_id(capability).to_owned();
            y += paragraph(frame, vec![Line::from(capability.description(app.lang))], y) + 1;
            let mut lines = vec![Line::from(vec![key(text.model), Span::raw(id.clone())])];
            if let Some(dataset) = app.draft.dataset(capability) {
                lines.push(Line::from(vec![
                    key(text.dataset),
                    Span::raw(dataset.to_owned()),
                ]));
            }
            if capability == Capability::Siglip {
                lines.push(Line::from(vec![
                    key(text.space),
                    Span::raw(settings::space_id(&id)),
                ]));
            }
            lines.push(Line::from(vec![
                key(text.disk),
                Span::raw(i18n::bytes(footprint.disk)),
            ]));
            lines.push(Line::from(vec![
                key(text.memory),
                Span::raw(format!("≈ {}", i18n::memory(footprint.memory))),
            ]));
            lines.push(Line::from(vec![
                key(text.license),
                Span::raw(capability.licenses().to_owned()),
            ]));
            y += paragraph(frame, lines, y);
            if capability == Capability::Siglip && y + 1 < bottom {
                paragraph(
                    frame,
                    vec![Line::styled(text.reindex_note, theme.accent())],
                    y + 1,
                );
            }
        }
        Row::Runtime => {
            y += paragraph(frame, vec![Line::from(text.detail_runtime)], y) + 1;
            if y < bottom {
                frame.render_widget(
                    Line::styled(app.context.system.platform_label(), theme.muted()),
                    Rect {
                        y,
                        height: 1,
                        ..content
                    },
                );
                y += 1;
            }
            for option in app.runtimes.clone() {
                if y >= bottom {
                    break;
                }
                let selected = option.backend == app.draft.runtime;
                let label = text.runtime_label(&option);
                let rect = Rect {
                    y,
                    height: 1,
                    ..content
                };
                if option.available() {
                    let action = HitAction::SelectRuntime(option.backend);
                    let style = pill(app, selected, true, &action);
                    let mark = if selected { "●" } else { "○" };
                    let mut line = LineBuilder::new(rect, &mut app.hit_map);
                    line.push_hit(
                        format!(" {mark} {label} "),
                        style,
                        action,
                        Some(TipKind::SelectChip),
                    );
                    frame.render_widget(line.finish(), rect);
                } else {
                    frame.render_widget(Line::styled(format!(" ✕ {label}"), theme.muted()), rect);
                }
                y += 1;
                if let Some(reason) = option.unavailable
                    && y < bottom
                {
                    frame.render_widget(
                        Line::styled(format!("   {}", text.unavailable(reason)), theme.muted()),
                        Rect {
                            y,
                            height: 1,
                            ..content
                        },
                    );
                    y += 1;
                }
            }
        }
        Row::Region => {
            y += paragraph(frame, vec![Line::from(text.detail_region)], y) + 1;
            for region in [Region::Cn, Region::Other] {
                if y >= bottom {
                    break;
                }
                let selected = region == app.draft.region;
                let action = HitAction::SelectRegion(region);
                let style = pill(app, selected, true, &action);
                let mark = if selected { "●" } else { "○" };
                let rect = Rect {
                    y,
                    height: 1,
                    ..content
                };
                let mut line = LineBuilder::new(rect, &mut app.hit_map);
                line.push_hit(
                    format!(" {mark} {} ", text.region(region)),
                    style,
                    action,
                    Some(TipKind::SelectChip),
                );
                frame.render_widget(line.finish(), rect);
                y += 2;
            }
        }
        Row::Cache => {
            let mut lines = vec![
                Line::from(text.detail_cache),
                Line::default(),
                Line::from(app.draft.cache_dir.display().to_string()),
            ];
            if let Some(free) = app.free {
                lines.push(Line::from(vec![
                    key(text.free),
                    Span::raw(i18n::bytes(free)),
                ]));
            }
            lines.push(Line::default());
            lines.push(Line::styled(text.double_click_hint, theme.muted()));
            paragraph(frame, lines, y);
        }
        row => {
            let detail = match row {
                Row::NodeName => text.detail_node_name,
                Row::ControlAddr => text.detail_control,
                _ => text.detail_network,
            };
            let network = &app.draft.network;
            let lines = vec![
                Line::from(detail),
                Line::default(),
                Line::from(vec![
                    key(text.discovery),
                    if network.discovery {
                        Span::styled(format!("● {}", text.on), theme.ok())
                    } else {
                        Span::styled(format!("○ {}", text.off), theme.muted())
                    },
                ]),
                Line::from(vec![
                    key(text.node_name),
                    Span::raw(network.node_name.clone()),
                ]),
                Line::from(vec![
                    key("gRPC"),
                    Span::raw(network.inference_addr.to_string()),
                ]),
            ];
            paragraph(frame, lines, y);
        }
    }
}

/// A line of the compact configuration list.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Item {
    CapabilitiesTitle,
    Capability(Capability),
    Options(Capability),
    Description(Capability),
    Note(usize),
    RunTitle,
    Run(Row),
    Hint,
}

/// The configuration in one column that scrolls with the focus.
fn draw_config_compact(frame: &mut Frame, area: Rect, app: &mut App) {
    let text = app.lang.text();
    let notes = capability_notes(app);
    let roomy = area.height >= 14;
    let mut items = vec![Item::CapabilitiesTitle];
    let mut focused = (0, 0);
    for capability in Capability::ALL {
        let start = items.len();
        items.push(Item::Capability(capability));
        if app.focus == Row::Capability(capability) {
            if option_value(app, capability).is_some() {
                items.push(Item::Options(capability));
            }
            if roomy {
                items.push(Item::Description(capability));
            }
            focused = (start, items.len() - 1);
        }
    }
    items.extend((0..notes.len()).map(Item::Note));
    items.push(Item::RunTitle);
    let run_rows = app.run_rows();
    for row in &run_rows {
        let start = items.len();
        items.push(Item::Run(*row));
        if app.focus == *row {
            items.push(Item::Hint);
            focused = (start, items.len() - 1);
        }
    }
    // The title of a section comes into view with its first row.
    if focused.0 > 0
        && matches!(
            items[focused.0 - 1],
            Item::CapabilitiesTitle | Item::RunTitle
        )
    {
        focused.0 -= 1;
    }

    let height = area.height as usize;
    let mut scroll = app.config_scroll.min(items.len().saturating_sub(height));
    if focused.1 >= scroll + height {
        scroll = focused.1 + 1 - height;
    }
    if focused.0 < scroll {
        scroll = focused.0;
    }
    app.config_scroll = scroll;

    let content_width = area.width.saturating_sub(1);
    let label_width = run_rows
        .iter()
        .map(|row| width(row_label(text, *row)))
        .max()
        .unwrap_or(0)
        + 2;
    let in_run = !matches!(app.focus, Row::Capability(_));
    for (index, item) in items.iter().enumerate().skip(scroll).take(height) {
        let rect = Rect::new(area.x, area.y + (index - scroll) as u16, content_width, 1);
        let indented = Rect {
            x: rect.x + 3,
            width: rect.width.saturating_sub(3),
            ..rect
        };
        match *item {
            Item::CapabilitiesTitle => {
                let border = if in_run {
                    app.theme.muted()
                } else {
                    app.theme.primary()
                };
                rule(
                    frame,
                    rect,
                    text.capabilities,
                    Some(capability_summary(app)),
                    border,
                );
            }
            Item::RunTitle => {
                let border = if in_run {
                    app.theme.primary()
                } else {
                    app.theme.muted()
                };
                rule(frame, rect, text.run_title, None, border);
            }
            Item::Capability(capability) => draw_compact_capability(frame, rect, app, capability),
            Item::Options(capability) => draw_options(frame, indented, app, capability),
            Item::Description(capability) => frame.render_widget(
                Line::styled(
                    truncate(capability.description(app.lang), indented.width as usize),
                    app.theme.muted(),
                ),
                indented,
            ),
            Item::Note(index) => {
                let (note, style) = &notes[index];
                frame.render_widget(
                    Line::styled(truncate(note, indented.width as usize), *style),
                    indented,
                );
            }
            Item::Run(row) => {
                let marker = if app.focus == row { "▌" } else { " " };
                frame.render_widget(
                    Line::styled(marker, app.theme.primary()),
                    Rect { width: 1, ..rect },
                );
                let cell = Rect {
                    x: rect.x + 2,
                    width: rect.width.saturating_sub(2),
                    ..rect
                };
                draw_run_cell(frame, cell, row, label_width, app);
            }
            Item::Hint => {
                let x = 2 + label_width as u16;
                let hint = if rect.width > x + 12 {
                    Rect {
                        x: rect.x + x,
                        width: rect.width - x,
                        ..rect
                    }
                } else {
                    indented
                };
                draw_run_hint(frame, hint, app);
            }
        }
    }
    let marks = app.theme.muted();
    let x = area.right().saturating_sub(1);
    if scroll > 0 {
        frame.render_widget(Line::styled("▲", marks), Rect::new(x, area.y, 1, 1));
    }
    if scroll + height < items.len() {
        frame.render_widget(
            Line::styled("▼", marks),
            Rect::new(x, area.bottom().saturating_sub(1), 1, 1),
        );
    }
}

/// A capability of the compact list: `▌ ● ON  Name      option  size`, with
/// the option and the size only where they fit.
fn draw_compact_capability(frame: &mut Frame, rect: Rect, app: &mut App, capability: Capability) {
    let text = app.lang.text();
    let row = Row::Capability(capability);
    let focused = app.focus == row;
    let focus = HitAction::FocusRow(row);
    let hovered = app.pointer.is_hovered(&focus);
    let enabled = app.draft.enabled(capability);
    let toggle = HitAction::ToggleCapability(capability);
    let toggle_style = switch(app, enabled, &toggle);
    let theme = app.theme;
    let size = footprint_label(app, capability);
    let toggle_label = switch_label(text, enabled);
    let label = capability.label(app.lang);
    let room = (rect.width as usize).saturating_sub(2 + width(&toggle_label) + 1);
    let mut rights = Vec::new();
    if !focused && let Some(option) = option_value(app, capability) {
        rights.push(format!("{option}  {size}"));
    }
    rights.push(size);
    let right = rights
        .into_iter()
        .find(|right| width(label) + 2 + width(right) <= room);
    let name_style = match (focused, enabled, hovered) {
        (true, _, _) => theme.primary().add_modifier(Modifier::BOLD),
        (false, false, _) => theme.muted(),
        (false, true, true) => theme.primary(),
        (false, true, false) => Style::default(),
    };

    app.hit_map.push(rect, focus, None);
    let mut line = LineBuilder::new(rect, &mut app.hit_map);
    line.push(if focused { "▌ " } else { "  " }, theme.primary());
    line.push_hit(
        toggle_label,
        toggle_style,
        toggle,
        Some(TipKind::ToggleCapability),
    );
    line.push(" ", Style::default());
    line.push(truncate(label, room), name_style);
    if let Some(right) = right {
        line.pad_to(rect.right() - width(&right) as u16);
        line.push(right, theme.muted());
    }
    let mut line = line.finish();
    if hovered && !focused {
        line = line.style(theme.hover_bg());
    }
    frame.render_widget(line, rect);
}

/// A bar of `cells` between `▕` and `▏`, filled to 1/8 of a cell.
fn bar(share: f64, cells: usize) -> String {
    let eighths = (share.clamp(0.0, 1.0) * cells as f64 * 8.0).round() as usize;
    let full = eighths / 8;
    let mut out = "█".repeat(full.min(cells));
    if full < cells {
        out.push_str(PARTIAL[eighths % 8]);
        let used = full + usize::from(eighths % 8 > 0);
        out.push_str(&" ".repeat(cells - used));
    }
    format!("▕{out}▏")
}

fn memory_label(app: &App) -> &'static str {
    let text = app.lang.text();
    match app.draft.runtime {
        lumi_config::Backend::Cpu | lumi_config::Backend::Metal => text.memory,
        _ => text.memory_and_vram,
    }
}

/// The disk and memory the draft takes, as two bars side by side. A
/// narrow terminal gets the numbers without bars.
fn resource_line(app: &App, total: u16) -> Line<'static> {
    let text = app.lang.text();
    let installed = app.total.disk - app.total.missing;
    let disk_capacity = app.free.map(|free| free + installed);
    let memory_capacity = app.context.system.memory;
    if total < 64 {
        let pair = |used: String, capacity: Option<String>| match capacity {
            Some(capacity) => format!("{used}/{capacity}"),
            None => used,
        };
        let line = format!(
            " {} {} · {} {}",
            text.disk,
            pair(i18n::bytes(app.total.disk), disk_capacity.map(i18n::bytes)),
            memory_label(app),
            pair(
                i18n::memory(app.total.memory),
                memory_capacity.map(i18n::memory)
            ),
        );
        return Line::styled(truncate(&line, total as usize), app.theme.muted());
    }
    let half = total as usize / 2;
    let meter = |label: &str, used: u64, capacity: Option<u64>, format: fn(u64) -> String| {
        let mut spans = vec![Span::styled(format!(" {label} "), app.theme.muted())];
        let numbers = match capacity {
            Some(capacity) => format!(" {} / {}", format(used), format(capacity)),
            None => format!(" {}", format(used)),
        };
        if let Some(capacity) = capacity.filter(|capacity| *capacity > 0) {
            let share = used as f64 / capacity as f64;
            let cells = half
                .saturating_sub(width(label) + width(&numbers) + 6)
                .clamp(4, 24);
            spans.push(Span::styled(bar(share, cells), app.theme.usage(share)));
        }
        spans.push(Span::raw(numbers));
        spans
    };
    let mut spans = meter(text.disk, app.total.disk, disk_capacity, i18n::bytes);
    let used: usize = spans.iter().map(|span| width(&span.content)).sum();
    spans.push(Span::raw(" ".repeat(half.saturating_sub(used))));
    spans.extend(meter(
        memory_label(app),
        app.total.memory,
        memory_capacity,
        i18n::memory,
    ));
    Line::from(spans)
}

fn draw_config_footer(frame: &mut Frame, area: Rect, app: &mut App, compact: bool) {
    let rows: Vec<Rect> = (0..area.height)
        .map(|row| Rect::new(area.x, area.y + row, area.width, 1))
        .collect();
    match rows.as_slice() {
        [bars, actions, legend] => {
            frame.render_widget(resource_line(app, bars.width), *bars);
            draw_action_bar(frame, *actions, app, compact);
            frame.render_widget(legend_line(app, legend.width), *legend);
        }
        [bars, actions] => {
            frame.render_widget(resource_line(app, bars.width), *bars);
            draw_action_bar(frame, *actions, app, compact);
        }
        [actions] => draw_action_bar(frame, *actions, app, compact),
        _ => {}
    }
}

/// The message of the status line: an edit error, a notice, or the tip of
/// the hovered control.
fn message(app: &App) -> Option<(String, Style)> {
    let text = app.lang.text();
    if let Some(error) = app.edit.as_ref().and_then(|edit| edit.error.as_ref()) {
        return Some((format!(" ✕ {}", text.validation(error)), app.theme.error()));
    }
    if let Some(notice) = &app.notice {
        let symbol = match notice.tone {
            Tone::Ok => "● ",
            Tone::Error => "✕ ",
            _ => "",
        };
        return Some((
            format!(" {symbol}{}", text.notice(&notice.kind)),
            app.theme.tone(notice.tone),
        ));
    }
    app.pointer
        .hovered_tip
        .map(|tip| (format!(" ℹ {}", text.tip(tip)), app.theme.primary()))
}

fn draw_action_bar(frame: &mut Frame, area: Rect, app: &mut App, compact: bool) {
    let text = app.lang.text();
    let message = message(app);
    let save = HitAction::EditSave;
    let cancel = HitAction::EditCancel;
    let reset = HitAction::ResetDraft;
    let apply = HitAction::OpenConfirm;
    let status = HitAction::SwitchTab(ScreenTab::Status);
    let can_apply = app.can_open_confirm();
    let mut buttons: Vec<(String, Style, HitAction, Option<TipKind>)> = Vec::new();
    if app.edit.is_some() {
        buttons.push((
            format!(" {} ", text.ok_btn),
            button(app, true, false, true, &save),
            save,
            None,
        ));
        buttons.push((
            format!(" {} ", text.cancel_btn),
            button(app, false, false, true, &cancel),
            cancel,
            None,
        ));
    } else {
        if app.dirty() {
            buttons.push((
                format!(" {} ", text.reset_btn),
                button(app, false, false, true, &reset),
                reset,
                Some(TipKind::ResetDraft),
            ));
        }
        let apply_label = if compact {
            format!(" {} ", text.apply_btn)
        } else {
            format!(" {} (a) ", text.apply_btn)
        };
        buttons.push((
            apply_label,
            button(app, can_apply, false, can_apply, &apply),
            apply,
            Some(TipKind::ApplyChanges),
        ));
        if area.width >= 60 {
            buttons.push((
                format!(" {} ", text.status_btn),
                button(app, false, false, true, &status),
                status,
                Some(TipKind::SwitchToStatus),
            ));
        }
    }
    let buttons_width: usize = buttons.iter().map(|(label, ..)| width(label) + 1).sum();
    let room = (area.width as usize).saturating_sub(buttons_width + 1);
    let mut line = LineBuilder::new(area, &mut app.hit_map);
    if let Some((message, style)) = message {
        line.push(truncate(&message, room), style);
    }
    line.pad_to((area.x + area.width).saturating_sub(buttons_width as u16));
    for (label, style, action, tip) in buttons {
        line.push_hit(label, style, action, tip);
        line.push(" ", Style::default());
    }
    frame.render_widget(line.finish(), area);
}

fn legend_line(app: &App, total: u16) -> Line<'static> {
    let text = app.lang.text();
    let keys = if app.edit.is_some() {
        text.footer_edit
    } else {
        match app.screen {
            Screen::Config => text.footer_config,
            Screen::Confirm(_) => text.footer_confirm,
            Screen::Status => text.footer_status,
        }
    };
    Line::styled(
        truncate(&format!(" {keys}"), total as usize),
        app.theme.muted(),
    )
}

// The confirmation.

/// Dims everything and makes a click outside the dialog do `action`.
fn backdrop(frame: &mut Frame, area: Rect, app: &mut App, action: HitAction, tip: Option<TipKind>) {
    let buffer = frame.buffer_mut();
    for y in area.top()..area.bottom() {
        for x in area.left()..area.right() {
            if let Some(cell) = buffer.cell_mut((x, y)) {
                cell.set_style(Style::default().add_modifier(Modifier::DIM));
            }
        }
    }
    app.hit_map.push(area, action, tip);
}

fn draw_confirm(frame: &mut Frame, area: Rect, app: &mut App, compact: bool) {
    let Screen::Confirm(confirm) = &app.screen else {
        return;
    };
    let text = app.lang.text();
    let lines = confirm_lines(app, confirm);
    let reindex = confirm.plan.changes.reindex.clone();
    let running = confirm.running;
    let acknowledged = confirm.acknowledged;
    let start_after = confirm.start_after;
    let focus = confirm.focus;
    let can_apply = confirm.can_apply();

    backdrop(
        frame,
        area,
        app,
        HitAction::ModalBackdrop,
        Some(TipKind::ConfirmBackdrop),
    );
    let margin = if compact { 2 } else { 8 };
    let popup_width = area.width.saturating_sub(margin).min(76);
    let content_width = popup_width.saturating_sub(4).max(1) as usize;
    let summary_height: u16 = lines
        .iter()
        .map(|line| line.width().max(1).div_ceil(content_width) as u16)
        .sum();
    let controls = if reindex.is_some() { 2 } else { 0 } + u16::from(!running);
    let wanted = summary_height + u16::from(controls > 0) + controls + 2 + 2;
    let popup_height = wanted.min(area.height.saturating_sub(if compact { 0 } else { 2 }));
    let popup = Rect {
        x: area.x + (area.width - popup_width) / 2,
        y: area.y + (area.height - popup_height) / 2,
        width: popup_width,
        height: popup_height,
    };
    frame.render_widget(Clear, popup);
    let inner = panel(
        frame,
        popup,
        text.confirm_title,
        app.theme.primary(),
        None,
        false,
    );
    app.hit_map.push(popup, HitAction::ModalCard, None);
    let content = Rect {
        x: inner.x + 1,
        width: inner.width.saturating_sub(2),
        ..inner
    };
    if content.height == 0 {
        return;
    }

    // The buttons stay on the last line and the checkboxes above them; the
    // summary gets what is left.
    let buttons_y = content.bottom() - 1;
    let room = content.height.saturating_sub(1 + controls);
    let spare = room.saturating_sub(summary_height);
    let controls_y = buttons_y - u16::from(spare >= 1) - controls.min(content.height - 1);
    let summary_end = controls_y.saturating_sub(u16::from(spare >= 2 && controls > 0));
    frame.render_widget(
        Paragraph::new(lines).wrap(Wrap { trim: false }),
        Rect {
            height: summary_end.saturating_sub(content.y),
            ..content
        },
    );

    let theme = app.theme;
    let checkbox = |frame: &mut Frame,
                    hit_map: &mut HitMap,
                    y: u16,
                    checked: bool,
                    label: &str,
                    focused: bool,
                    hovered: bool,
                    action: HitAction| {
        let style = if focused || hovered {
            theme.primary().add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        let rect = Rect {
            y,
            height: 1,
            ..content
        };
        let mark = if checked { "[x]" } else { "[ ]" };
        frame.render_widget(
            Line::styled(
                truncate(&format!("{mark} {label}"), rect.width as usize),
                style,
            ),
            rect,
        );
        hit_map.push(rect, action, None);
    };
    let mut y = controls_y;
    if let Some(reindex) = &reindex {
        if y >= content.y && y < buttons_y {
            frame.render_widget(
                Line::styled(
                    truncate(
                        &format!(
                            "! {} ({} → {})",
                            text.reindex_title, reindex.from, reindex.to
                        ),
                        content.width as usize,
                    ),
                    theme.error().add_modifier(Modifier::BOLD),
                ),
                Rect {
                    y,
                    height: 1,
                    ..content
                },
            );
        }
        y += 1;
        if y >= content.y && y < buttons_y {
            let hovered = app.pointer.is_hovered(&HitAction::ConfirmAck);
            checkbox(
                frame,
                &mut app.hit_map,
                y,
                acknowledged,
                text.reindex_ack,
                focus == ConfirmFocus::Acknowledge,
                hovered,
                HitAction::ConfirmAck,
            );
        }
        y += 1;
    }
    if !running && y >= content.y && y < buttons_y {
        let hovered = app.pointer.is_hovered(&HitAction::ConfirmStartAfter);
        checkbox(
            frame,
            &mut app.hit_map,
            y,
            start_after,
            text.start_after,
            focus == ConfirmFocus::StartAfter,
            hovered,
            HitAction::ConfirmStartAfter,
        );
    }

    let cancel_label = format!(" {} ", text.cancel_btn);
    let apply_label = format!(" {} ", text.confirm_apply_btn);
    let buttons_width = (width(&cancel_label) + 2 + width(&apply_label)) as u16;
    let cancel = HitAction::ConfirmCancel;
    let cancel_style = button(app, false, focus == ConfirmFocus::Cancel, true, &cancel);
    let apply = HitAction::ConfirmApply;
    let apply_style = button(
        app,
        can_apply,
        focus == ConfirmFocus::Apply,
        can_apply,
        &apply,
    );
    let hint_room = content.width.saturating_sub(buttons_width + 1) as usize;
    let rect = Rect {
        y: buttons_y,
        height: 1,
        ..content
    };
    let mut line = LineBuilder::new(rect, &mut app.hit_map);
    if hint_room >= 6 {
        line.push(truncate(text.click_outside_hint, hint_room), theme.muted());
    }
    line.pad_to(rect.right().saturating_sub(buttons_width));
    line.push_hit(cancel_label, cancel_style, cancel, None);
    line.push("  ", Style::default());
    line.push_hit(apply_label, apply_style, apply, None);
    frame.render_widget(line.finish(), rect);
}

fn confirm_lines(app: &App, confirm: &Confirm) -> Vec<Line<'static>> {
    let text = app.lang.text();
    let theme = &app.theme;
    let plan = &confirm.plan;
    let changes = &plan.changes;
    let names = |capabilities: &[Capability]| {
        capabilities
            .iter()
            .map(|capability| capability.label(app.lang))
            .collect::<Vec<_>>()
            .join(" · ")
    };
    let mut lines = Vec::new();
    if !changes.added.is_empty() {
        lines.push(Line::from(vec![
            Span::styled(format!("+ {}  ", text.added), theme.ok()),
            Span::raw(names(&changes.added)),
        ]));
    }
    if !changes.removed.is_empty() {
        lines.push(Line::from(vec![
            Span::styled(format!("− {}  ", text.removed), theme.error()),
            Span::raw(names(&changes.removed)),
        ]));
    }
    for (label, from, to) in setting_changes(app, confirm) {
        lines.push(Line::from(vec![
            Span::styled(format!("~ {label}  "), theme.accent()),
            Span::styled(from, theme.muted()),
            Span::raw(" → "),
            Span::raw(to),
        ]));
    }
    if lines.is_empty() {
        lines.push(Line::styled(text.nothing_changes, theme.muted()));
    }
    lines.push(Line::default());
    let total = changes.total;
    lines.push(Line::from(vec![
        Span::styled(format!("{} ", text.download_label), theme.muted()),
        Span::raw(i18n::bytes(total.missing)),
        Span::styled(format!(" · {} ", text.total), theme.muted()),
        Span::raw(i18n::bytes(total.disk)),
        Span::styled(format!(" · {} ", text.memory), theme.muted()),
        Span::raw(format!("≈ {}", i18n::memory(total.memory))),
    ]));
    if confirm.running && changes.config_changed {
        lines.push(Line::styled(
            format!("↻ {}", text.restart_needed),
            theme.primary(),
        ));
    }
    for check in &plan.checks {
        let (symbol, style) = if check.blocking() {
            ("✕", theme.error())
        } else {
            ("!", theme.accent())
        };
        lines.push(Line::styled(
            format!("{symbol} {}", text.check(check)),
            style,
        ));
    }
    if changes.reclaimable > 0 {
        lines.push(Line::styled(
            format!("{} {}", text.reclaimable, i18n::bytes(changes.reclaimable)),
            theme.muted(),
        ));
    }
    lines
}

/// The settings other than capabilities that change.
fn setting_changes(app: &App, confirm: &Confirm) -> Vec<(&'static str, String, String)> {
    let text = app.lang.text();
    let Some(before) = &confirm.plan.previous else {
        return Vec::new();
    };
    let after = &confirm.plan.settings;
    let mut changes = Vec::new();
    let mut compare = |label, from: String, to: String| {
        if from != to {
            changes.push((label, from, to));
        }
    };
    if before.capabilities.siglip.enabled && after.capabilities.siglip.enabled {
        compare(
            Capability::Siglip.label(app.lang),
            capability::option_label(&before.capabilities.siglip.model).to_owned(),
            capability::option_label(&after.capabilities.siglip.model).to_owned(),
        );
    }
    if before.capabilities.bioclip.enabled && after.capabilities.bioclip.enabled {
        compare(
            Capability::Bioclip.label(app.lang),
            before.capabilities.bioclip.dataset.clone(),
            after.capabilities.bioclip.dataset.clone(),
        );
    }
    compare(
        text.runtime,
        i18n::backend_name(before.runtime).into(),
        i18n::backend_name(after.runtime).into(),
    );
    compare(
        text.source,
        text.region_short(before.region).into(),
        text.region_short(after.region).into(),
    );
    compare(
        text.cache,
        home::display_path(&before.cache_dir),
        home::display_path(&after.cache_dir),
    );
    let on_off = |on: bool| if on { text.on } else { text.off }.to_owned();
    compare(
        text.discovery,
        on_off(before.network.discovery),
        on_off(after.network.discovery),
    );
    compare(
        text.node_name,
        before.network.node_name.clone(),
        after.network.node_name.clone(),
    );
    compare(
        text.inference_addr,
        before.network.inference_addr.to_string(),
        after.network.inference_addr.to_string(),
    );
    compare(
        text.control_addr,
        before.network.control_addr.to_string(),
        after.network.control_addr.to_string(),
    );
    changes
}

fn draw_discard(frame: &mut Frame, area: Rect, app: &mut App) {
    let text = app.lang.text();
    backdrop(frame, area, app, HitAction::DiscardNo, None);
    let popup_width = 58.min(area.width.saturating_sub(2));
    let popup_height = 6.min(area.height);
    let popup = Rect {
        x: area.x + (area.width - popup_width) / 2,
        y: area.y + (area.height - popup_height) / 2,
        width: popup_width,
        height: popup_height,
    };
    frame.render_widget(Clear, popup);
    let inner = panel(frame, popup, text.unsaved, app.theme.accent(), None, false);
    app.hit_map.push(popup, HitAction::ModalCard, None);
    let content = Rect {
        x: inner.x + 1,
        width: inner.width.saturating_sub(2),
        ..inner
    };
    if content.height < 2 {
        return;
    }
    frame.render_widget(
        Paragraph::new(text.discard_prompt).wrap(Wrap { trim: true }),
        Rect {
            y: content.y + u16::from(content.height > 3),
            height: content.height - 1,
            ..content
        },
    );
    let no_label = format!(" {} ", text.discard_no_btn);
    let mut yes_label = format!(" {} (y) ", text.discard_yes_btn);
    if width(&no_label) + 2 + width(&yes_label) > content.width as usize {
        yes_label = format!(" {} ", text.discard_yes_btn);
    }
    let buttons_width = (width(&no_label) + 2 + width(&yes_label)) as u16;
    let rect = Rect::new(
        content.right().saturating_sub(buttons_width).max(content.x),
        content.bottom() - 1,
        buttons_width.min(content.width),
        1,
    );
    let no = HitAction::DiscardNo;
    let no_style = button(app, false, true, true, &no);
    let yes = HitAction::DiscardYes;
    let yes_style = button(app, true, false, true, &yes);
    let mut line = LineBuilder::new(rect, &mut app.hit_map);
    line.push_hit(no_label, no_style, no, None);
    line.push("  ", Style::default());
    line.push_hit(yes_label, yes_style, yes, None);
    frame.render_widget(line.finish(), rect);
}

// The status view.

fn draw_status(frame: &mut Frame, area: Rect, app: &mut App, compact: bool) {
    let text = app.lang.text();
    let chrome = if compact { 1 } else { 2 };
    let models = app.snapshot().map_or(1, |snapshot| {
        snapshot.models.len().max(1)
            + snapshot
                .models
                .iter()
                .filter(|model| !model.error.is_empty())
                .count()
            + usize::from(!snapshot.error.is_empty())
    }) as u16;
    let header_rows = if compact && area.width < 70 { 2 } else { 1 };
    let wanted = chrome + header_rows + 1 + models + if app.busy.is_some() { 2 } else { 0 };
    let minimum_logs = if compact { 4 } else { 6 };
    let logs_fit = area.height >= wanted.min(8) + minimum_logs;
    let (status_area, logs_area) = if app.logs_open && logs_fit {
        let top = wanted.min(area.height - minimum_logs).max(area.height / 3);
        let [top, bottom] =
            Layout::vertical([Constraint::Length(top), Constraint::Min(0)]).areas(area);
        (top, Some(bottom))
    } else {
        (area, None)
    };

    let inner = panel(
        frame,
        status_area,
        text.status_title,
        app.theme.muted(),
        None,
        compact,
    );
    let content = Rect {
        x: inner.x + 1,
        width: inner.width.saturating_sub(2),
        ..inner
    };
    if content.height > 0 {
        draw_status_content(frame, content, app, header_rows, logs_fit);
    }
    if let Some(logs_area) = logs_area {
        draw_logs(frame, logs_area, app, compact);
    }
}

fn draw_status_content(
    frame: &mut Frame,
    content: Rect,
    app: &mut App,
    header_rows: u16,
    logs_fit: bool,
) {
    let text = app.lang.text();
    let theme = app.theme;
    let running = app.running();
    let idle = app.busy.is_none();
    let (symbol, label, tone) = app.daemon_badge();
    let mut header = vec![Span::styled(
        format!("{symbol} {label}"),
        theme.tone(tone).add_modifier(Modifier::BOLD),
    )];
    for fact in app.daemon_facts() {
        header.push(Span::styled(format!(" · {fact}"), theme.muted()));
    }
    let restart = HitAction::DaemonRestart;
    let restart_style = button(app, !running, false, idle, &restart);
    let stop = HitAction::DaemonStop;
    let stop_style = button(app, false, false, running && idle, &stop);
    let logs = HitAction::ToggleLogs;
    let logs_style = button(app, false, false, true, &logs);
    let mut buttons = vec![
        (
            format!(
                " {} ",
                if running {
                    text.restart_btn
                } else {
                    text.start_btn
                }
            ),
            restart_style,
            restart,
            TipKind::RestartDaemon,
        ),
        (
            format!(" {} ", text.stop_btn),
            stop_style,
            stop,
            TipKind::StopDaemon,
        ),
        (
            format!(
                " {} ",
                if app.logs_open {
                    text.hide_logs_btn
                } else {
                    text.logs_btn
                }
            ),
            logs_style,
            logs,
            TipKind::ToggleLogs,
        ),
    ];
    // A window too short for the logs has no logs button.
    if !logs_fit {
        buttons.pop();
    }
    let buttons_width: usize = buttons
        .iter()
        .map(|(label, ..)| width(label))
        .sum::<usize>()
        + buttons.len()
        - 1;

    let header_width: usize = header.iter().map(|span| width(&span.content)).sum();
    let header_rect = Rect {
        height: 1,
        ..content
    };
    let same_row = header_rows == 1 && header_width + buttons_width + 2 <= content.width as usize;
    let header_room = if same_row || header_rows > 1 {
        content.width as usize
    } else {
        (content.width as usize).saturating_sub(buttons_width + 2)
    };
    let header_text: String = header.iter().map(|span| span.content.as_ref()).collect();
    let header_line = if header_width <= header_room {
        Line::from(header)
    } else {
        Line::styled(truncate(&header_text, header_room), theme.tone(tone))
    };
    frame.render_widget(header_line, header_rect);
    let buttons_rect = if header_rows > 1 {
        Rect {
            y: content.y + 1,
            height: 1,
            ..content
        }
    } else {
        Rect {
            x: content.right().saturating_sub(buttons_width as u16),
            width: (buttons_width as u16).min(content.width),
            height: 1,
            ..content
        }
    };
    if buttons_rect.y < content.bottom() {
        let mut line = LineBuilder::new(buttons_rect, &mut app.hit_map);
        for (index, (label, style, action, tip)) in buttons.into_iter().enumerate() {
            if index > 0 {
                line.push(" ", Style::default());
            }
            line.push_hit(label, style, action, Some(tip));
        }
        frame.render_widget(line.finish(), buttons_rect);
    }

    let mut lines: Vec<Line> = Vec::new();
    match &app.daemon {
        DaemonState::Running { snapshot, ours } => {
            if !ours {
                lines.push(Line::styled(text.lumid_foreign, theme.error()));
            }
            if !snapshot.error.is_empty() {
                lines.push(Line::styled(snapshot.error.clone(), theme.error()));
            }
            let models = status::sorted_models(snapshot);
            if models.is_empty() {
                lines.push(Line::styled(text.no_models, theme.muted()));
            }
            let label_width = models
                .iter()
                .map(|model| width(&status::model_label(app.lang, model)))
                .max()
                .unwrap_or(0)
                + 2;
            for model in models {
                lines.extend(model_lines(app, model, label_width, content.width as usize));
            }
        }
        DaemonState::Unresponsive { pid } => lines.push(Line::styled(
            format!("✕ {} (pid {pid})", text.lumid_unresponsive),
            theme.error(),
        )),
        DaemonState::Stopped => {
            lines.push(Line::styled(text.not_running_hint, theme.muted()));
        }
        DaemonState::Unknown => {}
    }
    if let Some(busy) = app.busy {
        lines.push(Line::default());
        lines.push(Line::styled(
            format!("{} {}", app.spinner(), text.busy(busy)),
            theme.primary(),
        ));
    }
    let top = content.y + header_rows + 1;
    if top < content.bottom() {
        let lines: Vec<Line> = lines
            .into_iter()
            .map(|line| fit(line, content.width as usize))
            .collect();
        frame.render_widget(
            Paragraph::new(lines),
            Rect {
                y: top,
                height: content.bottom() - top,
                ..content
            },
        );
    }
}

/// A line cut to `cells` with an ellipsis, in the style of its first span.
fn fit(line: Line<'static>, cells: usize) -> Line<'static> {
    if line.width() <= cells {
        return line;
    }
    let style = line.spans.first().map_or(line.style, |span| span.style);
    let content: String = line
        .spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect();
    Line::styled(truncate(&content, cells), style)
}

/// A model: its capability, ID, backend, phase, and the download bar. A
/// narrow view leaves out the ID, then the backend, then the speed.
fn model_lines(
    app: &App,
    model: &ModelStatus,
    label_width: usize,
    total: usize,
) -> Vec<Line<'static>> {
    let text = app.lang.text();
    let badge = status::model_badge(text, model.phase);
    let symbol = if badge.tone == Tone::Busy {
        app.spinner()
    } else {
        badge.symbol
    };
    let label_width = label_width.min(total / 3);
    let mut spans = vec![Span::raw(pad(
        &truncate(
            &status::model_label(app.lang, model),
            label_width.saturating_sub(1),
        ),
        label_width,
    ))];
    if total >= 96 {
        spans.push(Span::styled(
            pad(status::model_id(model), 28),
            app.theme.muted(),
        ));
    }
    if total >= 72 && !model.backend.is_empty() {
        spans.push(Span::styled(pad(&model.backend, 8), app.theme.muted()));
    }
    let phase_width = [
        text.phase_waiting,
        text.phase_downloading,
        text.phase_loading,
        text.phase_warming,
        text.phase_ready,
        text.phase_failed,
    ]
    .iter()
    .map(|label| width(label))
    .max()
    .unwrap_or(0)
        + 3;
    spans.push(Span::styled(
        pad(&format!("{symbol} {}", badge.label), phase_width),
        app.theme.tone(badge.tone),
    ));
    if let Some(download) = &model.download {
        let used: usize = spans.iter().map(|span| width(&span.content)).sum();
        let room = total.saturating_sub(used);
        let progress = format!(
            " {}",
            status::progress_bytes(download.bytes_done, download.bytes_total)
        );
        let mut tail = vec![Span::raw(progress.clone())];
        if let Some((speed, eta)) = app.speeds.describe(model) {
            let mut extra = format!("  {speed}");
            if let Some(eta) = eta {
                extra.push_str(&format!("  {eta}"));
            }
            if width(&progress) + width(&extra) + 9 <= room {
                tail.push(Span::styled(extra, app.theme.muted()));
            }
        }
        let tail_width: usize = tail.iter().map(|span| width(&span.content)).sum();
        if let Some(total_bytes) = download.bytes_total.filter(|total| *total > 0) {
            let share = download.bytes_done as f64 / total_bytes as f64;
            if room >= tail_width + 9 {
                let cells = room.saturating_sub(tail_width + 3).clamp(6, 22);
                spans.push(Span::styled(bar(share, cells), app.theme.primary()));
                spans.extend(tail);
            } else if room >= width(&progress) {
                spans.extend(tail.into_iter().take(1));
            } else {
                spans.push(Span::raw(format!(" {:.0}%", share * 100.0)));
            }
        } else if room >= tail_width {
            spans.extend(tail);
        }
    }
    let mut lines = vec![Line::from(spans)];
    if !model.error.is_empty() {
        let indent = label_width.min(4);
        lines.push(Line::styled(
            format!(
                "{}{}",
                " ".repeat(indent),
                truncate(&model.error, total.saturating_sub(indent))
            ),
            app.theme.error(),
        ));
    }
    lines
}

fn draw_logs(frame: &mut Frame, area: Rect, app: &mut App, compact: bool) {
    let text = app.lang.text();
    let inner = panel(
        frame,
        area,
        text.logs_title,
        app.theme.muted(),
        None,
        compact,
    );
    let inner = if compact {
        inner
    } else {
        Rect {
            x: inner.x + 1,
            width: inner.width.saturating_sub(1),
            ..inner
        }
    };
    if inner.height < 2 || inner.width < 10 {
        return;
    }

    // The toolbar: level filters, then follow and clear on the right.
    let filters: Vec<(String, Style, HitAction)> = LogLevel::FILTERS
        .iter()
        .map(|level| {
            let action = HitAction::LogFilter(*level);
            let style = pill(app, app.logs.filter == *level, true, &action);
            (format!(" {} ", level.filter_label(app.lang)), style, action)
        })
        .collect();
    let next_filter = HitAction::LogFilterNext;
    let next_filter_style = pill(app, false, true, &next_filter);
    let next_filter_label = format!(
        " {} {} › ",
        text.level,
        app.logs.filter.filter_label(app.lang)
    );
    let follow_label = format!(
        " {} ",
        if app.logs.follow {
            text.follow_on
        } else {
            text.follow_off
        }
    );
    let follow = HitAction::LogToggleFollow;
    let follow_style = pill(app, app.logs.follow, true, &follow);
    let clear_label = format!(" {} ", text.clear_btn);
    let clear = HitAction::LogClear;
    let clear_style = button(app, false, false, true, &clear);
    let filters_width: usize = filters.iter().map(|(label, ..)| width(label) + 1).sum();
    let right_width = width(&follow_label) + 1 + width(&clear_label);
    let toolbar = Rect {
        height: 1,
        width: inner.width.saturating_sub(1),
        ..inner
    };
    let room = toolbar.width as usize;
    let mut line = LineBuilder::new(toolbar, &mut app.hit_map);
    if filters_width + right_width < room {
        for (label, style, action) in filters {
            line.push_hit(label, style, action, Some(TipKind::LogFilter));
            line.push(" ", Style::default());
        }
    } else {
        line.push_hit(
            next_filter_label,
            next_filter_style,
            next_filter,
            Some(TipKind::LogFilter),
        );
        line.push(" ", Style::default());
    }
    if line.room() > right_width {
        line.pad_to(toolbar.right().saturating_sub(right_width as u16));
        line.push_hit(follow_label, follow_style, follow, Some(TipKind::LogFollow));
        line.push(" ", Style::default());
        line.push_hit(clear_label, clear_style, clear, None);
    } else if line.room() > width(&follow_label) {
        line.pad_to(toolbar.right().saturating_sub(width(&follow_label) as u16));
        line.push_hit(follow_label, follow_style, follow, Some(TipKind::LogFollow));
    }
    frame.render_widget(line.finish(), toolbar);

    // The lines and a scrollbar.
    let list = Rect::new(
        inner.x,
        inner.y + 1,
        inner.width.saturating_sub(2),
        inner.height - 1,
    );
    let track = Rect::new(inner.right() - 1, inner.y + 1, 1, inner.height - 1);
    app.hit_map
        .push(list, HitAction::LogArea, Some(TipKind::LogScroll));
    app.hit_map
        .push(track, HitAction::LogScrollbar, Some(TipKind::LogScroll));
    let viewport = list.height as usize;
    let lines: Vec<(LogLevel, String)> = app
        .logs
        .filtered()
        .map(|line| (line.level, line.text()))
        .collect();
    let max_scroll = lines.len().saturating_sub(viewport);
    app.logs.scroll = if app.logs.follow {
        max_scroll
    } else {
        app.logs.scroll.min(max_scroll)
    };
    app.hit_map.log_viewport_rows = viewport;
    app.hit_map.log_total_lines = lines.len();
    app.hit_map.log_scrollbar = Some(track);

    let theme = app.theme;
    if lines.is_empty() {
        frame.render_widget(
            Line::styled(text.logs_empty, theme.muted()),
            Rect { height: 1, ..list },
        );
    } else {
        let shown: Vec<Line> = lines
            .iter()
            .skip(app.logs.scroll)
            .take(viewport)
            .map(|(level, line)| {
                let style = match level {
                    LogLevel::Error => theme.error(),
                    LogLevel::Warn => theme.accent(),
                    LogLevel::Debug => theme.muted(),
                    LogLevel::Info => Style::default(),
                };
                Line::styled(truncate(line, list.width as usize), style)
            })
            .collect();
        frame.render_widget(Paragraph::new(shown), list);
    }
    if max_scroll == 0 {
        return;
    }
    let mut state = ScrollbarState::new(max_scroll + 1).position(app.logs.scroll);
    let thumb = if app.pointer.dragging_scrollbar.is_some()
        || app.pointer.is_hovered(&HitAction::LogScrollbar)
    {
        theme.primary()
    } else {
        theme.muted()
    };
    let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
        .begin_symbol(Some("▲"))
        .end_symbol(Some("▼"))
        .track_style(theme.muted())
        .thumb_style(thumb);
    frame.render_stateful_widget(scrollbar, track, &mut state);
}

fn draw_status_footer(frame: &mut Frame, area: Rect, app: &mut App, compact: bool) {
    let text = app.lang.text();
    let notice_rect = Rect { height: 1, ..area };
    let message = message(app);
    let (config_label, quit_label) = if compact {
        (
            format!(" ⚙ {} ", text.tab_config),
            format!(" {} ", text.quit_btn),
        )
    } else {
        (
            format!(" ⚙ {} (c) ", text.tab_config),
            format!(" {} (q) ", text.quit_btn),
        )
    };
    let config = HitAction::SwitchTab(ScreenTab::Config);
    let config_style = button(app, false, false, true, &config);
    let quit = HitAction::QuitApp;
    let quit_style = button(app, false, false, true, &quit);
    let buttons_width = (width(&config_label) + 1 + width(&quit_label) + 1) as u16;
    let room = area.width.saturating_sub(buttons_width + 1) as usize;
    let mut line = LineBuilder::new(notice_rect, &mut app.hit_map);
    if let Some((message, style)) = message {
        line.push(truncate(&message, room), style);
    }
    line.pad_to(notice_rect.right().saturating_sub(buttons_width));
    line.push_hit(
        config_label,
        config_style,
        config,
        Some(TipKind::SwitchToConfig),
    );
    line.push(" ", Style::default());
    line.push_hit(quit_label, quit_style, quit, None);
    frame.render_widget(line.finish(), notice_rect);
    if area.height > 1 {
        frame.render_widget(
            legend_line(app, area.width),
            Rect {
                y: area.y + 1,
                height: 1,
                ..area
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crossterm::event::{
        KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
    };
    use ratatui::{Terminal, backend::TestBackend, layout::Position};

    use super::*;
    use crate::{
        cli::Context,
        home::Home,
        i18n::Lang,
        system::System,
        tui::app::{LogLine, Update},
    };

    fn app(lang: Lang) -> App {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "lumi-view-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        let context = Context {
            home: Home::locate(Some(root)).unwrap(),
            lang,
            system: System {
                os: "windows",
                arch: "aarch64",
                memory: Some(16 << 30),
                host_name: Some("studio".into()),
                nvidia: true,
                vulkan: true,
            },
        };
        let (updates, _) = tokio::sync::mpsc::unbounded_channel();
        let (addr, _) = tokio::sync::watch::channel(context.control_addr());
        App::new(context, updates, addr).unwrap()
    }

    fn render(app: &mut App, columns: u16, rows: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(columns, rows)).unwrap();
        terminal.draw(|frame| draw(frame, app)).unwrap();
        let buffer = terminal.backend().buffer();
        (0..rows)
            .map(|y| {
                let mut line = String::new();
                let mut x = 0;
                while x < columns {
                    let symbol = buffer[(x, y)].symbol();
                    line.push_str(symbol);
                    x += (width(symbol) as u16).max(1);
                }
                line.trim_end().to_owned()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn press(app: &mut App, code: KeyCode) {
        app.key(KeyEvent::new(code, KeyModifiers::NONE));
    }

    /// A cell where a click lands on `action`.
    fn spot(app: &App, columns: u16, rows: u16, action: &HitAction) -> Option<Position> {
        (0..rows)
            .flat_map(|y| (0..columns).map(move |x| Position::new(x, y)))
            .find(|position| {
                app.hit_map
                    .hit(*position)
                    .is_some_and(|region| region.action == *action)
            })
    }

    fn click(app: &mut App, columns: u16, rows: u16, action: HitAction) {
        render(app, columns, rows);
        let position = spot(app, columns, rows, &action)
            .unwrap_or_else(|| panic!("no {action:?} at {columns}×{rows}"));
        for kind in [
            MouseEventKind::Down(MouseButton::Left),
            MouseEventKind::Up(MouseButton::Left),
        ] {
            app.mouse(MouseEvent {
                kind,
                column: position.x,
                row: position.y,
                modifiers: KeyModifiers::NONE,
            });
        }
    }

    /// Draws every screen at the full, wide, compact, smallest, and too
    /// small sizes. `cargo test -p lumi screens -- --nocapture` prints them.
    #[test]
    fn screens_render_at_every_size() {
        for lang in [Lang::Zh, Lang::En] {
            let mut app = app(lang);
            let mut screens = vec![
                ("config", render(&mut app, 80, 24)),
                ("wide", render(&mut app, 120, 30)),
                ("compact", render(&mut app, 60, 20)),
                ("smallest", render(&mut app, 40, 12)),
            ];
            for _ in 0..5 {
                press(&mut app, KeyCode::Down);
            }
            screens.push(("runtime", render(&mut app, 120, 30)));
            screens.push(("runtime narrow", render(&mut app, 80, 24)));
            screens.push(("runtime compact", render(&mut app, 50, 14)));
            press(&mut app, KeyCode::Char('a'));
            screens.push(("confirm", render(&mut app, 80, 24)));
            screens.push(("confirm compact", render(&mut app, 40, 12)));
            press(&mut app, KeyCode::Esc);
            press(&mut app, KeyCode::Char('s'));
            app.update(Update::Daemon(DaemonState::Stopped));
            screens.push(("status", render(&mut app, 80, 24)));
            screens.push(("status compact", render(&mut app, 40, 12)));
            screens.push(("too small", render(&mut app, 39, 11)));
            for (name, screen) in &screens {
                println!("--- {lang:?} {name}\n{screen}");
            }
            let text = lang.text();
            let screen = |name: &str| &screens.iter().find(|(n, _)| *n == name).unwrap().1;
            assert!(screen("too small").contains("40×12"));
            let start: String = Capability::Siglip
                .description(lang)
                .chars()
                .take(8)
                .collect();
            assert!(screen("wide").contains(&start), "{}", screen("wide"));
            // Windows on ARM offers CUDA for RTX Spark.
            let cuda = format!("○ CUDA ({})", text.experimental);
            assert!(screen("runtime").contains(&cuda), "{}", screen("runtime"));
            assert!(screen("runtime compact").contains("○ CUDA"));
            for name in ["compact", "smallest"] {
                let compact = screen(name);
                assert!(compact.contains(text.capabilities), "{compact}");
                assert!(!compact.contains(text.too_small));
            }
            assert!(screen("confirm").contains(text.confirm_title));
            let confirm = screen("confirm compact");
            assert!(confirm.contains(text.confirm_title), "{confirm}");
            assert!(confirm.contains(text.cancel_btn), "{confirm}");
            assert!(screen("status compact").contains(text.not_running_hint));
        }
    }

    #[test]
    fn running_models_fit_every_width() {
        use crate::control::{DownloadProgress, ModelPhase, ModelStatus, Phase, StatusSnapshot};
        use crate::home_native::v2::ModelRef;

        let model = |id: &str, phase: ModelPhase, done: Option<u64>| ModelStatus {
            model: Some(ModelRef {
                id: id.into(),
                revision: "v1".into(),
            }),
            phase: phase as i32,
            backend: "CPU".into(),
            download: done.map(|done| DownloadProgress {
                bytes_done: done,
                bytes_total: Some(789_000_000),
            }),
            ..ModelStatus::default()
        };
        let snapshot = StatusSnapshot {
            pid: 4242,
            version: "0.1.0".into(),
            phase: Phase::Starting as i32,
            models: vec![
                model(
                    "siglip2-base-patch16-224",
                    ModelPhase::Downloading,
                    Some(300_000_000),
                ),
                model("yunet-sface", ModelPhase::Ready, None),
                ModelStatus {
                    error: "weights do not match the manifest".into(),
                    ..model("pp-ocrv6-tiny", ModelPhase::Failed, None)
                },
            ],
            ..StatusSnapshot::default()
        };
        for lang in [Lang::Zh, Lang::En] {
            let mut app = app(lang);
            app.screen = Screen::Status;
            app.update(Update::Daemon(DaemonState::Running {
                snapshot: Box::new(snapshot.clone()),
                ours: true,
            }));
            for (columns, rows) in [(120, 30), (80, 24), (40, 12)] {
                let screen = render(&mut app, columns, rows);
                println!("--- {lang:?} running {columns}×{rows}\n{screen}");
                assert!(screen.contains("pid 4242"), "{screen}");
                assert!(screen.contains(lang.text().phase_ready), "{screen}");
                assert!(
                    screen.contains("300/789 MB") || screen.contains("38%"),
                    "{screen}"
                );
                assert!(screen.contains("weights do"), "{screen}");
                for line in screen.lines() {
                    assert!(width(line) <= columns as usize, "{line}");
                }
            }
        }
    }

    #[test]
    fn compact_list_scrolls_to_the_focus() {
        let mut app = app(Lang::En);
        app.network_open = true;
        app.focus = Row::ControlAddr;
        let screen = render(&mut app, 40, 12);
        assert!(screen.contains("Control addr"), "{screen}");
        assert!(screen.contains('▲'), "{screen}");
        assert!(!screen.contains("Image Semantic"), "{screen}");
        app.focus = Row::Capability(Capability::Siglip);
        let screen = render(&mut app, 40, 12);
        assert!(screen.contains("Image Semantic"), "{screen}");
        assert!(screen.contains('▼'), "{screen}");
    }

    #[test]
    fn mouse_toggles_capabilities_and_language() {
        for (lang, columns, rows) in [(Lang::Zh, 80, 24), (Lang::En, 120, 30), (Lang::En, 44, 14)] {
            let mut app = app(lang);
            let face = app.draft.enabled(Capability::Face);
            click(
                &mut app,
                columns,
                rows,
                HitAction::ToggleCapability(Capability::Face),
            );
            assert_eq!(app.draft.enabled(Capability::Face), !face);
            // Toggling does not move the focus.
            assert_eq!(app.focus, Row::Capability(Capability::Siglip));

            let model = HitAction::SelectSiglipModel(1);
            if spot(&app, columns, rows, &model).is_some() {
                click(&mut app, columns, rows, model);
            } else {
                click(
                    &mut app,
                    columns,
                    rows,
                    HitAction::CycleNext(Row::Capability(Capability::Siglip)),
                );
            }
            assert_eq!(app.draft.capabilities.siglip.model, SIGLIP_MODELS[1]);

            // A narrow header leaves the language to the L key.
            let other = lang.other();
            let language = HitAction::SetLang(other);
            if spot(&app, columns, rows, &language).is_some() {
                click(&mut app, columns, rows, language);
            } else {
                press(&mut app, KeyCode::Char('L'));
            }
            assert_eq!(app.lang, other);
            assert!(render(&mut app, columns, rows).contains(other.text().capabilities));
        }
    }

    #[test]
    fn edits_a_field_with_the_mouse() {
        for (columns, rows) in [(110, 30), (40, 12)] {
            let mut app = app(Lang::Zh);
            // The compact list scrolls to the focused row.
            app.focus = Row::Network;
            click(&mut app, columns, rows, HitAction::ToggleNetwork);
            assert!(app.network_open);
            app.focus = Row::NodeName;
            click(&mut app, columns, rows, HitAction::StartEdit(Row::NodeName));
            let edit = app.edit.as_mut().unwrap();
            edit.buffer = "my-nas".into();
            edit.cursor = 6;
            click(&mut app, columns, rows, HitAction::EditSave);
            assert!(app.edit.is_none());
            assert_eq!(app.draft.network.node_name, "my-nas");
        }
    }

    #[tokio::test]
    async fn the_dialog_blocks_the_view_behind_it() {
        let mut app = app(Lang::Zh);
        click(&mut app, 110, 30, HitAction::OpenConfirm);
        assert!(matches!(app.screen, Screen::Confirm(_)));
        render(&mut app, 110, 30);
        let face = HitAction::ToggleCapability(Capability::Face);
        assert!(spot(&app, 110, 30, &face).is_none());
        click(&mut app, 110, 30, HitAction::ModalBackdrop);
        assert!(matches!(app.screen, Screen::Config));

        // Applying without starting writes the files and opens the status.
        click(&mut app, 110, 30, HitAction::OpenConfirm);
        click(&mut app, 110, 30, HitAction::ConfirmStartAfter);
        click(&mut app, 110, 30, HitAction::ConfirmApply);
        assert!(matches!(app.screen, Screen::Status));
    }

    #[test]
    fn logs_filter_and_scroll() {
        let mut app = app(Lang::En);
        app.screen = Screen::Status;
        for i in 0..40 {
            let level = if i % 5 == 0 { "WARN" } else { "INFO" };
            app.update(Update::Log(LogLine::from_file(&format!(
                "09:00:{i:02} {level} model m-{i} ready"
            ))));
        }
        render(&mut app, 110, 30);
        assert!(app.logs.follow);
        let position = spot(&app, 110, 30, &HitAction::LogArea).unwrap();
        app.mouse(MouseEvent {
            kind: MouseEventKind::ScrollUp,
            column: position.x,
            row: position.y,
            modifiers: KeyModifiers::NONE,
        });
        assert!(!app.logs.follow);
        click(&mut app, 110, 30, HitAction::LogFilter(LogLevel::Warn));
        assert_eq!(app.logs.filter, LogLevel::Warn);
        assert!(app.logs.follow);
        // A narrow toolbar cycles the level with one control.
        click(&mut app, 40, 14, HitAction::LogFilterNext);
        assert_eq!(app.logs.filter, LogLevel::Error);
        let screen = render(&mut app, 40, 14);
        assert!(!screen.contains("m-1 "), "{screen}");
    }

    #[test]
    fn bars_use_eighth_blocks() {
        assert_eq!(bar(0.0, 4), "▕    ▏");
        assert_eq!(bar(1.0, 4), "▕████▏");
        assert_eq!(bar(0.5, 4), "▕██  ▏");
        assert_eq!(bar(1.0 / 32.0, 4), "▕▏   ▏");
        assert_eq!(width(&bar(0.37, 10)), 12);
    }

    #[test]
    fn truncates_by_display_width() {
        assert_eq!(truncate("图像语义分析", 7), "图像语…");
        assert_eq!(truncate("short", 10), "short");
        assert_eq!(truncate("abc", 0), "");
    }
}
