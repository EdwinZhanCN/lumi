//! Colors from the Lumilio Photos theme (`#efa46c` primary, `#f4b854`
//! accent), reduced to what the terminal shows, with the hover, pressed, and
//! active states of clickable controls.

use ratatui::style::{Color, Modifier, Style};

use crate::status::Tone;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Depth {
    None,
    Basic,
    Indexed,
    True,
}

#[derive(Clone, Copy, Debug)]
pub struct Theme {
    depth: Depth,
}

impl Theme {
    pub fn detect() -> Self {
        let env = |name| std::env::var(name).unwrap_or_default();
        let depth = if std::env::var_os("NO_COLOR").is_some_and(|value| !value.is_empty()) {
            Depth::None
        } else if matches!(env("COLORTERM").as_str(), "truecolor" | "24bit") {
            Depth::True
        } else if env("TERM").contains("256color") {
            Depth::Indexed
        } else {
            Depth::Basic
        };
        Self { depth }
    }

    fn color(&self, rgb: (u8, u8, u8), indexed: u8, basic: Color) -> Option<Color> {
        match self.depth {
            Depth::None => None,
            Depth::Basic => Some(basic),
            Depth::Indexed => Some(Color::Indexed(indexed)),
            Depth::True => Some(Color::Rgb(rgb.0, rgb.1, rgb.2)),
        }
    }

    fn fg(&self, rgb: (u8, u8, u8), indexed: u8, basic: Color) -> Style {
        self.color(rgb, indexed, basic)
            .map_or_else(Style::default, |color| Style::default().fg(color))
    }

    /// `--color-primary`, oklch(78% 0.115 57).
    pub fn primary(&self) -> Style {
        self.fg((0xef, 0xa4, 0x6c), 179, Color::Yellow)
    }

    /// `--color-accent`.
    pub fn accent(&self) -> Style {
        self.fg((0xf4, 0xb8, 0x54), 215, Color::LightYellow)
    }

    pub fn muted(&self) -> Style {
        match self.depth {
            Depth::None => Style::default().add_modifier(Modifier::DIM),
            _ => self.fg((0x8a, 0x8a, 0x8a), 245, Color::DarkGray),
        }
    }

    pub fn ok(&self) -> Style {
        self.fg((0x6c, 0xc6, 0x7a), 77, Color::Green)
    }

    pub fn error(&self) -> Style {
        self.fg((0xe8, 0x6a, 0x5f), 167, Color::Red)
    }

    pub fn tone(&self, tone: Tone) -> Style {
        match tone {
            Tone::Muted => self.muted(),
            Tone::Busy => self.primary(),
            Tone::Ok => self.ok(),
            Tone::Error => self.error(),
        }
    }

    /// The tint of a hovered row.
    pub fn hover_bg(&self) -> Style {
        match self.color((0x32, 0x30, 0x2f), 236, Color::DarkGray) {
            Some(color) if self.depth != Depth::Basic => Style::default().bg(color),
            _ => Style::default().add_modifier(Modifier::UNDERLINED),
        }
    }

    /// Dark text on a colored ground, or reversed without colors.
    fn filled(&self, rgb: (u8, u8, u8), indexed: u8, basic: Color) -> Style {
        match self.color(rgb, indexed, basic) {
            Some(color) => Style::default()
                .fg(Color::Black)
                .bg(color)
                .add_modifier(Modifier::BOLD),
            None => Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD),
        }
    }

    /// The cell under the text cursor of a field being edited.
    pub fn cursor(&self) -> Style {
        self.filled((0xef, 0xa4, 0x6c), 179, Color::Yellow)
    }

    /// A clickable pill or chip.
    pub fn pill(&self, active: bool, hovered: bool, pressed: bool, enabled: bool) -> Style {
        if !enabled {
            return self.muted();
        }
        if pressed {
            return self.filled((0xf4, 0xb8, 0x54), 215, Color::LightYellow);
        }
        if active {
            return self.filled((0xef, 0xa4, 0x6c), 179, Color::Yellow);
        }
        if hovered {
            return match self.color((0x44, 0x3e, 0x39), 238, Color::DarkGray) {
                Some(color) if self.depth != Depth::Basic => {
                    self.primary().bg(color).add_modifier(Modifier::BOLD)
                }
                _ => self
                    .primary()
                    .add_modifier(Modifier::UNDERLINED | Modifier::BOLD),
            };
        }
        match self.color((0x2a, 0x28, 0x27), 235, Color::Black) {
            Some(color) if self.depth != Depth::Basic => Style::default().bg(color),
            _ => Style::default(),
        }
    }

    /// An on/off switch, `● ON` or `○ OFF`.
    pub fn switch(&self, on: bool, hovered: bool, pressed: bool) -> Style {
        let base = if pressed {
            self.pill(true, false, true, true)
        } else if on {
            match self.color((0x26, 0x3b, 0x2b), 22, Color::Green) {
                Some(color) if self.depth != Depth::Basic => {
                    self.ok().bg(color).add_modifier(Modifier::BOLD)
                }
                _ => self.ok().add_modifier(Modifier::BOLD),
            }
        } else {
            self.pill(false, hovered, false, true).patch(self.muted())
        };
        if hovered && !pressed {
            base.add_modifier(Modifier::UNDERLINED)
        } else {
            base
        }
    }

    /// A button. The primary one of a bar, and a focused one, are filled.
    pub fn button(
        &self,
        primary: bool,
        focused: bool,
        hovered: bool,
        pressed: bool,
        enabled: bool,
    ) -> Style {
        if !enabled {
            return match self.color((0x25, 0x25, 0x25), 235, Color::Black) {
                Some(color) if self.depth != Depth::Basic => self.muted().bg(color),
                _ => self.muted(),
            };
        }
        if pressed {
            return self.pill(true, false, true, true);
        }
        if primary || focused {
            let style = self.pill(true, false, false, true);
            return if hovered {
                style.add_modifier(Modifier::UNDERLINED)
            } else {
                style
            };
        }
        if hovered {
            return self.pill(false, true, false, true);
        }
        match self.color((0x34, 0x32, 0x30), 237, Color::DarkGray) {
            Some(color) if self.depth != Depth::Basic => Style::default().bg(color),
            _ => Style::default().add_modifier(Modifier::BOLD),
        }
    }

    /// The share thresholds of the resource bars.
    pub fn usage(&self, share: f64) -> Style {
        if share > 0.6 {
            self.error()
        } else if share >= 0.4 {
            self.accent()
        } else {
            Style::default()
        }
    }
}
