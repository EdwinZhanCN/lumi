//! User-facing text in Simplified Chinese and English.
//!
//! Notices, tips, and errors of the interface are kept as kinds, not as
//! strings, so switching the language redraws them in the new language.

use lumi_config::Backend;

use crate::{
    apply::Check,
    settings::Region,
    system::{RuntimeOption, Unavailable},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Lang {
    Zh,
    En,
}

impl Lang {
    /// The language of `--lang`, else of the locale environment.
    pub fn detect(explicit: Option<&str>) -> Self {
        let value = explicit.map(str::to_owned).or_else(|| {
            ["LC_ALL", "LC_MESSAGES", "LANG"]
                .iter()
                .find_map(|name| std::env::var(name).ok().filter(|value| !value.is_empty()))
        });
        match value {
            Some(value) if value.to_ascii_lowercase().starts_with("zh") => Self::Zh,
            _ => Self::En,
        }
    }

    pub fn text(self) -> &'static Text {
        match self {
            Self::Zh => &ZH,
            Self::En => &EN,
        }
    }

    pub fn other(self) -> Self {
        match self {
            Self::Zh => Self::En,
            Self::En => Self::Zh,
        }
    }
}

/// Why a value typed into a field is refused.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ValidationError {
    EmptyPath,
    NotAbsolutePath,
    UnsafeCache(String),
    InvalidNodeName,
    InvalidAddr,
    ControlMustBeLoopback,
    EnableAtLeastOne,
}

/// What lumi is busy with.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BusyKind {
    Saving,
    Stopping,
    Starting,
    RollingBack,
}

/// A message after an action.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NoticeKind {
    Saved,
    Started,
    Restarted,
    Stopped,
    Unchanged,
    ResetDraft,
    MousePaused,
    MouseResumed,
    ApplyFirst,
    BlockedByChecks,
    Validation(ValidationError),
    /// An error from lumi or lumid, in their words.
    Failed(String),
}

/// What hovering a control explains.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TipKind {
    SwitchToConfig,
    SwitchToStatus,
    SwitchLang,
    ToggleMouseCapture,
    ToggleCapability,
    CycleOption,
    SelectChip,
    EditField,
    ToggleNetwork,
    ToggleDiscovery,
    ApplyChanges,
    ResetDraft,
    RestartDaemon,
    StopDaemon,
    ToggleLogs,
    LogFilter,
    LogFollow,
    LogScroll,
    ConfirmBackdrop,
}

/// Every fixed string of the interface.
pub struct Text {
    pub tab_config: &'static str,
    pub tab_status: &'static str,
    pub mouse_on: &'static str,
    pub mouse_paused_badge: &'static str,
    pub capabilities: &'static str,
    pub run_title: &'static str,
    pub runtime: &'static str,
    pub source: &'static str,
    pub cache: &'static str,
    pub network: &'static str,
    pub discovery: &'static str,
    pub node_name: &'static str,
    pub inference_addr: &'static str,
    pub control_addr: &'static str,
    pub switch_on: &'static str,
    pub switch_off: &'static str,
    pub on: &'static str,
    pub off: &'static str,
    pub edit_btn: &'static str,
    pub ok_btn: &'static str,
    pub cancel_btn: &'static str,
    pub reset_btn: &'static str,
    pub apply_btn: &'static str,
    pub confirm_apply_btn: &'static str,
    pub status_btn: &'static str,
    pub start_btn: &'static str,
    pub restart_btn: &'static str,
    pub stop_btn: &'static str,
    pub logs_btn: &'static str,
    pub hide_logs_btn: &'static str,
    pub clear_btn: &'static str,
    pub follow_on: &'static str,
    pub follow_off: &'static str,
    pub filter_all: &'static str,
    pub level: &'static str,
    pub quit_btn: &'static str,
    pub recommended: &'static str,
    pub experimental: &'static str,
    pub no_nvidia: &'static str,
    pub no_vulkan: &'static str,
    pub region_cn: &'static str,
    pub region_other: &'static str,
    pub region_cn_short: &'static str,
    pub region_other_short: &'static str,
    pub free: &'static str,
    pub disk: &'static str,
    pub memory: &'static str,
    pub memory_and_vram: &'static str,
    pub to_download: &'static str,
    /// `to_download` at the start of a line.
    pub download_label: &'static str,
    pub total: &'static str,
    pub model: &'static str,
    pub dataset: &'static str,
    pub license: &'static str,
    pub space: &'static str,
    pub unsaved: &'static str,
    pub too_small: &'static str,
    pub discard_prompt: &'static str,
    pub discard_yes_btn: &'static str,
    pub discard_no_btn: &'static str,
    pub confirm_title: &'static str,
    pub added: &'static str,
    pub removed: &'static str,
    pub nothing_changes: &'static str,
    pub reindex_title: &'static str,
    pub reindex_note: &'static str,
    pub reindex_ack: &'static str,
    pub restart_needed: &'static str,
    pub start_after: &'static str,
    pub reclaimable: &'static str,
    pub status_title: &'static str,
    pub logs_title: &'static str,
    pub logs_empty: &'static str,
    pub lumid_stopped: &'static str,
    pub lumid_foreign: &'static str,
    pub lumid_unresponsive: &'static str,
    pub lumid_starting: &'static str,
    pub node_starting: &'static str,
    pub node_ready: &'static str,
    pub node_failed: &'static str,
    pub node_stopping: &'static str,
    pub phase_waiting: &'static str,
    pub phase_downloading: &'static str,
    pub phase_loading: &'static str,
    pub phase_warming: &'static str,
    pub phase_ready: &'static str,
    pub phase_failed: &'static str,
    pub uptime: &'static str,
    pub saving: &'static str,
    pub stopping: &'static str,
    pub starting: &'static str,
    pub started: &'static str,
    pub saved: &'static str,
    pub unchanged: &'static str,
    pub rolling_back: &'static str,
    pub no_models: &'static str,
    pub not_running_hint: &'static str,
    pub double_click_hint: &'static str,
    pub detail_region: &'static str,
    pub detail_runtime: &'static str,
    pub detail_cache: &'static str,
    pub detail_network: &'static str,
    pub detail_node_name: &'static str,
    pub detail_control: &'static str,
    pub footer_config: &'static str,
    pub footer_edit: &'static str,
    pub footer_confirm: &'static str,
    pub footer_status: &'static str,
    pub firewall: &'static str,
    pub unsafe_cache: &'static str,
    pub disk_full: &'static str,
    pub memory_high: &'static str,
    pub click_outside_hint: &'static str,
    pub empty_path: &'static str,
    pub invalid_path: &'static str,
    pub invalid_node_name: &'static str,
    pub invalid_addr: &'static str,
    pub control_loopback: &'static str,
    pub enable_one: &'static str,
    pub apply_first: &'static str,
}

impl Text {
    pub fn region(&self, region: Region) -> &'static str {
        match region {
            Region::Cn => self.region_cn,
            Region::Other => self.region_other,
        }
    }

    pub fn region_short(&self, region: Region) -> &'static str {
        match region {
            Region::Cn => self.region_cn_short,
            Region::Other => self.region_other_short,
        }
    }

    pub fn runtime_label(&self, option: &RuntimeOption) -> String {
        let mut label = backend_name(option.backend).to_owned();
        if option.recommended {
            label.push_str(&format!(" ({})", self.recommended));
        } else if option.experimental {
            label.push_str(&format!(" ({})", self.experimental));
        }
        label
    }

    pub fn unavailable(&self, reason: Unavailable) -> &'static str {
        match reason {
            Unavailable::NoNvidiaDriver => self.no_nvidia,
            Unavailable::NoVulkanLoader => self.no_vulkan,
        }
    }

    pub fn check(&self, check: &Check) -> String {
        match check {
            Check::UnsafeCache(path) => self
                .unsafe_cache
                .replace("{path}", &path.display().to_string()),
            Check::DiskFull { needed, free } => self
                .disk_full
                .replace("{needed}", &bytes(*needed))
                .replace("{free}", &bytes(*free)),
            Check::MemoryHigh { estimate, total } => self
                .memory_high
                .replace("{estimate}", &memory(*estimate))
                .replace("{total}", &memory(*total)),
            Check::Firewall => self.firewall.to_owned(),
        }
    }

    pub fn validation(&self, error: &ValidationError) -> String {
        match error {
            ValidationError::EmptyPath => self.empty_path.to_owned(),
            ValidationError::NotAbsolutePath => self.invalid_path.to_owned(),
            ValidationError::UnsafeCache(path) => self.unsafe_cache.replace("{path}", path),
            ValidationError::InvalidNodeName => self.invalid_node_name.to_owned(),
            ValidationError::InvalidAddr => self.invalid_addr.to_owned(),
            ValidationError::ControlMustBeLoopback => self.control_loopback.to_owned(),
            ValidationError::EnableAtLeastOne => self.enable_one.to_owned(),
        }
    }

    pub fn busy(&self, kind: BusyKind) -> &'static str {
        match kind {
            BusyKind::Saving => self.saving,
            BusyKind::Stopping => self.stopping,
            BusyKind::Starting => self.starting,
            BusyKind::RollingBack => self.rolling_back,
        }
    }

    pub fn notice(&self, kind: &NoticeKind) -> String {
        let fixed = match kind {
            NoticeKind::Saved => self.notice_saved(),
            NoticeKind::Started => self.started,
            NoticeKind::Restarted => self.notice_restarted(),
            NoticeKind::Stopped => self.notice_stopped(),
            NoticeKind::Unchanged => self.unchanged,
            NoticeKind::ResetDraft => self.notice_reset(),
            NoticeKind::MousePaused => self.notice_mouse_paused(),
            NoticeKind::MouseResumed => self.notice_mouse_resumed(),
            NoticeKind::ApplyFirst => self.apply_first,
            NoticeKind::BlockedByChecks => self.notice_blocked(),
            NoticeKind::Validation(error) => return self.validation(error),
            // Only the first line fits the status line.
            NoticeKind::Failed(message) => {
                return message.lines().next().unwrap_or_default().to_owned();
            }
        };
        fixed.to_owned()
    }

    fn zh(&self) -> bool {
        std::ptr::eq(self, &ZH)
    }

    fn pick(&self, zh: &'static str, en: &'static str) -> &'static str {
        if self.zh() { zh } else { en }
    }

    fn notice_saved(&self) -> &'static str {
        self.pick(
            "配置已保存（lumid 未启动）",
            "Configuration saved (lumid not started)",
        )
    }

    fn notice_restarted(&self) -> &'static str {
        self.pick("lumid 已重启", "lumid restarted")
    }

    fn notice_stopped(&self) -> &'static str {
        self.pick("lumid 已停止", "lumid stopped")
    }

    fn notice_reset(&self) -> &'static str {
        self.pick(
            "已还原为上次保存的配置",
            "Reverted the draft to the saved settings",
        )
    }

    fn notice_mouse_paused(&self) -> &'static str {
        self.pick(
            "已暂停鼠标捕获，可以划词复制；按 m 恢复",
            "Mouse capture paused for selecting text; press m to resume",
        )
    }

    fn notice_mouse_resumed(&self) -> &'static str {
        self.pick("已恢复鼠标交互", "Mouse interaction resumed")
    }

    fn notice_blocked(&self) -> &'static str {
        self.pick(
            "先修正标 ✕ 的问题再应用",
            "Resolve the checks marked ✕ before applying",
        )
    }

    pub fn tip(&self, tip: TipKind) -> &'static str {
        match tip {
            TipKind::SwitchToConfig => self.pick("打开配置页", "Open the configuration"),
            TipKind::SwitchToStatus => self.pick("打开状态与日志", "Open status and logs"),
            TipKind::SwitchLang => self.pick(
                "切换界面语言（中文 / English）",
                "Switch the interface language (中文 / English)",
            ),
            TipKind::ToggleMouseCapture => self.pick(
                "暂停鼠标捕获以便划词复制（按 m 恢复）",
                "Pause mouse capture to select text (m resumes)",
            ),
            TipKind::ToggleCapability => {
                self.pick("启用或停用这项能力", "Enable or disable the capability")
            }
            TipKind::CycleOption => self.pick("点 ‹ / › 切换选项", "Click ‹ / › to change"),
            TipKind::SelectChip => self.pick("选择这一项", "Select this option"),
            TipKind::EditField => self.pick(
                "点「编辑」或双击这一行修改",
                "Click Edit or double-click the row to change it",
            ),
            TipKind::ToggleNetwork => {
                self.pick("展开或收起网络设置", "Show or hide the network settings")
            }
            TipKind::ToggleDiscovery => self.pick(
                "开关局域网 mDNS 发现",
                "Turn LAN discovery over mDNS on or off",
            ),
            TipKind::ApplyChanges => self.pick(
                "预览变更并应用到 lumid",
                "Review the changes and apply them to lumid",
            ),
            TipKind::ResetDraft => self.pick("放弃还没应用的修改", "Discard the unapplied changes"),
            TipKind::RestartDaemon => self.pick("启动或重启 lumid", "Start or restart lumid"),
            TipKind::StopDaemon => self.pick("让 lumid 正常退出", "Stop lumid gracefully"),
            TipKind::ToggleLogs => self.pick("展开或收起日志", "Show or hide the logs"),
            TipKind::LogFilter => self.pick("按级别筛选日志", "Filter the logs by level"),
            TipKind::LogFollow => self.pick(
                "跟随最新日志，或停在当前位置",
                "Follow the newest entries, or stay in place",
            ),
            TipKind::LogScroll => self.pick(
                "滚轮或拖动滚动条查看更早的日志",
                "Scroll or drag the scrollbar to read earlier entries",
            ),
            TipKind::ConfirmBackdrop => self.pick("点弹窗外返回配置页", "Click outside to go back"),
        }
    }
}

pub fn backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Cpu => "CPU",
        Backend::Metal => "Metal",
        Backend::Cuda => "CUDA",
        Backend::Vulkan => "Vulkan",
    }
}

/// A byte count in decimal units, as disk vendors and the catalog use.
pub fn bytes(value: u64) -> String {
    const KB: f64 = 1e3;
    const MB: f64 = 1e6;
    const GB: f64 = 1e9;
    let value = value as f64;
    if value >= GB {
        format!("{:.2} GB", value / GB)
    } else if value >= MB {
        format!("{:.0} MB", value / MB)
    } else if value >= KB {
        format!("{:.0} KB", value / KB)
    } else {
        format!("{value:.0} B")
    }
}

/// A memory size in binary units, labeled the way operating systems show
/// them: 16 GiB of RAM reads `16 GB`.
pub fn memory(value: u64) -> String {
    const MIB: f64 = (1u64 << 20) as f64;
    const GIB: f64 = (1u64 << 30) as f64;
    let value = value as f64;
    if value >= GIB {
        let text = format!("{:.1}", value / GIB);
        format!("{} GB", text.strip_suffix(".0").unwrap_or(&text))
    } else {
        format!("{:.0} MB", value / MIB)
    }
}

static ZH: Text = Text {
    tab_config: "配置",
    tab_status: "状态",
    mouse_on: "鼠标",
    mouse_paused_badge: "选择文字 (m)",
    capabilities: "能力",
    run_title: "运行与网络",
    runtime: "Runtime",
    source: "下载源",
    cache: "缓存目录",
    network: "网络设置",
    discovery: "局域网发现",
    node_name: "节点名称",
    inference_addr: "推理地址",
    control_addr: "控制地址",
    switch_on: "● 开",
    switch_off: "○ 关",
    on: "开",
    off: "关",
    edit_btn: "编辑",
    ok_btn: "✓ 确定",
    cancel_btn: "取消",
    reset_btn: "↺ 重置",
    apply_btn: "✓ 应用变更",
    confirm_apply_btn: "✓ 确认应用",
    status_btn: "状态 →",
    start_btn: "▶ 启动",
    restart_btn: "↻ 重启",
    stop_btn: "■ 停止",
    logs_btn: "▾ 日志",
    hide_logs_btn: "▴ 收起日志",
    clear_btn: "清空",
    follow_on: "⬇ 跟随",
    follow_off: "⏸ 暂停",
    filter_all: "全部",
    level: "级别",
    quit_btn: "退出",
    recommended: "推荐",
    experimental: "实验性",
    no_nvidia: "未检测到 NVIDIA 驱动",
    no_vulkan: "未检测到 Vulkan",
    region_cn: "中国大陆 · hf-mirror.com",
    region_other: "全球 · huggingface.co",
    region_cn_short: "中国大陆 (hf-mirror)",
    region_other_short: "全球 (Hugging Face)",
    free: "可用",
    disk: "磁盘",
    memory: "内存",
    memory_and_vram: "内存 + 显存",
    to_download: "需下载",
    download_label: "需下载",
    total: "合计",
    model: "模型",
    dataset: "数据集",
    license: "许可证",
    space: "Space",
    unsaved: "未应用",
    too_small: "终端太小，至少需要 40×12",
    discard_prompt: "有未应用的修改，放弃并退出吗？",
    discard_yes_btn: "放弃并退出",
    discard_no_btn: "继续编辑",
    confirm_title: "确认变更",
    added: "新增",
    removed: "移除",
    nothing_changes: "配置没有变更，只启动 lumid",
    reindex_title: "embedding space 将变更",
    reindex_note: "切换模型会使 Lumilio Photos 重建语义索引。",
    reindex_ack: "我了解 Lumilio Photos 需要重建语义索引",
    restart_needed: "将重启 lumid",
    start_after: "应用后启动 lumid",
    reclaimable: "缓存里有当前配置用不到的文件，lumi prune 可释放",
    status_title: "节点状态",
    logs_title: "日志",
    logs_empty: "暂无日志",
    lumid_stopped: "lumid 未运行",
    lumid_foreign: "端口被其他 lumid 占用",
    lumid_unresponsive: "lumid 无响应",
    lumid_starting: "lumid 启动中",
    node_starting: "准备中",
    node_ready: "就绪",
    node_failed: "失败",
    node_stopping: "停止中",
    phase_waiting: "等待中",
    phase_downloading: "下载中",
    phase_loading: "加载中",
    phase_warming: "预热中",
    phase_ready: "就绪",
    phase_failed: "失败",
    uptime: "已运行",
    saving: "正在写入配置",
    stopping: "正在停止 lumid",
    starting: "正在启动 lumid",
    started: "lumid 已启动",
    saved: "配置已保存",
    unchanged: "配置没有变化",
    rolling_back: "新配置未能启动，正在恢复旧配置",
    no_models: "没有模型",
    not_running_hint: "点「▶ 启动」或按 r",
    double_click_hint: "点「编辑」或双击这一行修改",
    detail_region: "模型文件从这里下载。中国大陆网络建议使用 hf-mirror.com。",
    detail_runtime: "推理使用的计算后端。切换后 lumid 会下载该后端对应的模型文件。",
    detail_cache: "模型文件保存在这个目录。被移除的能力的文件会保留，可用 lumi prune 清理。",
    detail_network: "开启局域网发现后，同一网络里的 Lumilio Photos 会通过 mDNS 自动找到这个节点，不需要手动填地址。",
    detail_node_name: "节点在 Lumilio Photos 里显示的名字。",
    detail_control: "lumi 管理 lumid 用的地址，只在本机监听。",
    footer_config: "点击开关和按钮 · ↑↓ 移动 · 空格 开关 · ←→ 选项 · a 应用 · L 语言 · m 鼠标 · q 退出",
    footer_edit: "点击文本移动光标 · ←→ 移动 · Enter 确定 · Esc 取消",
    footer_confirm: "←→ 选择 · 空格 勾选 · Enter 确认 · Esc 或点弹窗外返回",
    footer_status: "r 重启 · x 停止 · l 日志 · ↑↓ 滚动 · f 级别 · c 配置 · q 退出",
    firewall: "首次在局域网地址上启动时，系统可能弹出防火墙授权。请允许 lumid 接收连接，否则 Photos 无法发现这个节点。",
    unsafe_cache: "缓存目录 {path} 是系统目录或主目录本身，请换一个目录。",
    disk_full: "磁盘空间不足：需下载 {needed}，可用 {free}（另需保留 1 GB）。",
    memory_high: "预估内存 {estimate} 超过系统内存 {total} 的 60%，可能影响其他程序。",
    click_outside_hint: "点弹窗外返回",
    empty_path: "路径不能为空",
    invalid_path: "请输入绝对路径（可以用 ~/ 开头）",
    invalid_node_name: "节点名只能包含小写字母、数字和连字符，最多 50 个字符",
    invalid_addr: "地址格式为 IP:端口，例如 0.0.0.0:50051",
    control_loopback: "控制地址只能是本机地址，例如 127.0.0.1:50052",
    enable_one: "至少启用一项能力",
    apply_first: "先在配置页应用一次配置",
};

static EN: Text = Text {
    tab_config: "Config",
    tab_status: "Status",
    mouse_on: "Mouse",
    mouse_paused_badge: "Select text (m)",
    capabilities: "Capabilities",
    run_title: "Runtime & network",
    runtime: "Runtime",
    source: "Source",
    cache: "Cache",
    network: "Network",
    discovery: "LAN discovery",
    node_name: "Node name",
    inference_addr: "Inference addr",
    control_addr: "Control addr",
    switch_on: "● ON",
    switch_off: "○ OFF",
    on: "on",
    off: "off",
    edit_btn: "Edit",
    ok_btn: "✓ Save",
    cancel_btn: "Cancel",
    reset_btn: "↺ Reset",
    apply_btn: "✓ Apply",
    confirm_apply_btn: "✓ Apply",
    status_btn: "Status →",
    start_btn: "▶ Start",
    restart_btn: "↻ Restart",
    stop_btn: "■ Stop",
    logs_btn: "▾ Logs",
    hide_logs_btn: "▴ Hide logs",
    clear_btn: "Clear",
    follow_on: "⬇ Follow",
    follow_off: "⏸ Paused",
    filter_all: "All",
    level: "Level",
    quit_btn: "Quit",
    recommended: "recommended",
    experimental: "experimental",
    no_nvidia: "No NVIDIA driver found",
    no_vulkan: "No Vulkan loader found",
    region_cn: "Mainland China · hf-mirror.com",
    region_other: "Global · huggingface.co",
    region_cn_short: "China (hf-mirror)",
    region_other_short: "Global (Hugging Face)",
    free: "free",
    disk: "Disk",
    memory: "Memory",
    memory_and_vram: "Memory + VRAM",
    to_download: "to download",
    download_label: "Download",
    total: "Total",
    model: "Model",
    dataset: "Dataset",
    license: "License",
    space: "Space",
    unsaved: "unsaved",
    too_small: "The terminal is too small; lumi needs 40×12",
    discard_prompt: "Discard the unapplied changes and quit?",
    discard_yes_btn: "Discard & quit",
    discard_no_btn: "Keep editing",
    confirm_title: "Confirm changes",
    added: "Add",
    removed: "Remove",
    nothing_changes: "Nothing changes; lumid only starts",
    reindex_title: "The embedding space changes",
    reindex_note: "Changing the model makes Lumilio Photos rebuild its semantic index.",
    reindex_ack: "I understand that Lumilio Photos must rebuild its semantic index",
    restart_needed: "lumid restarts",
    start_after: "Start lumid afterwards",
    reclaimable: "The cache holds files this configuration does not use; lumi prune frees",
    status_title: "Node status",
    logs_title: "Logs",
    logs_empty: "No log entries yet",
    lumid_stopped: "lumid stopped",
    lumid_foreign: "Another lumid uses the port",
    lumid_unresponsive: "lumid not answering",
    lumid_starting: "lumid starting",
    node_starting: "Starting",
    node_ready: "Ready",
    node_failed: "Failed",
    node_stopping: "Stopping",
    phase_waiting: "Waiting",
    phase_downloading: "Downloading",
    phase_loading: "Loading",
    phase_warming: "Warming up",
    phase_ready: "Ready",
    phase_failed: "Failed",
    uptime: "up",
    saving: "Writing the configuration",
    stopping: "Stopping lumid",
    starting: "Starting lumid",
    started: "lumid started",
    saved: "Configuration saved",
    unchanged: "The configuration is unchanged",
    rolling_back: "The new configuration did not start; restoring the previous one",
    no_models: "No models",
    not_running_hint: "Click ▶ Start or press r",
    double_click_hint: "Click Edit or double-click the row",
    detail_region: "Where lumid downloads model files. hf-mirror.com is faster from mainland China.",
    detail_runtime: "The compute backend for inference. After a change, lumid downloads the model files of that backend.",
    detail_cache: "Where model files are kept. Files of removed capabilities stay; lumi prune removes them.",
    detail_network: "With LAN discovery on, Lumilio Photos on the same network finds this node with mDNS, without typing an address.",
    detail_node_name: "The name of the node in Lumilio Photos.",
    detail_control: "The address that lumi uses to manage lumid. It listens on this machine only.",
    footer_config: "Click switches and buttons · ↑↓ move · space toggle · ←→ option · a apply · L language · m mouse · q quit",
    footer_edit: "Click to place the cursor · ←→ move · enter save · esc cancel",
    footer_confirm: "←→ choose · space check · enter confirm · esc or click outside to go back",
    footer_status: "r restart · x stop · l logs · ↑↓ scroll · f level · c configure · q quit",
    firewall: "On the first start on a LAN address, the system may ask for a firewall permission. Allow lumid to accept connections, or Photos cannot discover this node.",
    unsafe_cache: "The cache {path} is a system or home directory; choose another directory.",
    disk_full: "Not enough disk space: {needed} to download, {free} free (1 GB must stay free).",
    memory_high: "The estimated memory {estimate} exceeds 60% of the system's {total}.",
    click_outside_hint: "Click outside to go back",
    empty_path: "Enter a path",
    invalid_path: "Enter an absolute path (~/ works)",
    invalid_node_name: "Use lowercase letters, digits, and hyphens, at most 50 characters",
    invalid_addr: "Enter IP:port, such as 0.0.0.0:50051",
    control_loopback: "The control address must be local, such as 127.0.0.1:50052",
    enable_one: "Enable at least one capability",
    apply_first: "Apply a configuration first",
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_decimal_bytes() {
        assert_eq!(bytes(789_000_000), "789 MB");
        assert_eq!(bytes(4_120_000_000), "4.12 GB");
        assert_eq!(bytes(38_000), "38 KB");
        assert_eq!(bytes(12), "12 B");
        assert_eq!(memory(16 << 30), "16 GB");
        assert_eq!(memory(1_536 << 20), "1.5 GB");
        assert_eq!(memory(300 << 20), "300 MB");
    }

    #[test]
    fn detects_the_language() {
        assert_eq!(Lang::detect(Some("zh-CN")), Lang::Zh);
        assert_eq!(Lang::detect(Some("en")), Lang::En);
    }

    #[test]
    fn notices_follow_the_language() {
        let kind = NoticeKind::Validation(ValidationError::InvalidAddr);
        assert!(Lang::Zh.text().notice(&kind).contains("端口"));
        assert!(Lang::En.text().notice(&kind).contains("port"));
        assert_eq!(
            Lang::En.text().notice(&NoticeKind::Stopped),
            "lumid stopped"
        );
    }
}
