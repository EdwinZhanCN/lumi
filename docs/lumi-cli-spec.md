# lumi 行为规格（草案）

状态：第一版已实现，代码在 `crates/lumi`。范围：`lumi` 命令行与 TUI。Photos Desktop 的接入不在本文范围内。

## 1. 角色划分

| | `lumid` | `lumi` |
|---|---|---|
| 是什么 | 推理守护进程（`crates/lumid`） | 管理工具：TUI 和 CLI（`crates/lumi`） |
| 读写的文件 | 只读 `lumid.toml` | 读写 `lumi.toml`，生成 `lumid.toml` |
| 下载模型 | 是：下载、续传、校验 sha256 | 否：只显示 lumid 上报的进度 |
| 联网 | 访问 HF 或 hf-mirror | 不联网（`lumi update` 除外，它访问 lumi.lumilio.org） |
| 对外接口 | Home Native v2 推理接口，loopback control 接口 | 无 |

### 1.1 通信方式

lumid 运行期间，lumi 和它的所有交互都走 control RPC：gRPC 协议，监听 `control_addr`，只允许 loopback。只有两件事不走 RPC：

- 启动 lumid：进程还不存在，只能直接拉起。
- 写 `lumid.toml`：lumid 只在启动时读取它。

lumi 从不读取 lumid 的内部文件。

| 操作 | 方式 |
|---|---|
| 启动 | 以分离方式拉起 `lumid --config ~/.lumi/lumid.toml`：Unix 上用 `setsid`，Windows 上用 `DETACHED_PROCESS \| CREATE_NEW_PROCESS_GROUP`。stdout 和 stderr 追加写入 `logs/lumid.log`（超过 10 MB 时先轮转为 `lumid.log.1`），并写 `lumid.pid`。lumi 按 `LUMID_BIN`、lumi 所在目录、`PATH` 的顺序查找 lumid |
| 找到实例 | 从 `lumid.toml` 读出 `control_addr`，调用 `GetStatus`。用快照中的 `pid` 与 `lumid.pid` 比对，确认是 lumi 自己启动的那个实例，防止 pid 被别的进程复用后误杀 |
| 状态和进度 | `WatchStatus`（已有） |
| 日志 | `TailLogs`（已有） |
| 停止 | `Shutdown`（新增）。lumid 收到后：停止接受新的 `Invoke`，发送 mDNS goodbye，中止下载并保留 `.part` 文件，然后退出。lumi 等待进程退出；超时后，Unix 上发 `SIGTERM`/`SIGKILL`，Windows 上用 `TerminateProcess` 兜底 |
| 热重载 | 后续新增 `Reload`：重新读取配置，只加载或卸载有变化的模型，已就绪的模型不用重启。第一版用重启代替 |

**为什么停止也要走 RPC。** Windows 上，被分离启动的进程收不到 lumi 发来的 Ctrl-C。lumid 只监听 `ctrl_c` 和 `SIGTERM`，而 Lumen Hub 在 Windows 上停止时直接调用 `TerminateProcess`。强杀会让 mDNS goodbye 发不出去，Photos 要等记录过期后才会发现节点已经离线。用 RPC 停止，所有平台的行为就一致了。

**权限控制。**

- 只读 RPC（`GetStatus`、`WatchStatus`、`TailLogs`）保持开放，Photos Desktop 直接使用这几个。
- 会改变状态的 RPC（`Shutdown`、以后的 `Reload`）必须携带令牌：
  - lumid 每次启动时生成一个随机令牌，写入 `lumid.toml` 同目录下的 `lumid.token`。权限只给当前用户：Unix 上是 `0600`，Windows 上继承用户目录的 ACL。
  - lumi 调用时把令牌放在 metadata `authorization: Bearer <token>` 里。
  - 令牌缺失或不匹配时返回 `PERMISSION_DENIED`。

  这样在多用户的 NAS 上，其他本地用户可以查看状态，但不能停止 lumid。

## 2. 文件布局

默认根目录是 `~/.lumi`（Windows 上是 `%USERPROFILE%\.lumi`），可以用 `LUMI_HOME` 覆盖。

```
~/.lumi/
  lumi.toml          用户的选择，lumi 的唯一事实来源
  lumid.toml         由 lumi.toml 生成，不要手改
  lumid.pid          lumi 启动的 lumid 进程号
  lumi.lock          lumi 写操作的互斥锁
  logs/lumid.log     lumid 的 stdout 和 stderr
  models/            默认缓存目录：<model-id>/<revision>/...
```

### 2.1 `lumi.toml`

```toml
schema_version = 1
region = "cn"                 # cn | other
runtime = "metal"             # cpu | metal | cuda | vulkan
cache_dir = "/Users/me/.lumi/models"

[capabilities.siglip]
enabled = true
model = "siglip2-base-patch16-224"   # 或 siglip2-so400m-patch14-384

[capabilities.face]
enabled = true

[capabilities.ocr]
enabled = true

[capabilities.bioclip]
enabled = false
dataset = "TreeOfLife200MCore"       # 或 TreeOfLife200M

[network]
discovery = true                     # 局域网发现（mDNS），默认开启
node_name = "studio-mac"             # 默认取主机名，转成合法的 DNS label（见第 9 节）
inference_addr = "0.0.0.0:50051"     # discovery = true 时必须是非 loopback 地址
control_addr = "127.0.0.1:50052"     # 必须是 loopback
```

- **局域网发现默认开启。** 这是 Lumi 的核心体验：同一局域网内的 Lumilio Photos 可以自动发现这个节点，不需要手动填地址。
- 开启 discovery 时，`node_name` 不能为空。
- 关闭 discovery 后，推理地址保持原值。如果保留 `0.0.0.0`，其他设备仍然可以通过静态地址连接；只想本机使用时，在"网络"里把推理地址改成 `127.0.0.1:<port>`。
- 能力被关闭后，它的选项仍然保留。再次打开时恢复上次的选择。
- 至少要启用一个能力。
- 未知字段直接报错，不做静默忽略。

### 2.2 从 `lumi.toml` 生成 `lumid.toml`

同样的输入必须得到逐字节相同的输出。规则如下：

- `models` 的顺序固定为 siglip、face、ocr、bioclip，只包含已启用的能力。
- `revision` 取自 lumi 内置目录（见第 3 节），目前都是 `v1`。
- 产生 embedding 的模型，`space_id` 写成 `<model-id>/<revision>`。
- `manifest` 写成 `<cache_dir>/<model-id>/<revision>/manifest.toml` 的绝对路径。
- `backend` 统一取 `runtime` 的值。
- BioCLIP 的 `dataset` 总是显式写出。
- `default_model` 写成 SigLIP 的模型 ID。没有启用 SigLIP 时不写这一项（需要改 lumid，见第 9 节）。
- `discovery = true` 时写出 `node_name`；`discovery = false` 时不写。
- 新增 `[download] endpoint`：`cn` 对应 `https://hf-mirror.com`，`other` 对应 `https://huggingface.co`。环境变量 `LUMI_MODEL_ENDPOINT` 会覆盖这个值，用于测试。

## 3. 能力目录

lumi 在编译时从 `model-repository/*.toml` 生成一份内置目录，因此不联网也能算出磁盘占用。能力名称必须使用下表中的写法，内部 ID 与 Lumen Hub 保持一致。

| ID | 简体中文 | English | 选项 | 磁盘（单个 backend） | 预估内存 |
|---|---|---|---|---|---|
| `siglip` | 图像语义分析 | Image Semantic Analysis | SigLIP 2 Base / SO400M | 0.79 / 2.31 GB | 1.5 / 3.5 GB |
| `face` | 人物识别 | Person Recognition | 无 | 0.04 GB | 0.3 GB |
| `ocr` | OCR文字识别 | OCR Text Recognition | 无 | 0.05 GB | 0.5 GB |
| `bioclip` | BioCLIP物种识别 | BioCLIP Species Recognition | TreeOfLife200MCore / TreeOfLife200M | 4.12 / 5.15 GB | 4.5 / 5.5 GB |

另外计入 lumid 进程本身的 0.2 GB 基础内存。

- **磁盘**：数字来自 HF `edvv1n/<model-id>` 仓库 `v1` tag 下的实际文件大小。只计算所选 backend 的 vmfb、公共文件，以及所选的 BioCLIP 数据集。需要在 manifest 的文件引用里加上 `size` 字段，这样 lumi 可以从 `model-repository/` 直接读到。
- **内存**：按二进制单位计算和显示（16 GiB 的系统内存显示为 16 GB，与操作系统一致），表中的 0.5 GB 实际是 512 MB。目前是按权重大小、激活值和 BioCLIP 的 mmap 索引估出来的，以后换成实测的 warmup 后峰值 RSS。用 CUDA 或 Vulkan 时，权重主要放在显存里，界面上把这一项标成"内存 + 显存"。
- 默认启用：`siglip`（Base）、`face`、`ocr`。

## 4. Runtime 选项

lumi 先检测操作系统和架构，再探测驱动，然后生成可选项。平台支持但没检测到驱动的选项，会显示为不可选，并说明原因。

| 平台 | 可选项（第一个为默认） |
|---|---|
| macOS arm64 | Metal（推荐）、CPU |
| Linux x86-64 / Windows x86-64 | CUDA、Vulkan（实验性）、CPU |
| Linux arm64 | CPU、CUDA（实验性，SBSA / Jetson）、Vulkan（实验性） |
| Windows arm64 | CPU、Vulkan（实验性）、CUDA（实验性，仅 RTX Spark） |

驱动探测：

- CUDA：检测到 NVIDIA 驱动（能找到 `nvidia-smi`，或者 `libcuda` / `nvcuda.dll` 能被加载）。
- Vulkan：Vulkan loader 能被加载（`libvulkan.so.1` / `vulkan-1.dll`）。

x86-64 平台上，如果检测到 NVIDIA 驱动，默认选 CUDA；否则默认选 CPU。

backend 在 lumid 里是一个配置项，不需要换二进制。探测通过不代表推理一定能成功。模型在 lumid 中加载失败时，会以 `FAILED` 上报。

## 5. 命令

| 命令 | 行为 |
|---|---|
| `lumi` | 打开 TUI。还没有 `lumi.toml` 时，直接进入配置页，预填默认值；否则进入状态页 |
| `lumi start [--no-wait]` | 启动 lumid 并跟踪状态，直到所有模型就绪或失败。按 Ctrl-C 只是不再跟踪，lumid 继续运行。已经在运行时只跟踪 |
| `lumi stop [--timeout <s>]` | 先调用 `Shutdown` 请求正常退出，超时后（默认 10 秒）强制结束，见第 1.1 节 |
| `lumi restart [--no-wait]` | 依次执行 stop 和 start |
| `lumi status [--watch] [--json]` | 显示 lumid 和每个模型的阶段、下载进度、错误 |
| `lumi logs [-f] [--level <l>] [-n <lines>]` | 通过 `TailLogs` 查看日志，默认 100 行。lumid 没在运行时读 `logs/lumid.log` |
| `lumi apply [flags] [--yes] [--no-start \| --no-wait] [--json]` | 不打开界面，直接修改配置并应用，用于脚本和 NAS |
| `lumi prune [--yes]` | 删除缓存中当前配置不再引用的模型文件，删除前列出文件和大小 |
| `lumi update [--version <tag>] [--check] [--yes] [--no-wait]` | 安装最新的 lumi 和 lumid，lumid 在运行时重启到新版本，见第 8 节 |

全局参数：`--home <dir>`、`--lang zh-CN|en`（默认根据系统 locale 选择）。

`apply` 的参数示例：

```
lumi apply --enable siglip,face,ocr --disable bioclip \
  --siglip-model siglip2-base-patch16-224 --bioclip-dataset TreeOfLife200MCore \
  --region cn --runtime cpu --cache-dir /data/lumi \
  --discovery on --node-name nas --inference-addr 0.0.0.0:50051
```

没有指定的项保持原值；还没有 `lumi.toml` 时，从本机的默认值开始。加上 `--json` 时，stdout 每行输出一个 JSON 事件：`plan`、`saved`、`stopping`、`starting`、`started`、`rolling_back`，然后是跟踪期间的 `status`。

没有终端时（例如在脚本里），需要确认的步骤都要求 `--yes`，否则以退出码 2 结束。

退出码：

| 退出码 | 含义 |
|---|---|
| 0 | 成功 |
| 1 | 一般错误 |
| 2 | 参数或配置无效 |
| 3 | lumid 启动失败，已回滚 |
| 4 | 已经有另一个 lumi 或 lumid 实例占用资源 |

## 6. 应用配置的流程

TUI 里点"应用"和执行 `lumi apply`，走的是同一个流程：

1. 校验新的 `lumi.toml`，生成 `lumid.toml`。如果两份文件都与当前文件完全相同，而且 lumid 正在运行，提示"无变更"后结束；lumid 没在运行时，仍然可以只启动它。
2. 预检：
   - 缓存目录可写，而且不是危险路径（系统根目录或 home 根目录）。
   - 剩余空间不少于"需下载量 + 1 GB"，否则拒绝应用。需下载量 = 所选文件总大小 − 已存在且大小一致的文件。
   - 预估内存超过系统内存的 60% 时，给出警告，但不阻止应用。
   - 第一次在非 loopback 地址上启动时，提醒用户 macOS 或 Windows 可能会弹出防火墙授权，需要允许 lumid 接收局域网连接，否则 Photos 发现不了这个节点。
3. 确认变更。TUI 显示确认页；CLI 需要 `--yes`，否则询问。确认页的内容：
   - 新增和移除的能力，需下载量，是否需要重启 lumid。
   - SigLIP 模型变化时，用醒目样式提示："embedding space 将变为 `<new space>`，Lumilio Photos 需要重建语义索引"。
4. 获取 `lumi.lock`，拿不到就以退出码 4 结束。然后分别写入 `lumi.toml.tmp` 和 `lumid.toml.tmp`，再原子 rename。旧文件先备份到内存里。
5. 如果 lumid 正在运行，就重启它；如果没在运行，询问是否现在启动（`apply --yes` 时直接启动）。
6. 在 30 秒内判断启动是否成功。出现以下任一情况即视为启动失败：
   - lumid 进程退出（例如端口被占用）；
   - control 端口始终连不上。

   启动失败时，恢复两份旧文件，用旧配置重启 lumid，然后以退出码 3 结束。错误信息只包含这次启动写入的日志。第一次配置失败时没有旧文件可恢复，新文件保留，以退出码 1 结束。

   **模型 `FAILED`（例如网络错误、哈希不一致）不触发回滚。** 节点的 `PHASE_FAILED` 只表示所有模型都失败了，通常是网络问题，换回旧配置也解决不了，所以同样不回滚。界面只显示对应的错误，用户可以重试（`lumi restart`）或修改配置。下载未完成也不算失败。
7. 进入进度视图（第 7.3 节）。

被移除的能力，文件保留在缓存里，由 `lumi prune` 清理。TUI 的确认页会顺带提示"可释放 X GB"。

## 7. TUI

使用 ratatui 做单屏全屏界面，分为“配置”和“状态”两个标签页，确认变更是配置页上的弹窗。

- **鼠标优先，键盘可用。**
  - 开关、选项 chip、`‹ ›`、按钮、标签页都能点击。按下和松开落在同一个控件上才算一次点击。
  - 悬停时高亮控件，底栏显示它的说明。双击文本项进入编辑，点编辑框可以移动光标。
  - 弹窗打开时，背景变暗且不响应点击，点弹窗外等于取消。
  - 日志区支持滚轮、拖动滚动条、级别过滤和“跟随”。
  - 按 `m` 或点“鼠标”暂停鼠标捕获，方便用终端选中文字。
  - 所有操作都有对应按键。
- **中英文实时切换。** 点标题栏的“中文 / EN”或按 `L` 切换。提示、错误、进行中的状态都在绘制时按当前语言生成，切换后立即更新。

### 7.0 视觉设计

- **配色。** 取自 Lumilio Photos web 的主题色：
  - 主色 `#efa46c`，即 `--color-primary` 的 `oklch(78% 0.115 57)`；
  - 强调色 `#f4b854`，即 `--color-accent`。

  除这两种颜色外，只使用终端默认的前景色和背景色，加上一级弱化灰。状态色只用三种：就绪为绿，进行中为主色，失败为红。
- **终端能力分级。** 能用真彩色（`COLORTERM=truecolor|24bit`）时用真彩色；否则退到 256 色，用最接近的颜色；再不行就用 16 色。设置了 `NO_COLOR` 时不使用任何颜色。始终使用终端自己的背景色，不铺满屏背景。
- **不只靠颜色表达状态。** 状态徽标同时带文字和符号：`● 就绪`、`◐ 下载中`、`✕ 失败`。开关用 `●` 和 `○`。
- **结构。**
  - 顶部是一条标题栏：`◐ lumi`、节点名、局域网发现状态、lumid 状态徽标。
  - 中间每个能力是一张圆角卡片。获得焦点的卡片，边框用主色，其他卡片用弱化灰。
  - 底部是资源条：磁盘一条占比条（相对于缓存目录的可用空间），内存一条占比条（相对于系统内存）。占比低于 40% 显示为默认色，40% 到 60% 显示为强调色，超过 60% 显示为红色。
- **三档尺寸。**
  - **宽屏（≥110 列）。** 右侧显示详情面板：当前能力在 Photos 里能做什么、使用的模型、许可证、embedding space；选中 runtime 或下载源时，面板里列出可点的选项。
  - **标准（80×24 起）。** 详情折叠成卡片里的一行描述，runtime 和下载源的选项显示在“运行与网络”面板的最后一行。
  - **紧凑（40×12 到 80×24 之间）。**
    - 配置页改成单列列表，面板去掉边框，换成 `─ 标题 ───` 分隔线。列表跟随焦点滚动，上下有 `▲ ▼` 提示。
    - 标题栏按节点名、鼠标、语言、状态文字的顺序依次省略。
    - 放不下 chip 时改成 `‹ 值 ›`，资源条只显示数字。
    - 状态页的按钮换到第二行，模型行依次省略 ID、backend、速度。日志级别缩成一个循环切换的按钮，高度不够时不显示日志。
    - 确认弹窗优先保留按钮和勾选框，摘要用剩下的空间。
  - 小于 40×12 时，只显示“终端太小”和当前尺寸。
- **动效克制。** 只有在下载、加载或预热时，spinner 才以 10 fps 刷新；其他时候只在有事件发生时重绘。进度条用 `▏▎▍▌▋▊▉█` 表示到 1/8 格的精度。
- **中英文对齐。** 用 `unicode-width` 计算显示宽度，保证中文标签和英文标签对齐。

### 7.1 配置视图

标准尺寸（80×24）：

```
 ◐ lumi   配置   状态  · ● 未应用                     鼠标   中文  EN   ● lumid 就绪
╭ 能力 ─────────────────────────────────────────── 合计 876 MB · 需下载 876 MB ╮
│╭────────────────────────────────────────────────────────────────────────────╮│
││  ● 开  图像语义分析                             789 MB · 1.5 GB (↓ 789 MB) ││
││ 模型  ● SigLIP 2 Base   ○ SigLIP 2 SO400M                                  ││
││ 用自然语言搜索照片、以图搜图，并给照片打美学评分。                         ││
│╰────────────────────────────────────────────────────────────────────────────╯│
│   ● 开  人物识别                                             39 MB · 300 MB  │
│   ● 开  OCR文字识别                                          48 MB · 512 MB  │
│   ○ 关  BioCLIP物种识别  ‹ TreeOfLife200MCore ›            4.12 GB · 4.5 GB  │
╰──────────────────────────────────────────────────────────────────────────────╯
╭ 运行与网络 ──────────────────────────────────────────────────────────────────╮
│ 下载源    ‹ 全球 (Hugging Face) ›     Runtime   ‹ Metal (推荐) ›             │
│ 缓存目录  ~/.lumi/models        编辑  网络设置   ▸ ● mDNS · 0.0.0.0:50051    │
╰──────────────────────────────────────────────────────────────────────────────╯
 磁盘 ▕▏           ▏ 876 MB / 61.23 GB   内存 ▕██▍            ▏ 2.5 GB / 16 GB
                                              ↺ 重置   ✓ 应用变更 (a)   状态 →
 点击开关和按钮 · ↑↓ 移动 · 空格 开关 · ←→ 选项 · a 应用 · L 语言 · m 鼠标 · q 退出
```

紧凑尺寸（40×12）：

```
 ◐ lumi   配置   状态  ●        ● lumid
─ 能力 ─── 合计 876 MB · 需下载 876 MB
▌  ● 开  图像语义分析   789 MB · 1.5 GB
   模型  ‹  SigLIP 2 Base  ›
   ● 开  人物识别        39 MB · 300 MB
   ● 开  OCR文字识别     48 MB · 512 MB
   ○ 关  BioCLIP物种识别
─ 运行与网络 ──────────────────────────
  下载源    ‹ 全球 (Hugging Face) ›
  Runtime   ‹ Metal (推荐) ›
  缓存目录  ~/.lumi/models        编辑 ▼
                   ↺ 重置   ✓ 应用变更
```

- 合计实时更新。"需下载"只计算缓存里还缺的文件，有缺失时显示为"0.88 GB（需下载 0.52 GB）"。
- 不可选的 runtime 以灰色显示，并注明原因。
- "实验性"的 runtime 在名称后显示标记。
- 下载源的默认值：系统时区是 `Asia/Shanghai` 或 `Asia/Urumqi` 时默认 `cn`，其他情况默认 `other`。
- 点“网络设置”或在上面按 Enter，展开局域网发现开关、节点名、推理地址、控制地址。文本项双击、点“编辑”或按 Enter 编辑，保存时校验：缓存必须是绝对路径而且不是危险路径，节点名必须是 DNS label，控制地址必须是 loopback。
- 有未应用的修改时按 `q` 或点“退出”，会弹窗询问是否放弃修改。

### 7.2 确认视图

内容与第 6 节第 3 步相同：

- 默认焦点停在"取消"上。
- 如果涉及重建语义索引，用户需要先勾选"我了解需要重建索引"，"应用"按钮才能点。

### 7.3 状态 / 进度视图

数据来自 `WatchStatus`：

```
 lumid  就绪中 · instance 3f2a… · 已运行 4m
   图像语义分析     siglip2-base-patch16-224   下载中  ███████░░░  560/789 MB  12 MB/s  20s
   人物识别         yunet-sface                就绪
   OCR文字识别      pp-ocrv6-tiny              预热中
 l 日志  r 重启  x 停止  c 配置  q 退出（lumid 继续运行）
```

- 下载速度和剩余时间由 lumi 根据相邻两次快照的 `bytes_done` 计算。
- `FAILED` 的模型在下方展开显示 `error` 的内容。
- 日志面板默认打开，按 `l` 或点“收起日志”切换。日志来自 `TailLogs follow`，每次连上 lumid 先取最近 200 行；lumid 没在运行时显示 `logs/lumid.log` 的末尾。
- 日志可以按级别过滤（全部、INFO+、WARN+、ERROR）。向上滚动会暂停跟随，点“跟随”或按 `End` 回到末尾。
- 状态来自后台的 `WatchStatus`。连接断开后每秒重连一次，所以 CLI 或其他 lumi 启停 lumid 时，界面也会跟着更新。

## 8. `lumi update`

- **来源：** 和安装脚本相同，默认 `https://lumi.lumilio.org`，`LUMI_DOWNLOAD_BASE` 可以改。`/latest` 返回最新 tag，`/download/<tag>/lumi-<target>.tar.gz`（Windows 是 `.zip`）是安装包，旁边有 `.sha256`。`<target>` 是编译 lumi 时的 Rust target。
- **何时更新：** lumi 或 lumid 比最新版本旧时才更新，所以不加参数不会降级。`--version <tag>` 安装指定版本，可以是旧版本。`--check` 只显示版本，不安装。
- **步骤：**
  1. 下载到 `~/.lumi/update/<tag>/`，校验 sha256，用 tar 解包（Windows 用系统自带、能读 zip 的 `tar.exe`），在解包出的目录里找两个二进制。
  2. 运行解包出的 `lumi --version` 和 `lumid --version`，版本必须等于 tag，否则什么都不装。
  3. 两个二进制先复制到 lumi 所在目录，命名为 `<binary>.new`，保证后面替换时只是同一磁盘上的 rename。
  4. 拿到 home 锁。lumid 在运行时先停止，把 `lumid` 改名为 `lumid.old`，再把 `lumid.new` 改名为 `lumid`，然后启动并等它应答。
  5. 新 lumid 没能启动时，换回 `lumid.old` 并重新启动它，lumi 保持原样，以退出码 3 结束。
  6. 最后用同样的方法替换 lumi 自己，然后跟踪模型直到就绪（`--no-wait` 跳过）。
- **Windows：** 正在运行的 exe 不能删除或覆盖，但可以改名，所以用的是同一套 rename。正在运行的 `lumi.exe.old` 留到下次 update 时删除。
- **不更新的情况：** 设置了 `LUMID_BIN` 时，lumi 不负责那个 lumid，update 直接报错。
- **模型：** 模型的新 revision 放在新目录里，update 目前只替换二进制。以后加入模型更新时：`face`、`ocr`、`bioclip` 随 update 一起更新；`siglip` 的新 revision 意味着新的 embedding space，所以永远不自动更新，界面上只列出，并附带重建索引的警告。

## 9. lumi 依赖的 lumid 改动（已完成）

以下改动已经实现，细节见 [`rpc-v2.md`](rpc-v2.md)。

1. **共享配置 crate。** `Config` 和 `ConfiguredModel` 已移到共享 crate `lumi-config`，同时移过去的还有 `Backend`、模型目录和 manifest 文件清单解析。lumi 生成配置和 lumid 解析配置用的是同一套结构，并开启了 `deny_unknown_fields`。原来的 `lumi-app` 改名为 `lumid`，同时去掉了 `config render` 子命令。
2. **`[download] endpoint`。** lumid 为缺失或大小不对的文件下载：
   - 只下载所选 backend、本机平台和所选数据集需要的文件。
   - 下载先写入 `.part` 文件，用 HTTP Range 续传，校验 sha256 后再 rename 到最终位置。
   - 失败最多重试 3 次。仍然失败时，只有该模型报 `FAILED`，进程不退出。
   - 没有配置 `[download]` 时，缺文件直接报 `FAILED`，错误信息会提示添加 `[download]`。
3. **manifest 的来源。** 本地没有 manifest 时，lumid 直接写入编译时内置的 `model-repository/*.toml`，不从 HF 下载 manifest。信任链因此只依赖编译进二进制的 sha256，不需要再校验下载来的 manifest。本地已经有 manifest 时，按原样使用，方便开发调试。
4. **每个模型独立推进。** `DownloadProgress.bytes_total` 在开始下载前就已经填好。快照最多每 250 ms 推送一次。
5. **`default_model` 可选。** 只有同时配置了两个 SigLIP 2 模型时才必须填写。
6. **锁的粒度改成单个 bundle 目录。** 每个 bundle 目录下放一个 `.lumid-install.lock`，只在安装期间持有。
7. **manifest 的 `size` 字段。** `model-repository/` 和本地 `models/` 里的 manifest 都已补上。`size` 是可选字段：lumi-core 加载时先比对文件大小，再计算哈希。
8. **control proto。** 新增了 `StatusSnapshot.pid` 和 `Shutdown`，都是向后兼容的改动。
9. **令牌。** lumid 每次启动生成新的 `lumid.token`，权限 `0600`，正常退出时删除。
10. **mDNS goodbye。** 原来的退出路径已经会先注销 mDNS 服务。`Shutdown` 走的也是同一条路径。

lumi 遵守的两个约束：

- `node_name` 必须是 DNS label：不超过 50 个字符，只能包含字母、数字和 `-`。lumi 用主机名作为默认值时，先转换成小写并把其他字符换成 `-`。
- lumi 直接依赖 `lumi-config`，用 `catalog::BUNDLES` 加 `manifest::required_files` 在不联网的情况下算出磁盘占用。`lumi prune` 用 `manifest::all_files` 找出 manifest 列出、但当前配置用不到的文件，manifest 没有列出的文件（许可证等）从不删除。

## 10. 待定

- 内存预估值以后换成实测数据。
- Windows arm64 的 CUDA：lumi-core 已经链接 CUDA 驱动（iree-inference 的 `vulkan-cuda` runtime 包），但还没有在 RTX Spark 上实测推理。
- 是否提供 `lumi service install`，注册为 launchd、systemd 或 Windows 服务。第一版不做。
