# AudioTools 桌面版（CPUI）方案

- 日期：2026-12-07
- 分支：`v1`（冻结当前 Gradio 实现）、`v2`（桌面化，本文所在分支）
- 目标：用 [CPUI](https://github.com/DEEIX-AI/cpui) 写一个原生 macOS 桌面壳
  `AudioTools.app`，界面参照现有 Gradio 三页布局，后端完全复用当前
  `src/` 的参数与编排逻辑，做到「随用随起、退出即清、删除即卸」。

## 0. 结论

1. 前端用 Rust + `cpui 0.1.4`（立即模式、CPU 渲染、原生控件、单可执行文件），
   不嵌浏览器、不跑 WebView，三页布局与 Gradio 版一一对应。
2. 后端不重写：新增一个一次性的 Python 适配入口 `desktop_backend.py`，
   每个任务拉起一个进程，经 stdin 收一份 JSON 请求，经 stdout 逐行回
   NDJSON 事件（日志 / 结果 / 错误），任务结束进程退出。参数名、默认值、
   编排函数与 `web.py` 保持同源。
3. 桌面壳与后端之间不引入 HTTP 端口、不常驻服务、不装 launchd 单元。
   取消任务 = 杀进程组；关窗 = 清理全部子进程与任务临时目录。
4. 打包用 `cargo-packager` 出 `.app` / `.dmg`；先做「模式 A：复用本机
   audio-tools 仓库」跑通全链路，再做「模式 B：首次运行自举到
   `~/Library/Application Support/AudioTools/`」以便分发。
5. 本机可行性已做最小验证：`cpui 0.1.4` 在本机（macOS 27.2.1 arm64 /
   Rust 1.97.1）编译通过（308 个 crate，增量编译约 22 秒），带中文标签、
   Tabs、文件对话框调用的探针窗口可正常启动。中文输入法、文件对话框交互
   与最终视觉仍需人工确认（见第 9 节）。

## 1. 分支与基线

| 分支 | 提交 | 含义 |
|---|---|---|
| `main` | `92984e8` | 远端主线，保持不动 |
| `v1` | `92984e8` | 当前 Gradio Web 实现的冻结基线 |
| `v2` | `92984e8` | 桌面版开发分支，本文与后续代码在此 |

说明：`v1` / `v2` 均为本地分支，未推送、未改动 `main` 的跟踪关系。
若后续需要把 `v1` 指回旧 omnivoice.cpp 基线（`738f94f`），单独调整即可，
不影响 `v2` 的代码起点。

## 2. 现状：前后端运行逻辑

### 2.1 运行拓扑

```
浏览器
  │ HTTP（Gradio，0.0.0.0:38001）
  ▼
web.py（Gradio Blocks，三 Tab + 会话日志）
  │ 直接函数调用（同一 Python 进程）
  ▼
src/pipeline.py synthesize()      src/subtitle.py subtitles()
src/hymt2.py translate()          src/sensevoice.py _transcribe_ref()
  │ 构造 CLI 参数，subprocess
  ▼
audiocpp_cli（C++，ggml）          llama-completion（llama.cpp）
  │
  ▼
WAV / SRT 写入工程根目录 .tmp/（退出时 atexit 删除）
```

- 引擎与模型全部在子进程里按次加载，Python 侧没有常驻模型对象。
- 模型权重走 Hugging Face 默认缓存；引擎源码/构建产物在 `vendor/`；
  首次使用才 clone + cmake 构建、下载 GGUF。
- 每次生成结束（`finally`）调用 `pipeline.release()`，清掉
  `audiocpp._BINARY_CACHE`，下一次点击重新探测。长驻的 Gradio 进程因此
  不会跨请求残留引擎状态。
- web 启动只启动 UI，不预热引擎/模型。

### 2.2 三个页面的事件与参数流

| 页面 | 触发 | 处理函数 | 主要参数 | 产出 |
|---|---|---|---|---|
| 语音克隆 | 上传参考音频 | `_asr_on_upload` | `ref_audio`、`device` | 参考文本回填 + 日志 |
| 语音克隆 | 选择 txt | `_load_txt` | 文件路径 | 待合成文本回填 |
| 语音克隆 | 点击生成 | `_clone_fn`（生成器） | `text`、`ref_audio`、`ref_text`、`tts_model`、`device`、`language`、`draw_count` | 逐个 yield 音频结果 + 日志 |
| 粤语翻译 | 点击翻译 | `_hy_translate_fn` | `text`、`prompt` | 译文文本 + 日志 |
| SRT | 点击生成 | `_srt_fn` | 热词、音频、ASR 模型、设备、语种、ITN、标点、顿号、逗号断条、LLM 辅助、VAD 两项、排版六项 | SRT 文件 + 预览 + 日志 |

语音克隆的抽卡循环（每次 `synthesize` 都复用同一 `Config`）：

```python
cfg = _cfg(model, device)                 # device=auto -> ""
for i in range(draw_count):
    result = synthesize(cfg, logger,
                        text=text, language=lang,
                        ref_audio=ref_aud, ref_text=ref_txt or None,
                        out_dir=TMP_DIR, out_name=audio_base)
    yield result.out_path                 # 每出一个就上屏
```

SRT 的调用（参数名即协议字段，后续直接照搬）：

```python
result = subtitles(cfg, logger,
    audio=audio, out_dir=TMP_DIR, out_name=audio_base,
    asr_backend=model, itn=..., punctuation=..., enum_comma_space=...,
    break_on_comma=..., llm_mode=..., vad_merge_gap=..., vad_min_speech=...,
    max_line_width=..., max_lines=..., min_cue_width=...,
    max_block_seconds=..., max_gap_seconds=..., min_block_seconds=...)
```

### 2.3 设置与日志

- 设置唯一事实来源是 `src/config.py` 顶部常量（同名环境变量可覆盖）。
- 各页底部折叠区的模型/设备/语言/抽卡/排版参数是「进程内运行期设置」，
  界面改动只在本次运行有效，重启回到 `config.py` 默认值。
- 生成参数（步数、采样、guidance、seed 等）不在界面暴露，由各模型核心
  在拼 CLI 时从 `config.py` 读取。
- 终端日志是页面级共享缓冲（`gr.State`），三个 Tab 共用；固定 100 px
  高，最多 600 行，最新在底部；刷新页面即清空。

### 2.4 对桌面化的直接约束

1. 任务都是同步阻塞、分钟级；现有唯一进度反馈是日志文本。
2. 抽卡结果要「出一个显示一个」，不能等全部结束。
3. 输出命名（`<out_name>.<unix 秒>.wav`）与 SRT 命名在 Python 侧，
   桌面壳不要重复实现。
4. 参考音频的 ASR 在生成前可能再跑一次；`ref_text` 为空才转写。
5. 出错信息目前是 `RuntimeError` 文本（含 stderr 尾部），桌面端要能原样
   展示到日志与弹窗。

## 3. CPUI 调研

### 3.1 定位与运行模型

CPUI 是 Rust 的原生 GUI 框架，界面按立即模式编写：`App::ui` 每帧重新
声明整棵树，框架做差异绘制；事件结果就地返回（`if ui.button("…").clicked()`）。
渲染完全在 CPU（softbuffer），不创建 GPU 上下文；空闲窗口不重绘。
官方数据：空闲 800×600 窗口约 27 MB，`hello` 示例可执行文件约 2 MB，
macOS 上 100 ms 内开窗。

- 版本：`cpui 0.1.4`（2026-12-06）
- Rust：1.89+
- 平台：macOS 13+、Windows 10、Linux glibc 2.28（macOS/Windows/Linux 均标注 Verified）
- 许可：Apache-2.0
- 依赖：winit、softbuffer、harfrust/skrifa、accesskit 等；无 WebView

### 3.2 与本项目需求的核对

| 需求 | CPUI 能力 | 结论 |
|---|---|---|
| 三页 Tab | `ui.tabs(&mut page, &[(v, "标题")])` | 直接可用 |
| 折叠设置区 | `ui.collapsible("标题")` / `ui.accordion().children(…)` | 直接可用 |
| 多行文本（提示词、字幕预览） | `ui.textarea(&mut s)` 或 `ui.text_input(&mut s).multiline(rows)` | 直接可用 |
| 单行文本、占位符 | `ui.text_input`、`.placeholder()` | 直接可用 |
| 模型/设备/语种单选 | `radio`、`select`、`segmented` | 直接可用 |
| 抽卡次数、排版参数 | `slider`、`number_input` | 直接可用 |
| 复选开关 | `checkbox`、`switch` | 直接可用 |
| 选择音频/txt | `FileDialog::open_file().filter(…)` | 原生文件对话框 |
| 拖入文件 | `ui.dropped_files()`、`ui.files_hovering()` | 直接可用 |
| 结果音频播放 | 无内置音频 API | 需自建（见 3.3） |
| 保存 SRT / 另存 WAV | `FileDialog::save_file()` | 直接可用 |
| 长任务后台执行 | 线程 + channel + `ui.waker()`（官方指南第 8 节） | 直接可用 |
| 运行中禁用/转圈 | `.disabled(true)`、`.loading(true)` | 直接可用 |
| 错误提示 | `alert_dialog`、`toast` | 直接可用 |
| 日志滚动区 | `ui.scroll()` / `ui.list(len).show(…)`（虚拟列表） | 直接可用，需自己做贴底 |
| 中文显示 | 系统字体 + 回退链；`ui.text` 支持 CJK 换行 | 需人工确认字形 |
| 中文输入法 | 文本框已实现 preedit/caret 处理 | 需人工确认 |
| 剪贴板 | `copy_text` / `clipboard_text` | 可选 |
| 窗口尺寸/最小尺寸 | `Options::size(980, 680).min_size(…)` | 直接可用 |
| 通知 | 可选 crate `cpui-notify` | M3 可选 |
| 打包 | 官方给 `cargo-packager` 流程 | 需自建 sidecar 方案 |

### 3.3 CPUI 没有、需要自建或降级的部分

1. 音频播放：CPUI 没有播放器。MVP 用 macOS 自带 `/usr/bin/afplay`
   播 WAV（子进程，停止即 kill），零依赖、与「用完即卸」一致；缺点是
   不能暂停/拖动进度。二期可换 `rodio`（cpal）或 `AVAudioPlayer`，
   换取暂停、进度与播放状态。
2. 波形图：Gradio 的 Audio 组件带波形。CPUI 无现成组件；MVP 只显示
   文件名、时长、播放/停止，不做波形。需要时可用 `ui.canvas` 自绘。
3. Markdown/HTML：CPUI 是原生控件，不渲染 HTML/Markdown。现有
   `gr.Markdown` 的标题、说明文字改为 `ui.heading` / `ui.text` 排版。
4. 下载/构建进度条：现有 Python 只输出日志行，没有百分比。桌面端用
   不确定态 `progress` / `spinner` + 日志滚动，不伪造百分比。
5. 麦克风录音：Gradio 可录，CPUI 没有录音 API；MVP 只支持文件选择与
   拖放（与当前主要用法一致）。
6. 网页式富文本终端：用等宽文本 + 级别着色 + 虚拟列表替代。

### 3.4 本机可行性探针

已在 `.tmp/cpui-probe/` 做了最小探针（不进入版本库）：

- `Cargo.toml`：`cpui = "0.1.4"`。
- 代码：980×680 窗口、中文标题、三 Tab、文件对话框（音频过滤器）、
  多行输入。
- 结果：`cargo build` 成功；共解析/编译 308 个 crate，增量编译
  22.14 秒；debug 可执行文件 27 MB；直接运行可正常开窗，无崩溃。
- 环境：macOS 27.2.1（arm64）、Rust 1.97.1、cargo 1.97.1、
  CMake 4.5.1、libomp 已装、uv 0.13.12、Python 3.10.19（工程 `.venv`
  内 gradio 6.24 可用）。
- 限制：当前会话无屏幕录制权限，`screencapture` 失败，中文渲染、
  IME、文件对话框外观需在 M0 人工确认。

### 3.5 打包能力

CPUI 官方文档给出 `cargo-packager` 流程：

- macOS 产出 `.app` 与 `.dmg`；Windows 出 NSIS/WiX；Linux 出
  deb/AppImage/Pacman。
- 配置写在 `[package.metadata.packager]` 或 `Packager.toml`：
  `product-name`、`identifier`、`icons`、`before-packaging-command`、
  `[package.metadata.packager.macos] minimum-system-version = "13.0"`、
  `signing-identity` 等。
- 签名/公证可选：本地自用可 ad-hoc 签名；外发需要 Developer ID 与
  notarytool 凭据。
- CPUI 本身不打包；它宣称「一个可执行文件、无附加文件」，但我们的
  后端是 Python + 引擎 + 模型，必须通过打包器的 `resources`（或安装
  脚本）携带 sidecar。这一点在 M3 用真实 `.app` 验证。

### 3.6 版本策略

锁定 `cpui = "=0.1.4"` 或 `~0.1.4`，避免 0.1.x 的 API 微调打断构建；
升级时按官方 versioning 文档逐项核对，升级单独提交。

## 4. 目标架构

### 4.1 拓扑

```
┌────────────────────── AudioTools.app（Rust + cpui）──────────────────────┐
│  App 状态：三页表单 / 设置 / 日志 / 任务 / 播放器                        │
│  ui() 每帧声明界面；Waker 在后台事件到达时唤醒重绘                       │
│  JobManager：spawn worker、读 NDJSON、取消、清理                          │
└───────────────▲───────────────────────────────────┬──────────────────────┘
                │ stdout：NDJSON 事件               │ stdin：一份 JSON 请求
                │ stderr：仅诊断尾部                │ 环境变量：PATH / HF_HOME 等
┌───────────────┴───────────────────────────────────▼──────────────────────┐
│ desktop_backend.py（每任务一个进程，结束即退）                           │
│  op=defaults | transcribe | clone | translate | srt                       │
│  → src.pipeline.synthesize / src.subtitle.subtitles / src.hymt2.translate │
│  → audiocpp_cli / llama-completion（随任务进程一同结束）                  │
└───────────────────────────────────────────────────────────────────────────┘
```

### 4.2 为什么用「一次性 worker + stdio」而不是 HTTP 服务

| 维度 | 一次性 worker（选用） | 常驻 HTTP 服务 |
|---|---|---|
| 复用现有逻辑 | 直接调用 `synthesize/subtitles/translate` | 要给 Gradio/自建 API 做一层服务化 |
| 端口/鉴权/跨域 | 无 | 需要处理 |
| 取消与崩溃隔离 | 杀进程组即可，崩溃不拖垮 UI | 需监督进程与重启策略 |
| 残留 | 任务结束无进程、无端口 | 需守护、日志轮转、退出清理 |
| 冷启动成本 | 每次约 0.3–1 秒 Python 导入 | 只付一次 |
| 与「用完即卸」一致 | 是 | 否 |

冷启动相对于模型加载（秒级到分钟级）可以忽略，换来的是生命周期简单。

### 4.3 任务状态机

```
idle ──点击/上传──> starting ──ready──> running ──result*──> done
                         │                  │
                         └──error───────────┴──> error
                                            └──取消──> cancelled
```

- 全局同一时刻只允许一个任务（接口按钮互斥禁用），避免 GPU/CPU 争抢。
- 上传参考音频触发的 `transcribe` 也算任务；它结束后才允许点生成。
- 任务结束统一走 `cleanup`：关闭管道、回收子进程、按策略删除
  `jobs/<id>/`（默认保留到本次运行结束，便于试听与另存）。

## 5. 后端适配层设计

### 5.1 新增入口：`desktop_backend.py`（仓库根目录）

与 `vc.py` / `web.py` 平级，作为第三个入口；只做协议适配，不复制业务逻辑：

```python
# 伪代码
req = json.loads(sys.stdin.readline())
setup_logging_ndjson()                 # stdout 只留 NDJSON
if req["op"] == "defaults": ...
elif req["op"] == "transcribe": cfg = Config(ref_audio=..., device=...); _transcribe_ref(cfg, logger)
elif req["op"] == "clone": cfg = Config(tts_model=..., device=...); 逐次 synthesize(...)
elif req["op"] == "translate": translate(text=..., prompt=...)
elif req["op"] == "srt": subtitles(cfg, logger, **params)
emit({"event": "done"})
```

要点：

- 不 import gradio；只 import `src` 与标准库。
- 请求从 stdin 读一行 JSON，避免超长文本受 argv 限制。
- 每行事件 `print(json.dumps(..., ensure_ascii=False), flush=True)`。
- 退出码：0 成功；1 业务失败；2 参数错误；被信号杀死由父进程判定取消。
- `finally` 里调用 `pipeline.release()`（进程反正要退，保持与 web 同构）。

### 5.2 协议

请求（stdin 一行）：

```json
{
  "protocol": 1,
  "op": "clone",
  "params": {
    "text": "待合成文本",
    "ref_audio": "/abs/ref.wav",
    "ref_text": "",
    "tts_model": "omnivoice",
    "device": "auto",
    "language": "Auto",
    "draw_count": 2
  },
  "out_dir": "/Users/…/Library/Application Support/AudioTools/jobs/20261207-190000-ab12",
  "out_name": "ref"
}
```

事件（stdout，每行一条）：

```json
{"event":"ready","protocol":1,"pid":12345}
{"event":"log","time":"19:00:01","level":"INFO","message":"ref_text 未提供，用 SenseVoice 转写参考音频 …"}
{"event":"result","kind":"audio","index":0,"path":"…/ref.1765105201.wav","duration_sec":3.42}
{"event":"done","elapsed_sec":18.7}
{"event":"error","message":"ASR 转写结果为空（参考音频可能为静音）","detail":"…"}
```

各 op 的结果形状：

| op | result |
|---|---|
| `defaults` | `{"kind":"defaults","data":{…}}`，含模型/设备/语种列表、当前默认、SRT 默认值、`hotwords`、`prompt`、`project_root`、`engine_built` |
| `transcribe` | `{"kind":"text","text":"…"}` |
| `clone` | 每个抽卡一条 `{"kind":"audio","index":i,"path":…,"duration_sec":…}`，最后 `done` |
| `translate` | `{"kind":"text","text":"…"}` |
| `srt` | `{"kind":"srt","path":…,"text":…,"cues":42,"asr_backend":"qwen3_asr"}` |

事件顺序保证：`ready` 先于一切；`result` 可多条；`done` / `error` 二选一，
且是最后一条。

### 5.3 参数映射（与 web.py 一一对应）

桌面壳只负责收集原始值，转换全部在 worker 内完成，保持与 `_cfg()` 一致：

| 界面值 | JSON 字段 | worker 内处理 |
|---|---|---|
| 模型选择 | `tts_model` | `Config(tts_model=…)` |
| 设备 `auto` | `device` | `""`（引擎自选） |
| 语言 `Auto` | `language` | `None` |
| 抽卡次数 | `draw_count` | 1..8，循环 `synthesize` |
| 参考音频 | `ref_audio` | 绝对路径 |
| 参考文本 | `ref_text` | 空串 → `None`，由 `synthesize` 自动 ASR |
| 热词 | `hotwords` | 先写回 `hotword.txt`，再传入 `subtitles` |
| SRT 其余 16 项 | 同名 snake_case | 原样传 `subtitles(**params)` |

### 5.4 日志桥

- worker 在 `main()` 最开始设置 root logger：自定义 Handler 把
  `record.levelname/message` 变成 NDJSON 的 `log` 事件；时间格式
  `HH:MM:SS`，与现有终端一致。
- 第三方库噪音沿用 `_quiet_hf_logs()`；引擎/ASR 输出已被
  `run_cli()` 捕获，不会写 stdout。
- `stderr` 不作为协议：Python 未捕获异常、C 库警告都走 stderr，父进程
  只保留最后约 100 行用于错误详情。
- worker 侧不截断日志；桌面端缓冲上限 600 行（与 web 一致）。

### 5.5 生命周期与取消

- Rust 用 `std::process::Command` 启动
  `<python> <root>/desktop_backend.py`，cwd 设为工程根（引擎的
  `silero_vad` 相对路径依赖它）。
- `CommandExt::process_group(0)` 让 worker 成为新进程组组长；
  取消时 `kill(-pid, SIGTERM)`，3 秒后仍在则 `SIGKILL`。这样
  `audiocpp_cli` / `llama-completion` 不会成为孤儿。
- 关窗 / Cmd+Q / 应用退出：先取消当前任务，等待最多 3 秒，再退出；
  删除 `jobs/` 下本会话目录。
- 不注册登录项、不装 LaunchAgent、不监听端口；`web.py service`
  在桌面版不再使用。

### 5.6 音频输入规范化

Gradio 的 Audio 组件会在上传时把常见格式转成可播放文件；直接读路径时
`soundfile` 对 m4a/aac 不一定可用。方案：

- M1 只接受 `.wav`（文件对话框过滤 + 拖放校验），与 SRT 页现有说明
  一致；参考音频也先要求 wav。
- M2 增加 `prepare_audio(path)`：非 wav 时用 macOS 自带
  `/usr/bin/afconvert -f WAVE -d LEI16` 转到 `jobs/<id>/input.wav`；
  失败再退回 `soundfile` 读取并重写。转换只发生在任务进程内，产物随
  任务目录删除。

### 5.7 默认值来源

桌面壳不复制 `config.py` 的默认值。启动时异步跑一次
`op=defaults`（只 import `src.config` 与提示词文件，不碰引擎/模型），
拿到：

- 模型列表与默认模型
- 设备列表
- 语种列表
- SRT 默认参数（对应各 `SRT_*` 常量）
- 当前 `hotword.txt` 内容（重读，等价于 web 的页面加载事件）
- `hymt2_prompt.txt` 默认提示词
- 工程根、Python 路径、引擎是否已构建（用于诊断页）

`defaults` 失败（找不到 Python/仓库）时，桌面壳进入「环境未就绪」页，
提供选择工程目录与查看安装说明的入口，不让主界面假装可用。

### 5.8 错误模型

- worker 捕获所有异常：输出 `error` 事件（`type`、`message`、`detail`
  尾部），退出码 1。
- Rust 在日志里追加 `ERROR` 行，并弹 `alert_dialog`；保留已产出的结果
  （与 web 一致：抽卡中途失败，前面成功的仍可试听）。
- 找不到 Python/仓库/引擎构建失败：在任务开始前失败，错误里给出可执行
  的修复提示（选择目录、安装 Xcode CLT、安装 libomp 等）。

## 6. 前端设计

### 6.1 窗口与全局布局

- 窗口：默认 1080×780，最小 900×600；标题 `AudioTools`。
- 页面自上而下：
  1. 标题与一句说明（当前默认模型）；
  2. 「终端日志 Terminal」固定 100 px 高，位于 Tab 栏上方；
  3. 三 Tab；
  4. 每页底部的设置折叠区。

```
┌────────────────────────────────────────────────────────────┐
│ audio-tools made by David                                  │
│ 参考音频 + 文本 → 语音克隆；音频 → SRT 字幕。               │
│ 终端日志（自本次打开起；最新在底部）         [清空]（可选） │
│ ┌────────────────────────────────────────────────────────┐ │
│ │ 19:00:01 INFO   会话开始                               │ │
│ │ 19:00:03 INFO   ASR 转写完成，可修改后用于生成。       │ │
│ └────────────────────────────────────────────────────────┘ │
│ [语音克隆] [粤语翻译] [SRT 字幕]                            │
│ ┌───────────────────────────┬────────────────────────────┐ │
│ │ 左栏：输入                │ 右栏：结果/输出            │ │
│ │                           │                            │ │
│ └───────────────────────────┴────────────────────────────┘ │
│ ▸ 模型与运行设置（折叠）                                    │
└────────────────────────────────────────────────────────────┘
```

### 6.2 Gradio → CPUI 组件映射

| Gradio | CPUI |
|---|---|
| `gr.Markdown` 标题/说明 | `ui.heading` / `ui.title` / `ui.text().muted()` |
| `gr.Tabs` / `gr.Tab` | `ui.tabs(&mut page, …)` + `match page` |
| `gr.Row` / `gr.Column(scale=1)` | `ui.row().w_fill()` / `ui.column().w_fill()` |
| `gr.Audio(type="filepath")` | 路径文本 + `选择文件…` 按钮 + 拖放 + 播放按钮 |
| `gr.Textbox(lines=n)` | `ui.textarea(&mut s)`，高度用 `.h(…)` 控制 |
| `gr.UploadButton(".txt")` | `FileDialog::open_file().filter("文本", &["txt"])` |
| `gr.Button(variant="primary")` | `ui.button(…).primary()` / `.loading()` |
| `gr.Radio` | `ui.radio` / `ui.segmented` |
| `gr.Dropdown` | `ui.select` / `ui.combobox` |
| `gr.Slider` | `ui.slider(&mut v, min..=max)` |
| `gr.Checkbox` | `ui.checkbox` / `ui.switch` |
| `gr.Accordion(open=False)` | `ui.collapsible("…").children(…)`（单节） |
| `gr.HTML` 终端 | `ui.scroll()` + 等宽 `ui.text`（或 `ui.list`） |
| `gr.File` 下载 | 路径文本 + `在 Finder 中显示` + `另存为…` |
| Gradio 上传/结果文件 | 原生文件对话框 + 任务目录 |

### 6.3 三页布局

**Tab 1 语音克隆**

- 左栏：
  1. 参考音频（选择/拖放，上传后自动 ASR 回填）；
  2. 参考文本（多行，可改）；
  3. 文本文件（`.txt`，读入下方文本框）；
  4. 待合成文本（多行）；
  5. `生成 Generate`（主按钮，运行中 `.loading(true)` + 禁用）。
- 右栏：`结果 1..N` 卡片（默认最多 8）。每张卡：文件名、时长、
  `播放/停止`、`在 Finder 中显示`、`另存为…`。按抽卡进度逐张出现。
- 底部折叠「模型与运行设置」：模型单选、设备、语言、抽卡次数，
  加一行与 web 相同的说明（仅本次运行生效，持久化改 config.py）。

**Tab 2 粤语翻译**

- 左栏：普通话源文案（多行）+ `执行翻译`。
- 右栏：提示词模板（多行，默认来自 `hymt2_prompt.txt`）+ 译文
  （只读多行；可复制）。

**Tab 3 SRT 字幕**

- 左栏：热词/上下文（多行，启动时从 `hotword.txt` 读）、音频文件、
  `生成字幕`。
- 右栏：SRT 路径 + `另存为…`、`在 Finder 中显示`、SRT 预览（多行只读）。
- 底部折叠「模型与 ASR 设置」，按 web 的分组排：
  - 第一行：ASR 模型（segmented 或 radio）；
  - 第二行：设备、语种；
  - 第三行：分段合并间隙、最短语音段；
  - 第四行：ITN、输出标点、顿号转空格、逗号断条、断句辅助；
  - 第五行：每行宽度、每屏行数、单条最小宽度；
  - 第六行：单条最长秒数、句间断句间隙、单条最短秒数；
  - 末尾说明文字。

### 6.4 终端日志

- 一个 600 行的环形缓冲（`VecDeque<LogLine>`），等宽字体，按级别着色
  （INFO 灰、WARN 橙、ERROR 红），时间戳 `HH:MM:SS`。
- 固定 100 px 高，外层 `ui.scroll().h(100)`；新增行时若原本已在底部，
  用 `scroll_to_end(&area)` 贴底；用户向上翻时不要强行拉回
  （`is_scrolled_to_end(&area)` 判断）。
- 三个 Tab 共用同一缓冲；应用启动时写一行「会话开始」。
- 可选「清空」按钮（比 web 多一个便利项，不影响语义）。

### 6.5 任务交互

- 全局单任务：运行中所有「生成/翻译/生成字幕/选择参考音频」按钮禁用，
  当前按钮显示 loading。
- 运行中提供「取消」；取消后日志追加一行「已取消」，已产出结果保留。
- 任务运行中关窗或 Cmd+Q：`App::close_requested` 弹确认，确认后取消任务、
  等待子进程退出再关闭；避免留下孤儿推理进程。
- 结果事件到达即刷新对应卡片，不等 `done`。
- 任务成功用 toast 提示（可选），失败用 `alert_dialog` + 日志。

### 6.6 播放与导出

- MVP：`/usr/bin/afplay <wav>` 子进程；Rust 保存当前播放的 pid，
  「停止」即 kill；进程结束由等待线程发事件复位按钮。同一时刻只播一个。
- 二期：`rodio` 或 `AVAudioPlayer`，支持暂停、进度、音量。
- 另存：`FileDialog::save_file().file_name(默认名)`，Rust `fs::copy`；
  SRT 同理，默认 UTF-8。
- 在 Finder 中显示：`open -R <path>`。

### 6.7 中文与键盘

- 界面文案中英混排与 web 一致（「语音克隆 VoiceClone」等），便于对照。
- 文本框依赖 CPUI 的 IME preedit 支持；M0 用系统拼音输入法实测。
- 快捷键（可选）：Cmd+Enter 触发生成，Cmd+. 取消，Cmd+O 选择文件。

## 7. 打包与「用完即卸」

### 7.1 模式 A：复用本机仓库（先跑通）

适用：本机自用、开发调试。

- `.app` 只含 Rust 可执行文件与图标，几 MB。
- 启动时定位 audio-tools 工程根，顺序：
  1. 环境变量 `AUDIOTOOLS_ROOT`；
  2. `~/Library/Application Support/AudioTools/config.json` 里上次选择；
  3. 常见路径探测（`~/workspace/audio-tools` 等）；
  4. 弹出「选择目录」对话框，保存选择。
- Python 解释器优先 `<root>/.venv/bin/python`；不存在则用
  `<root>` 下的 `uv run python`（明确提示慢），再失败进入诊断页。
- 引擎、模型、`.tmp` 都沿用仓库现有位置；卸载 `.app` 不影响它们。
- 适合 M1–M3，能最快验证「桌面壳 + 现有参数逻辑」是否成立。

### 7.2 模式 B：自包含自举（可分发）

适用：把 `.app` 交给没有仓库/开发环境的人。

- 包内：Rust 可执行文件、`desktop_backend.py` 与 `src/` 源码、`uv`
  二进制、图标、（可选）预编译 `audiocpp_cli`。
- 首次启动在 `~/Library/Application Support/AudioTools/` 下建单一根：

```
AudioTools/
├── config.json            # 工程根/解释器/窗口选择
├── runtime/               # uv 安装的 CPython 3.10、venv
├── backend/<version>/     # src/、desktop_backend.py、pyproject、uv.lock
├── engine/                # 预编译 audiocpp_cli 或构建产物
├── models/                # HF_HOME 指向这里（GGUF 缓存）
├── jobs/                  # 任务临时目录（退出清）
└── logs/                  # 任务日志（可选保留 N 天）
```

- 自举步骤（带日志与失败回滚）：
  1. 校验 macOS 版本与 CPU 架构；
  2. `uv python install 3.10`（`UV_PYTHON_INSTALL_DIR` 指向 `runtime/`）；
  3. 复制/解包 backend 源码，`uv sync --frozen --project backend/<ver>`；
  4. 引擎：优先用包内预编译二进制（`otool -L` 确认只依赖系统库与
     随包 libomp）；没有则检查 `cmake`/`git` 并按现有
     `src/audiocpp._clone_and_build` 构建；
  5. 写入 `config.json`，进入主界面。
- 模型不预置：首次使用时按现有逻辑下载到 `models/`，日志可见。
- 由于 Python、引擎、模型都落在同一个 support 目录，卸载时可整体删除。

### 7.3 「用完即卸」的四层含义

| 层级 | 行为 |
|---|---|
| 任务进程 | 点击/上传才起，`done/error/取消` 即退；无常驻后端、无端口 |
| 临时文件 | `jobs/<id>/`，任务结束或应用退出删除；结果可另存 |
| 运行环境 | 模式 B 全部在单一 support 目录；提供「清理运行数据」 |
| 系统注册 | 无 LaunchAgent、无登录项、无浏览器配置、无安装收据 |
| 模型/引擎缓存 | 默认保留以免重复下载；「彻底清除」可删，需明确提示体积 |

### 7.4 卸载矩阵

| 删除对象 | 结果 |
|---|---|
| `AudioTools.app` | 应用消失；support 目录与缓存仍在 |
| `~/Library/Application Support/AudioTools/` | 运行环境、配置、日志、模型缓存全部消失 |
| 模式 A 的仓库 `vendor/`、`.tmp/` | 引擎源码/构建产物、临时文件消失 |
| HF 默认缓存（模式 A） | 模型消失，下次重新下载 |

### 7.5 签名与分发

- 本机自用：`codesign --force --deep -s - AudioTools.app`（ad-hoc）即可；
  首次打开若被 Gatekeeper 拦，右键打开或移除 quarantine 属性。
- 外发：Developer ID Application 证书 + hardened runtime + notarytool；
  包内 Python 运行时与 dylib 需要逐层签名，`cargo-packager` 支持
  `signing-identity`，但嵌套签名要在 M4 实测。
- 最低系统版本按 CPUI 要求写 13.0。

## 8. 目录与代码结构（v2 计划）

```
audio-tools/
├── desktop/                     # Rust crate（AudioTools.app）
│   ├── Cargo.toml               # cpui 固定 0.1.4；[package.metadata.packager]
│   ├── Packager.toml            # 可选，打包配置
│   ├── icons/                   # icon.icns / 128/256/512 png
│   └── src/
│       ├── main.rs              # cpui::run(Options…)
│       ├── app.rs               # App 状态机、三页分发
│       ├── backend.rs           # spawn worker、NDJSON 读取、取消
│       ├── job.rs               # Job/Event/结果模型
│       ├── audio.rs             # afplay 播放与停止
│       ├── defaults.rs          # 启动 defaults 探测与缓存
│       └── ui/
│           ├── clone.rs         # 语音克隆页
│           ├── translate.rs     # 粤语翻译页
│           ├── srt.rs           # SRT 页
│           └── terminal.rs      # 日志区
├── desktop_backend.py           # 一次性 worker（新入口，与 web.py 平级）
├── src/                         # 不动
├── web.py / vc.py               # 不动
└── docs/desktop-cpui-plan.md    # 本文
```

Rust 侧关键骨架：

```rust
// backend.rs：一个任务一个进程，stdout 逐行 NDJSON
let mut child = Command::new(python)
    .arg(root.join("desktop_backend.py"))
    .current_dir(&root)
    .env("PYTHONUNBUFFERED", "1")
    .env("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .process_group(0)
    .spawn()?;

writeln!(child.stdin.as_mut().unwrap(), "{}", request_json)?;

let (tx, rx) = mpsc::channel();
let waker = ui_waker.clone();
std::thread::spawn(move || {
    for line in BufReader::new(stdout).lines() {
        let _ = tx.send(Event::from_line(line));
        waker.wake();
    }
    let _ = tx.send(Event::Exited);
});
```

```rust
// app.rs：每帧先排空事件，再画界面
while let Ok(ev) = self.rx.try_recv() {
    self.apply(ev);
}
```

界面入口：

```rust
cpui::run(
    Options::new("AudioTools").size(1080, 780).min_size(900, 600),
    App::default(),
)
```

## 9. 里程碑与验收

### M0 可行性收尾（0.5 天）

- 人工确认：中文标题/正文无豆腐块、拼音输入法可输入中文、
  原生文件对话框可选 wav/txt、拖放文件可用。
- 交付：探针结论记录；修正字体或 IME 方案（如需要）。

验收：探针窗口内完成一次「选择文件 → 输入中文 → 切 Tab」。

### M1 语音克隆链路（2–3 天）

- `desktop_backend.py` 的 `defaults / transcribe / clone`；
- Rust：窗口、日志区、Tab1 左栏、抽卡结果卡、`afplay` 播放、取消；
- 参数与 `web.py` 对齐，抽卡逐个上屏。

验收：本机跑通「选参考音频 → 自动 ASR → 输入文本 → 抽 2 张 →
逐个出现 → 播放 → 另存为」，日志与终端版一致。

### M2 三页齐全（3–4 天）

- Tab2 翻译、Tab3 SRT（含 16 项设置）、两页的设置折叠区；
- 任务互斥、错误弹窗、SRT 另存与预览、热词读写。

验收：三页各自完成一次真实任务；取消任务后无残留进程；
错误输入（空文本、静音音频）有明确提示。

### M3 打包模式 A（1–2 天）

- `cargo-packager` 出 `AudioTools.app`，图标、bundle id；
- 从 Finder 启动，定位仓库、跑通 M1/M2；
- 记录 `.app` 体积、启动时间、首次构建/下载耗时。

验收：把 `.app` 拖到 Applications 后双击可用；退出后无
`desktop_backend.py` / `audiocpp_cli` / `llama-completion` 残留。

### M4 模式 B 自举与卸载（3–5 天）

- 包内 `uv`、backend 源码、预编译引擎（或构建路径）；
- 首次运行自举、失败回滚、清理/卸载入口；
- 签名与（可选）公证。

验收：在干净用户目录（无 `.venv`、无 `vendor/`）完成首次安装、
跑通一次克隆与一次 SRT；「清理运行数据」后 support 目录为空。

## 10. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 首次运行构建引擎/下载模型 | 数十分钟、数 GB，用户以为卡死 | 日志实时可见；复用本机 `vendor/` 与 HF 缓存；M4 预编译引擎；诊断页显示进度阶段 |
| Finder 启动 PATH 极简 | 找不到 `git`/`cmake`/`uv` | 显式 PATH + 绝对路径；启动自检；错误提示具体命令 |
| libomp 动态库依赖 | 换机后二进制起不来 | `otool -L` 检查；随包 `libomp.dylib` + `install_name_tool` 改 rpath；或静态链接 |
| Python 运行时体积/签名 | `.app` 变大、嵌套签名失败 | 固定 python-build-standalone 3.10；逐层签名；M4 单独验证 |
| 无音频波形/录音 | 与 Gradio 体验有差距 | MVP 接受；canvas 画波形、录音留二期 |
| 中文 IME/字体 | 无法输入或显示方块 | M0 人工实测；必要时显式 `Options::font` 指定苹方/思源 |
| 取消留下孤儿进程 | CPU/GPU 占满 | `process_group(0)` + `killpg`；退出兜底 `pkill -P` |
| stdout 被日志污染 | 协议解析失败 | stdout 只走 NDJSON；root logger 全部接管；引擎输出捕获到 stderr |
| 音频格式不兼容 | m4a/mp3 读不了 | M1 只收 wav；M2 `afconvert` 规范化 |
| cpui 0.1.x API 变动 | 升级构建失败 | 锁定 `=0.1.4`；升级单测后单独提交 |
| 模型缓存与「卸干净」冲突 | 用户以为没卸干净 | 卸载矩阵写清楚；提供「保留/清除缓存」两个按钮 |
| 公证与嵌套签名 | 外发被 Gatekeeper 拦 | 本地 ad-hoc；外发前用 Developer ID 全链路验证 |

## 11. 明确不做

- 不嵌入 WebView、不保留 Gradio 前端作为桌面壳。
- 不重写推理、不改模型核心、不改变 `config.py` 单一设置源。
- 不引入常驻 HTTP 服务、不装 LaunchAgent、不监听端口。
- 不做声音设计/自动音色（与项目定位一致）。
- 不在 v2 顺手改 `main` 的 Web/CLI 行为；桌面专属代码放
  `desktop/` 与 `desktop_backend.py`。

## 12. 参考

- CPUI 仓库：https://github.com/DEEIX-AI/cpui
- 入门指南（立即模式、后台线程 + Waker）：https://cpui.io/guides/guide/
- 布局：https://cpui.io/guides/layout/
- 主题与字体：https://cpui.io/guides/theming/
- 打包与分发：https://cpui.io/guides/distribution/
- 组件目录：https://cpui.io/components/
- 本仓库现状：`web.py`、`src/pipeline.py`、`src/subtitle.py`、
  `src/config.py`、`AGENTS.md`

## 13. 实现状态（2026-12-07，v2）

已落地：

- `desktop_backend.py`：一次性 worker，支持 `defaults / transcribe / clone /
  translate / srt`，stdout 全量 NDJSON，日志经 logging handler 转协议，
  异常输出 `error` 事件并附 traceback 尾部；退出前调用 `pipeline.release()`。
- `desktop/`：CPUI 0.1.4 桌面壳，含三 Tab、页面级终端日志（600 行、贴底）、
  任务状态条、取消、文件对话框、拖放、wav 试听（afplay）、另存为、
  Finder 定位、模型/设备/语种/抽卡与 SRT 全部设置项。
- 运行环境：自动定位仓库（`AUDIOTOOLS_ROOT` → config.json → cwd/父目录 →
  编译期仓库路径 → 常见目录）、`.venv/bin/python` 或 `uv run` 二选一；
  找不到时进入选择目录页，选择结果写入
  `~/Library/Application Support/AudioTools/config.json`。
- 生命周期：任务目录在 `.../AudioTools/jobs/<id>/`；启动清理残留，
  退出删除本次目录；取消向进程组发 SIGTERM，3 秒后 SIGKILL。
- 打包：`desktop/Cargo.toml` 已含 `cargo-packager` 配置与图标；
  已在本机产出 `AudioTools.app`（ad-hoc 签名，约 4 MB）。

与方案不同或尚未做的部分：

- 音频输入先只接受 `.wav`，Gradio 的上传转码尚未移植；`afconvert`
  规范化留到 M2。
- 打包只做模式 A（复用本机仓库）；模式 B 的自举、包内 Python 运行时与
  预编译引擎尚未实现。
- 试听用 `afplay`，无波形、进度、暂停。
- 未签名/未公证；外发前需要 Developer ID 与嵌套组件签名。
- 真实推理链路（引擎构建 + 模型下载 + 三页各跑一次）尚未在本机验证：
  当前 `vendor/audiocpp/build` 为空、HF 缓存无 audio-cpp 权重；已完成的
  验证是 worker `defaults` 全链路、错误路径、`compileall`、Rust debug/release
  构建、三页布局启动与 `.app` 启动。首次真实生成会触发较长时间构建/下载。

后续优先级：M2 音频规范化与真实素材端到端 → M3 在 Finder 启动下复验 →
M4 模式 B 自举与卸载入口。
