# audio-tools（repo 目录名仍是 tts-omnivoice）

四个独立的 macOS 桌面应用：Rust CPUI 前端 + 一次性 Python 后端。推理由本机
子进程完成：audio.cpp（`audiocpp_cli`）负责三个 TTS 模型与 SenseVoice ASR，
llama.cpp（`llama-completion`）负责 Hy-MT2 粤语翻译。Python 只做编排，没有 torch。

## Project

- Python >=3.10，仅 uv 管理（`uv sync` / `uv run`，禁 pip/venv/poetry）
- 唯一 Python 入口：`src/backend.py`（stdin 一行 JSON，stdout NDJSON，任务结束退出）
- 四个应用：`OmniVoice.app` / `Qwen3TTS.app` / `IndexTTS2.5.app` / `HyMT.app`，
  由根目录 `setup.py` 构建到 `apps/`（gitignore），Rust 源在 `src/ui/`
- 已移除：`web.py`、`vc.py`、SRT 字幕、Gradio、FireRedTTS-3、CosyVoice-3、
  MOSS、Fish Audio、AuK、Qwen3-ASR
- 仓库是个人 fork，push 走 `origin main`；绝不向上游（audio.cpp 等）提交 PR/issue
- 本地分支：`v1` 旧 omnivoice.cpp 基线，`v2` 旧 CPUI 三 Tab 版，`v3` 当前四应用版

## Commands

```bash
uv sync                                      # 安装 Python 依赖
uv run setup.py                              # 配置环境并构建四个 .app 到 apps/
cargo build --release --manifest-path src/ui/Cargo.toml
cargo run --release --manifest-path src/ui/Cargo.toml --bin omnivoice
.venv/bin/python -m compileall -q src        # 语法检查
```

真实素材验证：

```bash
printf '%s\n' '{"protocol":1,"op":"transcribe","params":{
  "ref_audio":"/abs/ref.wav","device":"cpu"}}' \
  | .venv/bin/python src/backend.py --app omnivoice
```

无测试套件。改动后至少执行 `compileall`、`cargo check`，再用真实 wav 跑一次
对应 worker 请求（ASR / clone / translate）。

## Architecture

- `src/backend.py` — 唯一后端入口。`--app <id>` / `AUDIOTOOLS_APP` 选择应用；
  在导入核心模块前，把界面推理参数写成环境变量。支持 `transcribe` / `clone` /
  `translate` 三种 op。stdout 只写协议，日志由 `_NdjsonHandler` 转成 log 事件。
- `setup.py` — 根目录构建入口。检查/同步 uv 环境，调用 cargo 构建 release
  二进制，写入 `Info.plist`、应用图标与许可证，生成 `apps/<App>.app` 并 ad-hoc
  签名。`apps/` 不纳入 git。
- `src/ui/` — Rust CPUI 工程。`lib.rs` 暴露 `run(AppKind)`，四个 `bin/*.rs`
  各对应一个 `.app`；`app.rs` 是全部界面（扁平布局、无 Tab、底部固定展开配置，
  启动时按内容高度自动调整窗口）；`config.rs` 读取 `config/apps/*.json`；
  `backend.rs` 管理 worker 进程组与事件。`icons/<App>.icns` 是各应用图标。
- `src/config.py` — 从 `config/apps/<id>.json` 与 `config/engine.json` 读取设置，
  同名环境变量覆盖。不要在其他文件散落默认值。
- `src/audiocpp.py` — 引擎定位/按需构建（custom 模型集仅
  `omnivoice,index_tts2,sense_asr,qwen3_tts`）、设备映射、子进程与 CPU 回退。
- `src/pipeline.py` — 唯一编排入口 `synthesize()`：缺 `ref_text` 时 SenseVoice
  转写 → 按应用模型分发 → `<out_name>.<unix秒>.wav` 写盘。`release()` 清引擎缓存。
- `src/omnivoice.py` / `qwen3_tts.py` / `indextts2.py` — 模型核心，均从
  `config.MODEL_REPO/MODEL_FILE/MODEL_LOCAL` 取权重路径；生成参数接受 kwargs，
  缺省用 app 配置。
- `src/sensevoice.py` — SenseVoice-Small 转写；16 kHz mono；cwd 必须是
  `vendor/audiocpp`（Silero VAD 相对路径）。
- `src/hymt2.py` + `src/llamarun.py` — 粤语翻译与 llama.cpp 单次补全。
- `src/hf.py` — HF 下载（本地优先 + hf-mirror 兜底），在 HF 缓存内生成带 `.gguf`
  的硬链接别名；自动下载不写工程目录。

## Conventions

- **配置规范**：推理参数只放 `config/apps/<id>.json` 的 `parameters`，共享设置放
  `config/engine.json`；`src/config.py` 只负责读取与 env 覆盖。界面只改本次运行
  的值，不写回文件。
- **四应用隔离**：一个应用只加载自己的模型；不要在 `AppKind` 之外增加运行时
  模型选择器或 Tab。
- **后端单文件**：业务适配只写在 `src/backend.py`；推理逻辑放 `src/` 核心模块，
  不新增 Web/CLI 入口。
- **进程生命周期**：每个任务一个 worker，结束即退出；取消必须杀进程组，连带
  `audiocpp_cli` / `llama-completion`。清理 `Application Support/AudioTools/<app>/jobs`。
- **UI 规范**：CPUI 即时模式；扁平、无卡片嵌套、无折叠面板、无 Tab；配置区固定
  在窗口底部并完整展开，启动时按内容高度自动调整窗口以免正文被截断。文案简体
  中文，不用 emoji。
- **模型权重**：只在 HF 默认缓存或用户手工放置的 `models/`；不提交、不复制进仓库。
- **输出命名**：`<out_dir>/<out_name>.<unix秒>.wav`，同秒冲突递增；唯一事实来源在
  `pipeline._unique_out_path`。
- **文本**：注释、文档、UI 文案、日志统一简体中文；不用 emoji 或特殊符号；避免
  营销话术与自我表达口吻。
- **改动流程**：先审阅 diff，再 `compileall` + `cargo check` + 真实素材验证；确认
  后才 commit 并推送。验证不通过不推送。

## Notes

- 项目以 Apache-2.0 发布，许可证文本在 `LICENSE`，第三方组件说明在 `NOTICE`。
- 本机 `vendor/audiocpp` 工作树可能缺少非 ASR 使用的 assets；ASR 至少需要
  `assets/framework/models/silero_vad/silero_vad_16k.safetensors`。
- macOS 全新机器构建 audio.cpp 需要 brew libomp；`src/audiocpp.py` 已注入
  include/flag，勿回退。
- `.app` 由 `uv run setup.py` 生成，不提交；通过可执行文件相对位置与运行时探测
  定位本机仓库，不嵌入编译期绝对路径；尚未模式 B（自包含 Python/权重）分发。
