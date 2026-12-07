# AudioTools

四个独立运行的 macOS 桌面应用，界面用 Rust [CPUI](https://github.com/DEEIX-AI/cpui)
编写，推理在本机 Python 子进程中调用 [audio.cpp](https://github.com/0xShug0/audio.cpp)
与 llama.cpp 完成。不使用 WebView，不上传音频和文本。

| 应用 | 业务 | 模型 |
|---|---|---|
| `OmniVoice.app` | 多语言零样本语音克隆 | OmniVoice |
| `Qwen3TTS.app` | 零样本语音克隆 | Qwen3-TTS 12Hz 1.7B Base |
| `IndexTTS2.5.app` | 中文/英文零样本语音克隆 | IndexTTS-2.5 |
| `HyMT.app` | 普通话到粤语文案翻译 | Hy-MT2-1.8B |

四个应用的 `.app` 由根目录 `setup.py` 生成到 `apps/` 下，不纳入 git。界面没有
Tab，推理配置固定在窗口底部并始终展开；每个应用只加载自己的模型与配置，启动
时按内容高度自动调整窗口。

## 目录

```
├── apps/                     # 构建产物（gitignore）
│   ├── OmniVoice.app
│   ├── Qwen3TTS.app
│   ├── IndexTTS2.5.app
│   └── HyMT.app
├── setup.py                  # 配置环境并构建 apps/
├── config/
│   ├── engine.json           # 引擎、ASR、翻译引擎、长文本分块
│   ├── hymt2_prompt.txt      # 粤语翻译默认提示词
│   └── apps/                 # 每个应用的模型与生成参数
│       ├── omnivoice.json
│       ├── qwen3tts.json
│       ├── indextts2.json
│       └── hymt.json
├── src/
│   ├── backend.py            # 唯一的 Python 入口：一次性 NDJSON worker
│   ├── config.py             # 读取 config/，环境变量覆盖
│   ├── audiocpp.py           # audio.cpp 引擎定位、构建与子进程调用
│   ├── omnivoice.py          # OmniVoice 模型核心
│   ├── qwen3_tts.py          # Qwen3-TTS 模型核心
│   ├── indextts2.py          # IndexTTS-2.5 模型核心
│   ├── sensevoice.py         # SenseVoice 参考音频转写
│   ├── hymt2.py              # Hy-MT2 粤语翻译
│   ├── llamarun.py           # llama.cpp 单次补全
│   ├── pipeline.py           # ASR → TTS → 写 WAV 编排
│   ├── hf.py                 # HuggingFace 下载与 .gguf 别名
│   ├── ui/                   # Rust CPUI 前端（Cargo 工程）
│   └── docs/                 # 引擎说明
├── vendor/                   # audio.cpp / llama.cpp 源码与构建产物（gitignore）
├── models/                   # 手工放置的权重（gitignore）
├── .venv/                    # uv 环境
├── LICENSE                   # Apache License 2.0
└── NOTICE                    # 第三方组件与模型许可说明
```

## 运行逻辑

1. `.app` 启动的是 Rust 进程，窗口内容由 `App::ui()` 每帧重建。
2. 选择参考音频后，前端启动一次性 worker：

   ```bash
   .venv/bin/python src/backend.py --app omnivoice
   ```

   请求通过 stdin 一行 JSON 传入，事件通过 stdout 逐行返回（`ready` / `log` /
   `result` / `done` / `error`）。任务结束后 worker 退出，不监听端口、不常驻。
3. 参考音频缺文本时，worker 先调用 SenseVoice 转写；克隆任务再按应用配置调用
   对应 TTS 模型，输出写到
   `~/Library/Application Support/AudioTools/<app>/jobs/`。
4. 取消任务时前端向 worker 的进程组发送 `SIGTERM`，3 秒后 `SIGKILL`，同时结束
   `audiocpp_cli` / `llama-completion` 子进程。
5. 音频试听使用 macOS 自带 `afplay`，不做波形与进度条。

## 配置

推理配置以 `config/` 为准：

- `config/apps/<id>.json` 定义应用标题、模型 GGUF、语言/设备列表、抽卡次数与
  生成参数（步数、温度、top-k、种子等）。界面底部的配置区直接读取这些默认值。
- `config/engine.json` 定义引擎仓库/分支、ASR 权重、翻译引擎、长文本分块等。
- `config/hymt2_prompt.txt` 是翻译提示词模板，含 `{text}` 占位。

界面上的修改只对本次运行生效；需要持久化时直接编辑对应 JSON，然后重启应用。
同名环境变量仍可临时覆盖。

## 构建与运行

```bash
uv run setup.py              # 检查/同步环境，构建四个 .app 到 apps/
open apps/OmniVoice.app      # 或 apps/Qwen3TTS.app / apps/IndexTTS2.5.app / apps/HyMT.app
```

`setup.py` 会检查 `.venv` 与 `uv.lock`，必要时执行 `uv sync --locked`，然后构建
Rust release 二进制并做 ad-hoc 签名。`apps/` 不纳入 git。四个应用分别使用
`src/ui/icons/<App>.icns`，图标为项目原创的模型配色标识，不使用模型官方 logo。

开发时也可以直接运行：

```bash
cargo run --release --manifest-path src/ui/Cargo.toml --bin omnivoice
```

首次执行 ASR、克隆或翻译时会自动构建 `audiocpp_cli` / `llama-completion` 并下载
GGUF 权重，耗时较长。`vendor/` 与 `models/` 已在 gitignore 中。

## 模型与缓存

- 权重经 HuggingFace 下载后只留在默认缓存（`~/.cache/huggingface/hub`，遵循
  `HF_HOME` / `HF_HUB_CACHE`），不写入工程目录。
- `models/` 仅用于手工放置权重；存在时优先使用。
- `config/apps/*.json` 中的 `model.repo` / `model.file` / `model.local` 是权重
  定位的唯一配置入口。
- 首次构建的 `audiocpp_cli` 在 `vendor/audiocpp/build/audiocpp/bin/`。

## 当前范围

- 只保留四个应用对应的三个 TTS 模型与一个翻译模型；SRT 字幕、Web 页面、CLI
  入口以及 FireRedTTS-3 / CosyVoice-3 / MOSS / Fish Audio / AuK 已移除。
- 输入音频只接受 WAV；不支持麦克风录音、波形编辑与断点续跑。
- `.app` 通过可执行文件相对位置、`AUDIOTOOLS_ROOT`、上次选择、当前目录及常见
  位置定位工程；当前只支持本机仓库模式，尚未内置自包含的 Python 运行时。

## 开源协议

本项目以 [Apache License 2.0](LICENSE) 发布，第三方组件与模型许可见
[NOTICE](NOTICE)。

## 排查

### ASR 报错 `Silero VAD weights not found`

`vendor/audiocpp` 工作树缺少：

```
assets/framework/models/silero_vad/silero_vad_16k.safetensors
```

引擎的 `sense_asr` 转写前会先跑 Silero VAD。恢复文件：

```bash
git -C vendor/audiocpp checkout -- \
  assets/framework/models/silero_vad/silero_vad_16k.safetensors
```

不需要重新构建或重启应用，重新选择参考音频即可。
