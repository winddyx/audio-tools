# AudioTools CPUI 前端

四个二进制共用同一套 Rust 界面与状态机，由 `AppKind` 选择应用配置：

| 二进制 | 应用 | 业务 |
|---|---|---|
| `omnivoice` | apps/OmniVoice.app | 语音克隆 |
| `qwen3tts` | apps/Qwen3TTS.app | 语音克隆 |
| `indextts2` | apps/IndexTTS2.5.app | 语音克隆 |
| `hymt` | apps/HyMT.app | 粤语翻译 |

每个应用使用 `icons/<App>.icns`：OmniVoice 青色、Qwen3TTS 紫色、IndexTTS2.5
橙色、HyMT 蓝色；图标为项目原创，不使用模型官方 logo。

界面是 CPUI 即时模式：每个应用一个窗口，没有 Tab，配置区固定在窗口底部并始终
展开。左侧输入、右侧结果与运行日志；翻译应用的提示词也放在左侧。首次布局完成
后按内容高度自动放大窗口，避免正文被底部配置区截断。

## 代码

- `lib.rs`：`run(AppKind)`，统一窗口尺寸与标题。
- `config.rs`：应用身份、`config/apps/*.json` 读取、参数类型与默认值。
- `app.rs`：全部界面绘制、文件选择、拖放、任务生命周期与日志。
- `backend.rs`：启动 `src/backend.py`，读取 NDJSON，取消时杀进程组。
- `paths.rs`：工程根、Python 解释器、`Application Support/AudioTools/<app>`。
- `audio.rs`：`afplay` 试听。

## 构建

```bash
# 只编译
cargo build --release --manifest-path src/ui/Cargo.toml

# 生成四个 apps/ 下的 .app
uv run setup.py

# 开发运行
cargo run --release --manifest-path src/ui/Cargo.toml --bin omnivoice
```

根目录 `setup.py` 把可执行文件、`icons/<App>.icns`、`Info.plist`、`LICENSE` 与
`NOTICE` 放进 `apps/<App>.app/Contents/`，然后做 ad-hoc 签名。`apps/` 是构建
产物，已被 gitignore。

## 前后端协议

前端每次任务启动一个 worker：

```bash
.venv/bin/python src/backend.py --app <id>
```

请求是一行 JSON，事件是逐行 NDJSON。前端只处理 `log`、`result`、`done`、
`error`；任务结束或取消后 worker 退出，前端删除本次任务目录。
