# AudioTools 桌面壳（CPUI）

原生 macOS 桌面入口：Rust + CPUI 负责界面，Python 一次性 worker 负责推理编排。
界面参照 `web.py` 的三 Tab（语音克隆 / 粤语翻译 / SRT 字幕），参数与默认值
仍由 `src/config.py` 和 `web.py` 同一套函数提供。

## 运行

前置条件：

- macOS 13 及以上（本机 27.2.1 已验证编译与启动）
- Rust 1.89 及以上
- 本仓库已有可用的 Python 环境：`.venv/bin/python`，或系统里有 `uv`
- 引擎与模型按需准备：首次生成会 clone + cmake 构建 `audiocpp_cli`，
  并按需下载 GGUF；耗时与体积见 `docs/desktop-cpui-plan.md`

开发运行：

```bash
cargo run --manifest-path desktop/Cargo.toml
```

等价于：

```bash
AUDIOTOOLS_ROOT="$PWD" cargo run --manifest-path desktop/Cargo.toml
```

工程目录按以下顺序定位：`AUDIOTOOLS_ROOT` → `~/Library/Application Support/AudioTools/config.json`
→ 当前目录及父目录 → 编译期仓库路径 → `~/workspace/audio-tools`。都找不到时，
界面会要求手动选择目录（选择包含 `desktop_backend.py` 的目录）。

发布构建：

```bash
cargo build --release --manifest-path desktop/Cargo.toml
```

打包（需先 `cargo install cargo-packager --locked`）：

```bash
cd desktop
cargo packager --release --formats app,dmg
```

产物在 `desktop/target/release/`。当前配置为「模式 A」：`.app` 只含 Rust
可执行文件，运行时复用本机仓库的 `.venv`、`vendor/` 与 HF 缓存。

## 结构

```
desktop/
├── Cargo.toml            # cpui 固定 0.1.4；packager 配置
├── icons/                # icon.icns / icon.ico / PNG
└── src/
    ├── main.rs           # 窗口入口
    ├── app.rs            # 状态、任务管理、文件对话框、日志、设置页
    ├── backend.rs        # 启动 worker、读 NDJSON、取消（killpg）
    ├── audio.rs          # afplay 试听
    ├── paths.rs          # 工程根 / Python / Application Support
    ├── model.rs          # 协议与界面数据类型
    ├── page_clone.rs     # 语音克隆页
    ├── page_translate.rs # 粤语翻译页
    └── page_srt.rs       # SRT 字幕页
```

Python 侧入口是仓库根目录的 `desktop_backend.py`。协议与参数映射见
`docs/desktop-cpui-plan.md` 第 5 节；`web.py` 与 `vc.py` 不受影响。

## 生命周期

- 每次点击生成、上传参考音频都启动一个新的 worker 进程；任务结束进程退出。
- 取消任务向 worker 的进程组发 `SIGTERM`，3 秒后仍存活则 `SIGKILL`，
  连带结束 `audiocpp_cli` / `llama-completion`。
- 任务结果写在 `~/Library/Application Support/AudioTools/jobs/<id>/`；
  应用退出时删除本次会话的任务目录，下次启动会清理残留。
- 不监听端口、不装 LaunchAgent、不写系统级路径。

## 已知限制

- 首次生成需要本机有 `git`、`cmake`、`libomp`（Homebrew）与网络；引擎构建
  和模型下载都只发生一次。
- 当前只支持 `.wav` 作为参考音频与字幕音频；Gradio 的自动转码尚未移植。
- 播放使用 `afplay`，只能播放/停止，没有进度与波形。
- AuK / AuK-Flash 与 CLI 一致，仅 NVIDIA CUDA 环境可用。
- `.app` 未签名；外发需要 Developer ID 与公证。

## 故障排查

### ASR 报 `Silero VAD weights not found`

说明 `vendor/audiocpp` 的工作树里 `assets/framework/models/silero_vad/` 不完整
（该目录随引擎源码分发，但可能被清理脚本删掉）。恢复权重后重试即可，不需要
重新构建引擎：

```bash
git -C vendor/audiocpp checkout -- \
  assets/framework/models/silero_vad/silero_vad_16k.safetensors
```

验证：

```bash
.venv/bin/python vc.py --transcribe <参考音频.wav>
```
