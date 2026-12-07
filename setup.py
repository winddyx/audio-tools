#!/usr/bin/env python3
"""audio-tools 构建入口：配置运行环境，并在 apps/ 下生成四个 macOS 应用。"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
UI = ROOT / "src" / "ui"
APPS = ROOT / "apps"
VERSION = "0.3.0"


@dataclass(frozen=True)
class AppSpec:
    name: str
    binary: str
    bundle_id: str
    icon: str


APP_SPECS = (
    AppSpec("OmniVoice", "omnivoice", "com.audiotools.omnivoice", "OmniVoice.icns"),
    AppSpec("Qwen3TTS", "qwen3tts", "com.audiotools.qwen3tts", "Qwen3TTS.icns"),
    AppSpec("IndexTTS2.5", "indextts2", "com.audiotools.indextts2", "IndexTTS2.5.icns"),
    AppSpec("HyMT", "hymt", "com.audiotools.hymt", "HyMT.icns"),
)


def fail(message: str) -> None:
    print(f"错误：{message}", file=sys.stderr)
    raise SystemExit(1)


def find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for directory in (
        Path.home() / ".cargo" / "bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ):
        candidate = directory / name
        if candidate.is_file():
            return str(candidate)
    return None


def run(command: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    print("  " + " ".join(command))
    subprocess.run(command, check=True, env=env, cwd=cwd)


def ensure_environment() -> None:
    if sys.version_info < (3, 10):
        fail("需要 Python 3.10 或更高版本")
    if not (ROOT / "pyproject.toml").is_file():
        fail(f"{ROOT} 不是 audio-tools 工程根目录")
    uv = find_tool("uv")
    if uv is None:
        if not (ROOT / ".venv" / "bin" / "python").is_file():
            fail("未找到 uv，无法创建 .venv；请先安装 uv")
    else:
        print("检查 Python 环境…")
        check = subprocess.run(
            [uv, "sync", "--check", "--locked"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if check.returncode != 0:
            print("同步 Python 环境…")
            run([uv, "sync", "--locked"], cwd=ROOT)
    if find_tool("cargo") is None:
        fail("未找到 cargo；请先安装 Rust 工具链（rustup）")
    for tool in ("codesign", "plutil"):
        if find_tool(tool) is None:
            fail(f"未找到 {tool}；请在 macOS 上运行")


def rust_env() -> dict[str, str]:
    env = os.environ.copy()
    remaps = []
    if " " not in str(ROOT) and " " not in str(Path.home()):
        remaps = [
            f"--remap-path-prefix={ROOT}=/build/audio-tools",
            f"--remap-path-prefix={Path.home()}=/build",
        ]
    if remaps:
        previous = env.get("RUSTFLAGS", "").strip()
        env["RUSTFLAGS"] = " ".join([previous, *remaps]).strip()
    return env


def build_binaries() -> Path:
    cargo = find_tool("cargo")
    assert cargo is not None
    raw_target = os.environ.get("CARGO_TARGET_DIR")
    target = Path(raw_target).expanduser() if raw_target else UI / "target"
    if not target.is_absolute():
        target = (ROOT / target).resolve()
    print("构建 Rust 前端…")
    run(
        [
            cargo,
            "build",
            "--release",
            "--manifest-path",
            str(UI / "Cargo.toml"),
            "--target-dir",
            str(target),
        ],
        env=rust_env(),
        cwd=ROOT,
    )
    return target / "release"


def info_plist(spec: AppSpec) -> str:
    name = escape(spec.name)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>zh_CN</string>
    <key>CFBundleDisplayName</key>
    <string>{name}</string>
    <key>CFBundleExecutable</key>
    <string>{name}</string>
    <key>CFBundleIconFile</key>
    <string>{escape(spec.icon)}</string>
    <key>CFBundleIdentifier</key>
    <string>{escape(spec.bundle_id)}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>{name}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>{VERSION}</string>
    <key>CFBundleVersion</key>
    <string>{VERSION}</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.utilities</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSHumanReadableCopyright</key>
    <string>audio-tools contributors</string>
</dict>
</plist>
"""


def package_app(spec: AppSpec, release: Path) -> Path:
    app = APPS / f"{spec.name}.app"
    contents = app / "Contents"
    macos = contents / "MacOS"
    resources = contents / "Resources"
    if app.exists():
        shutil.rmtree(app)
    macos.mkdir(parents=True)
    resources.mkdir(parents=True)

    binary = release / spec.binary
    if not binary.is_file():
        fail(f"缺少构建产物 {binary}")
    shutil.copy2(binary, macos / spec.name)
    (macos / spec.name).chmod(0o755)
    (contents / "PkgInfo").write_text("APPL????", encoding="utf-8")
    (contents / "Info.plist").write_text(info_plist(spec), encoding="utf-8")

    icon = UI / "icons" / spec.icon
    if not icon.is_file():
        fail(f"缺少图标 {icon}")
    shutil.copy2(icon, resources / spec.icon)
    for name in ("LICENSE", "NOTICE"):
        source = ROOT / name
        if source.is_file():
            shutil.copy2(source, resources / name)

    plutil = find_tool("plutil")
    codesign = find_tool("codesign")
    assert plutil is not None and codesign is not None
    run([plutil, "-lint", str(contents / "Info.plist")])
    run([codesign, "--force", "--sign", "-", "--timestamp=none", str(app)])
    return app


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    print(f"audio-tools {VERSION}")
    try:
        ensure_environment()
        APPS.mkdir(exist_ok=True)
        release = build_binaries()
        print("打包应用…")
        built = [package_app(spec, release) for spec in APP_SPECS]
    except subprocess.CalledProcessError as exc:
        fail(f"命令失败（退出码 {exc.returncode}）：{' '.join(map(str, exc.cmd))}")
    except KeyboardInterrupt:
        print("\n已取消", file=sys.stderr)
        raise SystemExit(130) from None
    for app in built:
        print(f"已生成 {app.relative_to(ROOT)}")
    print(f"完成，共 {len(built)} 个应用。打开：open apps/OmniVoice.app")


if __name__ == "__main__":
    main()
