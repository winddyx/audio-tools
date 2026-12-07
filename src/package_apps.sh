#!/usr/bin/env bash
# 构建四个独立 .app，产物放在工程根目录的 apps/ 下。
#
#   src/package_apps.sh            # 构建并打包
#   CARGO_TARGET_DIR=... ./...     # 自定义 Rust 构建目录
#
# 依赖：Rust 1.89+、cargo、macOS 的 codesign/plutil。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UI="$ROOT/src/ui"
APPS="$ROOT/apps"
mkdir -p "$APPS"
TARGET="${CARGO_TARGET_DIR:-$UI/target}"
ICON="$UI/icons/icon.icns"
VERSION="0.3.0"

# 不把本机用户名和仓库绝对路径写进构建产物，提交前先做路径重映射。
REMAP="--remap-path-prefix=$ROOT=/build/audio-tools --remap-path-prefix=$HOME=/build"
export RUSTFLAGS="${RUSTFLAGS:-} $REMAP"

cargo build --release --manifest-path "$UI/Cargo.toml" --target-dir "$TARGET"

make_app() {
    local app="$1" bin="$2" bundle_id="$3"
    local dir="$APPS/$app.app"
    local exe_dir="$dir/Contents/MacOS"
    local res_dir="$dir/Contents/Resources"

    rm -rf "$dir"
    mkdir -p "$exe_dir" "$res_dir"
    cp "$TARGET/release/$bin" "$exe_dir/$app"
    chmod +x "$exe_dir/$app"
    cp "$ICON" "$res_dir/icon.icns"
    printf 'APPL????' > "$dir/Contents/PkgInfo"

    cat > "$dir/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>zh_CN</string>
    <key>CFBundleDisplayName</key>
    <string>$app</string>
    <key>CFBundleExecutable</key>
    <string>$app</string>
    <key>CFBundleIconFile</key>
    <string>icon.icns</string>
    <key>CFBundleIdentifier</key>
    <string>$bundle_id</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>$app</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>$VERSION</string>
    <key>CFBundleVersion</key>
    <string>$VERSION</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.utilities</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSHumanReadableCopyright</key>
    <string>audio-tools</string>
</dict>
</plist>
PLIST

    plutil -lint "$dir/Contents/Info.plist" >/dev/null
    codesign --force --sign - --timestamp=none "$dir" >/dev/null
    echo "已生成 apps/$app.app"
}

make_app "OmniVoice" "omnivoice" "com.audiotools.omnivoice"
make_app "Qwen3TTS" "qwen3tts" "com.audiotools.qwen3tts"
make_app "IndexTTS2.5" "indextts2" "com.audiotools.indextts2"
make_app "HyMT" "hymt" "com.audiotools.hymt"
