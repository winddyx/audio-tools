"""
IndexTTS-2.5 模型核心（audiocpp `--family index_tts2`）

IndexTTS-2.5（IndexTeam/bilibili）多语言零样本 TTS：在 audio.cpp 中作为
`index_tts2` 族的 variant 2.5 实现（model config version 字段区分），
语音克隆走 `--task clon --voice-ref`。权重为 audio.cpp 专用 GGUF 包
（audio-cpp/audio.cpp-gguf，index-tts2_5-q8_0/f16/orig）。模型文件只在 HF
默认缓存（~/.cache/huggingface/hub）：缺失时自动经 HF 下载并在缓存内生成
引擎可用的 .gguf 别名（见 hf._ensure_gguf_file）；项目 models/ 仅支持手工放置。

只做语音克隆（ref_audio 必填；参考文本转写省略时由 SenseVoice 提供）。
"""

from __future__ import annotations

import logging
import os
import tempfile

from .audiocpp import (
    AudioResult,
    _backend_flag,
    _chunk_flags,
    _ensure_binary,
    ensure_tmp_dir,
    run_cli,
)
from .config import (
    Config,
    GEN_SEED,
    INDEXTTS_TEMPERATURE,
    INDEXTTS_TOP_K,
    INDEXTTS_TOP_P,
    MODEL_FILE,
    MODEL_LOCAL,
    MODEL_REPO,
    TMP_DIR,
)
from .hf import _ensure_gguf_file

# 模型族名（audiocpp --family 取值；2.0/2.5 共用 index_tts2，由模型 config 区分）
FAMILY = "index_tts2"

# 权重：项目 models/ 仅支持手工放置；默认放 HF 缓存（引擎须真实 .gguf 路径）
GGUF_LOCAL = MODEL_LOCAL
GGUF_HF_REPO = MODEL_REPO
GGUF_HF_FILE = MODEL_FILE

# 仅支持 zh / en（IndexTTS2.5 默认语言集）
_SUPPORTED_LANGS = {"", "zh", "en"}

# 生成参数 → audiocpp CLI 参数映射（config 顶部常量；空值 = 不传 = 引擎默认）
# IndexTTS-2.5 的 gpt 层采样参数（引擎默认 top_k=30 / top_p=0.8 / temperature=0.8）
_OPT_MAP = {
    "top_k": ("--top-k", INDEXTTS_TOP_K),                    # int
    "top_p": ("--top-p", INDEXTTS_TOP_P),                    # float
    "temperature": ("--temperature", INDEXTTS_TEMPERATURE),  # float
    "seed": ("--seed", GEN_SEED),                            # int; -1 = 不传
}


def _gen_flags(kwargs: dict) -> list[str]:
    """把生成参数拼成 CLI flag 列表（kwargs 优先，缺省用 app 配置）。

    0/空/-1 = 引擎默认，不发对应 flag。
    """
    flags: list[str] = []
    for k, (flag, default) in _OPT_MAP.items():
        v = kwargs.pop(k, None)
        if v is None:
            v = default
        if v is None or v == "":
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if k == "seed" and int(v) < 0:
                continue            # -1 = 随机
            if k == "top_k" and int(v) <= 0:
                continue            # 0 = 引擎默认
        flags += [flag, str(v)]
    return flags


def _ensure_model(logger: logging.Logger) -> str:
    """定位 IndexTTS2.5 GGUF：手工放置的本地文件优先，否则经 HF 下载。

    audio.cpp 按真实文件扩展名识别 GGUF，HF 缓存 blob/软链路径不能直接用，
    _ensure_gguf_file 会在 HF 默认缓存仓库目录内生成带 .gguf 的硬链接别名并
    返回。模型不落工程目录（GGUF_LOCAL 仅支持用户手工放置）。
    """
    if os.path.isfile(GGUF_LOCAL):
        return GGUF_LOCAL
    return _ensure_gguf_file(GGUF_HF_REPO, GGUF_HF_FILE, logger)


def generate(cfg: Config, logger: logging.Logger, **kwargs) -> AudioResult:
    """IndexTTS-2.5 语音克隆：ref_audio（+ref_text 可选）→ 音频。

    kwargs 支持：text / language（zh|en）/ ref_audio / ref_text（可选）。
    生成参数 top_k / top_p / temperature / seed 由调用方 kwargs 覆盖，
    缺省用 config/apps/indextts2.json（空值 = 引擎默认）。输出采样率
    22.05 kHz（以产出 wav 实际为准）。
    """
    text = kwargs.pop("text", "")
    language = kwargs.pop("language", None)
    ref_audio = kwargs.pop("ref_audio", None)
    ref_text = kwargs.pop("ref_text", None)
    if not ref_audio:
        raise ValueError("IndexTTS-2.5 语音克隆需要 ref_audio")
    ref_audio = os.path.abspath(ref_audio)
    if language and str(language).lower() not in _SUPPORTED_LANGS:
        logger.info("IndexTTS-2.5 仅支持 zh/en，忽略语言 %s", language)
        language = ""

    binary = _ensure_binary(logger)
    model = _ensure_model(logger)
    ensure_tmp_dir()

    fd, out_wav = tempfile.mkstemp(suffix=".wav", prefix="indextts-", dir=TMP_DIR)
    os.close(fd)
    try:
        cmd = [binary, "--task", "clon", "--family", FAMILY,
               "--model", model, "--backend", _backend_flag(cfg.device),
               "--text", text, "--voice-ref", ref_audio, "--out", out_wav]
        # 长文本分块（config.TEXT_CHUNK_SIZE/MODE，自动选 endline/default）
        cmd += _chunk_flags(text)
        if language:
            cmd += ["--language", str(language)]
        # 生成参数：kwargs 优先，其次 app 配置（0/空/-1 = 引擎默认，不发 flag）
        cmd += _gen_flags(kwargs)
        if kwargs:
            logger.info("IndexTTS-2.5 不支持以下生成参数，已忽略: %s",
                        ", ".join(sorted(str(k) for k in kwargs)))
        run_cli(cmd, cfg.device, logger)
        if not os.path.isfile(out_wav) or os.path.getsize(out_wav) == 0:
            raise RuntimeError("IndexTTS-2.5 未产出 WAV 文件")
        import soundfile as sf
        data, sr = sf.read(out_wav, dtype="float32", always_2d=False)
        return AudioResult(audio=data, sampling_rate=sr)
    finally:
        if os.path.exists(out_wav):
            try:
                os.remove(out_wav)
            except OSError:
                pass
