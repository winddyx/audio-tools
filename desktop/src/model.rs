//! 协议与界面共用的数据类型。

use std::path::PathBuf;

use serde::Deserialize;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Clone,
    Translate,
    Srt,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum JobKind {
    Defaults,
    Transcribe,
    Clone,
    Translate,
    Srt,
}

impl JobKind {
    pub fn label(self) -> &'static str {
        match self {
            JobKind::Defaults => "读取运行环境",
            JobKind::Transcribe => "参考音频 ASR",
            JobKind::Clone => "语音克隆",
            JobKind::Translate => "粤语翻译",
            JobKind::Srt => "SRT 字幕",
        }
    }
}

#[derive(Clone, Debug)]
pub struct LogLine {
    pub time: String,
    pub level: String,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct AudioOut {
    pub path: PathBuf,
    pub duration_sec: f64,
}

#[derive(Clone, Debug)]
pub struct SrtOut {
    pub path: PathBuf,
    pub cues: usize,
    pub asr_backend: String,
    pub duration_sec: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct SrtDefaults {
    pub vad_merge_gap: f64,
    pub vad_min_speech: f64,
    pub itn: bool,
    pub punctuation: bool,
    pub enum_comma_space: bool,
    pub break_on_comma: bool,
    pub llm_mode: String,
    pub max_line_width: i32,
    pub max_lines: i32,
    pub min_cue_width: i32,
    pub max_block_seconds: f64,
    pub max_gap_seconds: f64,
    pub min_block_seconds: f64,
}

impl Default for SrtDefaults {
    fn default() -> Self {
        Self {
            vad_merge_gap: 0.5,
            vad_min_speech: 0.3,
            itn: true,
            punctuation: false,
            enum_comma_space: true,
            break_on_comma: true,
            llm_mode: "off".to_string(),
            max_line_width: 64,
            max_lines: 1,
            min_cue_width: 8,
            max_block_seconds: 6.0,
            max_gap_seconds: 1.0,
            min_block_seconds: 0.8,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Defaults {
    pub models: Vec<String>,
    pub devices: Vec<String>,
    pub languages: Vec<String>,
    pub srt_backends: Vec<String>,
    pub tts_model: String,
    pub srt_asr: String,
    pub hotwords: String,
    pub prompt: String,
    pub project_root: String,
    pub python: String,
    pub engine_built: bool,
    pub srt: SrtDefaults,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            models: Vec::new(),
            devices: Vec::new(),
            languages: Vec::new(),
            srt_backends: Vec::new(),
            tts_model: "omnivoice".to_string(),
            srt_asr: "qwen3_asr".to_string(),
            hotwords: String::new(),
            prompt: String::new(),
            project_root: String::new(),
            python: String::new(),
            engine_built: false,
            srt: SrtDefaults::default(),
        }
    }
}

impl Defaults {
    pub fn models_or_default(&self) -> Vec<String> {
        if self.models.is_empty() {
            [
                "omnivoice",
                "indextts2",
                "fireredtts3",
                "cosyvoice3",
                "moss_tts_local",
                "qwen3_tts",
                "fish_audio",
                "auk",
                "auk_flash",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect()
        } else {
            self.models.clone()
        }
    }

    pub fn devices_or_default(&self) -> Vec<String> {
        if self.devices.is_empty() {
            ["auto", "cuda", "mps", "cpu", "xpu"]
                .iter()
                .map(|s| s.to_string())
                .collect()
        } else {
            self.devices.clone()
        }
    }

    pub fn languages_or_default(&self) -> Vec<String> {
        if self.languages.is_empty() {
            ["Auto", "zh", "en", "yue", "ja", "ko"]
                .iter()
                .map(|s| s.to_string())
                .collect()
        } else {
            self.languages.clone()
        }
    }

    pub fn srt_backends_or_default(&self) -> Vec<String> {
        if self.srt_backends.is_empty() {
            ["qwen3_asr", "sensevoice"]
                .iter()
                .map(|s| s.to_string())
                .collect()
        } else {
            self.srt_backends.clone()
        }
    }
}

/// 保存对话框里待写入的来源。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SaveKind {
    Audio,
    Srt,
}

#[derive(Clone, Debug)]
pub struct PendingSave {
    pub src: PathBuf,
    pub kind: SaveKind,
}
