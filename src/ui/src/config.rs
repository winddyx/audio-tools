//! 应用身份与 `config/apps/*.json` 的读取。

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::{json, Map, Value};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AppKind {
    OmniVoice,
    Qwen3Tts,
    IndexTts2,
    HyMt,
}

impl AppKind {
    pub fn id(self) -> &'static str {
        match self {
            AppKind::OmniVoice => "omnivoice",
            AppKind::Qwen3Tts => "qwen3tts",
            AppKind::IndexTts2 => "indextts2",
            AppKind::HyMt => "hymt",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            AppKind::OmniVoice => "OmniVoice",
            AppKind::Qwen3Tts => "Qwen3TTS",
            AppKind::IndexTts2 => "IndexTTS2.5",
            AppKind::HyMt => "HyMT",
        }
    }

    pub fn config_relative(self) -> String {
        format!("config/apps/{}.json", self.id())
    }
}

#[derive(Clone, Debug, Deserialize, Default)]
pub struct ModelInfo {
    #[serde(default)]
    pub label: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ParamSpec {
    pub key: String,
    pub label: String,
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default)]
    pub min: f64,
    #[serde(default)]
    pub max: f64,
    #[serde(default = "default_step")]
    pub step: f64,
    #[serde(default)]
    pub decimals: u32,
    #[serde(default, rename = "default")]
    pub default_value: f64,
    #[serde(default)]
    pub hint: String,
}

fn default_kind() -> String {
    "float".to_string()
}

fn default_step() -> f64 {
    1.0
}

impl ParamSpec {
    pub fn integer(&self) -> bool {
        self.kind == "int"
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct AppConfig {
    pub title: String,
    #[serde(default)]
    pub subtitle: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub model: ModelInfo,
    #[serde(default)]
    pub languages: Vec<String>,
    #[serde(default)]
    pub devices: Vec<String>,
    #[serde(default = "default_draw")]
    pub draw_count: i32,
    #[serde(default)]
    pub prompt_file: Option<String>,
    #[serde(default)]
    pub parameters: Vec<ParamSpec>,
}

fn default_draw() -> i32 {
    1
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            title: String::new(),
            subtitle: String::new(),
            kind: String::new(),
            description: String::new(),
            model: ModelInfo::default(),
            languages: Vec::new(),
            devices: Vec::new(),
            draw_count: 1,
            prompt_file: None,
            parameters: Vec::new(),
        }
    }
}

impl AppConfig {
    pub fn is_translate(&self) -> bool {
        self.kind == "translate"
    }

    pub fn default_values(&self) -> BTreeMap<String, f64> {
        self.parameters
            .iter()
            .map(|spec| (spec.key.clone(), spec.default_value))
            .collect()
    }

    pub fn inference_json(&self, values: &BTreeMap<String, f64>) -> Value {
        let mut map = Map::new();
        for spec in &self.parameters {
            let Some(value) = values.get(&spec.key) else {
                continue;
            };
            if spec.integer() {
                map.insert(spec.key.clone(), json!(value.round() as i64));
            } else {
                map.insert(spec.key.clone(), json!(value));
            }
        }
        Value::Object(map)
    }
}

/// 从工程根读取当前应用的配置。
pub fn load(root: &Path, kind: AppKind) -> Result<AppConfig, String> {
    let path = root.join(kind.config_relative());
    let text =
        fs::read_to_string(&path).map_err(|err| format!("读取 {} 失败: {err}", path.display()))?;
    let config: AppConfig = serde_json::from_str(&text)
        .map_err(|err| format!("解析 {} 失败: {err}", path.display()))?;
    if config.title.trim().is_empty() {
        return Err(format!("{} 缺少 title", path.display()));
    }
    Ok(config)
}

/// 读取配置里声明的提示词文件；缺失时返回空串（由核心模块用内置兜底）。
pub fn read_prompt(root: &Path, config: &AppConfig) -> String {
    let Some(relative) = &config.prompt_file else {
        return String::new();
    };
    fs::read_to_string(root.join(relative)).unwrap_or_default()
}
