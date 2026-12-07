//! 桌面壳主体：运行环境、任务生命周期、文件对话框、日志与三页分发。

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cpui::{App as CpuiApp, FileDialog, Ui};
use serde_json::{json, Value};

use crate::audio::Player;
use crate::backend::{self, RunningJob, WorkerEvent};
use crate::model::{
    AudioOut, Defaults, JobKind, LogLine, Page, PendingSave, SaveKind, SrtDefaults, SrtOut,
};
use crate::paths::{self, Python};

const DLG_ROOT: &str = "dlg_root";
const DLG_REF: &str = "dlg_ref";
const DLG_TXT: &str = "dlg_txt";
const DLG_SRT_AUDIO: &str = "dlg_srt_audio";
const DLG_SAVE: &str = "dlg_save";

pub(crate) const MAX_LOGS: usize = 600;

pub enum DefaultsState {
    NotStarted,
    Loading,
    Ready(Box<Defaults>),
    Failed(String),
}

pub struct CloneTab {
    pub ref_audio: Option<PathBuf>,
    pub ref_text: String,
    pub text: String,
    pub loaded_txt: Option<PathBuf>,
    pub model: String,
    pub device: String,
    pub language: String,
    pub draw_count: i32,
    pub results: Vec<AudioOut>,
}

impl Default for CloneTab {
    fn default() -> Self {
        Self {
            ref_audio: None,
            ref_text: String::new(),
            text: String::new(),
            loaded_txt: None,
            model: "omnivoice".to_string(),
            device: "auto".to_string(),
            language: "Auto".to_string(),
            draw_count: 2,
            results: Vec::new(),
        }
    }
}

#[derive(Default)]
pub struct TranslateTab {
    pub src: String,
    pub prompt: String,
    pub out: String,
}

pub struct SrtTab {
    pub hotwords: String,
    pub audio: Option<PathBuf>,
    pub asr: String,
    pub device: String,
    pub language: String,
    pub itn: bool,
    pub punctuation: bool,
    pub enum_comma_space: bool,
    pub break_on_comma: bool,
    pub llm_mode: String,
    pub vad_merge_gap: f64,
    pub vad_min_speech: f64,
    pub max_line_width: i32,
    pub max_lines: i32,
    pub min_cue_width: i32,
    pub max_block_seconds: f64,
    pub max_gap_seconds: f64,
    pub min_block_seconds: f64,
    pub result: Option<SrtOut>,
    pub preview: String,
}

impl Default for SrtTab {
    fn default() -> Self {
        let srt = SrtDefaults::default();
        Self {
            hotwords: String::new(),
            audio: None,
            asr: "qwen3_asr".to_string(),
            device: "auto".to_string(),
            language: "Auto".to_string(),
            itn: srt.itn,
            punctuation: srt.punctuation,
            enum_comma_space: srt.enum_comma_space,
            break_on_comma: srt.break_on_comma,
            llm_mode: srt.llm_mode,
            vad_merge_gap: srt.vad_merge_gap,
            vad_min_speech: srt.vad_min_speech,
            max_line_width: srt.max_line_width,
            max_lines: srt.max_lines,
            min_cue_width: srt.min_cue_width,
            max_block_seconds: srt.max_block_seconds,
            max_gap_seconds: srt.max_gap_seconds,
            min_block_seconds: srt.min_block_seconds,
            result: None,
            preview: String::new(),
        }
    }
}

pub struct App {
    pub(crate) support: PathBuf,
    pub(crate) root: Option<PathBuf>,
    pub(crate) python: Option<Python>,
    pub(crate) defaults: DefaultsState,
    pub(crate) defaults_applied: bool,
    pub(crate) page: Page,
    pub(crate) logs: VecDeque<LogLine>,
    pub(crate) job: Option<RunningJob>,
    pub(crate) job_dirs: Vec<PathBuf>,
    pub(crate) clone_tab: CloneTab,
    pub(crate) translate_tab: TranslateTab,
    pub(crate) srt_tab: SrtTab,
    pub(crate) player: Player,
    pub(crate) pending_save: Option<PendingSave>,
    pub(crate) root_error: Option<String>,
}

impl App {
    pub fn new(support: PathBuf) -> Self {
        let _ = fs::create_dir_all(support.join("jobs"));
        cleanup_jobs(&support);

        let root = paths::detect_root(&support);
        let python = root.as_deref().and_then(paths::detect_python);
        let mut app = Self {
            support,
            root,
            python,
            defaults: DefaultsState::NotStarted,
            defaults_applied: false,
            page: Page::Clone,
            logs: VecDeque::new(),
            job: None,
            job_dirs: Vec::new(),
            clone_tab: CloneTab::default(),
            translate_tab: TranslateTab::default(),
            srt_tab: SrtTab::default(),
            player: Player::default(),
            pending_save: None,
            root_error: None,
        };

        app.push_log("INFO", format!("会话开始（{}）", now_hms()));
        match (&app.root, &app.python) {
            (Some(root), Some(python)) => app.push_log(
                "INFO",
                format!(
                    "工程目录：{}；解释器：{}",
                    root.display(),
                    python.describe()
                ),
            ),
            (Some(root), None) => app.push_log(
                "WARN",
                format!(
                    "工程目录：{}；未找到 .venv/bin/python 或 uv",
                    root.display()
                ),
            ),
            _ => app.push_log("WARN", "未找到 audio-tools 工程目录，等待手动选择。"),
        }
        app
    }

    pub(crate) fn defaults_ready(&self) -> bool {
        matches!(self.defaults, DefaultsState::Ready(_))
    }

    pub(crate) fn busy(&self) -> bool {
        self.job.is_some()
    }

    pub(crate) fn job_kind(&self) -> Option<JobKind> {
        self.job.as_ref().map(|job| job.kind)
    }

    pub(crate) fn is_running(&self, kind: JobKind) -> bool {
        self.job_kind() == Some(kind)
    }

    pub(crate) fn push_log(&mut self, level: &str, message: impl Into<String>) {
        if self.logs.len() >= MAX_LOGS {
            self.logs.pop_front();
        }
        let message = message.into();
        self.logs.push_back(LogLine {
            time: now_hms(),
            level: level.to_string(),
            message,
        });
    }

    fn show_toast(&self, ui: &mut Ui, title: &str, message: &str) {
        let short: String = message.chars().take(180).collect();
        ui.toast(title).description(short).danger();
    }

    pub(crate) fn show_error(&mut self, ui: &mut Ui, message: impl Into<String>) {
        let message = message.into();
        self.push_log("ERROR", message.clone());
        self.show_toast(ui, "任务失败", &message);
    }

    // ── 事件 ───────────────────────────────────────────────

    fn pump_events(&mut self, ui: &mut Ui<'_>) {
        let mut events = Vec::new();
        if let Some(job) = &self.job {
            while let Ok(event) = job.rx.try_recv() {
                events.push(event);
            }
        }
        for event in events {
            self.apply_event(ui, event);
        }
    }

    fn apply_event(&mut self, ui: &mut Ui<'_>, event: WorkerEvent) {
        match event {
            WorkerEvent::Log {
                time,
                level,
                message,
            } => {
                if self.logs.len() >= MAX_LOGS {
                    self.logs.pop_front();
                }
                self.logs.push_back(LogLine {
                    time,
                    level,
                    message,
                });
            }
            WorkerEvent::Result(value) => self.apply_result(ui, value),
            WorkerEvent::Done { elapsed } => {
                if let Some(job) = &mut self.job {
                    job.got_done = true;
                }
                let label = self.job_kind().map(JobKind::label).unwrap_or("任务");
                self.push_log("INFO", format!("{label}完成（{elapsed:.1} 秒）"));
            }
            WorkerEvent::Error { message, detail } => {
                if let Some(job) = &mut self.job {
                    job.got_error = true;
                }
                self.push_log("ERROR", message.clone());
                if !detail.is_empty() {
                    for line in detail
                        .lines()
                        .rev()
                        .take(8)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                    {
                        self.push_log("ERROR", format!("  {line}"));
                    }
                }
                self.show_toast(ui, "任务失败", &message);
                if self.job_kind() == Some(JobKind::Defaults) {
                    self.defaults = DefaultsState::Failed(message);
                }
            }
            WorkerEvent::Exited { code, stderr_tail } => {
                self.finish_job(ui, code, stderr_tail);
            }
        }
    }

    fn apply_result(&mut self, ui: &mut Ui<'_>, value: Value) {
        let kind = value.get("kind").and_then(Value::as_str).unwrap_or("");
        match kind {
            "defaults" => {
                let data = value.get("data").cloned().unwrap_or(Value::Null);
                match serde_json::from_value::<Defaults>(data) {
                    Ok(defaults) => self.apply_defaults(defaults),
                    Err(err) => {
                        self.push_log("ERROR", format!("解析运行环境失败: {err}"));
                        self.defaults = DefaultsState::Failed(format!("解析运行环境失败: {err}"));
                    }
                }
            }
            "audio" => {
                let path = value.get("path").and_then(Value::as_str).map(PathBuf::from);
                let duration = value
                    .get("duration_sec")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                if let Some(path) = path {
                    self.clone_tab.results.push(AudioOut {
                        path,
                        duration_sec: duration,
                    });
                }
            }
            "text" => {
                let text = value
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                match self.job_kind() {
                    Some(JobKind::Transcribe) => {
                        if text.trim().is_empty() {
                            self.push_log("WARN", "ASR 转写结果为空（参考音频可能为静音）。");
                        }
                        self.clone_tab.ref_text = text;
                    }
                    Some(JobKind::Translate) => {
                        self.translate_tab.out = text;
                    }
                    _ => {
                        self.push_log("WARN", "收到未预期的文本结果。");
                    }
                }
            }
            "srt" => {
                let path = value.get("path").and_then(Value::as_str).map(PathBuf::from);
                let text = value
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let cues = value.get("cues").and_then(Value::as_u64).unwrap_or(0) as usize;
                let asr_backend = value
                    .get("asr_backend")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let duration_sec = value
                    .get("duration_sec")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                if let Some(path) = path {
                    self.srt_tab.preview = text;
                    self.srt_tab.result = Some(SrtOut {
                        path,
                        cues,
                        asr_backend,
                        duration_sec,
                    });
                }
            }
            "" => {
                self.show_error(ui, "收到缺少 kind 的结果事件");
            }
            other => {
                self.push_log("WARN", format!("未知结果类型: {other}"));
            }
        }
    }

    fn apply_defaults(&mut self, defaults: Defaults) {
        if !self.defaults_applied {
            self.clone_tab.model = defaults.tts_model.clone();
            self.clone_tab.device = "auto".to_string();
            self.clone_tab.language = "Auto".to_string();
            self.clone_tab.draw_count = 2;

            self.srt_tab.asr = defaults.srt_asr.clone();
            self.srt_tab.hotwords = defaults.hotwords.clone();
            self.srt_tab.itn = defaults.srt.itn;
            self.srt_tab.punctuation = defaults.srt.punctuation;
            self.srt_tab.enum_comma_space = defaults.srt.enum_comma_space;
            self.srt_tab.break_on_comma = defaults.srt.break_on_comma;
            self.srt_tab.llm_mode = defaults.srt.llm_mode.clone();
            self.srt_tab.vad_merge_gap = defaults.srt.vad_merge_gap;
            self.srt_tab.vad_min_speech = defaults.srt.vad_min_speech;
            self.srt_tab.max_line_width = defaults.srt.max_line_width;
            self.srt_tab.max_lines = defaults.srt.max_lines;
            self.srt_tab.min_cue_width = defaults.srt.min_cue_width;
            self.srt_tab.max_block_seconds = defaults.srt.max_block_seconds;
            self.srt_tab.max_gap_seconds = defaults.srt.max_gap_seconds;
            self.srt_tab.min_block_seconds = defaults.srt.min_block_seconds;

            self.translate_tab.prompt = defaults.prompt.clone();
            self.defaults_applied = true;
        }

        self.push_log(
            "INFO",
            format!(
                "运行环境就绪：默认模型 {}，引擎{}。",
                defaults.tts_model,
                if defaults.engine_built {
                    "已构建"
                } else {
                    "未构建（首次生成会自动构建）"
                }
            ),
        );
        if self.srt_tab.hotwords.is_empty() {
            self.srt_tab.hotwords = defaults.hotwords.clone();
        }
        self.defaults = DefaultsState::Ready(Box::new(defaults));
    }

    fn finish_job(&mut self, ui: &mut Ui<'_>, code: Option<i32>, stderr_tail: String) {
        let Some(job) = self.job.take() else { return };
        let canceled = job.cancel_requested;
        let kind = job.kind;
        let got_done = job.got_done;
        let got_error = job.got_error;

        if canceled {
            self.push_log("INFO", format!("{}已取消。", kind.label()));
        } else if !got_done {
            if got_error {
                if let Some(code) = code {
                    self.push_log("INFO", format!("{}结束（退出码 {code}）。", kind.label()));
                }
            } else {
                let tail = stderr_tail
                    .lines()
                    .rev()
                    .find(|line| !line.trim().is_empty())
                    .unwrap_or("")
                    .to_string();
                let mut message = format!(
                    "{}异常退出（退出码 {}）。",
                    kind.label(),
                    code.map(|c| c.to_string())
                        .unwrap_or_else(|| "无".to_string())
                );
                if !tail.is_empty() {
                    message.push_str(&format!(" {tail}"));
                }
                self.push_log("ERROR", message.clone());
                if kind == JobKind::Defaults {
                    self.defaults = DefaultsState::Failed(message);
                } else {
                    self.show_toast(ui, "任务失败", &message);
                }
            }
        } else {
            if let Some(code) = code {
                if code != 0 {
                    self.push_log("WARN", format!("{}结束时退出码为 {code}。", kind.label()));
                }
            }
            if kind == JobKind::Defaults && !self.defaults_ready() {
                self.defaults = DefaultsState::Failed("默认值读取完成但没有数据。".to_string());
            }
        }
    }

    fn maybe_start_defaults(&mut self, ui: &mut Ui<'_>) {
        if !matches!(self.defaults, DefaultsState::NotStarted) {
            return;
        }
        let (Some(_), Some(_)) = (&self.root, &self.python) else {
            let hint = if self.root.is_none() {
                "未找到 audio-tools 工程目录。".to_string()
            } else {
                "未找到可用的 Python（.venv/bin/python 或 uv）。".to_string()
            };
            self.defaults = DefaultsState::Failed(hint);
            return;
        };
        self.defaults = DefaultsState::Loading;
        if let Err(err) = self.start_job(
            ui,
            JobKind::Defaults,
            json!({"protocol": 1, "op": "defaults"}),
            "读取运行环境",
        ) {
            self.defaults = DefaultsState::Failed(err);
        }
    }

    // ── 任务 ───────────────────────────────────────────────

    fn start_job(
        &mut self,
        ui: &mut Ui<'_>,
        kind: JobKind,
        request: Value,
        label: &str,
    ) -> Result<(), String> {
        if self.job.is_some() {
            return Err("已有任务在运行，请稍候。".to_string());
        }
        let root = self.root.clone().ok_or("未配置 audio-tools 工程目录")?;
        let python = self.python.clone().ok_or("未找到 Python 解释器")?;
        let dir = self.new_job_dir();
        fs::create_dir_all(&dir)
            .map_err(|err| format!("创建任务目录失败（{}）: {err}", dir.display()))?;

        let mut request = request;
        if request.get("out_dir").is_some() {
            request["out_dir"] = json!(dir.to_string_lossy());
        }

        let waker = ui.waker();
        match backend::spawn(kind, &request, &root, &python, waker) {
            Ok(job) => {
                self.job = Some(job);
                self.job_dirs.push(dir);
                self.push_log("INFO", format!("任务开始：{label}"));
                Ok(())
            }
            Err(err) => {
                let _ = fs::remove_dir_all(&dir);
                Err(err)
            }
        }
    }

    pub(crate) fn start_transcribe(&mut self, ui: &mut Ui<'_>) -> Result<(), String> {
        let Some(ref_audio) = self.clone_tab.ref_audio.clone() else {
            return Err("请先选择参考音频".to_string());
        };
        let request = json!({
            "protocol": 1,
            "op": "transcribe",
            "params": {
                "ref_audio": ref_audio.to_string_lossy(),
                "device": self.clone_tab.device,
            }
        });
        self.start_job(ui, JobKind::Transcribe, request, "参考音频 ASR")
    }

    pub(crate) fn start_clone(&mut self, ui: &mut Ui<'_>) -> Result<(), String> {
        let Some(ref_audio) = self.clone_tab.ref_audio.clone() else {
            return Err("请先选择参考音频".to_string());
        };
        if self.clone_tab.text.trim().is_empty() {
            return Err("请先输入待合成文本".to_string());
        }
        let out_name = ref_audio
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .filter(|stem| !stem.is_empty())
            .unwrap_or_else(|| "audio".to_string());
        let request = json!({
            "protocol": 1,
            "op": "clone",
            "params": {
                "text": self.clone_tab.text,
                "ref_audio": ref_audio.to_string_lossy(),
                "ref_text": self.clone_tab.ref_text,
                "tts_model": self.clone_tab.model,
                "device": self.clone_tab.device,
                "language": self.clone_tab.language,
                "draw_count": self.clone_tab.draw_count,
            },
            "out_dir": "",
            "out_name": out_name,
        });
        self.start_job(ui, JobKind::Clone, request, "语音克隆")
    }

    pub(crate) fn start_translate(&mut self, ui: &mut Ui<'_>) -> Result<(), String> {
        if self.translate_tab.src.trim().is_empty() {
            return Err("请先输入普通话文案".to_string());
        }
        let request = json!({
            "protocol": 1,
            "op": "translate",
            "params": {
                "text": self.translate_tab.src,
                "prompt": self.translate_tab.prompt,
            }
        });
        self.start_job(ui, JobKind::Translate, request, "粤语翻译")
    }

    pub(crate) fn start_srt(&mut self, ui: &mut Ui<'_>) -> Result<(), String> {
        let Some(audio) = self.srt_tab.audio.clone() else {
            return Err("请先选择音频文件".to_string());
        };
        let out_name = audio
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .filter(|stem| !stem.is_empty())
            .unwrap_or_else(|| "audio".to_string());
        let request = json!({
            "protocol": 1,
            "op": "srt",
            "params": {
                "audio": audio.to_string_lossy(),
                "asr_backend": self.srt_tab.asr,
                "device": self.srt_tab.device,
                "language": self.srt_tab.language,
                "hotwords": self.srt_tab.hotwords,
                "itn": self.srt_tab.itn,
                "punctuation": self.srt_tab.punctuation,
                "enum_comma_space": self.srt_tab.enum_comma_space,
                "break_on_comma": self.srt_tab.break_on_comma,
                "llm_mode": self.srt_tab.llm_mode,
                "vad_merge_gap": self.srt_tab.vad_merge_gap,
                "vad_min_speech": self.srt_tab.vad_min_speech,
                "max_line_width": self.srt_tab.max_line_width,
                "max_lines": self.srt_tab.max_lines,
                "min_cue_width": self.srt_tab.min_cue_width,
                "max_block_seconds": self.srt_tab.max_block_seconds,
                "max_gap_seconds": self.srt_tab.max_gap_seconds,
                "min_block_seconds": self.srt_tab.min_block_seconds,
            },
            "out_dir": "",
            "out_name": out_name,
        });
        self.start_job(ui, JobKind::Srt, request, "SRT 字幕")
    }

    pub(crate) fn cancel_job(&mut self) {
        let Some(job) = &mut self.job else { return };
        if job.cancel_requested {
            return;
        }
        job.cancel();
        let label = job.kind.label();
        self.push_log("WARN", format!("正在取消{label}…"));
    }

    fn new_job_dir(&self) -> PathBuf {
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        self.support
            .join("jobs")
            .join(format!("{millis}-{}", process::id()))
    }

    // ── 文件对话框与拖放 ───────────────────────────────────

    fn handle_dialogs(&mut self, ui: &mut Ui<'_>) {
        if let Some(paths) = ui.file_dialog_result(DLG_ROOT) {
            if let Some(path) = paths.first().cloned() {
                self.try_set_root(path);
            }
        }
        if let Some(paths) = ui.file_dialog_result(DLG_REF) {
            if let Some(path) = paths.first().cloned() {
                self.set_ref_audio(ui, path);
            }
        }
        if let Some(paths) = ui.file_dialog_result(DLG_TXT) {
            if let Some(path) = paths.first().cloned() {
                self.load_txt(path);
            }
        }
        if let Some(paths) = ui.file_dialog_result(DLG_SRT_AUDIO) {
            if let Some(path) = paths.first().cloned() {
                self.set_srt_audio(path);
            }
        }
        if let Some(paths) = ui.file_dialog_result(DLG_SAVE) {
            if let Some(path) = paths.first().cloned() {
                self.finish_save(path);
            }
        }
    }

    fn handle_dropped(&mut self, ui: &mut Ui<'_>) {
        let dropped: Vec<PathBuf> = ui.dropped_files().to_vec();
        for path in dropped {
            let ext = path
                .extension()
                .map(|ext| ext.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if ext == "txt" {
                if self.page == Page::Clone {
                    self.load_txt(path);
                }
                continue;
            }
            if ext != "wav" {
                continue;
            }
            match self.page {
                Page::Srt => self.set_srt_audio(path),
                Page::Clone => {
                    self.set_ref_audio(ui, path);
                    break;
                }
                Page::Translate => {}
            }
        }
    }

    fn try_set_root(&mut self, path: PathBuf) {
        if !paths::is_project_root(&path) {
            self.root_error = Some(format!(
                "{} 不是 audio-tools 工程目录（缺少 desktop_backend.py 或 src/config.py）。",
                path.display()
            ));
            self.push_log("ERROR", self.root_error.clone().unwrap_or_default());
            return;
        }
        let python = paths::detect_python(&path);
        if python.is_none() {
            self.root_error = Some(format!(
                "{} 下没有 .venv/bin/python，也没有找到 uv。请先在该目录执行 uv sync。",
                path.display()
            ));
            self.push_log("ERROR", self.root_error.clone().unwrap_or_default());
        } else {
            self.root_error = None;
        }
        self.root = Some(path.clone());
        self.python = python;
        paths::write_config(
            &self.support,
            &paths::AppConfig {
                root: Some(path.to_string_lossy().to_string()),
            },
        );
        self.defaults = DefaultsState::NotStarted;
        self.defaults_applied = false;
        self.push_log("INFO", format!("使用工程目录：{}", path.display()));
    }

    fn set_ref_audio(&mut self, ui: &mut Ui<'_>, path: PathBuf) {
        self.clone_tab.ref_audio = Some(path.clone());
        self.clone_tab.ref_text.clear();
        self.push_log("INFO", format!("参考音频：{}", path.display()));
        if self.defaults_ready() && !self.busy() {
            if let Err(err) = self.start_transcribe(ui) {
                self.show_error(ui, err);
            }
        } else if self.busy() {
            self.push_log("WARN", "当前有任务在运行，暂不自动转写；生成时会自动 ASR。");
        }
    }

    fn set_srt_audio(&mut self, path: PathBuf) {
        self.srt_tab.audio = Some(path.clone());
        self.srt_tab.result = None;
        self.srt_tab.preview.clear();
        self.push_log("INFO", format!("字幕音频：{}", path.display()));
    }

    fn load_txt(&mut self, path: PathBuf) {
        match fs::metadata(&path) {
            Ok(meta) if meta.len() > 4 * 1024 * 1024 => {
                self.show_error_direct("文本文件超过 4 MB，未读取。");
            }
            _ => match fs::read_to_string(&path) {
                Ok(content) => {
                    self.clone_tab.text = content;
                    self.clone_tab.loaded_txt = Some(path.clone());
                    self.push_log(
                        "INFO",
                        format!(
                            "已读入文本文件 {}（{} 字符）",
                            path.file_name()
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_default(),
                            self.clone_tab.text.chars().count()
                        ),
                    );
                }
                Err(err) => {
                    self.show_error_direct(format!("读取文本失败（{}）: {err}", path.display()))
                }
            },
        }
    }

    fn show_error_direct(&mut self, message: impl Into<String>) {
        self.push_log("ERROR", message);
    }

    pub(crate) fn open_save(
        &mut self,
        ui: &mut Ui<'_>,
        src: PathBuf,
        default_name: String,
        kind: SaveKind,
    ) {
        self.pending_save = Some(PendingSave { src, kind });
        let dialog = FileDialog::save_file().file_name(default_name);
        ui.show_file_dialog(DLG_SAVE, dialog);
    }

    fn finish_save(&mut self, mut dest: PathBuf) {
        let Some(save) = self.pending_save.take() else {
            return;
        };
        if dest.extension().is_none() {
            dest.set_extension(match save.kind {
                SaveKind::Audio => "wav",
                SaveKind::Srt => "srt",
            });
        }
        match fs::copy(&save.src, &dest) {
            Ok(bytes) => {
                self.push_log(
                    "INFO",
                    format!("已保存 {}（{} 字节）", dest.display(), bytes),
                );
            }
            Err(err) => self.push_log("ERROR", format!("保存失败（{}）: {err}", dest.display())),
        }
    }

    pub(crate) fn models(&self) -> Vec<String> {
        match &self.defaults {
            DefaultsState::Ready(defaults) => defaults.models_or_default(),
            _ => Defaults::default().models_or_default(),
        }
    }

    pub(crate) fn devices(&self) -> Vec<String> {
        match &self.defaults {
            DefaultsState::Ready(defaults) => defaults.devices_or_default(),
            _ => Defaults::default().devices_or_default(),
        }
    }

    pub(crate) fn languages(&self) -> Vec<String> {
        match &self.defaults {
            DefaultsState::Ready(defaults) => defaults.languages_or_default(),
            _ => Defaults::default().languages_or_default(),
        }
    }

    pub(crate) fn srt_backends(&self) -> Vec<String> {
        match &self.defaults {
            DefaultsState::Ready(defaults) => defaults.srt_backends_or_default(),
            _ => Defaults::default().srt_backends_or_default(),
        }
    }

    // ── 绘制 ───────────────────────────────────────────────

    fn draw(&mut self, ui: &mut Ui<'_>) {
        ui.column().p(16).gap(10).fill().children(|ui| {
            ui.heading("audio-tools made by David");
            ui.text("参考音频 + 文本 → 语音克隆；音频 → SRT 字幕。各页设置在其底部「模型与运行设置」中。")
                .muted();

            if !self.defaults_ready() {
                self.draw_setup(ui);
                return;
            }

            self.draw_status(ui);
            ui.text("终端日志 Terminal（自本次打开起；最新在底部）")
                .font_medium();
            self.draw_terminal(ui);

            let pages = [
                (Page::Clone, "语音克隆 VoiceClone"),
                (Page::Translate, "粤语翻译 Translate"),
                (Page::Srt, "SRT 字幕生成 SRT Subtitles"),
            ];
            ui.tabs(&mut self.page, &pages).line();
            ui.scroll().fill().children(|ui| {
                ui.column().pb(24).children(|ui| {
                    match self.page {
                        Page::Clone => crate::page_clone::clone_page(self, ui),
                        Page::Translate => crate::page_translate::translate_page(self, ui),
                        Page::Srt => crate::page_srt::srt_page(self, ui),
                    }
                });
            });
        });
    }

    fn draw_status(&mut self, ui: &mut Ui<'_>) {
        let Some(job) = &self.job else { return };
        let label = job.kind.label().to_string();
        let elapsed = job.elapsed();
        let cancel = job.cancel_requested;
        let mut do_cancel = false;
        ui.row().gap(8).items_center().children(|ui| {
            ui.spinner();
            ui.text(format!("{label} 进行中（{elapsed:.0} 秒）"));
            if cancel {
                ui.text("取消中…").muted();
            } else if ui.button("取消").small().clicked() {
                do_cancel = true;
            }
        });
        if do_cancel {
            self.cancel_job();
        }
        ui.request_repaint_after(Duration::from_secs(1));
    }

    fn draw_terminal(&self, ui: &mut Ui<'_>) {
        let logs = &self.logs;
        ui.list(logs.len())
            .h(100)
            .row_height(16)
            .stick_to_end()
            .show(|ui, row| {
                let line = &logs[row];
                let color = match line.level.as_str() {
                    "ERROR" => ui.theme().danger,
                    "WARN" => ui.theme().warning,
                    _ => ui.theme().muted_foreground,
                };
                ui.text(format!("{} {:<7} {}", line.time, line.level, line.message))
                    .mono()
                    .text_sm()
                    .text_color(color);
            });
    }

    fn draw_setup(&mut self, ui: &mut Ui<'_>) {
        let busy = self.busy();
        ui.column().gap(10).children(|ui| {
            match &self.defaults {
                DefaultsState::Loading => {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.spinner();
                        ui.text("正在读取运行环境…");
                    });
                }
                DefaultsState::Failed(message) => {
                    ui.alert(message).danger().title("运行环境未就绪");
                }
                _ => {}
            }

            if let Some(err) = &self.root_error {
                ui.alert(err).danger().title("目录不可用");
            }

            ui.text("AudioTools 需要一个 audio-tools 仓库目录（其中包含 desktop_backend.py 与 src/），以及该仓库的 .venv 或 uv。")
                .muted();
            match &self.root {
                Some(root) => {
                    ui.text(format!("工程目录：{}", root.display()));
                }
                None => {
                    ui.text("工程目录：未选择").muted();
                }
            }
            match &self.python {
                Some(python) => {
                    ui.text(format!("解释器：{}", python.describe()));
                }
                None => {
                    ui.text("解释器：未找到").muted();
                }
            }

            ui.row().gap(8).children(|ui| {
                if ui.button("选择 audio-tools 目录…")
                    .primary()
                    .disabled(busy)
                    .clicked()
                {
                    ui.show_file_dialog(DLG_ROOT, FileDialog::open_folder());
                }
                if ui.button("重新检测").disabled(busy).clicked() {
                    self.root = paths::detect_root(&self.support);
                    self.python = self.root.as_deref().and_then(paths::detect_python);
                    self.defaults = DefaultsState::NotStarted;
                    self.defaults_applied = false;
                    self.root_error = None;
                    self.push_log("INFO", "重新检测运行环境。");
                }
            });

            if !self.logs.is_empty() {
                ui.text("最近日志").muted();
                self.draw_terminal(ui);
            }
        });
    }

    fn open_ref_dialog(&self, ui: &mut Ui<'_>) {
        ui.show_file_dialog(
            DLG_REF,
            FileDialog::open_file()
                .title("选择参考音频")
                .filter("WAV 音频", &["wav"]),
        );
    }

    pub(crate) fn open_ref_dialog_public(&self, ui: &mut Ui<'_>) {
        self.open_ref_dialog(ui);
    }

    pub(crate) fn open_txt_dialog(&self, ui: &mut Ui<'_>) {
        ui.show_file_dialog(
            DLG_TXT,
            FileDialog::open_file()
                .title("选择文本文件")
                .filter("文本", &["txt"]),
        );
    }

    pub(crate) fn open_srt_audio_dialog(&self, ui: &mut Ui<'_>) {
        ui.show_file_dialog(
            DLG_SRT_AUDIO,
            FileDialog::open_file()
                .title("选择音频")
                .filter("WAV 音频", &["wav"]),
        );
    }
}

impl Drop for App {
    fn drop(&mut self) {
        if let Some(job) = &mut self.job {
            job.cancel();
        }
        self.player.stop();
        for dir in &self.job_dirs {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

impl CpuiApp for App {
    fn ui(&mut self, ui: &mut Ui<'_>) {
        self.pump_events(ui);
        self.handle_dialogs(ui);
        self.handle_dropped(ui);
        self.maybe_start_defaults(ui);
        if self.player.is_playing() {
            if self.player.poll() {
                self.push_log("INFO", "播放结束。");
            }
            ui.request_repaint_after(Duration::from_millis(250));
        }
        self.draw(ui);
    }
}

// ── 小工具 ─────────────────────────────────────────────────

fn cleanup_jobs(support: &Path) {
    let jobs = support.join("jobs");
    let _ = fs::remove_dir_all(&jobs);
    let _ = fs::create_dir_all(&jobs);
}

fn now_hms() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::localtime_r(&seconds, &mut tm);
    }
    format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
}
