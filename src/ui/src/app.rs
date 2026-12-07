//! 四个应用共用的扁平界面：输入、结果、日志与底部展开的推理配置。

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cpui::{App as CpuiApp, FileDialog, Ui};
use serde_json::{json, Value};

use crate::audio::Player;
use crate::backend::{self, RunningJob, WorkerEvent};
use crate::config::{self, AppConfig, AppKind, ParamSpec};
use crate::model::{AudioOut, JobKind, LogLine, PendingSave};
use crate::paths::{self, Python};

const DLG_ROOT: &str = "dlg_root";
const DLG_REF: &str = "dlg_ref";
const DLG_TXT: &str = "dlg_txt";
const DLG_SAVE: &str = "dlg_save";

pub(crate) const MAX_LOGS: usize = 500;

/// 自动适配内容高度时的窗口上限，超出的部分仍由滚动区承载。
const MAX_AUTO_HEIGHT: f32 = 1200.0;

pub struct CloneState {
    pub ref_audio: Option<PathBuf>,
    pub ref_text: String,
    pub text: String,
    pub loaded_txt: Option<PathBuf>,
    pub device: String,
    pub language: String,
    pub draw_count: i32,
    pub values: BTreeMap<String, f64>,
    pub results: Vec<AudioOut>,
}

impl CloneState {
    fn new(config: &AppConfig) -> Self {
        Self {
            ref_audio: None,
            ref_text: String::new(),
            text: String::new(),
            loaded_txt: None,
            device: "auto".to_string(),
            language: "Auto".to_string(),
            draw_count: config.draw_count.max(1),
            values: config.default_values(),
            results: Vec::new(),
        }
    }
}

pub struct TranslateState {
    pub src: String,
    pub out: String,
    pub prompt: String,
    pub device: String,
    pub values: BTreeMap<String, f64>,
}

impl TranslateState {
    fn new(config: &AppConfig, prompt: String) -> Self {
        Self {
            src: String::new(),
            out: String::new(),
            prompt,
            device: "auto".to_string(),
            values: config.default_values(),
        }
    }
}

pub struct App {
    kind: AppKind,
    support: PathBuf,
    root: Option<PathBuf>,
    python: Option<Python>,
    config: Option<AppConfig>,
    config_error: Option<String>,
    root_error: Option<String>,
    clone: CloneState,
    translate: TranslateState,
    logs: VecDeque<LogLine>,
    job: Option<RunningJob>,
    job_dirs: Vec<PathBuf>,
    player: Player,
    pending_save: Option<PendingSave>,
    height_fitted: bool,
}

impl App {
    pub fn new(kind: AppKind) -> Self {
        let support = paths::support_dir(kind.id());
        let _ = fs::create_dir_all(support.join("jobs"));
        cleanup_jobs(&support);

        let root = paths::detect_root(&support);
        let python = root.as_deref().and_then(paths::detect_python);
        let mut app = Self {
            kind,
            support,
            root,
            python,
            config: None,
            config_error: None,
            root_error: None,
            clone: CloneState::new(&AppConfig::default()),
            translate: TranslateState::new(&AppConfig::default(), String::new()),
            logs: VecDeque::new(),
            job: None,
            job_dirs: Vec::new(),
            player: Player::default(),
            pending_save: None,
            height_fitted: false,
        };

        app.push_log("INFO", format!("会话开始（{}）", now_hms()));
        app.load_config();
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

    fn load_config(&mut self) {
        let Some(root) = self.root.clone() else {
            return;
        };
        match config::load(&root, self.kind) {
            Ok(config) => {
                let prompt = config::read_prompt(&root, &config);
                self.clone = CloneState::new(&config);
                self.translate = TranslateState::new(&config, prompt);
                self.push_log(
                    "INFO",
                    format!(
                        "已加载 {}（{}）",
                        self.kind.config_relative(),
                        config.model.label
                    ),
                );
                self.config = Some(config);
                self.config_error = None;
                self.height_fitted = false;
            }
            Err(err) => {
                self.config = None;
                self.config_error = Some(err.clone());
                self.push_log("ERROR", err);
            }
        }
    }

    fn is_translate(&self) -> bool {
        self.config.as_ref().is_some_and(AppConfig::is_translate)
    }

    fn busy(&self) -> bool {
        self.job.is_some()
    }

    fn job_kind(&self) -> Option<JobKind> {
        self.job.as_ref().map(|job| job.kind)
    }

    fn is_running(&self, kind: JobKind) -> bool {
        self.job_kind() == Some(kind)
    }

    fn push_log(&mut self, level: &str, message: impl Into<String>) {
        if self.logs.len() >= MAX_LOGS {
            self.logs.pop_front();
        }
        self.logs.push_back(LogLine {
            time: now_hms(),
            level: level.to_string(),
            message: message.into(),
        });
    }

    fn show_error(&mut self, ui: &mut Ui<'_>, message: impl Into<String>) {
        let message = message.into();
        self.push_log("ERROR", message.clone());
        let short: String = message.chars().take(180).collect();
        ui.toast("任务失败").description(short).danger();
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
                self.show_error(ui, message);
            }
            WorkerEvent::Exited { code, stderr_tail } => {
                self.finish_job(ui, code, stderr_tail);
            }
        }
    }

    fn apply_result(&mut self, ui: &mut Ui<'_>, value: Value) {
        let kind = value.get("kind").and_then(Value::as_str).unwrap_or("");
        match kind {
            "audio" => {
                let path = value.get("path").and_then(Value::as_str).map(PathBuf::from);
                let duration = value
                    .get("duration_sec")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                if let Some(path) = path {
                    self.clone.results.push(AudioOut {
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
                        self.clone.ref_text = text;
                    }
                    Some(JobKind::Translate) => {
                        self.translate.out = text;
                    }
                    _ => self.push_log("WARN", "收到未预期的文本结果。"),
                }
            }
            "" => self.show_error(ui, "收到缺少 kind 的结果事件"),
            other => self.push_log("WARN", format!("未知结果类型: {other}")),
        }
    }

    fn finish_job(&mut self, ui: &mut Ui<'_>, code: Option<i32>, stderr_tail: String) {
        let Some(job) = self.job.take() else { return };
        let canceled = job.cancel_requested;
        let kind = job.kind;
        let got_done = job.got_done;
        let got_error = job.got_error;

        if canceled {
            self.push_log("INFO", format!("{}已取消。", kind.label()));
        } else if !got_done && !got_error {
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
            self.show_error(ui, message);
        } else if got_done {
            if let Some(code) = code {
                if code != 0 {
                    self.push_log("WARN", format!("{}结束时退出码为 {code}。", kind.label()));
                }
            }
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
        match backend::spawn(kind, self.kind.id(), &request, &root, &python, waker) {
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

    fn start_transcribe(&mut self, ui: &mut Ui<'_>) -> Result<(), String> {
        let Some(ref_audio) = self.clone.ref_audio.clone() else {
            return Err("请先选择参考音频".to_string());
        };
        let request = json!({
            "protocol": 1,
            "op": "transcribe",
            "params": {
                "ref_audio": ref_audio.to_string_lossy(),
                "device": self.clone.device.clone(),
            }
        });
        self.start_job(ui, JobKind::Transcribe, request, "参考音频转写")
    }

    fn start_clone(&mut self, ui: &mut Ui<'_>) -> Result<(), String> {
        let Some(ref_audio) = self.clone.ref_audio.clone() else {
            return Err("请先选择参考音频".to_string());
        };
        if self.clone.text.trim().is_empty() {
            return Err("请先输入待合成文本".to_string());
        }
        let Some(config) = &self.config else {
            return Err("推理配置未加载".to_string());
        };
        let inference = config.inference_json(&self.clone.values);
        let out_name = ref_audio
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .filter(|stem| !stem.is_empty())
            .unwrap_or_else(|| "audio".to_string());
        let request = json!({
            "protocol": 1,
            "op": "clone",
            "params": {
                "text": self.clone.text.clone(),
                "ref_audio": ref_audio.to_string_lossy(),
                "ref_text": self.clone.ref_text.clone(),
                "device": self.clone.device.clone(),
                "language": self.clone.language.clone(),
                "draw_count": self.clone.draw_count,
                "inference": inference,
            },
            "out_dir": "",
            "out_name": out_name,
        });
        self.start_job(ui, JobKind::Clone, request, "语音克隆")
    }

    fn start_translate(&mut self, ui: &mut Ui<'_>) -> Result<(), String> {
        if self.translate.src.trim().is_empty() {
            return Err("请先输入普通话文案".to_string());
        }
        let Some(config) = &self.config else {
            return Err("推理配置未加载".to_string());
        };
        let inference = config.inference_json(&self.translate.values);
        let request = json!({
            "protocol": 1,
            "op": "translate",
            "params": {
                "text": self.translate.src.clone(),
                "prompt": self.translate.prompt.clone(),
                "device": self.translate.device.clone(),
                "inference": inference,
            }
        });
        self.start_job(ui, JobKind::Translate, request, "粤语翻译")
    }

    fn cancel_job(&mut self) {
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
                self.load_txt(path);
                continue;
            }
            if ext == "wav" && !self.is_translate() {
                self.set_ref_audio(ui, path);
                break;
            }
        }
    }

    fn try_set_root(&mut self, path: PathBuf) {
        if !paths::is_project_root(&path) {
            self.root_error = Some(format!(
                "{} 不是 audio-tools 工程目录（缺少 src/backend.py 或 config/apps）。",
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
        self.load_config();
    }

    fn set_ref_audio(&mut self, ui: &mut Ui<'_>, path: PathBuf) {
        self.clone.ref_audio = Some(path.clone());
        self.clone.ref_text.clear();
        self.clone.results.clear();
        self.push_log("INFO", format!("参考音频：{}", path.display()));
        if self.config.is_some() && !self.busy() {
            if let Err(err) = self.start_transcribe(ui) {
                self.show_error(ui, err);
            }
        } else if self.busy() {
            self.push_log("WARN", "当前有任务在运行，暂不自动转写；生成时会自动 ASR。");
        }
    }

    fn load_txt(&mut self, path: PathBuf) {
        match fs::metadata(&path) {
            Ok(meta) if meta.len() > 4 * 1024 * 1024 => {
                self.push_log("ERROR", "文本文件超过 4 MB，未读取。");
            }
            _ => match fs::read_to_string(&path) {
                Ok(content) => {
                    let chars = content.chars().count();
                    if self.is_translate() {
                        self.translate.src = content;
                    } else {
                        self.clone.text = content;
                        self.clone.loaded_txt = Some(path.clone());
                    }
                    self.push_log("INFO", format!("已读入 {}（{chars} 字符）", path.display()));
                }
                Err(err) => self.push_log(
                    "ERROR",
                    format!("读取文本失败（{}）: {err}", path.display()),
                ),
            },
        }
    }

    pub(crate) fn open_save(&mut self, ui: &mut Ui<'_>, src: PathBuf, default_name: String) {
        self.pending_save = Some(PendingSave { src });
        let dialog = FileDialog::save_file().file_name(default_name);
        ui.show_file_dialog(DLG_SAVE, dialog);
    }

    fn finish_save(&mut self, mut dest: PathBuf) {
        let Some(save) = self.pending_save.take() else {
            return;
        };
        if dest.extension().is_none() {
            dest.set_extension("wav");
        }
        match fs::copy(&save.src, &dest) {
            Ok(bytes) => self.push_log(
                "INFO",
                format!("已保存 {}（{} 字节）", dest.display(), bytes),
            ),
            Err(err) => self.push_log("ERROR", format!("保存失败（{}）: {err}", dest.display())),
        }
    }

    fn open_ref_dialog(&self, ui: &mut Ui<'_>) {
        ui.show_file_dialog(
            DLG_REF,
            FileDialog::open_file()
                .title("选择参考音频")
                .filter("WAV 音频", &["wav"]),
        );
    }

    fn open_txt_dialog(&self, ui: &mut Ui<'_>) {
        ui.show_file_dialog(
            DLG_TXT,
            FileDialog::open_file()
                .title("选择文本文件")
                .filter("文本", &["txt"]),
        );
    }

    // ── 绘制 ───────────────────────────────────────────────

    fn draw(&mut self, ui: &mut Ui<'_>) {
        let translate = self.is_translate();
        let (window_width, window_height) = ui.window_size();
        let mut content_height = 0.0;
        let mut viewport_height = 0.0;
        ui.column().p(18).gap(12).fill().children(|ui| {
            self.draw_header(ui);
            if self.config.is_none() || self.python.is_none() {
                self.draw_setup(ui);
                return;
            }
            self.draw_job_status(ui);
            let (_, viewport) = ui.column().fill().children_with_response(|ui| {
                ui.scroll().fill().children(|ui| {
                    let (_, content) =
                        ui.column()
                            .pb(18)
                            .gap(18)
                            .w_fill()
                            .children_with_response(|ui| {
                                if translate {
                                    self.draw_translate(ui);
                                } else {
                                    self.draw_clone(ui);
                                }
                            });
                    content_height = content.rect().h;
                });
            });
            viewport_height = viewport.rect().h;
            ui.separator();
            self.draw_config(ui);
        });
        self.fit_height(
            ui,
            window_width,
            window_height,
            content_height,
            viewport_height,
        );
    }

    /// 首次布局完成后按内容高度放大窗口，避免启动时正文被底部配置区挤掉。
    fn fit_height(
        &mut self,
        ui: &mut Ui<'_>,
        window_width: f32,
        window_height: f32,
        content_height: f32,
        viewport_height: f32,
    ) {
        if self.height_fitted || content_height <= 0.0 || viewport_height <= 0.0 {
            return;
        }
        self.height_fitted = true;
        let chrome = (window_height - viewport_height).max(0.0);
        let required = (content_height + chrome).ceil();
        if required <= window_height + 1.0 {
            return;
        }
        let target = required.min(MAX_AUTO_HEIGHT);
        if target > window_height + 1.0 {
            ui.set_window_size(window_width, target);
            ui.request_repaint();
        }
    }

    fn draw_header(&mut self, ui: &mut Ui<'_>) {
        let title = self
            .config
            .as_ref()
            .map(|config| config.title.clone())
            .unwrap_or_else(|| self.kind.title().to_string());
        let subtitle = self
            .config
            .as_ref()
            .map(|config| config.subtitle.clone())
            .unwrap_or_default();
        let description = self
            .config
            .as_ref()
            .map(|config| config.description.clone())
            .unwrap_or_default();
        ui.row().w_fill().items_baseline().gap(12).children(|ui| {
            ui.title(title);
            ui.text(subtitle).muted();
            ui.text("本地运行").text_sm().muted();
        });
        if !description.is_empty() {
            ui.text(description).text_sm().muted();
        }
    }

    fn draw_job_status(&mut self, ui: &mut Ui<'_>) {
        let mut cancel = false;
        if let Some(job) = &self.job {
            let label = job.kind.label();
            let elapsed = job.elapsed();
            let cancel_requested = job.cancel_requested;
            ui.row().w_fill().gap(8).items_center().children(|ui| {
                ui.spinner();
                ui.text(format!("{label}进行中（{elapsed:.0} 秒）"));
                if cancel_requested {
                    ui.text("取消中…").muted();
                } else if ui.button("取消").small().clicked() {
                    cancel = true;
                }
            });
            ui.request_repaint_after(Duration::from_secs(1));
        }
        if cancel {
            self.cancel_job();
        }
    }

    fn draw_clone(&mut self, ui: &mut Ui<'_>) {
        let busy = self.busy();
        let running = self.is_running(JobKind::Clone);
        let transcribing = self.is_running(JobKind::Transcribe);
        let ref_label = self
            .clone
            .ref_audio
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "未选择".to_string());
        let loaded_txt = self
            .clone
            .loaded_txt
            .as_ref()
            .and_then(|path| path.file_name())
            .map(|name| name.to_string_lossy().to_string());
        let can_generate =
            !busy && self.clone.ref_audio.is_some() && !self.clone.text.trim().is_empty();
        let mut choose_ref = false;
        let mut open_txt = false;
        let mut generate = false;

        ui.row().w_fill().gap(24).items_start().children(|ui| {
            ui.column().w(500).gap(10).children(|ui| {
                ui.text("参考音频").font_medium();
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    if ui.button("选择 WAV…").disabled(busy).clicked() {
                        choose_ref = true;
                    }
                    ui.text(ref_label).truncate().w_fill().muted();
                });

                ui.field("参考文本").children(|ui| {
                    ui.textarea(&mut self.clone.ref_text)
                        .placeholder("选择参考音频后自动转写，可在此校对…")
                        .multiline(3);
                });
                if transcribing {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.spinner();
                        ui.text("SenseVoice 转写中…").text_sm().muted();
                    });
                }

                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    if ui.button("载入文本文件…").disabled(busy).clicked() {
                        open_txt = true;
                    }
                    if let Some(name) = &loaded_txt {
                        ui.text(name).text_sm().muted().truncate();
                    }
                });
                ui.field("待合成文本").children(|ui| {
                    ui.textarea(&mut self.clone.text)
                        .placeholder("输入需要合成的文本，或载入 txt…")
                        .multiline(9);
                });
                if ui
                    .button("生成")
                    .primary()
                    .loading(running)
                    .disabled(!can_generate)
                    .clicked()
                {
                    generate = true;
                }
                ui.text("参考文本留空时，生成前会自动转写；音色由参考音频决定。")
                    .text_sm()
                    .muted();
            });

            ui.column().w_fill().gap(10).children(|ui| {
                ui.text("生成结果").font_medium();
                if running {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.spinner();
                        ui.text("生成中，结果会逐个出现…").text_sm().muted();
                    });
                }
                self.draw_results(ui);
                self.draw_terminal(ui);
            });
        });

        if choose_ref {
            self.open_ref_dialog(ui);
        }
        if open_txt {
            self.open_txt_dialog(ui);
        }
        if generate {
            if let Err(err) = self.start_clone(ui) {
                self.show_error(ui, err);
            }
        }
    }

    fn draw_results(&mut self, ui: &mut Ui<'_>) {
        if self.clone.results.is_empty() {
            ui.text("生成结果会显示在这里，每抽一次出现一行。").muted();
            return;
        }
        let results = self.clone.results.clone();
        let mut action: Option<(usize, ResultAction)> = None;
        for (index, result) in results.iter().enumerate() {
            let playing = self.player.playing(&result.path);
            let path = result.path.clone();
            let name = file_name(&path);
            ui.row().w_fill().gap(8).items_center().children(|ui| {
                ui.text(format!("{:02}", index + 1))
                    .mono()
                    .text_sm()
                    .muted();
                ui.text(name).truncate().w_fill();
                ui.text(format!("{:.1} 秒", result.duration_sec))
                    .text_sm()
                    .muted();
                if ui
                    .button(if playing { "停止" } else { "播放" })
                    .small()
                    .clicked()
                {
                    action = Some((index, ResultAction::Play));
                }
                if ui.button("Finder").small().clicked() {
                    action = Some((index, ResultAction::Reveal));
                }
                if ui.button("另存为…").small().clicked() {
                    action = Some((index, ResultAction::Save));
                }
            });
            ui.separator();
        }
        if let Some((index, act)) = action {
            let result = &results[index];
            match act {
                ResultAction::Play => {
                    if self.player.playing(&result.path) {
                        self.player.stop();
                    } else if let Err(err) = self.player.play(&result.path) {
                        self.show_error(ui, err);
                    }
                }
                ResultAction::Reveal => {
                    let _ = std::process::Command::new("open")
                        .arg("-R")
                        .arg(&result.path)
                        .spawn();
                }
                ResultAction::Save => {
                    self.open_save(ui, result.path.clone(), file_name(&result.path));
                }
            }
        }
    }

    fn draw_translate(&mut self, ui: &mut Ui<'_>) {
        let busy = self.busy();
        let running = self.is_running(JobKind::Translate);
        let can_run = !busy && !self.translate.src.trim().is_empty();
        let mut translate = false;
        let mut open_txt = false;

        ui.row().w_fill().gap(24).items_start().children(|ui| {
            ui.column().w(520).gap(10).children(|ui| {
                ui.row().w_fill().items_center().gap(8).children(|ui| {
                    ui.text("普通话文案").font_medium();
                    if ui.button("载入 txt…").small().disabled(busy).clicked() {
                        open_txt = true;
                    }
                });
                ui.textarea(&mut self.translate.src)
                    .placeholder("输入需要翻译成粤语的普通话或中文文案…")
                    .multiline(10);
                ui.field("提示词").children(|ui| {
                    ui.textarea(&mut self.translate.prompt)
                        .placeholder("提示词模板；{text} 会被源文案替换…")
                        .multiline(5);
                });
                if ui
                    .button("翻译")
                    .primary()
                    .loading(running)
                    .disabled(!can_run)
                    .clicked()
                {
                    translate = true;
                }
                ui.text("提示词默认读取 config/hymt2_prompt.txt，可直接编辑该文件。")
                    .text_sm()
                    .muted();
            });

            ui.column().w_fill().gap(10).children(|ui| {
                ui.row().w_fill().items_center().gap(8).children(|ui| {
                    ui.text("粤语译文").font_medium();
                    if ui.button("复制").small().clicked() && !self.translate.out.is_empty() {
                        ui.copy_text(self.translate.out.clone());
                    }
                });
                ui.textarea(&mut self.translate.out)
                    .placeholder("翻译结果会显示在这里…")
                    .multiline(10);
                self.draw_terminal(ui);
            });
        });

        if open_txt {
            self.open_txt_dialog(ui);
        }
        if translate {
            if let Err(err) = self.start_translate(ui) {
                self.show_error(ui, err);
            }
        }
    }

    fn draw_config(&mut self, ui: &mut Ui<'_>) {
        let Some(config) = self.config.clone() else {
            return;
        };
        let mut reset = false;
        ui.column()
            .w_fill()
            .p(14)
            .gap(10)
            .bg_muted()
            .children(|ui| {
                ui.row().w_fill().items_baseline().gap(10).children(|ui| {
                    ui.text("推理配置").font_medium();
                    ui.text(format!(
                        "模型 {} · {} · 修改仅本次运行生效",
                        config.model.label,
                        self.kind.config_relative()
                    ))
                    .text_sm()
                    .muted();
                    if ui.button("恢复默认").small().clicked() {
                        reset = true;
                    }
                });

                let devices: Vec<(String, String)> = config
                    .devices
                    .iter()
                    .map(|v| (v.clone(), v.clone()))
                    .collect();
                let languages: Vec<(String, String)> = config
                    .languages
                    .iter()
                    .map(|v| (v.clone(), v.clone()))
                    .collect();
                ui.grid(150).w_fill().gap(14).children(|ui| {
                    if config.is_translate() {
                        ui.field("设备").children(|ui| {
                            ui.select(&mut self.translate.device, &devices).w_fill();
                        });
                    } else {
                        ui.field("设备").children(|ui| {
                            ui.select(&mut self.clone.device, &devices).w_fill();
                        });
                        if !languages.is_empty() {
                            ui.field("语言").children(|ui| {
                                ui.select(&mut self.clone.language, &languages).w_fill();
                            });
                        }
                        ui.field("抽卡次数").children(|ui| {
                            ui.number_input(&mut self.clone.draw_count, 1..=8).w_fill();
                        });
                    }
                    for spec in &config.parameters {
                        self.draw_param(ui, spec);
                    }
                });
            });
        if reset {
            self.reset_config();
        }
    }

    fn draw_param(&mut self, ui: &mut Ui<'_>, spec: &ParamSpec) {
        let target = if self.is_translate() {
            self.translate.values.get_mut(&spec.key)
        } else {
            self.clone.values.get_mut(&spec.key)
        };
        let Some(value) = target else {
            return;
        };
        ui.field(&spec.label)
            .description(if spec.hint.is_empty() {
                String::new()
            } else {
                spec.hint.clone()
            })
            .children(|ui| {
                let input = ui.number_input(value, spec.min..=spec.max).w_fill();
                if spec.integer() {
                    input.step(spec.step).decimals(0);
                } else {
                    input.step(spec.step).decimals(spec.decimals as usize);
                }
            });
    }

    fn reset_config(&mut self) {
        let Some(config) = self.config.clone() else {
            return;
        };
        if config.is_translate() {
            self.translate.values = config.default_values();
            self.translate.device = "auto".to_string();
        } else {
            self.clone.values = config.default_values();
            self.clone.device = "auto".to_string();
            self.clone.language = "Auto".to_string();
            self.clone.draw_count = config.draw_count.max(1);
        }
    }

    fn draw_terminal(&self, ui: &mut Ui<'_>) {
        ui.text("运行日志").font_medium();
        if self.logs.is_empty() {
            ui.text("暂无日志。").text_sm().muted();
            return;
        }
        let logs = &self.logs;
        ui.list(logs.len())
            .h(150)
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
                    .text_color(color)
                    .truncate();
            });
    }

    fn draw_setup(&mut self, ui: &mut Ui<'_>) {
        let busy = self.busy();
        ui.column().gap(10).children(|ui| {
            if let Some(err) = &self.config_error {
                ui.alert(err).danger().title("推理配置不可用");
            }
            if let Some(err) = &self.root_error {
                ui.alert(err).danger().title("目录不可用");
            }
            ui.text(
                "应用需要 audio-tools 工程目录（包含 src/backend.py、config/apps 与 .venv 或 uv）。",
            )
            .muted();
            match &self.root {
                Some(root) => ui.text(format!("工程目录：{}", root.display())),
                None => ui.text("工程目录：未选择").muted(),
            };
            match &self.python {
                Some(python) => ui.text(format!("解释器：{}", python.describe())),
                None => ui.text("解释器：未找到").muted(),
            };
            ui.row().gap(8).children(|ui| {
                if ui
                    .button("选择 audio-tools 目录…")
                    .primary()
                    .disabled(busy)
                    .clicked()
                {
                    ui.show_file_dialog(DLG_ROOT, FileDialog::open_folder());
                }
                if ui.button("重新检测").disabled(busy).clicked() {
                    self.root = paths::detect_root(&self.support);
                    self.python = self.root.as_deref().and_then(paths::detect_python);
                    self.root_error = None;
                    self.load_config();
                }
            });
        });
    }
}

#[derive(Clone, Copy)]
enum ResultAction {
    Play,
    Reveal,
    Save,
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

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string())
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
