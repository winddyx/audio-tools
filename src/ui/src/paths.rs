//! 运行环境定位：Application Support 目录、audio-tools 工程根、Python 解释器。

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug)]
pub enum Python {
    /// 工程内 `.venv/bin/python`。
    Venv(PathBuf),
    /// 通过 `uv run --project <root> python` 启动。
    Uv(PathBuf),
}

impl Python {
    pub fn command(&self, root: &Path) -> (PathBuf, Vec<OsString>) {
        match self {
            Python::Venv(path) => (path.clone(), Vec::new()),
            Python::Uv(uv) => {
                let mut args = vec![
                    OsString::from("run"),
                    OsString::from("--project"),
                    root.as_os_str().to_os_string(),
                    OsString::from("python"),
                ];
                // `--project` 后面紧跟脚本路径，由 backend 追加。
                args.shrink_to_fit();
                (uv.clone(), args)
            }
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Python::Venv(path) => path.display().to_string(),
            Python::Uv(path) => format!("{}（uv run）", path.display()),
        }
    }
}

pub fn home_dir() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn support_dir(app_id: &str) -> PathBuf {
    home_dir()
        .join("Library/Application Support/AudioTools")
        .join(app_id)
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
pub struct AppConfig {
    pub root: Option<String>,
}

pub fn config_path(support: &Path) -> PathBuf {
    support.join("config.json")
}

pub fn read_config(support: &Path) -> AppConfig {
    fs::read_to_string(config_path(support))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

pub fn write_config(support: &Path, cfg: &AppConfig) {
    let _ = fs::create_dir_all(support);
    if let Ok(text) = serde_json::to_string_pretty(cfg) {
        let _ = fs::write(config_path(support), text);
    }
}

pub fn is_project_root(path: &Path) -> bool {
    path.join("src/backend.py").is_file() && path.join("config/apps/omnivoice.json").is_file()
}

fn normalize(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// 依次尝试：环境变量、上次选择、当前目录及父目录、可执行文件所在目录及父目录、常见位置。
pub fn detect_root(support: &Path) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Some(value) = env::var_os("AUDIOTOOLS_ROOT") {
        candidates.push(PathBuf::from(value));
    }
    if let Some(root) = read_config(support).root {
        candidates.push(PathBuf::from(root));
    }
    if let Ok(cwd) = env::current_dir() {
        let mut cursor = Some(cwd.as_path());
        for _ in 0..4 {
            if let Some(dir) = cursor {
                candidates.push(dir.to_path_buf());
                cursor = dir.parent();
            }
        }
    }
    // 不写入编译期绝对路径：从可执行文件位置向上找，兼容 apps/<App>.app 与 src/ui/target。
    if let Ok(exe) = env::current_exe() {
        let mut cursor = exe.parent();
        for _ in 0..6 {
            let Some(dir) = cursor else { break };
            candidates.push(dir.to_path_buf());
            cursor = dir.parent();
        }
    }
    candidates.push(home_dir().join("workspace/audio-tools"));
    candidates.push(home_dir().join("audio-tools"));
    candidates.push(home_dir().join("Developer/audio-tools"));

    let mut seen = Vec::new();
    for candidate in candidates {
        let path = normalize(&candidate);
        if seen.contains(&path) {
            continue;
        }
        seen.push(path.clone());
        if is_project_root(&path) {
            return Some(path);
        }
    }
    None
}

fn executable(path: &Path) -> bool {
    path.is_file()
}

pub fn detect_python(root: &Path) -> Option<Python> {
    let venv = root.join(".venv/bin/python");
    if executable(&venv) {
        return Some(Python::Venv(venv));
    }

    let mut uv_candidates: Vec<PathBuf> = Vec::new();
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            uv_candidates.push(dir.join("uv"));
        }
    }
    uv_candidates.push(PathBuf::from("/opt/homebrew/bin/uv"));
    uv_candidates.push(PathBuf::from("/usr/local/bin/uv"));
    uv_candidates.push(home_dir().join(".local/bin/uv"));
    uv_candidates.push(home_dir().join(".cargo/bin/uv"));

    for uv in uv_candidates {
        if executable(&uv) {
            return Some(Python::Uv(uv));
        }
    }
    None
}

/// 给子进程用的 PATH：Finder 启动时继承不到 homebrew。
pub fn child_path() -> String {
    "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin".to_string()
}
