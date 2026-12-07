//! 一次性 Python worker 的启动、事件读取与取消。

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use cpui::Waker;
use serde_json::Value;

use crate::model::JobKind;
use crate::paths::{self, Python};

#[derive(Debug)]
pub enum WorkerEvent {
    Log {
        time: String,
        level: String,
        message: String,
    },
    Result(Value),
    Done {
        elapsed: f64,
    },
    Error {
        message: String,
        detail: String,
    },
    Exited {
        code: Option<i32>,
        stderr_tail: String,
    },
}

pub struct RunningJob {
    pub kind: JobKind,
    pub rx: Receiver<WorkerEvent>,
    pub pid: u32,
    pub started: Instant,
    pub cancel_requested: bool,
    pub got_done: bool,
    pub got_error: bool,
}

impl RunningJob {
    pub fn elapsed(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    pub fn cancel(&mut self) {
        if self.cancel_requested {
            return;
        }
        self.cancel_requested = true;
        let pid = self.pid;
        signal_group(pid, libc::SIGTERM);
        thread::spawn(move || {
            thread::sleep(Duration::from_secs(3));
            signal_group(pid, libc::SIGKILL);
        });
    }
}

#[cfg(unix)]
fn signal_group(pid: u32, signal: i32) {
    // 负 pid = 整个进程组，连带 audiocpp_cli / llama-completion。
    unsafe {
        libc::kill(-(pid as i32), signal);
    }
}

pub fn spawn(
    kind: JobKind,
    app_id: &str,
    request: &Value,
    root: &Path,
    python: &Python,
    waker: Waker,
) -> Result<RunningJob, String> {
    let (program, prefix) = python.command(root);
    let script = root.join("src/backend.py");

    let mut command = Command::new(&program);
    command.args(&prefix).arg(&script).args(["--app", app_id]);
    command
        .current_dir(root)
        .env("AUDIOTOOLS_APP", app_id)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PATH", paths::child_path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }

    let mut child: Child = command
        .spawn()
        .map_err(|err| format!("启动 Python 失败（{}）: {err}", program.display()))?;
    let pid = child.id();

    if let Some(mut stdin) = child.stdin.take() {
        let mut payload =
            serde_json::to_vec(request).map_err(|err| format!("序列化请求失败: {err}"))?;
        payload.push(b'\n');
        if let Err(err) = stdin.write_all(&payload) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("写入请求失败: {err}"));
        }
        // stdin 关闭，worker 读完一行即可继续。
    }

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "无法读取 worker stdout".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "无法读取 worker stderr".to_string())?;

    let (tx, rx) = channel();
    let tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));

    let out_waker = waker.clone();
    let out_tx = tx.clone();
    let out_thread = thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if line.trim().is_empty() {
                continue;
            }
            if let Some(event) = parse_line(&line) {
                if out_tx.send(event).is_err() {
                    break;
                }
                out_waker.wake();
            }
        }
    });

    let err_tail = tail.clone();
    let err_thread = thread::spawn(move || {
        for line in BufReader::new(stderr).lines() {
            let Ok(line) = line else { break };
            let mut tail = match err_tail.lock() {
                Ok(tail) => tail,
                Err(poisoned) => poisoned.into_inner(),
            };
            if tail.len() >= 80 {
                tail.pop_front();
            }
            tail.push_back(line);
        }
    });

    let wait_waker = waker.clone();
    thread::spawn(move || {
        let status = child.wait();
        let _ = out_thread.join();
        let _ = err_thread.join();
        let stderr_tail = {
            let tail = match tail.lock() {
                Ok(tail) => tail,
                Err(poisoned) => poisoned.into_inner(),
            };
            tail.iter().cloned().collect::<Vec<_>>().join("\n")
        };
        let _ = tx.send(WorkerEvent::Exited {
            code: status.ok().and_then(|status| status.code()),
            stderr_tail,
        });
        wait_waker.wake();
    });

    Ok(RunningJob {
        kind,
        rx,
        pid,
        started: Instant::now(),
        cancel_requested: false,
        got_done: false,
        got_error: false,
    })
}

fn parse_line(line: &str) -> Option<WorkerEvent> {
    let value: Value = match serde_json::from_str(line) {
        Ok(value) => value,
        Err(_) => {
            // stdout 上出现非协议文本时不要丢，按日志显示便于诊断。
            return Some(WorkerEvent::Log {
                time: String::new(),
                level: "OUT".to_string(),
                message: line.to_string(),
            });
        }
    };
    let event = match value.get("event").and_then(Value::as_str).unwrap_or("") {
        "log" => WorkerEvent::Log {
            time: value
                .get("time")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            level: value
                .get("level")
                .and_then(Value::as_str)
                .unwrap_or("INFO")
                .to_string(),
            message: value
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        },
        "result" => WorkerEvent::Result(value),
        "done" => WorkerEvent::Done {
            elapsed: value
                .get("elapsed_sec")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
        },
        "error" => WorkerEvent::Error {
            message: value
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("未知错误")
                .to_string(),
            detail: value
                .get("detail")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        },
        // ready 与未来新增的事件不进入日志。
        _ => return None,
    };
    Some(event)
}
