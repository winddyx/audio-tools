//! 结果试听：macOS 自带 afplay 子进程，停止即 kill；不引入音频依赖。

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

#[derive(Default)]
pub struct Player {
    child: Option<Child>,
    path: Option<PathBuf>,
}

impl Player {
    pub fn playing(&self, path: &Path) -> bool {
        self.child.is_some() && self.path.as_deref() == Some(path)
    }

    pub fn is_playing(&self) -> bool {
        self.child.is_some()
    }

    pub fn play(&mut self, path: &Path) -> Result<(), String> {
        self.stop();
        let afplay = if Path::new("/usr/bin/afplay").is_file() {
            PathBuf::from("/usr/bin/afplay")
        } else {
            PathBuf::from("afplay")
        };
        let child = Command::new(&afplay)
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|err| format!("无法播放 {}: {err}", path.display()))?;
        self.child = Some(child);
        self.path = Some(path.to_path_buf());
        Ok(())
    }

    pub fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.path = None;
    }

    /// 每帧轮询；返回播放状态是否变化（用于日志/重绘）。
    pub fn poll(&mut self) -> bool {
        let finished = match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(Some(_))),
            None => false,
        };
        if finished {
            self.child = None;
            self.path = None;
        }
        finished
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.stop();
    }
}
