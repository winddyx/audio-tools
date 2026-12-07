//! AudioTools 四个桌面应用共用的 CPUI 前端。

mod app;
mod audio;
mod backend;
mod config;
mod model;
mod paths;

pub use app::App;
pub use config::AppKind;

/// 以指定应用身份启动窗口；标题在读取配置前先用静态名称。
pub fn run(kind: AppKind) -> Result<(), cpui::Error> {
    let app = App::new(kind);
    cpui::run(
        cpui::Options::new(kind.title())
            .size(1120, 820)
            .min_size(960, 700),
        app,
    )
}
