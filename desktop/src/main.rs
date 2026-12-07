//! AudioTools.app 入口：原生 CPUI 窗口 + 一次性 Python worker。

mod app;
mod audio;
mod backend;
mod model;
mod page_clone;
mod page_srt;
mod page_translate;
mod paths;

fn main() -> Result<(), cpui::Error> {
    let support = paths::support_dir();
    let app = app::App::new(support);
    cpui::run(
        cpui::Options::new("AudioTools")
            .size(1080, 780)
            .min_size(900, 600),
        app,
    )
}
