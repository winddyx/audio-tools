//! 语音克隆页。

use std::path::Path;
use std::process::Command;

use cpui::Ui;

use crate::app::App;
use crate::model::{JobKind, SaveKind};

#[derive(Clone, Copy)]
enum Action {
    Play,
    Reveal,
    Save,
}

pub(crate) fn clone_page(app: &mut App, ui: &mut Ui<'_>) {
    let busy = app.busy();
    let running = app.is_running(JobKind::Clone);
    let transcribing = app.is_running(JobKind::Transcribe);
    let ref_path = app.clone_tab.ref_audio.clone();
    let ref_label = ref_path
        .as_ref()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "未选择".to_string());
    let loaded_txt = app
        .clone_tab
        .loaded_txt
        .as_ref()
        .and_then(|path| path.file_name())
        .map(|name| name.to_string_lossy().to_string());
    let can_generate =
        !busy && app.clone_tab.ref_audio.is_some() && !app.clone_tab.text.trim().is_empty();

    ui.row().w_fill().gap(16).items_start().children(|ui| {
        // 左栏：输入
        ui.column().w_fill().gap(8).children(|ui| {
            ui.text("1. 参考音频 Reference Audio（wav）")
                .text_sm()
                .muted();
            let mut choose = false;
            ui.row().w_fill().gap(8).children(|ui| {
                if ui.button("选择音频…").disabled(busy).clicked() {
                    choose = true;
                }
                ui.text(ref_label).truncate().w_fill();
            });
            if choose {
                app.open_ref_dialog_public(ui);
            }

            ui.field("2. 参考文本（ASR 自动转写，可修改）")
                .children(|ui| {
                    ui.textarea(&mut app.clone_tab.ref_text)
                        .placeholder("上传参考音频后自动填入转写文本…")
                        .multiline(3);
                });
            if transcribing {
                ui.row().gap(8).items_center().children(|ui| {
                    ui.spinner();
                    ui.text("SenseVoice 转写中…").text_sm().muted();
                });
            }

            let mut open_txt = false;
            ui.row().w_fill().gap(8).children(|ui| {
                if ui.button("3. 文本文件（.txt，可选）").clicked() {
                    open_txt = true;
                }
                if let Some(name) = &loaded_txt {
                    ui.text(name).text_sm().muted().truncate();
                }
            });
            if open_txt {
                app.open_txt_dialog(ui);
            }

            ui.field("4. 待合成文本 Text to Synthesize").children(|ui| {
                ui.textarea(&mut app.clone_tab.text)
                    .placeholder("输入需要合成的文本（或上传 txt 自动填入）…")
                    .multiline(7);
            });

            let mut generate = false;
            if ui
                .button("生成 Generate")
                .primary()
                .loading(running)
                .disabled(!can_generate)
                .clicked()
            {
                generate = true;
            }
            if generate {
                if let Err(err) = app.start_clone(ui) {
                    app.show_error(ui, err);
                }
            }
        });

        // 右栏：结果
        ui.column().w_fill().gap(8).children(|ui| {
            if running {
                ui.row().gap(8).items_center().children(|ui| {
                    ui.spinner();
                    ui.text("生成中，结果会逐个出现…").text_sm().muted();
                });
            } else if app.clone_tab.results.is_empty() {
                ui.text("生成结果会显示在这里，每抽一次出现一张卡片。")
                    .muted();
            }

            let results = app.clone_tab.results.clone();
            let mut action: Option<(usize, Action)> = None;
            for (index, result) in results.iter().enumerate() {
                let playing = app.player.playing(&result.path);
                let path = result.path.clone();
                let name = file_name(&path);
                ui.column()
                    .w_fill()
                    .gap(6)
                    .p(10)
                    .bg_muted()
                    .rounded(8)
                    .children(|ui| {
                        ui.row().w_fill().gap(8).items_baseline().children(|ui| {
                            ui.text(format!("结果 {} Result {}", index + 1, index + 1))
                                .font_medium();
                            ui.text(format!("{name} · {:.1} 秒", result.duration_sec))
                                .text_sm()
                                .muted();
                        });
                        ui.row().gap(8).children(|ui| {
                            if ui
                                .button(if playing { "停止" } else { "播放" })
                                .small()
                                .clicked()
                            {
                                action = Some((index, Action::Play));
                            }
                            if ui.button("在 Finder 中显示").small().clicked() {
                                action = Some((index, Action::Reveal));
                            }
                            if ui.button("另存为…").small().clicked() {
                                action = Some((index, Action::Save));
                            }
                        });
                    });
            }
            if let Some((index, act)) = action {
                let result = &results[index];
                match act {
                    Action::Play => {
                        if app.player.playing(&result.path) {
                            app.player.stop();
                        } else if let Err(err) = app.player.play(&result.path) {
                            app.show_error(ui, err);
                        }
                    }
                    Action::Reveal => {
                        let _ = Command::new("open").arg("-R").arg(&result.path).spawn();
                    }
                    Action::Save => {
                        let name = file_name(&result.path);
                        app.open_save(ui, result.path.clone(), name, SaveKind::Audio);
                    }
                }
            }
        });
    });

    // 底部设置
    let models = app.models();
    let devices = app.devices();
    let languages = app.languages();
    let model_opts: Vec<(String, String)> = models
        .iter()
        .map(|value| (value.clone(), value.clone()))
        .collect();
    let device_opts: Vec<(String, String)> = devices
        .iter()
        .map(|value| (value.clone(), value.clone()))
        .collect();
    let language_opts: Vec<(String, String)> = languages
        .iter()
        .map(|value| (value.clone(), value.clone()))
        .collect();

    ui.collapsible("模型与运行设置 Model & Runtime Settings").children(|ui| {
        ui.column().gap(10).children(|ui| {
            ui.field("模型选择 TTS Model")
                .description("首次使用会自动下载权重；AuK 需要 NVIDIA GPU。")
                .children(|ui| {
                    ui.select(&mut app.clone_tab.model, &model_opts).w_fill();
                });
            ui.row().w_fill().gap(12).children(|ui| {
                ui.column().w_fill().children(|ui| {
                    ui.field("推理设备 Device").children(|ui| {
                        ui.select(&mut app.clone_tab.device, &device_opts).w_fill();
                    });
                });
                ui.column().w_fill().children(|ui| {
                    ui.field("语言 Language（默认）").children(|ui| {
                        ui.select(&mut app.clone_tab.language, &language_opts).w_fill();
                    });
                });
                ui.column().w_fill().children(|ui| {
                    ui.field("抽卡次数 Draw Count").children(|ui| {
                        ui.slider(&mut app.clone_tab.draw_count, 1..=8).step(1);
                    });
                });
            });
            ui.text("本区设置只在当前运行生效；持久化修改请编辑 src/config.py 顶部变量或设置同名环境变量。生成参数（步数 / 采样等）同样在 config.py 调整。")
                .text_sm()
                .muted();
        });
    });
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string())
}
