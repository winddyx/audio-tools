//! SRT 字幕页。

use std::ops::RangeInclusive;
use std::process::Command;

use cpui::Ui;

use crate::app::App;
use crate::model::{JobKind, SaveKind};

pub(crate) fn srt_page(app: &mut App, ui: &mut Ui<'_>) {
    let busy = app.busy();
    let running = app.is_running(JobKind::Srt);
    let audio = app.srt_tab.audio.clone();
    let audio_label = audio
        .as_ref()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "未选择".to_string());
    let can_generate = !busy && audio.is_some();

    ui.row().w_fill().gap(16).items_start().children(|ui| {
        // 左栏：输入
        ui.column().w_fill().gap(8).children(|ui| {
            ui.field("1. ASR 热词/上下文 Hotwords（仅 Qwen3-ASR）")
                .children(|ui| {
                    ui.textarea(&mut app.srt_tab.hotwords)
                        .placeholder(
                            "专有名词/术语，如：赣州、贵阳、腾讯会议…（每次生成写入 hotword.txt）",
                        )
                        .multiline(4);
                });

            ui.text("2. 音频文件 Audio (wav)").text_sm().muted();
            let mut choose = false;
            ui.row().w_fill().gap(8).children(|ui| {
                if ui.button("选择音频…").disabled(busy).clicked() {
                    choose = true;
                }
                ui.text(audio_label).truncate().w_fill();
            });
            if choose {
                app.open_srt_audio_dialog(ui);
            }

            let mut generate = false;
            if ui
                .button("生成字幕 Generate SRT")
                .primary()
                .loading(running)
                .disabled(!can_generate)
                .clicked()
            {
                generate = true;
            }
            if generate {
                if let Err(err) = app.start_srt(ui) {
                    app.show_error(ui, err);
                }
            }

            if running {
                ui.row().gap(8).items_center().children(|ui| {
                    ui.spinner();
                    ui.text("字幕生成中…").text_sm().muted();
                });
            }
        });

        // 右栏：结果
        ui.column().w_fill().gap(8).children(|ui| {
            if let Some(result) = &app.srt_tab.result {
                let path = result.path.clone();
                let name = path
                    .file_name()
                    .map(|name| name.to_string_lossy().to_string())
                    .unwrap_or_else(|| path.display().to_string());
                let cues = result.cues;
                let backend = result.asr_backend.clone();
                let duration = result.duration_sec;
                let mut save = false;
                let mut reveal = false;
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    ui.text(name).truncate().w_fill();
                    if ui.button("另存为…").small().clicked() {
                        save = true;
                    }
                    if ui.button("在 Finder 中显示").small().clicked() {
                        reveal = true;
                    }
                });
                ui.text(format!("{cues} 条 · {backend} · 音频 {duration:.1} 秒"))
                    .text_sm()
                    .muted();
                if save {
                    let name = path
                        .file_name()
                        .map(|name| name.to_string_lossy().to_string())
                        .unwrap_or_else(|| "subtitle.srt".to_string());
                    app.open_save(ui, path.clone(), name, SaveKind::Srt);
                }
                if reveal {
                    let _ = Command::new("open").arg("-R").arg(&path).spawn();
                }
            } else {
                ui.text("生成后这里显示 SRT 文件、条数与预览。").muted();
            }

            ui.field("SRT 预览 Preview").children(|ui| {
                ui.textarea(&mut app.srt_tab.preview)
                    .placeholder("生成后在此预览字幕内容…")
                    .multiline(18);
            });
        });
    });

    let asr_opts: Vec<(String, String)> = app
        .srt_backends()
        .into_iter()
        .map(|value| (value.clone(), value))
        .collect();
    let device_opts: Vec<(String, String)> = app
        .devices()
        .into_iter()
        .map(|value| (value.clone(), value))
        .collect();
    let language_opts: Vec<(String, String)> = app
        .languages()
        .into_iter()
        .map(|value| (value.clone(), value))
        .collect();
    let llm_opts: Vec<(String, String)> = ["off", "punct", "breaks", "both"]
        .iter()
        .map(|value| (value.to_string(), value.to_string()))
        .collect();

    ui.collapsible("模型与 ASR 设置 Model & ASR Settings").children(|ui| {
        ui.column().gap(10).children(|ui| {
            ui.field("ASR 模型 Model")
                .description("qwen3_asr = 词级时间轴并按标点断句（首次约 2.3 GB 下载）；sensevoice = VAD 分段 + 段级时间轴。")
                .children(|ui| {
                    ui.select(&mut app.srt_tab.asr, &asr_opts).w_fill();
                });

            ui.row().w_fill().gap(12).children(|ui| {
                ui.column().w_fill().children(|ui| {
                    ui.field("推理设备 Device").children(|ui| {
                        ui.select(&mut app.srt_tab.device, &device_opts).w_fill();
                    });
                });
                ui.column().w_fill().children(|ui| {
                    ui.field("语种 Language").children(|ui| {
                        ui.select(&mut app.srt_tab.language, &language_opts).w_fill();
                    });
                });
            });

            ui.row().w_fill().gap(12).children(|ui| {
                ui.column().w_fill().children(|ui| {
                    float_field(ui, "分段合并间隙 Merge Gap (s)",
                                &mut app.srt_tab.vad_merge_gap, 0.0..=2.0, 0.1);
                });
                ui.column().w_fill().children(|ui| {
                    float_field(ui, "最短语音段 Min Speech (s)",
                                &mut app.srt_tab.vad_min_speech, 0.0..=2.0, 0.1);
                });
            });

            ui.row().w_fill().gap(12).children(|ui| {
                ui.checkbox(&mut app.srt_tab.itn, "文本规范化 ITN");
                ui.checkbox(&mut app.srt_tab.punctuation, "输出标点 Punctuation");
                ui.checkbox(&mut app.srt_tab.enum_comma_space, "顿号转空格 、→空格");
                ui.checkbox(&mut app.srt_tab.break_on_comma, "逗号断条 Break on Comma");
            });

            ui.row().w_fill().gap(12).children(|ui| {
                ui.column().w_fill().children(|ui| {
                    ui.field("断句辅助 LLM Assist").children(|ui| {
                        ui.select(&mut app.srt_tab.llm_mode, &llm_opts).w_fill();
                    });
                });
                ui.column().w(220).children(|ui| {
                    ui.field("每屏行数 Max Lines").children(|ui| {
                        ui.slider(&mut app.srt_tab.max_lines, 1..=3).step(1);
                    });
                });
            });

            ui.row().w_fill().gap(12).children(|ui| {
                ui.column().w_fill().children(|ui| {
                    int_field(ui, "每行宽度 Max Line Width",
                              &mut app.srt_tab.max_line_width, 16..=64, 2);
                });
                ui.column().w_fill().children(|ui| {
                    int_field(ui, "单条最小宽度 Min Cue Width",
                              &mut app.srt_tab.min_cue_width, 0..=24, 2);
                });
            });

            ui.row().w_fill().gap(12).children(|ui| {
                ui.column().w_fill().children(|ui| {
                    float_field(ui, "单条最长秒数 Max Block (s)",
                                &mut app.srt_tab.max_block_seconds, 1.0..=12.0, 0.5);
                });
                ui.column().w_fill().children(|ui| {
                    float_field(ui, "句间断句间隙 Max Gap (s)",
                                &mut app.srt_tab.max_gap_seconds, 0.2..=3.0, 0.1);
                });
                ui.column().w_fill().children(|ui| {
                    float_field(ui, "单条最短秒数 Min Block (s)",
                                &mut app.srt_tab.min_block_seconds, 0.0..=3.0, 0.1);
                });
            });

            ui.text("断条与折行都落在标点上：以标点为界把文本切成从句，从句整体成条；断条按整篇代价最优求解，停顿超上限处必断。本区设置只在当前运行生效，持久化修改请编辑 src/config.py 顶部变量或设置同名环境变量。")
                .text_sm()
                .muted();
        });
    });
}

fn int_field(ui: &mut Ui<'_>, label: &str, value: &mut i32, range: RangeInclusive<i32>, step: i32) {
    ui.field(label).children(|ui| {
        ui.slider(value, range).step(step);
    });
}

fn float_field(
    ui: &mut Ui<'_>,
    label: &str,
    value: &mut f64,
    range: RangeInclusive<f64>,
    step: f64,
) {
    ui.field(label).children(|ui| {
        ui.slider(value, range).step(step);
    });
}
