//! 粤语翻译页。

use cpui::Ui;

use crate::app::App;
use crate::model::JobKind;

pub(crate) fn translate_page(app: &mut App, ui: &mut Ui<'_>) {
    let busy = app.busy();
    let running = app.is_running(JobKind::Translate);
    let can_run = !busy && !app.translate_tab.src.trim().is_empty();

    ui.row().w_fill().gap(16).items_start().children(|ui| {
        ui.column().w_fill().gap(8).children(|ui| {
            ui.field("1. 普通话文案 Source (普通话)").children(|ui| {
                ui.textarea(&mut app.translate_tab.src)
                    .placeholder("输入需要翻译成粤语的普通话/中文文案…")
                    .multiline(16);
            });
            let mut translate = false;
            if ui
                .button("执行翻译 Translate")
                .primary()
                .loading(running)
                .disabled(!can_run)
                .clicked()
            {
                translate = true;
            }
            if translate {
                if let Err(err) = app.start_translate(ui) {
                    app.show_error(ui, err);
                }
            }
        });

        ui.column().w_fill().gap(8).children(|ui| {
            ui.field("2. 翻译提示词 Prompt（可编辑；{text} 会被源文案替换）")
                .children(|ui| {
                    ui.textarea(&mut app.translate_tab.prompt).multiline(8);
                });
            ui.field("3. 粤语译文 Result (粤语)").children(|ui| {
                ui.textarea(&mut app.translate_tab.out)
                    .placeholder("翻译结果将显示在这里…")
                    .multiline(16);
            });
            ui.row().gap(8).children(|ui| {
                if ui.button("复制译文").small().clicked() && !app.translate_tab.out.is_empty()
                {
                    ui.copy_text(app.translate_tab.out.clone());
                }
                if running {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.spinner();
                        ui.text("翻译中…").text_sm().muted();
                    });
                }
            });
        });
    });
}
