#![windows_subsystem = "windows"]
mod codec;
mod model;
mod player;
mod portable;
mod raster;
mod rows;
mod ui;
mod worker;

use gpui::*;
fn main() {
    if std::env::var_os("PIV_ISOLATED_TASK").is_some() {
        worker::entry();
        return;
    }
    gpui_platform::application().run(|cx| {
        let bounds = WindowBounds::centered(None, size(px(1100.), px(756.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(bounds),
                window_min_size: Some(size(px(880.), px(640.))),
                titlebar: Some(TitlebarOptions {
                    title: Some("Photo in Voice".into()),
                    appears_transparent: true,
                    ..Default::default()
                }),
                app_owns_titlebar_drag: true,
                ..Default::default()
            },
            |w, cx| cx.new(|cx| ui::Studio::new(w, cx)),
        )
        .detach_and_log_err(cx);
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();
        cx.activate(true);
    });
}
