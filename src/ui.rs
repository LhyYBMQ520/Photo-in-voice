mod motion;
mod visuals;
use crate::{model::*, portable, worker::Task as Job};
use gpui::{prelude::*, *};
use motion::{Motion, blend};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use visuals::*;

#[derive(Clone, Copy)]
struct Colors {
    bg: u32,
    panel: u32,
    edge: u32,
    text: u32,
    muted: u32,
    accent: u32,
    tint: u32,
    button: u32,
}
impl Colors {
    fn new(dark: bool) -> Self {
        if dark {
            Self {
                bg: 0x141518,
                panel: 0x1d1f23,
                edge: 0x323439,
                text: 0xf2f2ef,
                muted: 0xa4a7af,
                accent: 0xf3c477,
                tint: 0x3a3022,
                button: 0xf3c477,
            }
        } else {
            Self {
                bg: 0xf4f5f7,
                panel: 0xffffff,
                edge: 0xe0e2e6,
                text: 0x20242a,
                muted: 0x696e78,
                accent: 0x956015,
                tint: 0xfff3dc,
                button: 0xf1bd66,
            }
        }
    }
}
fn row() -> Div {
    div().flex().flex_row().items_center()
}
fn gear(progress: f32) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |bounds, _, window, _| {
            let center = bounds.center();
            let scale = 1. + 0.1 * progress;
            let rotation = 30_f32.to_radians() * progress;
            let polar = |angle: f32, radius: f32| {
                let (sin, cos) = (angle + rotation).sin_cos();
                center + point(px(cos * radius * scale), px(sin * radius * scale))
            };
            let mut path = PathBuilder::stroke(px(1.5 * scale));
            let step = std::f32::consts::TAU / 8.;
            path.move_to(polar(-step / 2., 7.));
            for tooth in 0..8 {
                let at = |offset, radius| polar(step * tooth as f32 + offset, radius);
                path.line_to(at(-0.26, 7.));
                path.line_to(at(-0.17, 8.8));
                path.curve_to(at(-0.1, 9.3), at(-0.16, 9.3));
                path.line_to(at(0.1, 9.3));
                path.curve_to(at(0.17, 8.8), at(0.16, 9.3));
                path.line_to(at(0.26, 7.));
                path.line_to(at(step / 2., 7.));
            }
            path.close();
            let radius = point(px(3. * scale), px(3. * scale));
            path.move_to(polar(0., 3.));
            path.arc_to(radius, px(0.), false, true, polar(std::f32::consts::PI, 3.));
            path.arc_to(radius, px(0.), false, true, polar(0., 3.));
            path.close();
            if let Ok(path) = path.build() {
                window.paint_path(path, window.text_style().color);
            }
        },
    )
    .size(px(24.))
}

fn window_glyph(area: WindowControlArea, maximized: bool) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |bounds, _, window, _| {
            let center = bounds.center();
            let at = |x: f32, y: f32| center + point(px(x), px(y));
            let mut path = PathBuilder::stroke(px(1.2));
            match area {
                WindowControlArea::Min => {
                    path.move_to(at(-8., 0.));
                    path.line_to(at(8., 0.));
                }
                WindowControlArea::Close => {
                    for x in [-6., 6.] {
                        path.move_to(at(x, -6.));
                        path.line_to(at(-x, 6.));
                    }
                }
                WindowControlArea::Max => {
                    let radius = point(px(4.), px(4.));
                    // Only trace the visible edge of the rear window.
                    if maximized {
                        path.move_to(at(-5., -4.));
                        path.curve_to(at(-1., -7.), at(-4., -7.));
                        path.line_to(at(4., -7.));
                        path.arc_to(radius, px(0.), false, true, at(8., -3.));
                        path.line_to(at(8., 1.));
                        path.curve_to(at(5., 5.), at(8., 4.));
                    }
                    let rect = |x, y| {
                        if maximized {
                            at(x - 1.5, y + 1.5)
                        } else {
                            at(x, y)
                        }
                    };
                    path.move_to(rect(-2.5, -5.5));
                    for (end, corner) in [
                        ((2.5, -5.5), (6.5, -1.5)),
                        ((6.5, 1.5), (2.5, 5.5)),
                        ((-2.5, 5.5), (-6.5, 1.5)),
                        ((-6.5, -1.5), (-2.5, -5.5)),
                    ] {
                        path.line_to(rect(end.0, end.1));
                        path.arc_to(radius, px(0.), false, true, rect(corner.0, corner.1));
                    }
                    path.close();
                }
                WindowControlArea::Drag => return,
            }
            if let Ok(path) = path.build() {
                window.paint_path(path, window.text_style().color);
            }
        },
    )
    .size(px(20.))
}
fn col() -> Div {
    div().flex().flex_col()
}
fn name(path: &Option<PathBuf>) -> String {
    path.as_ref()
        .and_then(|v| v.file_name())
        .map(|v| v.to_string_lossy().into_owned())
        .unwrap_or_else(|| "未选择".into())
}
fn next(v: &mut usize, opts: &[usize]) {
    *v = opts[(opts.iter().position(|i| i == v).unwrap_or(0) + 1) % opts.len()];
}
const TAB_WIDTH: f32 = 90.;
struct TabDrag {
    start: Pixels,
    origin: f32,
    clicked_decode: bool,
    moved: bool,
}
impl TabDrag {
    fn position(&mut self, x: Pixels) -> f32 {
        let dx = f32::from(x - self.start);
        self.moved |= dx.abs() >= 4.;
        if self.moved {
            (self.origin + dx / TAB_WIDTH).clamp(0., 1.)
        } else {
            self.origin
        }
    }
    fn release(mut self, x: Pixels) -> bool {
        let position = self.position(x);
        if self.moved {
            position >= 0.5
        } else {
            self.clicked_decode
        }
    }
}
enum FileDialog {
    Open,
    Save,
}

pub struct Studio {
    title_icon: Arc<Image>,
    cfg: Settings,
    writer: Arc<portable::Writer>,
    saving: bool,
    settings_unsaved: bool,
    dialog_open: bool,
    decode: bool,
    settings: bool,
    fx: Motion,
    advanced: bool,
    gray: bool,
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    meta: Option<Meta>,
    job: Option<Job>,
    plan: Option<Plan>,
    probing: bool,
    paused: bool,
    done: usize,
    volume: u8,
    start: Instant,
    status: String,
    error: bool,
    original: Option<Arc<RenderImage>>,
    image: Option<Arc<RenderImage>>,
    zoom: f32,
    pan: Point<Pixels>,
    tab_drag: Option<TabDrag>,
    drag: Option<Point<Pixels>>,
    focus: FocusHandle,
}
impl Drop for Studio {
    fn drop(&mut self) {
        if self.saving
            && let Ok(dir) = portable::directory()
        {
            let _ = self.writer.flush(&dir);
        }
    }
}
impl Studio {
    fn save_settings(&mut self, data: Vec<u8>, cx: &mut Context<Self>) {
        let Ok(dir) = portable::directory() else {
            self.settings_unsaved = true;
            return;
        };
        self.writer.queue(data);
        if self.saving {
            return;
        }
        self.saving = true;
        let writer = self.writer.clone();
        cx.spawn(async move |this, cx| {
            loop {
                let worker = writer.clone();
                let dir = dir.clone();
                let failed = cx
                    .background_executor()
                    .spawn(async move { worker.flush(&dir).is_err() })
                    .await;
                let again = this
                    .update(cx, |s, cx| {
                        s.saving = writer.pending();
                        if s.settings_unsaved != failed {
                            s.settings_unsaved = failed;
                            cx.notify();
                        }
                        s.saving
                    })
                    .unwrap_or(false);
                if !again {
                    break;
                }
            }
        })
        .detach();
    }
    pub fn new(w: &mut Window, cx: &mut Context<Self>) -> Self {
        let cfg = portable::directory()
            .map(|dir| portable::load(&dir))
            .unwrap_or_default();
        cx.observe_window_appearance(w, |_, _, cx| cx.notify())
            .detach();
        let focus = cx.focus_handle();
        focus.focus(w, cx);
        Self {
            title_icon: Arc::new(Image::from_bytes(
                ImageFormat::Png,
                include_bytes!("../assets/title-record.png").to_vec(),
            )),
            cfg,
            writer: Arc::default(),
            saving: false,
            settings_unsaved: false,
            dialog_open: false,
            decode: false,
            settings: false,
            fx: Motion::default(),
            advanced: false,
            gray: false,
            input: None,
            output: None,
            meta: None,
            job: None,
            plan: None,
            probing: false,
            paused: false,
            done: 0,
            volume: 5,
            start: Instant::now(),
            status: "就绪".into(),
            error: false,
            original: None,
            image: None,
            zoom: 1.,
            pan: Point::default(),
            tab_drag: None,
            drag: None,
            focus,
        }
    }
    fn reset_view(&mut self) {
        self.zoom = 1.;
        self.pan = Point::default();
    }
    fn clear(&mut self, w: &mut Window) {
        for old in [self.image.take(), self.original.take()]
            .into_iter()
            .flatten()
        {
            let _ = w.drop_image(old);
        }
        self.reset_view();
        self.fx.reset_job();
        self.input = None;
        self.output = None;
        self.drag = None;
        self.meta = None;
        self.done = 0;
        self.error = false;
        self.status = "就绪".into();
    }
    // Never enter the Windows modal message loop inside a GPUI event handler.
    fn show_file_dialog(&mut self, kind: FileDialog, w: &mut Window, cx: &mut Context<Self>) {
        let save = matches!(kind, FileDialog::Save);
        self.dialog_open = true;
        self.fx.pressed = None;
        self.fx.over = None;
        self.fx.holding = None;
        self.tab_drag = None;
        self.drag = None;
        let ext = if self.decode { "png" } else { "flac" };
        let suggested = name(&self.output);
        let dialog = rfd::AsyncFileDialog::new().set_parent(w);
        cx.spawn_in(w, async move |this, cx| {
            let selected = if save {
                dialog
                    .set_file_name(suggested)
                    .add_filter(ext, &[ext])
                    .save_file()
                    .await
            } else {
                dialog
                    .add_filter("图片和音频", &["png", "jpg", "jpeg", "webp", "bmp", "flac"])
                    .pick_file()
                    .await
            };
            let _ = cx.update(|w, cx| {
                this.update(cx, |s, cx| {
                    s.dialog_open = false;
                    s.fx.restart_frames();
                    s.focus.focus(w, cx);
                    if let Some(file) = selected {
                        if save {
                            s.output = Some(file.path().with_extension(ext));
                        } else {
                            s.choose(file.path().to_owned(), w, cx);
                        }
                    }
                    cx.notify();
                })
            });
        })
        .detach();
    }

    fn choose(&mut self, path: PathBuf, w: &mut Window, cx: &mut Context<Self>) {
        if self.dialog_open || self.job.is_some() {
            return;
        }
        self.clear(w);
        self.decode = path
            .extension()
            .is_some_and(|v| v.eq_ignore_ascii_case("flac"));
        self.settings = false;
        let ext = if self.decode { "png" } else { "flac" };
        let mut dest = path.with_extension(ext);
        if dest.exists() {
            let mut n = path.file_stem().unwrap_or_default().to_owned();
            n.push(format!(" - PIV.{ext}"));
            dest = path.with_file_name(n);
        }
        self.output = Some(dest);
        self.input = Some(path);
        self.launch(true, w, cx);
    }
    fn launch(&mut self, probe: bool, w: &mut Window, cx: &mut Context<Self>) {
        let Some(input) = self.input.clone() else {
            return;
        };
        if self.job.is_some() {
            return;
        }
        self.fx.reset_job();
        self.fx.over = None;
        self.fx.pressed = None;
        self.probing = probe;
        self.paused = false;
        self.done = 0;
        self.error = false;
        if !probe && self.decode {
            if let Some(old) = self.image.take() {
                let _ = w.drop_image(old);
            }
        }
        self.status = if probe {
            "正在读取文件…"
        } else {
            "正在准备… "
        }
        .into();
        self.start = Instant::now();
        self.plan = crate::worker::available()
            .ok()
            .map(|n| Plan::new(&self.cfg, n));
        self.job = Some(Job::start(Request {
            input,
            output: if probe { None } else { self.output.clone() },
            decode: self.decode,
            settings: self.cfg.clone(),
            volume: self.volume,
        }));
        // High refresh consumes the latest slot in the frame callback. The timer
        // still collects completion when frames stop (minimized, paused, etc.).
        let latest = Arc::downgrade(&self.job.as_ref().unwrap().latest);
        let delay = Duration::from_secs_f64(
            1. / if self.decode && self.cfg.mode == 2 {
                10.
            } else if self.cfg.fps() == 120 && !self.fx.reduced {
                15.
            } else {
                self.cfg.fps().min(60) as f64
            },
        );
        cx.spawn_in(w, async move |this, cx| {
            loop {
                cx.background_executor().timer(delay).await;
                if !cx
                    .update(|w, cx| {
                        this.update(cx, |s, cx| {
                            // A frame may already have finished this job and started another.
                            if !s
                                .job
                                .as_ref()
                                .is_some_and(|job| latest.ptr_eq(&Arc::downgrade(&job.latest)))
                            {
                                return false;
                            }
                            // Only skip polling when the native frame callback itself
                            // has read the slot recently. Mouse-driven renders don't count.
                            if s.fx.frame_poll_recent(Instant::now()) {
                                return true;
                            }
                            s.poll(w, cx, true)
                        })
                        .unwrap_or(false)
                    })
                    .unwrap_or(false)
                {
                    break;
                }
            }
        })
        .detach();
        cx.notify();
    }
    fn poll(&mut self, w: &mut Window, cx: &mut Context<Self>, wake: bool) -> bool {
        let Some(job) = &self.job else { return false };
        let update = {
            let mut latest = job.latest.lock().unwrap();
            if !w.is_visible() && !latest.as_ref().is_some_and(|u| u.end) {
                return true;
            }
            latest.take()
        };
        let Some(u) = update else { return true };
        let now = Instant::now();
        self.fx.pressure = u.pressure;
        self.fx.bands = u.bands;
        if u.end {
            if !self.probing {
                self.fx.finished = Some(now);
            }
        }
        if let Some(m) = u.meta {
            if !self.probing {
                let frozen = self.paused || u.pressure;
                self.fx
                    .progress
                    .set(u.done as f32 / m.count() as f32, now, frozen);
                self.fx
                    .reveal
                    .set(u.picture_done as f32 / m.count() as f32, now, frozen);
            }
            self.meta = Some(m);
            self.done = self.done.max(u.done);
            let (tw, th) = m.thumb();
            let make = |bytes| {
                Arc::new(RenderImage::new([image::Frame::new(
                    image::RgbaImage::from_raw(tw as _, th as _, bytes).unwrap(),
                )]))
            };
            if !u.pixels.is_empty() {
                if let Some(old) = self.image.take() {
                    let _ = w.drop_image(old);
                }
                let mut data = u.pixels;
                if data.len() == tw * th * 4 {
                    if let Some(old) = self.original.replace(make(data.clone())) {
                        let _ = w.drop_image(old);
                    }
                    for p in data.chunks_exact_mut(4) {
                        let y = ((p[2] as u32 * 299 + p[1] as u32 * 587 + p[0] as u32 * 114 + 500)
                            / 1000) as u8;
                        p[..3].fill(y);
                    }
                } else {
                    data = data.into_iter().flat_map(|v| [v, v, v, 255]).collect();
                }
                self.image = Some(make(data));
            }
        }
        self.error = u.error;
        self.status = if !u.note.is_empty() {
            u.note
        } else {
            match (u.end, self.probing, self.decode) {
                (true, true, _) => "文件已就绪",
                (true, false, _) => "已保存",
                (_, true, _) => "读取中",
                (_, _, true) => "正在还原",
                _ => "正在编码",
            }
            .into()
        };
        if u.end {
            self.job = None;
            self.fx.pressure = false;
            self.plan = None;
            self.paused = false;
            self.probing = false;
        }

        if wake {
            cx.notify();
        }
        !u.end
    }
    fn action(&mut self, key: &'static str, w: &mut Window, cx: &mut Context<Self>) {
        if self.dialog_open {
            return;
        }
        let busy = self.job.is_some();
        let old = self.cfg.clone();
        let prev = serde_json::to_vec(&self.cfg).unwrap();
        match key {
            "theme" => self.cfg.theme = (self.cfg.theme + 1) % 3,
            "settings" => self.settings = !self.settings,
            "gpu" if !busy => {
                let fps = self.cfg.fps();
                self.cfg.standard_fps = fps == 30;
                self.cfg.fast_gpu = fps == 60;
            }
            "effects" => self.cfg.motion = (self.cfg.motion + 1) % 3,
            "style" => self.cfg.simple_line = !self.cfg.simple_line,
            "wave" if !busy => self.cfg.hide_wave = !self.cfg.hide_wave,
            "budget" if !busy => next(&mut self.cfg.budget, &[0, 128, 256, 512, 1024, 2048]),
            "cache" if !busy => self.cfg.prefer_disk = !self.cfg.prefer_disk,
            "line" => self.cfg.hide_line = !self.cfg.hide_line,
            "encode" | "decode" if !busy => {
                self.settings = false;
                if self.decode != (key == "decode") {
                    self.clear(w);
                    self.decode = !self.decode;
                }
            }
            "clear-image" if !busy && !self.decode => {
                self.clear(w);
                self.gray = false;
                self.settings = false;
            }
            "open" | "browse" if !busy => self.show_file_dialog(FileDialog::Open, w, cx),
            "output" if !busy => self.show_file_dialog(FileDialog::Save, w, cx),
            "run" if !busy => {
                if self.meta.is_some() {
                    self.launch(false, w, cx)
                } else {
                    self.action("open", w, cx)
                }
            }
            "listen" if !busy => {
                if let Some(p) = self.output.clone() {
                    self.choose(p, w, cx);
                }
            }
            "folder" => {
                if let Some(p) = self.output.as_deref().and_then(|p| p.parent()) {
                    let _ = std::process::Command::new("explorer.exe").arg(p).spawn();
                }
            }
            "pause" if busy => {
                self.paused = !self.paused;
                let _ = self
                    .job
                    .as_ref()
                    .unwrap()
                    .sender
                    .send(if self.paused { 201 } else { 202 });
            }
            "cancel" => {
                if let Some(j) = &self.job {
                    let _ = j.sender.send(203);
                    self.status = "正在停止…".into();
                }
            }
            "quieter" | "louder" => {
                let before = self.volume;
                self.volume = if key == "louder" {
                    (self.volume + 5).min(100)
                } else {
                    self.volume.saturating_sub(5)
                };
                self.fx.volume = Some(Instant::now());
                self.fx.boundary = self.volume == before;
                if let Some(j) = &self.job {
                    let _ = j.sender.send(self.volume);
                }
            }
            "gray" => self.gray = !self.gray,
            "fit" => self.reset_view(),
            "in" => self.zoom = (self.zoom * 1.25).min(12.),
            "out" => self.zoom = (self.zoom / 1.25).max(0.2),
            "full" => w.toggle_fullscreen(),
            "advanced" => self.advanced = !self.advanced,
            "scan" if !busy => self.cfg.meta.rows = !self.cfg.meta.rows,
            "mode" if !busy => self.cfg.mode = (self.cfg.mode + 1) % 3,
            "mute" if !busy => self.cfg.mute = !self.cfg.mute,
            "threads" if !busy => next(&mut self.cfg.threads, &[0, 1, 2, 4, 6, 8]),
            "spp" if !busy => next(&mut self.cfg.meta.spp, &[24, 48, 96, 192]),
            "rate" if !busy => next(&mut self.cfg.meta.rate, &[44100, 48000, 96000]),
            "fft" if !busy => next(&mut self.cfg.meta.fft, &[256, 512, 1024, 2048]),
            "low" if !busy => next(&mut self.cfg.meta.low, &[250, 500, 750, 1000]),
            "high" if !busy => next(&mut self.cfg.meta.high, &[2500, 3000, 4000, 6000]),
            "reset" if !busy => self.cfg = Settings::default(),
            _ => {}
        }
        let data = serde_json::to_vec(&self.cfg).unwrap();
        if data != prev {
            let now = Instant::now();
            self.fx.changed = Some(now);
            if old.meta.rows != self.cfg.meta.rows && self.input.is_none() {
                self.fx.sweep = Some(now);
            }
            self.fx.flash.clear();
            for (id, changed) in [
                ("budget", old.budget != self.cfg.budget),
                ("cache", old.prefer_disk != self.cfg.prefer_disk),
                ("threads", old.threads != self.cfg.threads),
                ("gpu", old.fps() != self.cfg.fps()),
                ("effects", old.motion != self.cfg.motion),
                ("theme", old.theme != self.cfg.theme),
                ("style", old.simple_line != self.cfg.simple_line),
                ("line", old.hide_line != self.cfg.hide_line),
                ("wave", old.hide_wave != self.cfg.hide_wave),
            ] {
                if changed {
                    self.fx.flash.push(id);
                }
            }
            if key != "reset" {
                self.fx.flash.push(key);
            }
            self.save_settings(data, cx);
        }
        cx.notify();
    }

    fn release_tab(&mut self, e: &MouseUpEvent, w: &mut Window, cx: &mut Context<Self>) {
        if let Some(drag) = self.tab_drag.take() {
            let decode = drag.release(e.position.x);
            self.action(if decode { "decode" } else { "encode" }, w, cx);
        }
    }

    fn button(
        &self,
        key: &'static str,
        label: impl Into<SharedString>,
        selected: bool,
        p: Colors,
        cx: &Context<Self>,
    ) -> Stateful<Div> {
        let primary = matches!(key, "run" | "browse");
        let tab = matches!(key, "encode" | "decode");
        let hold = matches!(key, "quieter" | "louder");
        let lift = if self.fx.primary == Some(key) {
            self.fx.lift.position
        } else {
            0.
        };
        let press = if self.fx.primary == Some(key) {
            self.fx.press.position
        } else {
            0.
        };
        let flash = if self.fx.flash.contains(&key) {
            1. - self.fx.age(self.fx.changed, 0.35)
        } else {
            0.
        };
        let base = if primary {
            blend(
                blend(p.button, 0xffc771, self.fx.action.position),
                0xffd280,
                lift,
            )
        } else if key == "cancel" {
            blend(p.bg, 0xd14c3d, self.fx.phase.position)
        } else if selected {
            p.tint
        } else {
            p.bg
        };
        let disabled = self.job.is_some()
            && matches!(
                key,
                "open"
                    | "output"
                    | "mode"
                    | "encode"
                    | "decode"
                    | "scan"
                    | "rate"
                    | "low"
                    | "high"
                    | "spp"
                    | "fft"
                    | "wave"
                    | "gpu"
                    | "budget"
                    | "cache"
                    | "threads"
                    | "reset"
                    | "mute"
            );
        row()
            .id(key)
            .h(px(if primary { 42. - 1.3 * press } else { 32. }))
            .flex_shrink_0()
            .px_3()
            .justify_center()
            .rounded(px(if tab { 16. } else { 7. }))
            .whitespace_nowrap()
            .when(tab, |d| d.w(px(TAB_WIDTH)))
            .when(!tab, |d| d.bg(rgb(blend(base, 0xf5bb50, flash * 0.55))))
            .when(primary, |d| {
                d.relative()
                    .top(px(-1.5 * lift))
                    .mx(px(3.8 * press))
                    .text_size(px(14. - 0.42 * press))
                    .when(lift > 0.2, |d| d.shadow_sm())
            })
            .text_color(rgb(if primary {
                0x30220e
            } else if key == "cancel" {
                0xffffff
            } else if selected {
                p.accent
            } else {
                p.text
            }))
            .when(primary || selected, |d| d.font_weight(FontWeight::SEMIBOLD))
            .when(disabled, |d| d.opacity(0.45))
            .when(!disabled, |d| {
                d.cursor_pointer()
                    .when(!tab && !primary && key != "cancel" && flash <= 0., |d| {
                        d.hover(move |d| d.bg(rgb(p.edge)))
                    })
                    .when(primary, |d| {
                        d.on_hover(cx.listener(move |s, over: &bool, _, cx| {
                            if *over {
                                s.fx.primary = Some(key);
                                s.fx.over = Some(key);
                            } else if s.fx.over == Some(key) {
                                s.fx.over = None;
                            }
                            cx.notify();
                        }))
                    })
                    .when(primary || hold, |d| {
                        d.on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |s, _, w, cx| {
                                if hold {
                                    s.action(key, w, cx);
                                    s.fx.holding =
                                        Some((key, Instant::now() + Duration::from_millis(400)));
                                } else {
                                    s.fx.primary = Some(key);
                                    s.fx.pressed = Some(key);
                                }
                                cx.notify();
                            }),
                        )
                        .on_mouse_up(
                            MouseButton::Left,
                            cx.listener(|s, _, _, cx| {
                                s.fx.holding = None;
                                s.fx.pressed = None;
                                cx.notify();
                            }),
                        )
                        .on_mouse_up_out(
                            MouseButton::Left,
                            cx.listener(|s, _, _, cx| {
                                s.fx.holding = None;
                                s.fx.pressed = None;
                                cx.notify();
                            }),
                        )
                    })
                    .when(tab, |d| {
                        d.on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |s, e: &MouseDownEvent, _, cx| {
                                s.tab_drag = Some(TabDrag {
                                    start: e.position.x,
                                    origin: s.fx.pill.position.clamp(0., 1.),
                                    clicked_decode: key == "decode",
                                    moved: false,
                                });
                                cx.notify();
                            }),
                        )
                    })
                    .when(!hold && !tab, |d| {
                        d.on_click(cx.listener(move |s, _, w, cx| s.action(key, w, cx)))
                    })
            })
            .when(key == "run" || key == "cancel", |d| {
                d.gap_2().child(action_icon(
                    self.fx.action.position,
                    key == "cancel",
                    self.fx.phase.position,
                ))
            })
            .child(label.into())
    }
    fn title(&self, p: Colors, w: &Window, cx: &Context<Self>) -> Div {
        let progress = self.fx.gear.position;
        let mut bar = row()
            .h(px(50.))
            .flex_shrink_0()
            .bg(rgb(p.panel))
            .border_b_1()
            .border_color(rgb(p.edge))
            .child(
                row()
                    .h_full()
                    .pl_5()
                    .gap_3()
                    .flex_1()
                    .window_control_area(WindowControlArea::Drag)
                    .child(img(self.title_icon.clone()).size(px(32.)))
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_size(px(15.))
                            .child("Photo in Voice"),
                    ),
            )
            .child(
                row()
                    .id("settings")
                    .size(px(34.))
                    .flex_shrink_0()
                    .mr_3()
                    .rounded_full()
                    .justify_center()
                    .cursor_pointer()
                    .bg(rgb(blend(
                        p.bg,
                        p.tint,
                        progress.max(self.fx.drawer.position),
                    )))
                    .text_color(rgb(blend(
                        p.text,
                        p.accent,
                        progress.max(self.fx.drawer.position),
                    )))
                    .on_hover(cx.listener(|s, hovered: &bool, _, cx| {
                        s.fx.gear_over = *hovered;
                        cx.notify();
                    }))
                    .on_click(cx.listener(|s, _, w, cx| s.action("settings", w, cx)))
                    .child(gear(progress)),
            );
        for (id, area) in [
            ("min", WindowControlArea::Min),
            ("max", WindowControlArea::Max),
            ("close", WindowControlArea::Close),
        ] {
            bar = bar.child(
                row()
                    .id(id)
                    .w(px(45.))
                    .h_full()
                    .justify_center()
                    .text_color(rgb(p.text))
                    .window_control_area(area)
                    .child(window_glyph(area, w.is_maximized()))
                    .hover(move |d| {
                        if id == "close" {
                            d.bg(rgb(0xc42b1c)).text_color(rgb(0xffffff))
                        } else {
                            d.bg(rgb(p.edge))
                        }
                    })
                    .on_click(move |_, w, cx| match id {
                        "min" => w.minimize_window(),
                        "max" => w.zoom_window(),
                        _ => cx.quit(),
                    }),
            );
        }
        bar
    }
    fn options(&self, p: Colors, m: Meta, cx: &Context<Self>, settings: bool, decode: bool) -> Div {
        let plan = self.plan.unwrap_or_else(|| {
            Plan::new(&self.cfg, crate::worker::available().unwrap_or_default())
        });
        let btn = |k, v: String| self.button(k, v, false, p, cx);
        let line = |label: &'static str, value: Stateful<Div>| {
            row()
                .flex_shrink_0()
                .justify_between()
                .child(div().text_color(rgb(p.muted)).child(label))
                .child(value)
        };
        let heading = |label: &'static str| {
            div()
                .mt_1()
                .mb_1()
                .text_size(px(15.))
                .font_weight(FontWeight::SEMIBOLD)
                .child(label)
        };
        let divider = || div().my_2().h(px(1.)).w_full().bg(rgb(p.edge));
        let mut body = col().gap_2().p_5();
        if settings {
            let hint = "仅在绘制时刷新。高刷模式会增加显卡负载，实际帧率取决于显示器和设备性能。";
            body = body
                .child(heading("外观与性能"))
                .child(line(
                    "界面主题",
                    btn("theme", ["跟随系统", "浅色", "深色"][self.cfg.theme].into()),
                ))
                .child(line("动画帧率", btn("gpu", format!("{} FPS", self.cfg.fps()))))
                .child(line(
                    "动态效果",
                    btn("effects", ["跟随系统", "开启", "关闭"][self.cfg.motion].into()),
                ))
                .child(line(
                    "扫描效果",
                    btn("style", if self.cfg.simple_line { "简洁" } else { "光束" }.into()),
                ))
                .child(line(
                    "声波可视化",
                    btn("wave", if self.cfg.hide_wave { "关闭" } else { "开启" }.into()),
                ))
                .child(div().text_color(rgb(p.muted)).text_size(px(12.)).child(hint))
                .child(line(
                    "扫描线",
                    btn(
                        "line",
                        if self.cfg.hide_line {
                            "隐藏"
                        } else {
                            "显示"
                        }
                        .into(),
                    ),
                ))
                .child(divider())
                .child(heading("任务保护"))
                .child(line("内存预算",btn("budget",if self.cfg.budget==0{"自动".into()}else{format!("{} MiB",self.cfg.budget)})))
                .child(line("逐列缓存",btn("cache",if self.cfg.prefer_disk{"优先磁盘"}else{"自动"}.into())))
                .child(line(
                    "工作线程",
                    btn(
                        "threads",
                        if self.cfg.threads == 0 {
                            format!("自动 · {}", self.cfg.workers())
                        } else {
                            self.cfg.threads.to_string()
                        },
                    ),
                ))
                .child(div().text_color(rgb(p.muted)).child(
                    format!("预计任务上限 {} MiB，最多 {} 线程。预算受可用内存限制，内存紧张时会暂停。逐列缓存按需使用程序目录的空间。",plan.cap/MB,plan.threads),
                ))
                .child(divider())
                .child(btn("reset", "恢复默认设置".into()));
        } else {
            body = body.child(heading(if decode {
                "还原图像"
            } else {
                "生成音频"
            }));
            for (label, path, id) in [
                ("输入文件", &self.input, "open"),
                ("输出文件", &self.output, "output"),
            ] {
                body = body.child(
                    col()
                        .gap_1()
                        .child(
                            div()
                                .text_color(rgb(p.muted))
                                .text_size(px(12.))
                                .child(label),
                        )
                        .child(
                            row()
                                .gap_2()
                                .child(div().flex_1().min_w_0().truncate().child(name(path)))
                                .child(btn(id, if id == "open" { "打开" } else { "更改" }.into())),
                        ),
                );
            }
            body = body.child(divider());
            if decode {
                body = body.child(line(
                    "播放模式",
                    btn(
                        "mode",
                        ["快速还原", "同步播放", "静默导出"][self.cfg.mode].into(),
                    ),
                ));
                if self.cfg.mode == 0 {
                    body = body.child(line(
                        "还原时播放",
                        btn("mute", if self.cfg.mute { "关闭" } else { "开启" }.into()),
                    ));
                }
                if self.cfg.mode != 2 {
                    body = body.child(
                        row()
                            .justify_between()
                            .child(div().text_color(rgb(p.muted)).child("播放音量"))
                            .child(
                                row()
                                    .gap_2()
                                    .child(btn("quieter", "−".into()))
                                    .child({
                                        let t = self.fx.age(self.fx.volume, 0.25);
                                        let a = (t * std::f32::consts::PI).sin();
                                        div()
                                            .relative()
                                            .w(px(49.))
                                            .text_center()
                                            .font_family("Consolas")
                                            .text_size(px(14. + a * 1.6))
                                            .left(px(if self.fx.boundary {
                                                a * 2. * (t * 18.).sin()
                                            } else {
                                                0.
                                            }))
                                            .child(format!("{}%", self.volume))
                                    })
                                    .child(btn("louder", "＋".into())),
                            ),
                    );
                }
                if self.meta.is_some() {
                    body = body.child(divider()).child(heading("音频信息"));
                    for (label, v) in [
                        ("扫描方向", if m.rows { "逐行" } else { "逐列" }.into()),
                        ("频率范围", format!("{} – {} Hz", m.low, m.high)),
                        ("采样率", format!("{} Hz", m.rate)),
                        ("采样点 / FFT", format!("{} / {}", m.spp, m.fft)),
                    ] {
                        body = body.child(
                            row()
                                .justify_between()
                                .child(div().text_color(rgb(p.muted)).child(label))
                                .child(v),
                        );
                    }
                }
            } else {
                body = body
                    .child(line(
                        "扫描方向",
                        btn("scan", if m.rows { "逐行" } else { "逐列" }.into())
                            .gap_2()
                            .child(arrow(self.fx.arrow.position)),
                    ))
                    .child(line("每像素采样点", btn("spp", m.spp.to_string())))
                    .child(line("采样率", btn("rate", format!("{} Hz", m.rate))))
                    .child(line(
                        "高级参数",
                        btn(
                            "advanced",
                            if self.advanced { "收起" } else { "展开" }.into(),
                        ),
                    ));
                let expand = self.fx.advanced.position;
                if expand > 0.001 {
                    body = body.child(
                        col()
                            .h(px(112. * expand))
                            .gap_2()
                            .overflow_hidden()
                            .opacity(expand)
                            .child(line("最低频率", btn("low", format!("{} Hz", m.low))))
                            .child(
                                line("最高频率", btn("high", format!("{} Hz", m.high)))
                                    .opacity(((expand - 0.16) / 0.84).clamp(0., 1.)),
                            )
                            .child(
                                line("FFT 点数", btn("fft", m.fft.to_string()))
                                    .opacity(((expand - 0.32) / 0.68).clamp(0., 1.)),
                            ),
                    );
                }
            }
            if m.w > 0 {
                body = body.child(divider()).child(
                    row()
                        .justify_between()
                        .child(div().text_color(rgb(p.muted)).child("音频时长"))
                        .child(duration(m.samples() / m.rate)),
                );
                body = body.child(
                    row()
                        .justify_between()
                        .child(div().text_color(rgb(p.muted)).child("像素处理"))
                        .child(if m.rows {
                            "逐行流式".to_owned()
                        } else if plan.spill(m) {
                            format!("磁盘 · {} MiB", m.count().div_ceil(MB))
                        } else {
                            "内存分块".to_owned()
                        }),
                );
            }
        }
        body
    }
    fn panel(&self, p: Colors, m: Meta, cx: &Context<Self>) -> Div {
        let btn = |k, v: String| self.button(k, v, false, p, cx);
        let drawer = self.fx.drawer.position.clamp(0., 1.);
        let tab = self.fx.tab.position.clamp(0., 1.);
        let mut layers = div().relative().flex_1().min_h_0().overflow_hidden();
        let mut pages = [
            (
                false,
                false,
                (1. - drawer) * (1. - tab),
                -12. * tab - 16. * drawer,
                "encode-options",
            ),
            (
                false,
                true,
                (1. - drawer) * tab,
                12. * (1. - tab) - 16. * drawer,
                "decode-options",
            ),
            (true, false, drawer, 16. * (1. - drawer), "preferences"),
        ];
        pages.sort_by_key(|(settings, decode, _, _, _)| {
            *settings == self.settings && (*settings || *decode == self.decode)
        });
        for (settings, decode, opacity, offset, id) in pages {
            if opacity <= 0.001 {
                continue;
            }
            let active = settings == self.settings && (settings || decode == self.decode);
            let page = div()
                .id(id)
                .absolute()
                .top_0()
                .left(px(offset))
                .size_full()
                .overflow_y_scroll()
                .opacity(opacity)
                .child(self.options(p, m, cx, settings, decode));
            layers = layers.child(page);
            if !active {
                layers = layers.child(div().absolute().inset_0().occlude());
            }
        }
        let mut panel = col()
            .w(px(306.))
            .h_full()
            .flex_shrink_0()
            .border_l_1()
            .border_color(rgb(p.edge))
            .bg(rgb(p.panel))
            .child(layers);
        let mut footer = col().p_5().gap_2().border_t_1().border_color(rgb(p.edge));
        if self.job.is_some() {
            footer = footer.child(
                row()
                    .gap_2()
                    .child(btn("pause", if self.paused { "继续" } else { "暂停" }.into()).flex_1())
                    .child(btn("cancel", "停止".into()).flex_1()),
            );
        } else if !self.settings {
            if self.done > 0 && self.done == m.count() && !self.error {
                footer = footer.child(
                    row()
                        .gap_2()
                        .child(btn("folder", "打开目录".into()).flex_1())
                        .when(!self.decode, |r| {
                            r.child(btn("listen", "去试听".into()).flex_1())
                        }),
                );
            }
            footer = footer.child(self.button(
                "run",
                if self.meta.is_none() {
                    "选择文件"
                } else if self.decode {
                    "开始还原"
                } else {
                    "开始编码"
                },
                true,
                p,
                cx,
            ));
        }
        if !self.settings || self.job.is_some() {
            panel = panel.child(footer);
        }
        panel
    }

    fn workspace(&self, p: Colors, w: &Window, cx: &Context<Self>, m: Meta, progress: f32) -> Div {
        let full = w.is_fullscreen();
        let f = &self.fx;
        let zoom = f.zoom.position;
        let pan = point(px(f.x.position), px(f.y.position));
        let chrome = 1. - f.full.position;
        let btn = |key, label| self.button(key, label, false, p, cx);
        let mut view = col()
            .relative()
            .flex_1()
            .min_h_0()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .bg(rgb(p.bg))
            .on_scroll(cx.listener(move |s, e: &ScrollEvent, w, cx| {
                let before = s.zoom;
                let factor = if e.delta.pixel_delta(px(16.)).y > px(0.) {
                    1.25
                } else {
                    0.8
                };
                s.zoom = (before * factor).clamp(0.2, 12.);
                let size = w.viewport_size();
                let center = point(
                    (size.width - px(if full { 0. } else { 306. })) * 0.5,
                    size.height * 0.5 + px(if full { 0. } else { 8. }),
                );
                let offset = e.position - center - s.pan;
                s.pan = s.pan + offset * (1. - s.zoom / before);
                cx.notify();
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                    if e.click_count == 2 {
                        s.reset_view();
                        cx.notify()
                    }
                    s.fx.moved = None;
                    s.fx.pan_speed = Point::default();
                    s.drag = Some(e.position)
                }),
            )
            .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                if e.pressed_button == Some(MouseButton::Left) {
                    if let Some(prev) = s.drag {
                        s.drag = Some(e.position);
                        let now = Instant::now();
                        let delta = e.position - prev;
                        if let Some(last) = s.fx.moved {
                            let dt = now.duration_since(last).as_secs_f32().max(0.005);
                            s.fx.pan_speed = delta * (0.042 / dt).min(3.);
                        }
                        s.fx.moved = Some(now);
                        s.pan = s.pan + delta;
                        cx.notify();
                    }
                } else {
                    s.drag = None;
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|s, _, _, cx| {
                    if s.drag.take().is_some()
                        && !s.fx.reduced
                        && s.fx.moved.is_some_and(|t| t.elapsed().as_millis() < 55)
                    {
                        s.pan = s.pan + s.fx.pan_speed;
                        cx.notify();
                    }
                }),
            );
        let pic = if !self.gray && !self.decode {
            self.original.as_ref()
        } else {
            self.image.as_ref()
        };
        if let Some(pic) = pic.filter(|_| !cx.has_active_drag() || self.job.is_some()) {
            let size = w.viewport_size();
            let avail_w = (f32::from(size.width) - 354. * chrome).max(1.);
            let avail_h = (f32::from(size.height) - 270. * chrome).max(1.);
            let fit = (avail_w / m.w as f32).min(avail_h / m.h as f32);
            let iw = px(m.w as f32 * fit * zoom);
            let ih = px(m.h as f32 * fit * zoom);
            let mut picture = div()
                .relative()
                .flex_shrink_0()
                .w(iw)
                .h(ih)
                .left(pan.x)
                .top(pan.y)
                .when(
                    self.job.is_some() && !(self.cfg.simple_line || f.reduced),
                    |d| d.overflow_hidden(),
                );
            let reveal = if self.decode { f.reveal.value } else { 1. };
            let image = img(pic.clone())
                .flex_shrink_0()
                .w(iw)
                .h(ih)
                .object_fit(ObjectFit::Fill);
            picture = picture.child(
                div()
                    .absolute()
                    .left_0()
                    .top_0()
                    .overflow_hidden()
                    .w(if m.rows { iw } else { iw * reveal })
                    .h(if m.rows { ih * reveal } else { ih })
                    .child(image),
            );
            let position = if self.decode { reveal } else { progress };
            if !self.cfg.hide_line
                && self.job.is_some()
                && !self.probing
                && position > 0.
                && position < 1.
            {
                picture = picture.child(beam(
                    m.rows,
                    position,
                    self.cfg.simple_line || f.reduced,
                    1.,
                ));
            }
            if !self.decode && self.job.is_none() {
                // Keep the control reachable when zooming past the canvas edges.
                let right = ((iw - size.width + px(306. * chrome)) * 0.5 + pan.x).max(px(0.));
                let top = ((ih - size.height + px(220. * chrome)) * 0.5 - pan.y).max(px(0.));
                let near_exit = full
                    && (size.width - iw) * 0.5 - pan.x < px(110.)
                    && (size.height - ih) * 0.5 + pan.y < px(50.);
                picture = picture.child(
                    row()
                        .id("clear-image")
                        .absolute()
                        .right(right + px(8.).min((iw - px(30.)) * 0.5))
                        .top(
                            top + if near_exit {
                                px(54.)
                            } else {
                                px(8.).min((ih - px(30.)) * 0.5)
                            },
                        )
                        .size(px(30.))
                        .justify_center()
                        .rounded_full()
                        .shadow_sm()
                        .border_1()
                        .border_color(rgb(p.edge))
                        .bg(rgb(p.panel).opacity(0.94))
                        .text_color(rgb(p.text))
                        .cursor_pointer()
                        .hover(move |d| {
                            d.bg(rgb(p.tint))
                                .text_color(rgb(p.accent))
                                .border_color(rgb(p.accent))
                        })
                        .child(window_glyph(WindowControlArea::Close, false))
                        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                        .on_click(cx.listener(|s, _, w, cx| s.action("clear-image", w, cx))),
                );
            }
            view = view.child(picture);
        } else {
            let disc = row()
                .id("record")
                .justify_center()
                .on_hover(cx.listener(|s, hovered: &bool, _, cx| {
                    if *hovered && s.job.is_none() {
                        s.fx.ripple = Some(Instant::now());
                        cx.notify();
                    }
                }))
                .child(self.record(p));
            let text = if self.job.is_some() {
                if self.probing {
                    "正在检查文件"
                } else {
                    "正在处理"
                }
            } else if self.meta.is_some() {
                "准备还原图像"
            } else if self.decode {
                "拖入 FLAC 音频"
            } else {
                "拖入图片，生成声音"
            };
            let mut captions = div().relative().mt_6().w_full().h(px(58.));
            for decode in [false, true] {
                let t = f.tab.position.clamp(0., 1.);
                let opacity = if decode { t } else { 1. - t };
                if opacity <= 0. {
                    continue;
                }
                let title = if self.job.is_some() || self.meta.is_some() {
                    text
                } else if decode {
                    "拖入 FLAC 音频"
                } else {
                    "拖入图片，生成声音"
                };
                captions = captions.child(
                    col()
                        .absolute()
                        .w_full()
                        .items_center()
                        .opacity(opacity)
                        .left(px(12. * (if decode { 1. } else { 0. } - t)))
                        .child(
                            div()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_size(px(21.))
                                .child(title),
                        )
                        .child(div().mt_2().text_color(rgb(p.muted)).child(if decode {
                            "FLAC  ·  Photo in Voice"
                        } else {
                            "PNG    /    JPG    /    BMP    /    WebP"
                        })),
                );
            }
            view = view
                .child(disc)
                .child(captions)
                .when(self.job.is_none() && self.input.is_none(), |v| {
                    v.child(self.button("browse", "浏览文件", true, p, cx).mt_5())
                });
        }
        let sweep = f.age(f.sweep, 0.27);
        if sweep < 1. && self.input.is_none() && !self.cfg.hide_line {
            view = view.child(beam(
                m.rows,
                sweep,
                false,
                0.48 * (sweep * std::f32::consts::PI).sin(),
            ));
        }
        if self.decode && f.spectrum_alpha > 0. {
            view = view.child(spectrum(f, p));
        }
        if f.drawer.position > 0. && !full {
            view = view.child(
                div()
                    .absolute()
                    .inset_0()
                    .bg(rgb(0x000000).opacity(0.045 * f.drawer.position)),
            );
        }
        if full && chrome < 0.001 {
            return view.child(
                div()
                    .absolute()
                    .top_3()
                    .right_3()
                    .child(btn("full", "退出全屏")),
            );
        }
        let top = row()
            .justify_between()
            .px_5()
            .h(px(64. * chrome))
            .opacity(chrome)
            .overflow_hidden()
            .flex_shrink_0()
            .child(
                row()
                    .relative()
                    .rounded_full()
                    .bg(rgb(p.panel))
                    .child(
                        div()
                            .absolute()
                            .left(px(f.pill.position * TAB_WIDTH))
                            .top_0()
                            .w(px(TAB_WIDTH))
                            .h(px(32.))
                            .rounded_full()
                            .bg(rgb(p.tint)),
                    )
                    .child(self.button("encode", "图片编码", !self.decode, p, cx))
                    .child(self.button("decode", "音频解码", self.decode, p, cx)),
            )
            .when(self.meta.is_some(), |d| {
                d.child(
                    div()
                        .text_color(rgb(p.muted))
                        .child(format!("{} × {} px", m.w, m.h)),
                )
            });
        let tool = row()
            .justify_between()
            .h(px(56. * chrome))
            .opacity(chrome)
            .overflow_hidden()
            .px_5()
            .flex_shrink_0()
            .child(
                row()
                    .gap_2()
                    .when(!self.decode && self.original.is_some(), |r| {
                        r.child(btn(
                            "gray",
                            if self.gray {
                                "显示原图"
                            } else {
                                "灰度预览"
                            },
                        ))
                    }),
            )
            .child(
                row()
                    .gap_2()
                    .child(btn("out", "−"))
                    .child(
                        div()
                            .w(px(54.))
                            .text_center()
                            .font_family("Consolas")
                            .child(format!("{:.0}%", zoom * 100.)),
                    )
                    .child(btn("in", "＋"))
                    .child(btn("fit", "适应"))
                    .child(btn("full", "全屏")),
            );
        col()
            .flex_1()
            .min_w_0()
            .h_full()
            .child(top)
            .child(view)
            .child(tool)
    }
}
impl Render for Studio {
    fn render(&mut self, w: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let dark = match self.cfg.theme {
            1 => false,
            2 => true,
            _ => matches!(
                w.appearance(),
                WindowAppearance::Dark | WindowAppearance::VibrantDark
            ),
        };
        if !w.is_window_active() || self.job.is_some() || w.is_fullscreen() {
            self.tab_drag = None;
        }
        self.animate(w, cx, dark);
        let f = &self.fx;
        let p = Colors::palette(f.dark.position);
        let chrome = 1. - f.full.position;
        let full = w.is_fullscreen();
        let mut m = self.meta.unwrap_or_default();
        if !self.decode {
            m = Meta {
                w: m.w,
                h: m.h,
                ..self.cfg.meta
            };
        }
        let progress = f.progress.value;
        let mut status = if f.pressure {
            "可用内存偏低，等待恢复…".into()
        } else if self.paused {
            "已暂停".to_string()
        } else {
            self.status.clone()
        };
        if self.job.is_some()
            && !self.probing
            && !self.paused
            && !self.error
            && self.done > 0
            && progress > 0.
            && progress < 1.
        {
            let sec = self.start.elapsed().as_secs_f32().max(0.01);
            status.push_str(&format!(
                "    ·    {:.0} px/s    ·    剩余约 {}",
                self.done as f32 / sec,
                duration((sec * (1. - progress) / progress) as usize)
            ));
        }
        col()
            .id("studio")
            .relative()
            .overflow_hidden()
            .size_full()
            .track_focus(&self.focus)
            .bg(rgb(p.bg))
            .text_color(rgb(p.text))
            .text_size(px(14.))
            .font_family("Microsoft YaHei UI")
            .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                if let Some(drag) = &mut s.tab_drag {
                    if e.pressed_button == Some(MouseButton::Left) {
                        s.fx.pill.position = drag.position(e.position.x);
                        s.fx.pill.velocity = 0.;
                    } else {
                        s.tab_drag = None;
                    }
                    cx.notify();
                }
            }))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::release_tab))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::release_tab))
            .on_drop(cx.listener(|s, files: &ExternalPaths, w, cx| {
                if let Some(path) = files.paths().first() {
                    s.choose(path.clone(), w, cx);
                }
            }))
            .on_key_down(cx.listener(
                |s, e: &KeyDownEvent, w, cx| match e.keystroke.key.as_str() {
                    "escape" if w.is_fullscreen() => w.toggle_fullscreen(),
                    "f11" => w.toggle_fullscreen(),
                    "space" if s.job.is_some() => s.action("pause", w, cx),
                    _ => {}
                },
            ))
            .when(chrome > 0.001, |r| {
                r.child(
                    self.title(p, w, cx)
                        .h(px(50. * chrome))
                        .opacity(chrome)
                        .overflow_hidden(),
                )
            })
            .child(
                row()
                    .flex_1()
                    .min_h_0()
                    .child(self.workspace(p, w, cx, m, progress))
                    .when(chrome > 0.001, |r| {
                        r.child(
                            div()
                                .flex_shrink_0()
                                .w(px(306. * chrome))
                                .h_full()
                                .overflow_hidden()
                                .opacity(chrome)
                                .child(
                                    self.panel(p, m, cx)
                                        .relative()
                                        .left(px(16. * (1. - chrome))),
                                ),
                        )
                    }),
            )
            .when(!full, |r| {
                r.child(
                    div()
                        .h(px(2.))
                        .relative()
                        .overflow_hidden()
                        .bg(rgb(p.edge))
                        .child(div().h_full().w(relative(progress)).bg(rgb(if self.error {
                            0xe45847
                        } else {
                            p.button
                        })))
                        .when(f.age(f.finished, 0.6) < 1. && !self.error, |d| {
                            d.child(beam(false, f.age(f.finished, 0.6), false, 0.95))
                        }),
                )
                .child(
                    row()
                        .px_5()
                        .py_3()
                        .gap_3()
                        .bg(rgb(p.panel))
                        .text_size(px(13.))
                        .text_color(rgb(p.muted))
                        .child(self.indicator(p))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .text_color(rgb(if self.error { 0xe45847 } else { p.muted }))
                                .child(status),
                        )
                        .when(self.settings_unsaved, |bar| {
                            bar.child(
                                div()
                                    .text_color(rgb(0xde6558))
                                    .child("设置未保存，请检查程序目录写入权限和空间"),
                            )
                        })
                        .child(format!(
                            "{} 线程    ·    {:.1}%",
                            self.plan.map_or_else(|| self.cfg.workers(), |p| p.threads),
                            progress * 100.
                        )),
                )
            })
            .when(self.error && f.age(f.finished, 0.6) < 1., |r| {
                r.child(
                    div()
                        .absolute()
                        .inset_0()
                        .border_2()
                        .border_color(rgb(0xe45847).opacity(1. - f.age(f.finished, 0.6))),
                )
            })
    }
}

#[cfg(test)]
#[::core::prelude::v1::test]
fn tab_drag_snaps_and_preserves_clicks() {
    let drag = |origin, clicked_decode| TabDrag {
        start: px(100.),
        origin,
        clicked_decode,
        moved: false,
    };
    assert!(drag(0., true).release(px(101.)));
    assert!(drag(0., false).release(px(150.)));
    assert!(!drag(1., true).release(px(50.)));
    assert!(!drag(0., false).release(px(138.)));
    let mut d = drag(1., true);
    assert_eq!(d.position(px(-80.)), 0.);
    assert!(d.release(px(100.)));
}

#[cfg(test)]
#[::core::prelude::v1::test]
#[ignore = "requires a Windows graphics session"]
fn hidden_window_renders_pages() {
    gpui_platform::application().run(|cx| {
        let handle = cx.open_window(
            WindowOptions {
                show: false,
                focus: false,
                window_bounds: Some(WindowBounds::centered(None, size(px(880.), px(640.)), cx)),
                ..Default::default()
            },
            |w, cx| cx.new(|cx| Studio::new(w, cx)),
        );
        cx.spawn(async move |cx| {
            let handle = handle.await.unwrap();
            // A hidden Win32 window starts with an unset client size until its first resize.
            handle
                .update(cx, |_, w, _| w.resize(size(px(900.), px(660.))))
                .unwrap();
            for _ in 0..100 {
                if handle
                    .update(cx, |_, w, _| w.viewport_size().width > px(0.))
                    .unwrap()
                {
                    break;
                }
                cx.background_executor()
                    .timer(Duration::from_millis(10))
                    .await;
            }
            cx.update(|cx| {
                for key in ["advanced", "decode", "settings", "settings", "encode"] {
                    handle
                        .update(cx, |s, w, cx| {
                            s.cfg.motion = 2;
                            s.action(key, w, cx);
                        })
                        .unwrap();
                    cx.update_window(handle.into(), |_, w, cx| w.draw(cx).clear(cx))
                        .unwrap();
                }
                // Dispatch only to the hidden GPUI window. No OS pointer events.
                for (start, end, expected) in [(60., 140., true), (140., 60., false)] {
                    cx.update_window(handle.into(), |_, w, cx| {
                        let button = MouseButton::Left;
                        let position = point(px(start), px(82.));
                        w.dispatch_event(
                            MouseDownEvent {
                                button,
                                position,
                                click_count: 1,
                                ..Default::default()
                            }
                            .to_platform_input(),
                            cx,
                        );
                        w.dispatch_event(
                            MouseMoveEvent {
                                pressed_button: Some(button),
                                position: point(px(end), px(82.)),
                                ..Default::default()
                            }
                            .to_platform_input(),
                            cx,
                        );
                    })
                    .unwrap();
                    handle
                        .update(cx, |s, _, _| {
                            assert_ne!(s.decode, expected);
                            assert_eq!(s.fx.pill.position > 0.5, expected);
                        })
                        .unwrap();
                    cx.update_window(handle.into(), |_, w, cx| {
                        w.dispatch_event(
                            MouseUpEvent {
                                button: MouseButton::Left,
                                position: point(px(end), px(82.)),
                                click_count: 1,
                                ..Default::default()
                            }
                            .to_platform_input(),
                            cx,
                        );
                        w.draw(cx).clear(cx);
                    })
                    .unwrap();
                    handle
                        .update(cx, |s, _, _| assert_eq!(s.decode, expected))
                        .unwrap();
                }
                // Reuse a bounded preview for a real-world image size while changing scan order.
                let meta = Meta {
                    w: 6890,
                    h: 4134,
                    ..Default::default()
                };
                let (tw, th) = meta.thumb();
                let preview = Arc::new(RenderImage::new([image::Frame::new(
                    image::RgbaImage::new(tw as _, th as _),
                )]));
                handle
                    .update(cx, |s, _, _| {
                        s.input = Some("preview.png".into());
                        s.meta = Some(meta);
                        s.original = Some(preview.clone());
                        // Hold the write queue so this test never overwrites portable preferences.
                        s.saving = true;
                    })
                    .unwrap();
                for _ in 0..24 {
                    handle
                        .update(cx, |s, w, cx| {
                            let rows = s.cfg.meta.rows;
                            s.action("scan", w, cx);
                            assert_ne!(rows, s.cfg.meta.rows);
                            assert!(s.job.is_none() && s.fx.sweep.is_none());
                            assert!(Arc::ptr_eq(s.original.as_ref().unwrap(), &preview));
                        })
                        .unwrap();
                    cx.update_window(handle.into(), |_, w, cx| w.draw(cx).clear(cx))
                        .unwrap();
                }
                handle
                    .update(cx, |s, _, _| {
                        s.saving = false;
                        s.cfg.hide_wave = false;
                        s.cfg.mode = 0;
                        s.decode = false;
                        s.done = 1;
                        s.job = Some(Job {
                            latest: Default::default(),
                            sender: std::sync::mpsc::channel().0,
                        });
                        s.fx.bands[7][7] = 255;
                    })
                    .unwrap();
                handle.update(cx, |_, _, cx| cx.notify()).unwrap();
                cx.update_window(handle.into(), |_, w, cx| w.draw(cx).clear(cx))
                    .unwrap();
                handle
                    .update(cx, |s, _, cx| {
                        assert_eq!(s.fx.spectrum_alpha, 0.);
                        s.decode = true;
                        s.image = Some(preview.clone());
                        cx.notify();
                    })
                    .unwrap();
                cx.update_window(handle.into(), |_, w, cx| w.draw(cx).clear(cx))
                    .unwrap();
                handle
                    .update(cx, |s, _, _| {
                        assert_eq!(s.fx.spectrum_alpha, 1.);
                        assert_eq!(s.fx.level[7][7], 1.);
                        s.job = None;
                    })
                    .unwrap();
                handle
                    .update(cx, |s, w, cx| {
                        s.decode = false;
                        s.output = Some("preview.flac".into());
                        s.zoom = 2.;
                        s.pan = point(px(15.), px(24.));
                        s.gray = true;
                        s.action("clear-image", w, cx);
                        assert!(s.input.is_none() && s.output.is_none() && s.meta.is_none());
                        assert!(s.original.is_none() && s.image.is_none());
                        assert!(!s.dialog_open && !s.gray && !s.decode && !s.error);
                        assert_eq!(s.status, "就绪");
                        assert_eq!(s.done, 0);
                        assert_eq!(s.zoom, 1.);
                        assert_eq!(s.pan, Point::default());
                    })
                    .unwrap();
                cx.update_window(handle.into(), |_, w, cx| w.draw(cx).clear(cx))
                    .unwrap();
                cx.quit();
            });
        })
        .detach();
    });
}
