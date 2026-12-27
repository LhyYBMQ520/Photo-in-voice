use crate::{model::*, portable, worker::Task as Job};
use gpui::{prelude::*, *};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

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
fn mark(p: Colors) -> Div {
    row().gap(px(3.)).children([6, 14, 22, 11, 17, 7].map(|h| {
        div()
            .rounded_full()
            .w(px(3.))
            .h(px(h as f32))
            .bg(rgb(p.accent))
    }))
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
pub struct Studio {
    title_icon: Arc<Image>,
    cfg: Settings,
    settings_unsaved: bool,
    decode: bool,
    settings: bool,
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
    drag: Option<Point<Pixels>>,
    focus: FocusHandle,
}
impl Studio {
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
            settings_unsaved: false,
            decode: false,
            settings: false,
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
        self.meta = None;
        self.done = 0;
        self.error = false;
        self.status = "就绪".into();
    }
    fn choose(&mut self, path: PathBuf, w: &mut Window, cx: &mut Context<Self>) {
        if self.job.is_some() {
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
        if self.cfg.fast_gpu && self.decode && !probe && self.cfg.mode != 2 {
            cx.on_next_frame(w, Self::frame);
            cx.notify();
            return;
        }
        cx.spawn_in(w, async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(33))
                    .await;
                if !cx
                    .update(|w, cx| this.update(cx, |s, cx| s.poll(w, cx)).unwrap_or(false))
                    .unwrap_or(false)
                {
                    break;
                }
            }
        })
        .detach();
        cx.notify();
    }
    fn frame(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        if self.poll(w, cx) {
            cx.on_next_frame(w, Self::frame);
        }
    }
    fn poll(&mut self, w: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(job) = &self.job else { return false };
        let update = job.latest.lock().unwrap().take();
        let Some(u) = update else { return true };
        if let Some(m) = u.meta {
            self.meta = Some(m);
            self.done = u.done;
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
            self.plan = None;
            self.paused = false;
            self.probing = false;
        }
        cx.notify();
        !u.end
    }
    fn action(&mut self, key: &str, w: &mut Window, cx: &mut Context<Self>) {
        let busy = self.job.is_some();
        let prev = serde_json::to_vec(&self.cfg).unwrap();
        match key {
            "theme" => self.cfg.theme = (self.cfg.theme + 1) % 3,
            "settings" => self.settings = !self.settings,
            "gpu" if !busy => self.cfg.fast_gpu = !self.cfg.fast_gpu,
            "budget" if !busy => next(&mut self.cfg.budget, &[0, 128, 256, 512, 1024, 2048]),
            "cache" if !busy => self.cfg.prefer_disk = !self.cfg.prefer_disk,
            "line" => self.cfg.hide_line = !self.cfg.hide_line,
            "encode" | "decode" if !busy => {
                self.settings = false;
                if self.decode != (key == "decode") {
                    self.clear(w);
                    self.decode = !self.decode;
                    self.input = None;
                    self.output = None;
                }
            }
            "open" | "browse" if !busy => {
                let dlg = rfd::FileDialog::new()
                    .add_filter("图片和音频", &["png", "jpg", "jpeg", "webp", "bmp", "flac"]);
                if let Some(path) = dlg.pick_file() {
                    self.choose(path, w, cx);
                }
            }
            "output" if !busy => {
                let ext = if self.decode { "png" } else { "flac" };
                if let Some(p) = rfd::FileDialog::new()
                    .set_file_name(name(&self.output))
                    .add_filter(ext, &[ext])
                    .save_file()
                {
                    self.output = Some(p.with_extension(ext));
                }
            }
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
                self.volume = if key == "louder" {
                    (self.volume + 5).min(100)
                } else {
                    self.volume.saturating_sub(5)
                };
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
            self.settings_unsaved = portable::directory()
                .and_then(|dir| portable::save(&dir, &data))
                .is_err();
        }
        cx.notify();
    }

    fn button(
        &self,
        key: &'static str,
        label: impl Into<SharedString>,
        selected: bool,
        p: Colors,
        cx: &Context<Self>,
    ) -> Stateful<Div> {
        let primary = key == "run";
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
                    | "gpu"
                    | "budget"
                    | "cache"
                    | "threads"
                    | "reset"
                    | "mute"
            );
        row()
            .id(key)
            .h(px(if primary { 42. } else { 32. }))
            .px_3()
            .justify_center()
            .rounded(px(7.))
            .whitespace_nowrap()
            .bg(rgb(if primary {
                p.button
            } else if selected {
                p.tint
            } else {
                p.bg
            }))
            .text_color(rgb(if primary {
                0x30220e
            } else if selected {
                p.accent
            } else {
                p.text
            }))
            .when(primary || selected, |d| d.font_weight(FontWeight::SEMIBOLD))
            .when(disabled, |d| d.opacity(0.45))
            .when(!disabled, |d| {
                d.cursor_pointer()
                    .hover(move |d| d.bg(rgb(if primary { 0xffcf80 } else { p.edge })))
                    .on_click(cx.listener(move |s, _, w, cx| s.action(key, w, cx)))
            })
            .child(label.into())
    }
    fn title(&self, p: Colors, w: &Window, cx: &Context<Self>) -> Div {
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
                self.button(
                    "settings",
                    if self.settings {
                        "返回工作区"
                    } else {
                        "设置"
                    },
                    self.settings,
                    p,
                    cx,
                )
                .mr_3(),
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
    fn panel(&self, p: Colors, m: Meta, cx: &Context<Self>) -> Div {
        let plan = self.plan.unwrap_or_else(|| {
            Plan::new(&self.cfg, crate::worker::available().unwrap_or_default())
        });
        let btn = |k, v: String| self.button(k, v, false, p, cx);
        let line = |label: &'static str, value: Stateful<Div>| {
            row()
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
        if self.settings {
            body = body
                .child(heading("外观与性能"))
                .child(line(
                    "界面主题",
                    btn("theme", ["跟随系统", "浅色", "深色"][self.cfg.theme].into()),
                ))
                .child(line(
                    "GPU 预览",
                    btn(
                        "gpu",
                        if self.cfg.fast_gpu {
                            "高刷 · 120 FPS"
                        } else {
                            "节能 · 30 FPS"
                        }
                        .into(),
                    ),
                ))
                .child(div().text_color(rgb(p.muted)).text_size(px(12.)).child(
                    "仅在绘制时刷新。高刷模式会增加显卡负载，实际帧率取决于显示器和设备性能。",
                ))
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
            body = body.child(heading(if self.decode {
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
            if self.decode {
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
                                    .child(format!("{}%", self.volume))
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
                        btn("scan", if m.rows { "逐行  ↓" } else { "逐列  →" }.into()),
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
                if self.advanced {
                    body = body
                        .child(line("最低频率", btn("low", format!("{} Hz", m.low))))
                        .child(line("最高频率", btn("high", format!("{} Hz", m.high))))
                        .child(line("FFT 点数", btn("fft", m.fft.to_string())));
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
        let mut panel = col()
            .w(px(306.))
            .h_full()
            .flex_shrink_0()
            .border_l_1()
            .border_color(rgb(p.edge))
            .bg(rgb(p.panel))
            .child(
                div()
                    .id("options")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .child(body),
            );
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
        let btn = |key, label| self.button(key, label, false, p, cx);
        let mut view = col()
            .relative()
            .flex_1()
            .min_h_0()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .bg(rgb(p.bg))
            .on_scroll(cx.listener(|s, e: &ScrollEvent, w, cx| {
                s.action(
                    if e.delta.pixel_delta(px(16.)).y > px(0.) {
                        "in"
                    } else {
                        "out"
                    },
                    w,
                    cx,
                )
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                    if e.click_count == 2 {
                        s.reset_view();
                        cx.notify()
                    }
                    s.drag = Some(e.position)
                }),
            )
            .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                if e.pressed_button == Some(MouseButton::Left) {
                    if let Some(prev) = s.drag.replace(e.position) {
                        s.pan = s.pan + (e.position - prev);
                        cx.notify();
                    }
                } else {
                    s.drag = None;
                }
            }))
            .on_mouse_up(MouseButton::Left, cx.listener(|s, _, _, _| s.drag = None));
        let pic = if !self.gray && !self.decode {
            self.original.as_ref()
        } else {
            self.image.as_ref()
        };
        if let Some(pic) = pic {
            let size = w.viewport_size();
            let avail_w = (f32::from(size.width) - if full { 0. } else { 354. }).max(1.);
            let avail_h = (f32::from(size.height) - if full { 0. } else { 270. }).max(1.);
            let fit = (avail_w / m.w as f32).min(avail_h / m.h as f32);
            let iw = px(m.w as f32 * fit * self.zoom);
            let ih = px(m.h as f32 * fit * self.zoom);
            let mut picture = div()
                .relative()
                .flex_shrink_0()
                .w(iw)
                .h(ih)
                .left(self.pan.x)
                .top(self.pan.y)
                .child(img(pic.clone()).size_full().object_fit(ObjectFit::Fill));
            if self.decode && !self.cfg.hide_line && progress > 0. && progress < 1. {
                let line = div().absolute().bg(rgb(0xf9c26d));
                picture = picture.child(if m.rows {
                    line.top(ih * progress).h(px(1.5)).w_full()
                } else {
                    line.left(iw * progress).w(px(1.5)).h_full()
                });
            }
            view = view.child(picture);
        } else {
            let mut disc = row().relative().size(px(144.)).justify_center();
            for i in 0..8 {
                let n = 144. - i as f32 * 10.;
                disc = disc.child(
                    div()
                        .absolute()
                        .size(px(n))
                        .left(px((144. - n) * 0.5))
                        .top(px((144. - n) * 0.5))
                        .rounded_full()
                        .border_1()
                        .border_color(rgb(if i == 0 || i == 7 { p.accent } else { p.edge })),
                );
            }
            disc = disc.child(
                row()
                    .justify_center()
                    .size(px(64.))
                    .rounded_full()
                    .bg(rgb(p.tint))
                    .child(mark(p)),
            );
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
            view = view
                .child(disc)
                .child(
                    div()
                        .mt_6()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_size(px(21.))
                        .child(text),
                )
                .child(div().mt_2().text_color(rgb(p.muted)).child(if self.decode {
                    "FLAC  ·  Photo in Voice"
                } else {
                    "PNG    /    JPG    /    BMP    /    WebP"
                }))
                .when(self.job.is_none() && self.input.is_none(), |v| {
                    v.child(self.button("browse", "浏览文件", true, p, cx).mt_5())
                });
        }
        if full {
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
            .h(px(64.))
            .flex_shrink_0()
            .child(
                row()
                    .gap_2()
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
            .h(px(56.))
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
                    .child(format!("{:.0}%", self.zoom * 100.))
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
        let p = Colors::new(dark);
        let full = w.is_fullscreen();
        let mut m = self.meta.unwrap_or_default();
        if !self.decode {
            m = Meta {
                w: m.w,
                h: m.h,
                ..self.cfg.meta
            };
        }
        let progress = (self.done as f32 / m.count().max(1) as f32).min(1.);
        let mut status = if self.paused {
            "已暂停".to_string()
        } else {
            self.status.clone()
        };
        if self.job.is_some()
            && !self.probing
            && !self.paused
            && !self.error
            && self.done > 0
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
            .size_full()
            .track_focus(&self.focus)
            .bg(rgb(p.bg))
            .text_color(rgb(p.text))
            .text_size(px(14.))
            .font_family("Microsoft YaHei UI")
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
            .when(!full, |r| r.child(self.title(p, w, cx)))
            .child(
                row()
                    .flex_1()
                    .min_h_0()
                    .child(self.workspace(p, w, cx, m, progress))
                    .when(!full, |r| r.child(self.panel(p, m, cx))),
            )
            .when(!full, |r| {
                r.child(
                    div()
                        .h(px(3.))
                        .bg(rgb(p.edge))
                        .child(div().h_full().w(relative(progress)).bg(rgb(p.button))),
                )
                .child(
                    row()
                        .px_5()
                        .py_3()
                        .gap_3()
                        .bg(rgb(p.panel))
                        .text_size(px(13.))
                        .text_color(rgb(p.muted))
                        .child(div().rounded_full().size(px(7.)).bg(rgb(if self.error {
                            0xde6558
                        } else {
                            p.accent
                        })))
                        .child(div().flex_1().child(status))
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
    }
}
