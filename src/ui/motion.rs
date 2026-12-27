use super::*;

#[link(name = "user32")]
unsafe extern "system" {
    fn SystemParametersInfoW(action: u32, param: u32, value: *mut i32, flags: u32) -> i32;
}
fn system_motion() -> bool {
    let mut enabled = 1;
    // SPI_GETCLIENTAREAANIMATION writes a single BOOL and changes no system settings.
    unsafe {
        SystemParametersInfoW(0x1042, 0, &mut enabled, 0);
    }
    enabled != 0
}

#[derive(Default)]
pub(super) struct Motion {
    pub reduced: bool,
    scheduled: bool,
    generation: u64,
    frame_poll: Option<Instant>,
    frame_due: Option<Instant>,
    pub primary: Option<&'static str>,
    pub last: Option<Instant>,
    pub spin: f32,
    pub gear_over: bool,
    pub gear: SpringState,
    pub pill: SpringState,
    pub tab: SpringState,
    pub drawer: SpringState,
    pub advanced: SpringState,
    pub arrow: SpringState,
    pub zoom: SpringState,
    pub x: SpringState,
    pub y: SpringState,
    pub full: SpringState,
    pub attraction: SpringState,
    pub dark: SpringState,
    pub over: Option<&'static str>,
    pub pressed: Option<&'static str>,
    pub press: SpringState,
    pub lift: SpringState,
    pub level: [[f32; 8]; 8],
    pub bands: Spectrum,
    pub spectrum_alpha: f32,
    pub ripple: Option<Instant>,
    pub sweep: Option<Instant>,
    pub volume: Option<Instant>,
    pub boundary: bool,
    pub flash: Vec<&'static str>,
    pub changed: Option<Instant>,
    pub finished: Option<Instant>,
    pub now: Option<Instant>,
    pub holding: Option<(&'static str, Instant)>,
    pub progress: Ramp,
    pub reveal: Ramp,
    pub next_check: Option<Instant>,
    pub system: bool,
    pub running: bool,
    pub pressure: bool,
    pub action: SpringState,
    pub phase: SpringState,
    pub pan_speed: Point<Pixels>,
    pub moved: Option<Instant>,
}
#[derive(Default)]
pub(super) struct Ramp {
    from: f32,
    pub value: f32,
    target: f32,
    since: Option<Instant>,
    sample: Option<Instant>,
    duration: f32,
}
impl Ramp {
    pub fn set(&mut self, target: f32, now: Instant, frozen: bool) {
        if target <= self.target {
            return;
        }
        if !frozen {
            self.advance(now, false);
        }
        self.from = self.value;
        self.target = target.min(1.);
        // Allow a late frame without exhausting the confirmed progress. A
        // single fast sample must not shorten the next ramp to one frame.
        self.duration = self.sample.replace(now).map_or(0.05, |t| {
            let gap = now.duration_since(t).as_secs_f32().min(0.12);
            (self.duration * 0.75 + gap * 0.25).clamp(0.040, 0.12)
        });
        self.since = Some(now);
    }
    fn advance(&mut self, now: Instant, snap: bool) -> bool {
        let Some(t) = self.since else { return false };
        let k = (now.duration_since(t).as_secs_f32() / self.duration).min(1.);
        if snap || k >= 1. {
            self.value = self.target;
            self.since = None;
            return false;
        }
        self.value = (self.from + (self.target - self.from) * k).min(self.target);
        true
    }
}
pub(super) fn blend(a: u32, b: u32, t: f32) -> u32 {
    let channel = |shift: u32| {
        let x = ((a >> shift) & 255) as f32;
        (x + (((b >> shift) & 255) as f32 - x) * t.clamp(0., 1.)).round() as u32
    };
    channel(16) << 16 | channel(8) << 8 | channel(0)
}
impl Colors {
    pub(super) fn palette(t: f32) -> Self {
        let a = Self::new(false);
        let b = Self::new(true);
        Self {
            bg: blend(a.bg, b.bg, t),
            panel: blend(a.panel, b.panel, t),
            edge: blend(a.edge, b.edge, t),
            text: blend(a.text, b.text, t),
            muted: blend(a.muted, b.muted, t),
            accent: blend(a.accent, b.accent, t),
            tint: blend(a.tint, b.tint, t),
            button: blend(a.button, b.button, t),
        }
    }
}
impl Motion {
    pub fn age(&self, stamp: Option<Instant>, seconds: f32) -> f32 {
        if self.reduced {
            return 1.;
        }
        match (self.now, stamp) {
            (Some(now), Some(t)) => {
                (now.saturating_duration_since(t).as_secs_f32() / seconds).min(1.)
            }
            _ => 1.,
        }
    }
    pub fn restart_frames(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.scheduled = false;
        self.frame_due = None;
        self.last = None;
        self.frame_poll = None;
    }
    pub fn frame_poll_recent(&self, now: Instant) -> bool {
        self.running
            && self
                .frame_poll
                .is_some_and(|t| now.saturating_duration_since(t) < Duration::from_millis(50))
    }
    fn update_spectrum(&mut self, show: bool, frozen: bool, dt: f32, snap: bool) -> bool {
        if !show {
            self.spectrum_alpha = if snap {
                0.
            } else {
                (self.spectrum_alpha - dt / 0.30).max(0.)
            };
            return self.spectrum_alpha > 0.;
        }
        if frozen {
            return false;
        }
        self.spectrum_alpha = if snap {
            1.
        } else {
            (self.spectrum_alpha + dt / 0.12).min(1.)
        };
        let attack = 1. - (-dt * 32.).exp();
        let release = 1. - (-dt * 12.).exp();
        for (level, &b) in self
            .level
            .as_flattened_mut()
            .iter_mut()
            .zip(self.bands.as_flattened())
        {
            let target = b as f32 / 255.;
            *level += (target - *level) * if *level < target { attack } else { release };
            if snap || (*level - target).abs() < 0.002 {
                *level = target;
            }
        }
        // Active jobs already schedule frames. Only fading out needs extra ones.
        false
    }
    pub fn reset_job(&mut self) {
        self.restart_frames();
        self.progress = Ramp::default();
        self.reveal = Ramp::default();
        self.bands = EMPTY_SPECTRUM;
        self.level = Default::default();
        self.spectrum_alpha = 0.;
        self.finished = None;
        self.pressure = false;
    }
}
fn advance(s: &mut SpringState, target: f32, dt: f32, bounce: bool, snap: bool) -> bool {
    let cfg = if bounce {
        SpringConfig::new(620., 36., 1.)
    } else {
        SpringConfig::new(1100., 66.4, 1.)
    };
    if !snap {
        *s = cfg.step(*s, target, dt);
    }
    if snap
        || cfg.is_settled(*s, target, 0.001)
        || ((s.position - target).abs() <= target.abs() * f32::EPSILON * 4.
            && s.velocity.abs() <= target.abs() * f32::EPSILON * 128.)
    {
        *s = SpringState {
            position: target,
            velocity: 0.,
        };
        false
    } else {
        true
    }
}
impl Studio {
    fn high_refresh(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        let generation = self.fx.generation;
        cx.on_next_frame(w, move |s, w, cx| {
            if s.fx.generation != generation {
                return;
            }
            let now = Instant::now();
            let due = s.fx.frame_due.unwrap_or(now);
            if w.is_visible() && now + Duration::from_millis(1) < due {
                s.high_refresh(w, cx);
                return;
            }
            let interval = Duration::from_secs_f64(1. / 120.);
            s.fx.frame_due = Some(if due + interval <= now {
                now + interval
            } else {
                due + interval
            });
            s.fx.scheduled = false;
            if s.fx.running && s.job.is_some() && w.is_visible() {
                s.fx.frame_poll = Some(now);
                s.poll(w, cx, false);
            }
            cx.notify();
        });
    }
    pub(super) fn animate(&mut self, w: &mut Window, cx: &mut Context<Self>, dark: bool) {
        let now = Instant::now();
        if let Some((key, repeat)) = self.fx.holding {
            if !w.is_window_active() || self.settings || !self.decode || w.is_fullscreen() {
                self.fx.holding = None;
            } else if now >= repeat {
                self.action(key, w, cx);
                self.fx.holding = Some((key, now + Duration::from_millis(90)));
            }
        }
        let f = &mut self.fx;
        let first = f.now.is_none();
        let dt = f
            .last
            .map_or(0., |t| now.duration_since(t).as_secs_f32().min(1.));
        f.now = Some(now);
        if f.next_check.is_none_or(|t| now >= t) {
            f.system = system_motion();
            f.next_check = Some(now + Duration::from_secs(1));
        }
        f.reduced = match self.cfg.motion {
            1 => false,
            2 => true,
            _ => !f.system,
        };
        let visible = w.is_visible();
        let snap = first || f.reduced || !visible;
        let drag = cx.has_active_drag() && self.job.is_none();
        let active = self.job.is_some()
            && !self.paused
            && !f.pressure
            && !(self.decode && self.cfg.mode == 2);
        f.running = active && visible && !f.reduced;
        let mut busy = false;
        let flag = |b: bool| if b { 1. } else { 0. };
        macro_rules! slide {
            ($name:ident,$goal:expr) => {
                busy |= advance(&mut f.$name, $goal, dt, false, snap)
            };
        }
        slide!(gear, flag(f.gear_over));
        slide!(drawer, flag(self.settings));
        slide!(advanced, flag(self.advanced));
        slide!(arrow, flag(self.cfg.meta.rows));
        slide!(full, flag(w.is_fullscreen()));
        slide!(press, flag(f.pressed.is_some()));
        slide!(lift, flag(f.over.is_some()));
        slide!(action, flag(self.meta.is_some()));
        slide!(phase, flag(self.job.is_some()));
        slide!(dark, flag(dark));
        if self.tab_drag.is_none() {
            busy |= advance(&mut f.pill, flag(self.decode), dt, true, snap);
        }
        busy |= advance(&mut f.tab, flag(self.decode), dt, true, snap);
        busy |= advance(&mut f.attraction, flag(drag), dt, true, snap);
        busy |= advance(&mut f.zoom, self.zoom, dt, false, snap);
        busy |= advance(
            &mut f.x,
            self.pan.x.into(),
            dt,
            false,
            snap || self.drag.is_some(),
        );
        busy |= advance(
            &mut f.y,
            self.pan.y.into(),
            dt,
            false,
            snap || self.drag.is_some(),
        );
        if self.job.is_none() || (!self.paused && !f.pressure) {
            busy |= f.progress.advance(
                now,
                snap || self.job.is_none() || self.decode && self.cfg.mode == 2,
            );
            busy |= f.reveal.advance(now, snap || self.job.is_none());
        }
        if f.running || drag && !snap {
            f.spin = (f.spin + dt) % 8.;
            busy = true;
        }

        let show = self.decode
            && self.job.is_some()
            && !self.probing
            && self.done > 0
            && !self.cfg.hide_wave
            && self.cfg.mode != 2;
        busy |= f.update_spectrum(show, self.paused || f.pressure, dt, snap);
        for (stamp, duration) in [
            (f.ripple, 0.65),
            (f.sweep, 0.27),
            (f.volume, 0.25),
            (f.changed, 0.35),
            (f.finished, 0.6),
        ] {
            busy |= f.age(stamp, duration) < 1.;
        }
        busy = visible && (busy || f.holding.is_some());
        f.last = busy.then_some(now);
        if busy && !f.scheduled {
            f.scheduled = true;
            let fps = self.cfg.fps();
            if fps == 120 {
                self.high_refresh(w, cx);
            } else {
                let generation = f.generation;
                cx.spawn(async move |this, cx| {
                    cx.background_executor()
                        .timer(Duration::from_secs_f64(1. / fps as f64))
                        .await;
                    let _ = this.update(cx, |s, cx| {
                        if s.fx.generation != generation {
                            return;
                        }
                        s.fx.scheduled = false;
                        cx.notify();
                    });
                })
                .detach();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Duration, Instant, Ramp, SpringState, advance};
    #[test]
    fn dialog_return_and_missing_frame_cannot_suppress_progress() {
        let now = Instant::now();
        let mut f = super::Motion::default();
        f.scheduled = true;
        f.running = true;
        f.frame_poll = Some(now);
        assert!(f.frame_poll_recent(now));
        f.last = Some(now + Duration::from_millis(65));
        assert!(!f.frame_poll_recent(now + Duration::from_millis(67)));
        let old = f.generation;
        f.restart_frames();
        assert_ne!(old, f.generation);
        assert!(!f.scheduled && !f.frame_poll_recent(now));
        assert!(f.last.is_none() && f.frame_due.is_none());
    }
    #[test]
    fn bounded_reveal() {
        let mut r = Ramp::default();
        let t = Instant::now();
        r.set(0.5, t, false);
        assert!(r.advance(t + Duration::from_millis(25), false));
        assert!((r.value - 0.25).abs() < 0.001);
        r.set(0.8, t + Duration::from_millis(25), false);
        r.set(0.1, t + Duration::from_millis(26), false);
        assert!(!r.advance(t + Duration::from_secs(1), false));
        assert_eq!(r.value, 0.8);
    }
    #[test]
    fn continuous_samples_advance_before_retargeting() {
        for hz in [30, 60, 120] {
            let mut r = Ramp::default();
            let start = Instant::now();
            for i in 1..=hz {
                let now = start + Duration::from_secs_f64(i as f64 / hz as f64);
                let before = r.value;
                let target = i as f32 / hz as f32;
                r.set(target, now, false);
                r.advance(now, false);
                assert!(r.value >= before && r.value <= target);
                if i > 1 {
                    assert!(r.value > before);
                }
            }
            assert!(r.value > 0.95);
        }
    }
    #[test]
    fn uneven_updates_near_halfway_do_not_stall_or_overshoot() {
        let mut r = Ramp::default();
        let t = Instant::now();
        r.set(0.48, t, false);
        r.advance(t, true);
        let mut confirmed = r.value;
        for ms in (8..=160).step_by(8) {
            let now = t + Duration::from_millis(ms);
            let before = r.value;
            if [8, 24, 56, 72, 104, 120, 152].contains(&ms) {
                confirmed = 0.48 + ms as f32 / 4000.;
                r.set(confirmed, now, false);
            }
            r.advance(now, false);
            assert!(r.value <= confirmed);
            if ms > 8 {
                assert!(r.value > before);
            }
        }
        assert!(r.value > 0.5);
        r.advance(t + Duration::from_secs(1), false);
        assert_eq!(r.value, confirmed);
    }
    #[test]
    fn spectrum_follows_elapsed_time_and_freezes_then_fades() {
        for hz in [30, 60, 120] {
            let mut f = super::Motion::default();
            let dt = 1. / hz as f32;
            f.bands[7][7] = 255;
            for _ in 0..hz / 10 {
                f.update_spectrum(true, false, dt, false);
            }
            let peak = f.level[7][7];
            assert!((peak - (1. - (-3.2_f32).exp())).abs() < 0.001);
            f.bands[7][7] = 0;
            assert!(!f.update_spectrum(true, true, 1., false));
            assert_eq!(f.level[7][7], peak);
            assert!(f.update_spectrum(false, false, 0.1, false));
            assert!(!f.update_spectrum(false, false, 0.21, false));
            assert_eq!(f.spectrum_alpha, 0.);
        }
    }
    #[test]
    fn interrupted_spring_settles() {
        let mut s = SpringState::default();
        advance(&mut s, 1., 0.05, true, false);
        assert!(s.position > 0.);
        for _ in 0..120 {
            advance(&mut s, 0., 1. / 120., true, false);
        }
        assert_eq!(s.position, 0.);
        assert_eq!(s.velocity, 0.);
    }
}
