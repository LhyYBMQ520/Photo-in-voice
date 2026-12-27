use super::*;
use std::f32::consts::{PI, TAU};
fn disc_bounds(c: Point<Pixels>, r: f32) -> Bounds<Pixels> {
    Bounds::new(c - point(px(r), px(r)), size(px(2. * r), px(2. * r)))
}
fn ring(w: &mut Window, c: Point<Pixels>, r: f32, width: f32, color: Rgba) {
    w.paint_quad(
        outline(disc_bounds(c, r), color, BorderStyle::Solid)
            .corner_radii(px(r))
            .border_widths(px(width)),
    );
}
fn arc(w: &mut Window, c: Point<Pixels>, r: f32, start: f32, len: f32, width: f32, color: Rgba) {
    let at = |a: f32| c + point(px(r * a.cos()), px(r * a.sin()));
    let mut path = PathBuilder::stroke(px(width));
    path.move_to(at(start));
    path.arc_to(point(px(r), px(r)), px(0.), len > PI, true, at(start + len));
    if let Ok(path) = path.build() {
        w.paint_path(path, color)
    }
}
pub(super) fn arrow(t: f32) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |b, _, w, _| {
            let angle = t * PI / 2.;
            let (s, c) = angle.sin_cos();
            let at = |x: f32, y: f32| b.center() + point(px(c * x - s * y), px(s * x + c * y));
            let mut path = PathBuilder::stroke(px(1.4));
            path.move_to(at(-6., 0.));
            path.line_to(at(6., 0.));
            path.move_to(at(1., -5.));
            path.line_to(at(6., 0.));
            path.line_to(at(1., 5.));
            if let Ok(path) = path.build() {
                w.paint_path(path, w.text_style().color);
            }
        },
    )
    .size(px(16.))
}
pub(super) fn beam(rows: bool, progress: f32, simple: bool, alpha: f32) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |b, _, w, _| {
            let distance = f32::from(if rows { b.size.height } else { b.size.width }) * progress;
            let end = if simple { px(14.) } else { px(0.) };
            let stripe = |offset: f32, width: f32| {
                let x = px(distance + offset);
                let (origin, dim) = if rows {
                    (
                        b.origin + point(-end, x),
                        size(b.size.width + end * 2., px(width)),
                    )
                } else {
                    (
                        b.origin + point(x, -end),
                        size(px(width), b.size.height + end * 2.),
                    )
                };
                Bounds::new(origin, dim)
            };
            if !simple {
                let gold = rgb(0xffac26);
                let trail = linear_gradient(
                    if rows { 180. } else { 90. },
                    linear_color_stop(gold.opacity(0.), 0.),
                    linear_color_stop(gold.opacity(0.34 * alpha), 1.),
                );
                w.paint_quad(fill(stripe(-64., 64.), trail));
                w.paint_quad(fill(stripe(-5., 10.), rgb(0xffc44b).opacity(0.13 * alpha)));
                w.paint_quad(fill(stripe(-2., 4.), rgb(0xffbd46).opacity(0.4 * alpha)));
            }
            // Quads snap to device pixels. Keep the leading edges subpixel-accurate.
            let mut edge = |width: f32, color: u32| {
                let rect = stripe(-width / 2., width).intersect(&w.content_mask().bounds);
                if rect.size.width <= px(0.) || rect.size.height <= px(0.) {
                    return;
                }
                let mut path = PathBuilder::fill();
                path.add_polygon(
                    &[
                        rect.origin,
                        rect.top_right(),
                        rect.bottom_right(),
                        rect.bottom_left(),
                    ],
                    true,
                );
                if let Ok(path) = path.build() {
                    w.paint_path(path, rgb(color).opacity(alpha));
                }
            };
            edge(2., 0xffb43c);
            if !simple {
                edge(1., 0xfff6d1);
            }
        },
    )
    .absolute()
    .inset_0()
}
pub(super) fn spectrum(f: &Motion, p: Colors) -> impl IntoElement {
    let levels = f.level;
    let alpha = f.spectrum_alpha;
    let dark = f.dark.position;
    canvas(
        |_, _, _| (),
        move |b, _, w, _| {
            let width = f32::from(b.size.width).min(680.);
            if width < 128. {
                return;
            }
            let step = width / 64.;
            let bar = (step * 0.62).min(6.);
            let origin = b.center().x - px(width * 0.5);
            let base = b.bottom_left().y - px(6.);
            let shade = linear_gradient(
                0.,
                linear_color_stop(rgb(p.panel).opacity(0.84 * alpha), 0.),
                linear_color_stop(rgb(p.panel).opacity(0.), 1.),
            );
            w.paint_quad(
                fill(
                    Bounds::new(
                        point(origin - px(8.), b.origin.y),
                        size(px(width + 16.), b.size.height),
                    ),
                    shade,
                )
                .corner_radii(px(9.)),
            );
            let amber = linear_gradient(
                0.,
                linear_color_stop(
                    rgb(blend(0xb55e08, 0xe38a1d, dark)).opacity(0.94 * alpha),
                    0.,
                ),
                linear_color_stop(rgb(blend(0xffb221, 0xffdf89, dark)).opacity(alpha), 1.),
            );
            for (i, &level) in levels.as_flattened().iter().enumerate() {
                let height = px(3. + 39. * level);
                let x = origin + px(step * (i as f32 + 0.5) - bar * 0.5);
                let bounds = Bounds::new(point(x, base - height), size(px(bar), height));
                w.paint_quad(fill(bounds, amber).corner_radii(px(bar * 0.5).min(height * 0.5)));
            }
        },
    )
    .absolute()
    .bottom(px(6.))
    .left(px(60.))
    .right(px(60.))
    .h(px(54.))
}
impl Studio {
    pub(super) fn record(&self, p: Colors) -> impl IntoElement {
        let f = &self.fx;
        let attract = f.attraction.position;
        let scale = 1. + 0.1 * attract;
        let spin = f.spin;
        let phase = TAU * spin / 8.;
        let ripple = f.age(f.ripple, 0.65);
        let levels = f
            .level
            .map(|group| group.into_iter().fold(0.0_f32, f32::max));
        let spectrum_alpha = f.spectrum_alpha;
        let wave = !self.cfg.hide_wave && !f.reduced;
        canvas(
            |_, _, _| (),
            move |b, _, w, _| {
                let c = b.center();
                let gold = rgb(blend(p.accent, 0xfec157, attract));
                if ripple < 1. {
                    ring(
                        w,
                        c,
                        72. + 24. * ripple,
                        1.6,
                        gold.opacity(0.55 * (1. - ripple)),
                    );
                }
                for i in 1..=4 {
                    ring(
                        w,
                        c,
                        72. * scale + i as f32 * 2.,
                        2.,
                        gold.opacity(0.04 * (5 - i) as f32 * attract.clamp(0., 1.)),
                    );
                }
                let grooves = 8;
                for i in 0..grooves {
                    let r = (72. - i as f32 * 5.) * scale;
                    ring(
                        w,
                        c,
                        r,
                        1.,
                        if i == 0 || i == grooves - 1 {
                            gold
                        } else {
                            rgb(p.edge)
                        },
                    );
                    arc(
                        w,
                        c,
                        r,
                        phase + i as f32 * 0.13,
                        0.7,
                        1.2,
                        rgb(0xf4b445).opacity(0.85),
                    );
                    arc(
                        w,
                        c,
                        r,
                        phase + PI - i as f32 * 0.08,
                        0.38,
                        1.,
                        gold.opacity(0.68),
                    );
                }
                let radius = px(32. * scale);
                w.paint_quad(fill(disc_bounds(c, radius.into()), rgb(p.tint)).corner_radii(radius));
                for (i, base) in [8., 14., 20., 12., 23., 16., 11., 6.]
                    .into_iter()
                    .enumerate()
                {
                    let i_f = i as f32;
                    let v = if wave {
                        levels[i] * spectrum_alpha * 17.
                            + attract * (3. + 3. * (spin * 9. + i_f).sin())
                    } else {
                        0.
                    };
                    let height = (base + v) * scale;
                    let x = (i_f - 3.5) * 5.5 * scale;
                    let bar = 3.1 * scale;
                    w.paint_quad(
                        fill(
                            Bounds::new(
                                c + point(px(x - bar / 2.), px(-height / 2.)),
                                size(px(bar), px(height)),
                            ),
                            gold,
                        )
                        .corner_radii(px(bar / 2.)),
                    );
                }
            },
        )
        .size(px(146.))
    }
    pub(super) fn indicator(&self, p: Colors) -> impl IntoElement {
        let f = &self.fx;
        let success = self.job.is_none() && self.done > 0 && !self.error;
        let color = rgb(if self.error {
            0xe45847
        } else if f.pressure {
            0xe99332
        } else if success {
            0x32a46c
        } else {
            p.accent
        });
        let pulse = if f.running {
            0.5 + 0.5 * (f.spin * TAU / 1.6).sin()
        } else {
            0.
        };
        let finish = f.age(f.finished, 0.6);
        canvas(
            |_, _, _| (),
            move |b, _, w, _| {
                let c = b.center();
                if success {
                    let mut path = PathBuilder::stroke(px(2.));
                    let k = (finish * 3.).min(1.);
                    path.move_to(c + point(px(-5.), px(0.)));
                    path.line_to(c + point(px(-1.), px(4.)));
                    path.line_to(c + point(px(-1. + 7. * k), px(4. - 9. * k)));
                    if let Ok(path) = path.build() {
                        w.paint_path(path, color);
                    }
                } else {
                    w.paint_quad(
                        fill(
                            disc_bounds(c, 3.5 + pulse),
                            color.opacity(1. - pulse * 0.25),
                        )
                        .corner_radii(px(5.)),
                    );
                    if pulse > 0. {
                        ring(w, c, 5. + pulse * 3., 2., color.opacity(0.25 * pulse));
                    }
                }
            },
        )
        .size(px(16.))
    }
}
pub(super) fn action_icon(ready: f32, stop: bool, running: f32) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |b, _, w, _| {
            let c = b.center();
            let at = |x, y| c + point(px(x), px(y));
            let color = w.text_style().color;
            if stop {
                let side = 4. + running;
                w.paint_quad(fill(disc_bounds(c, side), color).corner_radii(px(1.5)));
            } else {
                let mut folder = PathBuilder::stroke(px(1.4));
                folder.add_polygon(
                    &[
                        at(-7., -5.),
                        at(-2., -5.),
                        at(0., -3.),
                        at(7., -3.),
                        at(7., 5.),
                        at(-7., 5.),
                    ],
                    true,
                );
                if let Ok(path) = folder.build() {
                    w.paint_path(path, color.opacity(1. - ready));
                }
                let mut play = PathBuilder::fill();
                play.add_polygon(&[at(-4., -6.), at(6., 0.), at(-4., 6.)], true);
                if let Ok(path) = play.build() {
                    w.paint_path(path, color.opacity(ready));
                }
            }
        },
    )
    .size(px(16.))
}
