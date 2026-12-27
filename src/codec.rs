use crate::{model::*, player::Player, portable, raster, rows, worker::Control};
use anyhow::{Context, Result, ensure};
use flacenc::{
    bitsink::ByteSink,
    component::{BitRepr, StreamInfo},
    error::Verify,
    source::{Fill, FrameBuf},
};
use rayon::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex32};
use std::{
    io::{BufWriter, Write},
    path::Path,
    sync::{Arc, atomic::Ordering::Relaxed},
    thread,
    time::{Duration, Instant},
};
const BLOCK: usize = 4032;

fn disk(dir: &Path, bytes: usize) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<_> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0;
    // SAFETY: wide is NUL terminated; free is a live output variable.
    ensure!(
        unsafe {
            windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        } != 0,
        "无法读取 {} 的剩余空间",
        dir.display()
    );
    ensure!(
        free as usize > bytes + 256 * MB,
        "{} 空间不足，请至少预留 {:.2} GiB",
        dir.display(),
        (bytes + 256 * MB) as f64 / 1073741824.
    );
    Ok(())
}
fn header(out: &mut impl Write, m: Meta) -> Result<StreamInfo> {
    let mut info = StreamInfo::new(m.rate, 1, 16)?;
    info.set_total_samples(m.samples());
    info.set_block_sizes(BLOCK, BLOCK)?;
    info.set_frame_sizes(0, 0)?;
    let mut sink = ByteSink::new();
    info.write(&mut sink)?;
    out.write_all(b"fLaC\x00\x00\x00\x22")?;
    out.write_all(sink.as_slice())?;
    let tag = format!("IMAGE_METADATA={}", serde_json::to_string(&m)?);
    let len = tag.len() + 15;
    out.write_all(&((1u32 << 31) | (4 << 24) | len as u32).to_be_bytes())?;
    out.write_all(b"\x03\0\0\0PIV\x01\0\0\0")?;
    out.write_all(&(tag.len() as u32).to_le_bytes())?;
    out.write_all(tag.as_bytes())?;
    Ok(info)
}
fn preview(m: Meta, i: usize, note: &str, p: &[u8]) -> Result<()> {
    Update {
        meta: Some(m),
        done: i,
        note: note.into(),
        ..Default::default()
    }
    .send(p)
}
// A gray value maps linearly to a tone (or the decoded FFT peak).
fn distribution(pixels: &[u8]) -> Spectrum {
    let mut bins = [0usize; 64];
    for &v in pixels {
        bins[v as usize / 4] += 1;
    }
    let peak = bins.iter().copied().max().unwrap_or(0).max(1) as f32;
    std::array::from_fn(|group| {
        std::array::from_fn(|i| (255. * (bins[group * 8 + i] as f32 / peak).sqrt()) as u8)
    })
}

#[cfg(test)]
#[test]
fn tones_cover_all_bins() {
    assert_eq!(distribution(&[]), EMPTY_SPECTRUM);
    for v in 0..=255u8 {
        let bands = distribution(&[v]);
        assert_eq!(bands.as_flattened()[v as usize / 4], 255);
        assert_eq!(bands.as_flattened().iter().filter(|&&x| x != 0).count(), 1);
    }
}

fn wave(m: Meta) -> Vec<Vec<i32>> {
    (0..256)
        .map(|v| {
            let f = m.low as f64 + v as f64 * (m.high - m.low) as f64 / 255.;
            (0..m.spp)
                .map(|t| {
                    (32767. * (std::f64::consts::TAU * f * t as f64 / m.rate as f64).sin()).round()
                        as i32
                })
                .collect()
        })
        .collect()
}
fn encode(
    m: Meta,
    req: &Request,
    plan: Plan,
    dir: &Path,
    out: &mut impl Write,
    c: &Control,
) -> Result<()> {
    let info = header(out, m)?;
    let waves = wave(m);
    let mut config = flacenc::config::Encoder::default();
    config.subframe_coding.use_lpc = false;
    let cfg = config
        .into_verified()
        .map_err(|_| anyhow::anyhow!("FLAC 配置错误"))?;
    let step = BLOCK / m.spp;

    let batch = step * plan.batch();
    let mut pending = Vec::with_capacity(batch);
    let mut last = Instant::now();
    let mut frame = 0usize;
    let mut done = 0usize;
    let mut write_batch = |pixels: &[u8]| -> Result<()> {
        c.check()?;
        let frames = pixels
            .par_chunks(step)
            .enumerate()
            .map(|(offset, chunk)| -> Result<Vec<u8>> {
                let mut samples = Vec::with_capacity(BLOCK);
                for &v in chunk {
                    samples.extend_from_slice(&waves[v as usize]);
                }
                let mut buf = FrameBuf::with_size(1, BLOCK)?;
                buf.fill_interleaved(&samples)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let f = flacenc::encode_fixed_size_frame(&cfg, &buf, frame + offset, &info)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let mut sink = ByteSink::new();
                f.write(&mut sink)?;
                Ok(sink.as_slice().to_vec())
            })
            .collect::<Result<Vec<_>>>()?;
        for frame in frames {
            out.write_all(&frame)?;
        }

        frame += pixels.len().div_ceil(step);
        done += pixels.len();
        if last.elapsed() >= Duration::from_secs_f64(1. / req.settings.fps().min(60) as f64)
            || done == m.count()
        {
            Update {
                meta: Some(m),
                done,
                ..Default::default()
            }
            .send(&[])?;
            last = Instant::now();
        }
        Ok(())
    };
    raster::pipe(
        m,
        false,
        plan,
        dir,
        c,
        |sink| rows::load(req, m, plan, c, sink),
        &mut |mut data| {
            while !data.is_empty() {
                let n = (batch - pending.len()).min(data.len());
                pending.extend_from_slice(&data[..n]);
                data = &data[n..];
                if pending.len() == batch {
                    write_batch(&pending)?;
                    pending.clear();
                }
            }
            Ok(())
        },
    )?;
    if !pending.is_empty() {
        write_batch(&pending)?;
    }
    Ok(())
}
fn read_meta(path: &Path) -> Result<Meta> {
    let f = claxon::FlacReader::open(path)?;
    let m: Meta = serde_json::from_str(
        f.get_tag("IMAGE_METADATA")
            .next()
            .context("缺少 Photo in Voice 元数据")?,
    )?;
    m.validate()?;
    let info = f.streaminfo();
    ensure!(
        info.channels == 1
            && info.bits_per_sample == 16
            && info.sample_rate as usize == m.rate
            && info.samples == Some(m.samples() as _),
        "音频与图像元数据不一致"
    );
    Ok(m)
}

fn decode(
    m: Meta,
    path: &Path,
    req: &Request,
    c: Arc<Control>,
    plan: Plan,
    sink: &mut raster::Sink<'_>,
) -> Result<Option<Player>> {
    let mut audio = claxon::FlacReader::open(path)?;
    let mut samples = audio.samples();

    let (tw, th) = m.thumb();
    let mut thumb = vec![0u8; tw * th];
    let settings = &req.settings;
    let sync = settings.mode == 1;
    let silent = settings.mode == 2;
    let mut player = None;
    let mut note = "";
    if sync || (!silent && !settings.mute) {
        match Player::open(path, m, !settings.hide_wave, c.clone()) {
            Ok(p) => player = Some(p),
            Err(e) if sync => return Err(e),
            Err(_) => note = "无法播放，继续快速还原",
        }
    }
    let fft = FftPlanner::<f32>::new().plan_fft_forward(m.fft);
    let window: Vec<_> = (0..m.spp)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / (m.spp - 1) as f32).cos())
        .collect();
    let first = ((m.low - 100) * m.fft).div_ceil(m.rate);
    let last = ((m.high + 100) * m.fft / m.rate).min(m.fft / 2);
    ensure!(first <= last, "频段无效");
    let mut done = 0;
    let mut tick = Instant::now();
    let interval = Duration::from_secs_f64(
        1. / if silent {
            10.
        } else {
            settings.fps().min(60) as f64
        },
    );
    let mut image_tick = Instant::now();
    let image_interval = Duration::from_secs_f64(1. / (settings.fps() / 2).min(30) as f64);
    let block_len = plan.batch() * 64;
    let mut buffer = Vec::with_capacity(block_len * m.spp);
    while done < m.count() {
        c.check()?;
        let n = if sync { 256 } else { block_len }.min(m.count() - done);
        buffer.clear();
        for _ in 0..n * m.spp {
            buffer.push(samples.next().context("音频提前结束")?? as f32);
        }
        let block: Vec<u8> = buffer
            .par_chunks_exact(m.spp)
            .map_init(
                || {
                    (
                        vec![Complex32::default(); m.fft],
                        vec![Complex32::default(); fft.get_inplace_scratch_len()],
                    )
                },
                |(buf, scratch), p| {
                    buf.fill(Complex32::default());
                    for ((v, &x), &w) in buf.iter_mut().zip(p).zip(&window) {
                        v.re = x * w
                    }
                    fft.process_with_scratch(buf, scratch);
                    let peak = (first..=last)
                        .max_by(|&i, &j| buf[i].norm_sqr().total_cmp(&buf[j].norm_sqr()))
                        .unwrap();
                    ((peak as f32 * m.rate as f32 / m.fft as f32 - m.low as f32) * 255.
                        / (m.high - m.low) as f32)
                        .round() as u8
                },
            )
            .collect();
        let base = done;
        while done < base + n {
            c.check()?;
            let until = if sync {
                let p = player.as_ref().unwrap();
                let pos = p.position.load(Relaxed);
                ensure!(
                    !p.failed.load(Relaxed) || pos >= m.samples(),
                    "播放中断，请改用静默导出"
                );
                (pos / m.spp).min(base + n)
            } else {
                base + n
            };
            if until <= done {
                thread::sleep(Duration::from_millis(3));
                continue;
            }
            for i in done..until {
                let j = m.index(i);
                let gray = block[i - base];

                if !silent {
                    thumb[j / m.w * th / m.h * tw + j % m.w * tw / m.w] = gray;
                }
            }
            sink(&block[done - base..until - base])?;
            done = until;
            if tick.elapsed() >= interval || done == m.count() {
                let picture =
                    !silent && (image_tick.elapsed() >= image_interval || done == m.count());
                let bands = if silent || settings.hide_wave {
                    EMPTY_SPECTRUM
                } else if let Some(p) = &player {
                    p.bands()
                } else {
                    distribution(&block)
                };
                Update {
                    meta: Some(m),
                    done,
                    bands,
                    note: note.into(),
                    ..Default::default()
                }
                .send(if picture {
                    image_tick = Instant::now();
                    &thumb
                } else {
                    &[]
                })?;
                tick = Instant::now();
            }
        }
    }
    Ok(player)
}
pub fn run(req: Request, c: Arc<Control>, plan: Plan) -> Result<()> {
    let m = if req.decode {
        read_meta(&req.input)?
    } else {
        rows::sizes(&req)?
    };
    let Some(dest) = req.output.as_ref() else {
        if req.decode {
            preview(m, 0, "", &[])?;
        } else {
            rows::load(&req, m, plan, &c, &mut |_| Ok(()))?;
        }
        return Ok(());
    };
    ensure!(!dest.exists(), "输出文件已存在，请选择新文件名");
    let output_dir = dest.parent().context("无输出目录")?;
    let cache_dir = portable::directory()?;
    let mut required = if req.decode {
        m.count() * 2 + MB
    } else {
        m.samples() * 2 + m.samples() / 16 + MB
    };
    if plan.spill(m) {
        // Canonical paths resolve drive aliases and directory junctions.
        if cache_dir.canonicalize()?.components().next()
            == output_dir.canonicalize()?.components().next()
        {
            required += plan.cache(m);
        } else {
            disk(&cache_dir, plan.cache(m))?;
        }
    }
    disk(output_dir, required)?;
    let kind = if plan.spill(m) {
        "磁盘分块"
    } else if m.rows {
        "逐行流式"
    } else {
        "内存分块"
    };
    preview(
        m,
        0,
        &format!(
            "{} · 预算 {} MiB · {} 线程",
            kind,
            plan.cap / MB,
            plan.threads
        ),
        &[],
    )?;
    let mut temp = tempfile::NamedTempFile::new_in(output_dir)?;
    let mut player = None;
    {
        let mut out = BufWriter::with_capacity(256 * 1024, temp.as_file_mut());
        if req.decode {
            c.check()?;
            let mut png = png::Encoder::new(&mut out, m.w as _, m.h as _);
            png.set_color(png::ColorType::Grayscale);
            png.set_depth(png::BitDepth::Eight);
            let mut writer = png.write_header()?;
            {
                let mut stream = writer.stream_writer_with_size(65536)?;
                raster::pipe(
                    m,
                    true,
                    plan,
                    &cache_dir,
                    &c,
                    |sink| {
                        player = decode(m, &req.input, &req, c.clone(), plan, sink)?;
                        if !m.rows {
                            preview(m, m.count(), "正在按行写出 PNG", &[])?;
                        }
                        Ok(())
                    },
                    &mut |chunk| {
                        c.check()?;
                        stream.write_all(chunk)?;
                        Ok(())
                    },
                )?;
                stream.finish()?;
            }
            writer.finish()?;
        } else {
            encode(m, &req, plan, &cache_dir, &mut out, &c)?;
        }
        out.flush()?;
    }
    c.check()?;
    temp.persist_noclobber(dest)?;
    if let Some(p) = player {
        let tick = if req.settings.hide_wave {
            Duration::from_millis(100)
        } else {
            Duration::from_secs_f64(1. / req.settings.fps().min(60) as f64)
        };
        while p.position.load(Relaxed) < m.samples() && !p.failed.load(Relaxed) {
            if c.check().is_err() {
                break;
            }
            Update {
                meta: Some(m),
                done: m.count(),
                bands: p.bands(),
                note: "已保存 · 正在播放".into(),
                ..Default::default()
            }
            .send(&[])?;
            thread::sleep(tick);
        }
    }
    preview(m, m.count(), "已保存", &[])?;
    Ok(())
}
