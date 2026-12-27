use crate::{
    model::{EMPTY_SPECTRUM, Meta, Spectrum},
    worker::Control,
};
use anyhow::{Context, Result, ensure};
use cpal::{
    Stream,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use rustfft::{FftPlanner, num_complex::Complex32};
use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc::sync_channel,
    },
};

const HOP: usize = 1024;
const FFT_LEN: usize = 4096;

struct Analyzer {
    fft: Arc<dyn rustfft::Fft<f32>>,
    window: [f32; HOP],
    data: Vec<Complex32>,
    scratch: Vec<Complex32>,
    bins: Vec<(usize, usize)>,
}

impl Analyzer {
    fn new(m: Meta) -> Self {
        let fft = FftPlanner::<f32>::new().plan_fft_forward(FFT_LEN);
        let scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
        // Include the nearest FFT bin for narrow frequency ranges.
        let first = (m.low * FFT_LEN + m.rate / 2) / m.rate;
        let last = (m.high * FFT_LEN + m.rate / 2) / m.rate;
        let bins = (first..=last)
            .map(|i| {
                let offset = (i * m.rate).saturating_sub(m.low * FFT_LEN);
                (i, (offset * 64 / ((m.high - m.low) * FFT_LEN)).min(63))
            })
            .collect();
        Self {
            fft,
            scratch,
            bins,
            window: std::array::from_fn(|i| {
                (std::f32::consts::PI * i as f32 / (HOP - 1) as f32)
                    .sin()
                    .powi(2)
            }),
            data: vec![Complex32::default(); FFT_LEN],
        }
    }

    fn analyze(&mut self, chunk: &[f32]) -> Spectrum {
        self.data.fill(Complex32::default());
        for ((x, &sample), &window) in self.data.iter_mut().zip(chunk).zip(&self.window) {
            x.re = sample * window;
        }
        self.fft
            .process_with_scratch(&mut self.data, &mut self.scratch);
        let mut levels = EMPTY_SPECTRUM;
        for &(i, band) in &self.bins {
            let amplitude = self.data[i].norm() * (4. / HOP as f32);
            let level = &mut levels.as_flattened_mut()[band];
            *level = (*level).max((255. * amplitude.sqrt()) as u8);
        }
        levels
    }
}

#[cfg(test)]
#[test]
fn spectrum_tracks_tones_and_silence() {
    for rate in [44100, 48000, 96000] {
        let m = Meta {
            rate,
            ..Meta::default()
        };
        let mut analyzer = Analyzer::new(m);
        for hz in [625., 1700., 2800.] {
            let chunk = (0..HOP)
                .map(|i| (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin() * 0.5)
                .collect::<Vec<_>>();
            let spectrum = analyzer.analyze(&chunk);
            let peak = spectrum
                .as_flattened()
                .iter()
                .enumerate()
                .max_by_key(|(_, v)| **v)
                .unwrap()
                .0;
            let expected = (hz as usize - m.low) * 64 / (m.high - m.low);
            assert!(peak.abs_diff(expected) <= 1);
        }
        assert_eq!(analyzer.analyze(&[0.; HOP]), EMPTY_SPECTRUM);
    }
}

pub struct Player {
    _stream: Stream,
    pub position: Arc<AtomicUsize>,
    spectrum: Arc<[AtomicU64; 8]>,
    pub failed: Arc<AtomicBool>,
}
impl Player {
    pub fn bands(&self) -> Spectrum {
        std::array::from_fn(|i| self.spectrum[i].load(Relaxed).to_le_bytes())
    }
    pub fn open(path: &Path, m: Meta, visualize: bool, ctrl: Arc<Control>) -> Result<Self> {
        let rate = m.rate;
        let dev = cpal::default_host()
            .default_output_device()
            .context("没有可用音频输出设备")?;
        let cfg = dev.default_output_config()?;
        ensure!(
            cfg.sample_format() == cpal::SampleFormat::F32,
            "音频设备不支持浮点播放，请使用静默导出"
        );
        let out_rate = cfg.sample_rate().0 as usize;
        let channels = cfg.channels() as usize;
        let (send, recv) = sync_channel::<(Vec<f32>, Spectrum)>(if visualize { 32 } else { 8 });
        let mut reader = claxon::FlacReader::open(path)?;
        let position = Arc::new(AtomicUsize::new(0));
        let pos = position.clone();
        let spectrum = Arc::new(std::array::from_fn::<_, 8, _>(|_| AtomicU64::new(0)));
        let levels = spectrum.clone();
        let failed = Arc::new(AtomicBool::new(false));
        let err = failed.clone();
        let disconnected = failed.clone();
        let (mut data, mut cursor, mut phase, mut count) =
            (Vec::<f32>::new(), 0usize, 0usize, 0usize);
        let stream = dev.build_output_stream(
            &cfg.into(),
            move |buf: &mut [f32], _| {
                buf.fill(0.);
                if ctrl.paused.load(Relaxed)
                    || ctrl.pressure.load(Relaxed)
                    || ctrl.cancel.load(Relaxed)
                {
                    return;
                }
                let gain = ctrl.volume.load(Relaxed) as f32 / 100.;
                for frame in buf.chunks_mut(channels) {
                    if cursor >= data.len() {
                        match recv.try_recv() {
                            Ok((next, levels_now)) => {
                                if visualize {
                                    for (slot, group) in levels.iter().zip(levels_now) {
                                        slot.store(u64::from_le_bytes(group), Relaxed);
                                    }
                                }
                                cursor -= data.len();
                                data = next;
                            }
                            Err(std::sync::mpsc::TryRecvError::Empty) => break,
                            Err(_) => {
                                disconnected.store(true, Relaxed);
                                break;
                            }
                        }
                    }
                    let Some(sample) = data.get(cursor) else {
                        break;
                    };
                    frame.fill(sample * gain);
                    phase += rate;
                    let step = phase / out_rate;
                    phase %= out_rate;
                    cursor += step;
                    count += step;
                }
                pos.store(count, Relaxed);
            },
            move |_| err.store(true, Relaxed),
            None,
        )?;
        std::thread::spawn(move || {
            let mut samples = reader.samples();
            // FFT and scratch storage stay on the reader thread, outside the audio callback.
            let mut analyzer = visualize.then(|| Analyzer::new(m));
            let chunk_len = if visualize { HOP } else { 4096 };
            loop {
                let mut chunk = Vec::with_capacity(chunk_len);
                for _ in 0..chunk_len {
                    match samples.next() {
                        Some(Ok(v)) => chunk.push(v as f32 / 32768.),
                        Some(Err(_)) => return,
                        None => break,
                    }
                }
                if chunk.is_empty() {
                    break;
                }
                let bands = analyzer
                    .as_mut()
                    .map_or(EMPTY_SPECTRUM, |a| a.analyze(&chunk));
                if send.send((chunk, bands)).is_err() {
                    break;
                }
            }
        });
        stream.play()?;
        Ok(Self {
            _stream: stream,
            spectrum,
            position,
            failed,
        })
    }
}
