use crate::worker::Control;
use anyhow::{Context, Result, ensure};
use cpal::{
    Stream,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
        mpsc::sync_channel,
    },
};

pub struct Player {
    _stream: Stream,
    pub position: Arc<AtomicUsize>,
    pub failed: Arc<AtomicBool>,
}
impl Player {
    pub fn open(path: &Path, rate: usize, ctrl: Arc<Control>) -> Result<Self> {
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
        let (send, recv) = sync_channel::<Vec<f32>>(8);
        let mut reader = claxon::FlacReader::open(path)?;
        let position = Arc::new(AtomicUsize::new(0));
        let pos = position.clone();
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
                            Ok(next) => {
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
            loop {
                let mut chunk = Vec::with_capacity(4096);
                for _ in 0..4096 {
                    match samples.next() {
                        Some(Ok(v)) => chunk.push(v as f32 / 32768.),
                        Some(Err(_)) => return,
                        None => break,
                    }
                }
                if chunk.is_empty() || send.send(chunk).is_err() {
                    break;
                }
            }
        });
        stream.play()?;
        Ok(Self {
            _stream: stream,
            position,
            failed,
        })
    }
}
