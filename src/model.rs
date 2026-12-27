use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    io::{Read, Write},
    path::PathBuf,
};
// Eight packed words carry 64 bins, also grouped for the small record icon.
pub type Spectrum = [[u8; 8]; 8];
pub const EMPTY_SPECTRUM: Spectrum = [[0; 8]; 8];
pub const MB: usize = 1024 * 1024;
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Meta {
    pub w: usize,
    pub h: usize,
    pub low: usize,
    pub high: usize,
    pub rate: usize,
    pub spp: usize,
    pub fft: usize,
    pub rows: bool,
}
impl Default for Meta {
    fn default() -> Self {
        Self {
            w: 0,
            h: 0,
            low: 500,
            high: 3000,
            rate: 44100,
            spp: 48,
            fft: 512,
            rows: false,
        }
    }
}
impl Meta {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=500000).contains(&self.w) && (1..=500000).contains(&self.h),
            "图像尺寸无效，单边最多 50 万像素"
        );
        ensure!(
            [44100, 48000, 96000].contains(&self.rate)
                && self.high < self.rate / 2
                && self.low < self.high
                && self.low >= 100
                && [24, 48, 96, 192].contains(&self.spp)
                && [256, 512, 1024, 2048].contains(&self.fft),
            "音频参数不受支持"
        );
        ensure!(
            self.samples() < (1usize << 36),
            "超出单个 FLAC 的采样数上限，请减少每像素采样点"
        );
        Ok(())
    }
    pub fn count(self) -> usize {
        self.w * self.h
    }
    pub fn samples(self) -> usize {
        self.count() * self.spp
    }
    pub fn index(self, i: usize) -> usize {
        if self.rows {
            i
        } else {
            i % self.h * self.w + i / self.h
        }
    }
    pub fn thumb(self) -> (usize, usize) {
        let s = self.w.max(self.h).div_ceil(1024).max(1);
        (self.w.div_ceil(s), self.h.div_ceil(s))
    }
}
#[derive(Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Settings {
    pub theme: usize,
    pub fast_gpu: bool,
    pub standard_fps: bool,
    pub motion: usize,
    pub simple_line: bool,
    pub hide_wave: bool,
    pub mode: usize,
    pub threads: usize,
    pub meta: Meta,
    pub hide_line: bool,
    pub mute: bool,
    pub budget: usize,
    pub prefer_disk: bool,
}
impl Settings {
    pub fn fps(&self) -> u32 {
        if self.fast_gpu {
            120
        } else if self.standard_fps {
            60
        } else {
            30
        }
    }
    pub fn check(&self) -> Result<()> {
        ensure!(
            self.mode < 3
                && self.motion < 3
                && self.theme < 3
                && self.threads <= 8
                && [0, 128, 256, 512, 1024, 2048].contains(&self.budget),
            "设置无效"
        );
        Meta {
            w: 1,
            h: 1,
            ..self.meta
        }
        .validate()
    }
    pub fn workers(&self) -> usize {
        let n = std::thread::available_parallelism().map_or(1, usize::from);
        if self.threads == 0 {
            n.saturating_sub(2).clamp(1, 4)
        } else {
            self.threads.min(n).clamp(1, 8)
        }
    }
}
#[derive(Clone, Copy)]
pub struct Plan {
    pub cap: usize,
    pub band: usize,
    pub threads: usize,
    pub ram: usize,
}
impl Plan {
    pub fn new(s: &Settings, free: usize) -> Self {
        let requested = if s.budget == 0 { 512 } else { s.budget };
        let cap = (requested * MB).min(free / 3);
        Self {
            cap,
            band: (cap / 64).clamp(MB, 8 * MB),
            threads: s.workers().min((cap / (96 * MB)).clamp(1, 8)),
            ram: if s.prefer_disk {
                0
            } else {
                (cap / 8).min(32 * MB)
            },
        }
    }
    pub fn spill(self, m: Meta) -> bool {
        !m.rows && m.count() > self.ram
    }
    pub fn cache(self, m: Meta) -> usize {
        if self.spill(m) { m.count() } else { 0 }
    }
    pub fn batch(self) -> usize {
        (self.threads * 16).min(64)
    }
}
#[derive(Serialize, Deserialize)]
pub struct Request {
    pub input: PathBuf,
    pub output: Option<PathBuf>,
    pub decode: bool,
    pub settings: Settings,
    pub volume: u8,
}
#[derive(Serialize, Deserialize, Default)]
pub struct Update {
    #[serde(default)]
    pub bands: Spectrum,
    #[serde(default)]
    pub pressure: bool,
    #[serde(skip)]
    pub picture_done: usize,
    pub meta: Option<Meta>,
    pub done: usize,
    pub note: String,
    pub end: bool,
    pub error: bool,
    #[serde(skip)]
    pub pixels: Vec<u8>,
}
// Length-prefixed control records and a bounded raw preview. No full-size images cross the pipe.
impl Update {
    pub fn send(&self, bytes: &[u8]) -> Result<()> {
        let mut out = std::io::stdout().lock();
        let header = serde_json::to_vec(self)?;
        for n in [header.len(), bytes.len()] {
            out.write_all(&(n as u32).to_le_bytes())?;
        }
        out.write_all(&header)?;
        out.write_all(bytes)?;
        out.flush()?;
        Ok(())
    }
    pub fn read(r: &mut impl Read) -> Result<Self> {
        let mut buf = [0; 4];
        r.read_exact(&mut buf)?;
        let len = u32::from_le_bytes(buf) as usize;
        r.read_exact(&mut buf)?;
        let size = u32::from_le_bytes(buf) as usize;
        ensure!(len < 65536 && size <= 4 * MB, "预览数据异常");
        let mut data = vec![0; len];
        r.read_exact(&mut data)?;
        let mut u: Self = serde_json::from_slice(&data)?;
        if let Some(m) = u.meta {
            m.validate()?;
            let (w, h) = m.thumb();
            ensure!(
                size == 0 || size == w * h || size == w * h * 4,
                "预览尺寸异常"
            );
        }
        if size > 0 {
            u.picture_done = u.done;
        }
        u.pixels.resize(size, 0);
        r.read_exact(&mut u.pixels)?;
        Ok(u)
    }
}
pub fn duration(seconds: usize) -> String {
    format!(
        "{:02}:{:02}:{:02}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60
    )
}
