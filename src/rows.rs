use crate::{model::*, raster::Sink, worker::Control};
use anyhow::{Context, Result, ensure};
use image::ImageFormat;
use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

pub fn sizes(req: &Request) -> Result<Meta> {
    let reader = image::ImageReader::open(&req.input)?.with_guessed_format()?;
    ensure!(
        matches!(
            reader.format(),
            Some(ImageFormat::Png | ImageFormat::Bmp | ImageFormat::Jpeg | ImageFormat::WebP)
        ),
        "请选择 PNG、BMP、JPEG 或 WebP 图片"
    );
    let (w, h) = reader.into_dimensions()?;
    let m = Meta {
        w: w as usize,
        h: h as usize,
        ..req.settings.meta
    };
    m.validate()?;
    Ok(m)
}
pub fn load(req: &Request, m: Meta, plan: Plan, c: &Control, sink: &mut Sink<'_>) -> Result<()> {
    let (tw, th) = m.thumb();
    let mut thumb = vec![0; tw * th * 4];
    let mut gray = vec![0; m.w];
    let mut y = 0;
    let mut row = |data: &[u8], channels: usize, bgr: bool| -> Result<()> {
        c.check()?;
        ensure!(y < m.h && data.len() == m.w * channels, "图像行长度异常");
        // Only downsample one source row per preview line.
        let sample = (y + 1) * th / m.h != y * th / m.h;
        for (x, p) in data.chunks_exact(channels).enumerate() {
            let [r, g, b] = if channels < 3 {
                [p[0]; 3]
            } else if bgr {
                [p[2], p[1], p[0]]
            } else {
                [p[0], p[1], p[2]]
            };
            if req.output.is_some() {
                gray[x] = ((r as u32 * 299 + g as u32 * 587 + b as u32 * 114 + 500) / 1000) as u8;
            }
            if sample {
                let i = (y * th / m.h * tw + x * tw / m.w) * 4;
                thumb[i..i + 4].copy_from_slice(&[b, g, r, 255]);
            }
        }
        y += 1;
        if req.output.is_some() {
            sink(&gray)?;
        }
        Ok(())
    };
    let reader = image::ImageReader::open(&req.input)?.with_guessed_format()?;
    match reader.format() {
        Some(ImageFormat::Png) => {
            let mut decoder = png::Decoder::new(BufReader::new(File::open(&req.input)?));
            decoder.set_transformations(png::Transformations::normalize_to_color8());
            let mut d = decoder.read_info()?;
            ensure!(
                d.info().width as usize == m.w && d.info().height as usize == m.h,
                "图片尺寸已改变"
            );
            if d.info().interlaced {
                drop(d);
                wic(&req.input, m, plan, &mut row)?;
            } else {
                let channels = d.output_color_type().0.samples();
                for _ in 0..m.h {
                    row(d.next_row()?.context("PNG 不完整")?.data(), channels, false)?;
                }
                d.finish()?;
            }
        }
        Some(ImageFormat::Bmp) => {
            if !bmp(&req.input, m, plan, &mut row)? {
                wic(&req.input, m, plan, &mut row)?;
            }
        }
        Some(ImageFormat::Jpeg) => wic(&req.input, m, plan, &mut row)?,
        Some(ImageFormat::WebP) if m.count() * 10 < plan.cap / 2 => {
            let mut reader = reader;
            let mut limits = image::Limits::default();
            limits.max_alloc = Some((plan.cap / 2) as _);
            limits.max_image_width = Some(m.w as _);
            limits.max_image_height = Some(m.h as _);
            reader.limits(limits);
            let img = reader.decode()?.into_rgb8();
            ensure!(img.dimensions() == (m.w as _, m.h as _), "图片尺寸已改变");
            for line in img.as_raw().chunks_exact(m.w * 3) {
                row(line, 3, false)?
            }
        }
        Some(ImageFormat::WebP) => {
            wic(&req.input, m, plan, &mut row).context("大图 WebP 解码失败，可改用非隔行 PNG")?
        }
        _ => anyhow::bail!("图片格式不受支持"),
    }
    ensure!(y == m.h, "图片不完整");
    if req.output.is_none() {
        Update {
            meta: Some(m),
            ..Default::default()
        }
        .send(&thumb)?;
    }
    Ok(())
}
type Row<'a> = dyn FnMut(&[u8], usize, bool) -> Result<()> + 'a;
fn bmp(path: &Path, m: Meta, plan: Plan, row: &mut Row<'_>) -> Result<bool> {
    let mut f = File::open(path)?;
    let mut hdr = [0; 54];
    f.read_exact(&mut hdr)?;
    let field = |i: usize| u32::from_le_bytes(hdr[i..i + 4].try_into().unwrap());
    let bits = u16::from_le_bytes([hdr[28], hdr[29]]);
    if field(14) < 40 || field(30) != 0 || !matches!(bits, 24 | 32) {
        return Ok(false);
    }
    let h = field(22) as i32;
    let offset = field(10) as usize;
    ensure!(
        field(18) as usize == m.w && h.unsigned_abs() as usize == m.h && offset >= 54,
        "BMP 尺寸无效"
    );
    let bytes = bits as usize / 8;
    let stride = (m.w * bytes).next_multiple_of(4);
    ensure!(
        f.metadata()?.len() >= (offset + stride * m.h) as u64,
        "BMP 数据不完整"
    );
    let lines = (plan.band / stride).max(1).min(m.h);
    let mut band = vec![0; lines * stride];
    for y in (0..m.h).step_by(lines) {
        let n = lines.min(m.h - y);
        let start = if h > 0 { m.h - y - n } else { y };
        f.seek(SeekFrom::Start((offset + stride * start) as u64))?;
        f.read_exact(&mut band[..n * stride])?;
        for i in 0..n {
            let j = if h > 0 { n - i - 1 } else { i };
            row(&band[j * stride..j * stride + m.w * bytes], bytes, true)?;
        }
    }
    Ok(true)
}
// Request consecutive strips from Windows codecs. Internal codec allocations
// remain subject to the same process commit limit as our own buffers.
fn wic(path: &Path, m: Meta, plan: Plan, row: &mut Row<'_>) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows::{
        Win32::{Foundation::GENERIC_READ, Graphics::Imaging::*, System::Com::*},
        core::PCWSTR,
    };
    let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    struct Apartment;
    impl Drop for Apartment {
        fn drop(&mut self) {
            unsafe { CoUninitialize() }
        }
    }
    // SAFETY: COM is initialized on this worker thread. Interfaces drop before the
    // apartment guard; name and the destination slice outlive each synchronous call.
    unsafe {
        CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
        let _guard = Apartment;
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)?;
        let decoder = factory.CreateDecoderFromFilename(
            PCWSTR(name.as_ptr()),
            None,
            GENERIC_READ,
            WICDecodeMetadataCacheOnDemand,
        )?;
        let frame = decoder.GetFrame(0)?;
        let (mut w, mut h) = (0, 0);
        frame.GetSize(&mut w, &mut h)?;
        ensure!((w as usize, h as usize) == (m.w, m.h), "图片尺寸已改变");
        let source = WICConvertBitmapSource(&GUID_WICPixelFormat24bppRGB, &frame)?;
        let stride = m.w * 3;
        let lines = (plan.band / stride).max(1).min(m.h);
        let mut buf = vec![0; stride * lines];
        for y in (0..m.h).step_by(lines) {
            let n = lines.min(m.h - y);
            let rect = WICRect {
                X: 0,
                Y: y as _,
                Width: w as _,
                Height: n as _,
            };
            source.CopyPixels(&rect, stride as _, &mut buf[..n * stride])?;
            for line in buf[..n * stride].chunks_exact(stride) {
                row(line, 3, false)?;
            }
        }
    }
    Ok(())
}
