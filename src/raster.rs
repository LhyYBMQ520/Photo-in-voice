//! Bounded scan-order conversion. Row-major streams go directly to the
//! consumer. A column scan transposes twice across an encode/decode round trip.
use crate::{model::*, worker::Control};
use anyhow::{Context, Result, ensure};
use std::{
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

pub type Sink<'a> = dyn FnMut(&[u8]) -> Result<()> + 'a;

pub fn pipe(
    m: Meta,
    decoding: bool,
    plan: Plan,
    dir: &Path,
    c: &Control,
    produce: impl FnOnce(&mut Sink<'_>) -> Result<()>,
    consume: &mut Sink<'_>,
) -> Result<()> {
    let (width, height) = if decoding { (m.h, m.w) } else { (m.w, m.h) };
    if m.rows {
        let mut total = 0;
        produce(&mut |part| {
            total += part.len();
            ensure!(total <= m.count(), "像素数量超出预期");
            consume(part)
        })?;
        ensure!(total == m.count(), "像素数据不完整");
        return Ok(());
    }
    let mut file = if plan.spill(m) {
        Some(
            tempfile::tempfile_in(dir)
                .context("无法在程序目录创建转置缓存，请检查写入权限和空间")?,
        )
    } else {
        None
    };
    // A slab contains complete input rows. Store its columns together so
    // each output band needs one contiguous read per slab, not one per pixel.
    let slab_rows = if file.is_some() {
        (plan.band / width).max(1).min(height)
    } else {
        height
    };
    let mut input = Vec::with_capacity(slab_rows * width);
    let mut scratch = Vec::new();
    let mut written = 0;
    produce(&mut |mut part| {
        while !part.is_empty() {
            c.check()?;
            let rows = slab_rows.min(height - written);
            ensure!(rows > 0, "像素数量超出预期");
            let take = (rows * width - input.len()).min(part.len());
            input.extend_from_slice(&part[..take]);
            part = &part[take..];
            if input.len() == rows * width {
                if let Some(f) = &mut file {
                    scratch.resize(input.len(), 0);
                    transpose(&input, &mut scratch, width, rows);
                    f.write_all(&scratch)?;
                    input.clear();
                }
                written += rows;
            }
        }
        Ok(())
    })?;
    ensure!(written == height, "像素数据不完整");
    if let Some(mut file) = file {
        file.flush()?;
        let band_cols = (plan.band / height).max(1);
        for x in (0..width).step_by(band_cols) {
            let cols = band_cols.min(width - x);
            input.resize(cols * height, 0);
            for y in (0..height).step_by(slab_rows) {
                c.check()?;
                let rows = slab_rows.min(height - y);
                file.seek(SeekFrom::Start((y * width + x * rows) as u64))?;
                scratch.resize(cols * rows, 0);
                file.read_exact(&mut scratch)?;
                for (out, src) in input
                    .chunks_exact_mut(height)
                    .zip(scratch.chunks_exact(rows))
                {
                    out[y..y + rows].copy_from_slice(src);
                }
            }
            consume(&input)?;
        }
    } else {
        let cols = (plan.band / height).max(1);
        for start in (0..width).step_by(cols) {
            c.check()?;
            let n = cols.min(width - start);
            scratch.resize(n * height, 0);
            for (y, row) in input.chunks_exact(width).enumerate() {
                for x in 0..n {
                    scratch[x * height + y] = row[start + x];
                }
            }
            consume(&scratch)?;
        }
    }
    Ok(())
}
fn transpose(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    for x0 in (0..width).step_by(32) {
        for (y, row) in src.chunks_exact(width).enumerate() {
            for x in x0..width.min(x0 + 32) {
                dst[x * height + y] = row[x];
            }
        }
    }
}
