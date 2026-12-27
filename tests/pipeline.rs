#![allow(dead_code)]
#[path = "../src/model.rs"]
mod model;
use model::*;
use std::{
    io::{BufReader, Write},
    path::Path,
    process::{Command, Stdio},
};

fn request(path: &Path, out: Option<&Path>, rows: bool) -> Request {
    let mut settings = Settings::default();
    settings.mode = 2;
    settings.meta.rows = rows;
    Request {
        input: path.into(),
        output: out.map(Path::to_owned),
        decode: path.extension().unwrap() == "flac",
        settings,
        volume: 0,
    }
}
fn run(req: Request, cancel: bool) -> (Update, Option<Meta>) {
    observe(req, cancel, |_| {})
}
fn observe(req: Request, cancel: bool, mut inspect: impl FnMut(&Update)) -> (Update, Option<Meta>) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_piv"))
        .env("PIV_ISOLATED_TASK", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = child.stdin.take().unwrap();
    writeln!(pipe, "{}", serde_json::to_string(&req).unwrap()).unwrap();
    if cancel {
        pipe.write_all(&[201, 203]).unwrap();
    }
    let mut data = BufReader::new(child.stdout.take().unwrap());
    let mut meta = None;
    let last = loop {
        let event = Update::read(&mut data).unwrap();
        inspect(&event);
        if event.end {
            break event;
        }
        if event.meta.is_some() {
            meta = event.meta;
        }
    };
    assert!(child.wait().unwrap().success());
    (last, meta)
}
#[test]
fn round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("彩色.png");
    let img = image::GrayImage::from_fn(113, 79, |x, y| {
        image::Luma([((17 * x + 7 * y) % 256) as u8])
    });
    img.save(&src).unwrap();
    for rows in [false, true] {
        let audio = dir.path().join(format!("voice-{rows}.flac"));
        let target = dir.path().join(format!("result-{rows}.png"));
        let (result, m) = run(request(&src, Some(&audio), rows), false);
        assert!(!result.error, "{}", result.note);
        assert_eq!(m.unwrap().rows, rows);
        let mut file = claxon::FlacReader::open(&audio).unwrap();
        assert_eq!(file.samples().map(Result::unwrap).count(), 113 * 79 * 48);
        let (result, decoded) = run(request(&audio, Some(&target), !rows), false);
        assert!(!result.error, "{}", result.note);
        assert_eq!(decoded, m);
        let restored = image::open(&target).unwrap().to_luma8();
        assert_eq!(restored.dimensions(), img.dimensions());
        let mae = restored
            .as_raw()
            .iter()
            .zip(img.as_raw())
            .map(|(a, b)| a.abs_diff(*b) as u64)
            .sum::<u64>() as f64
            / img.len() as f64;
        assert!(mae < 10., "{mae}");
        assert!(run(request(&src, Some(&audio), rows), false).0.error);
    }
}
#[test]
fn preview_rates_preserve_output_and_finish_reveal() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("image.png");
    image::GrayImage::from_fn(91, 45, |x, y| image::Luma([(x + y) as u8]))
        .save(&src)
        .unwrap();
    let mut reference = None;
    for fps in [30, 60, 120] {
        let audio = dir.path().join(format!("{fps}.flac"));
        let png = dir.path().join(format!("{fps}.png"));
        let mut r = request(&src, Some(&audio), false);
        r.settings.fast_gpu = fps == 120;
        r.settings.standard_fps = fps == 60;
        r.settings.hide_wave = fps == 60;
        assert_eq!(r.settings.fps(), fps);
        let mut saw_bands = false;
        let (result, _) = observe(r, false, |u| saw_bands |= u.bands != EMPTY_SPECTRUM);
        assert!(!result.error, "{}", result.note);
        assert!(!saw_bands, "encoding should skip spectrum analysis");
        let mut r = request(&audio, Some(&png), false);
        r.settings.mode = 0;
        r.settings.mute = true;
        r.settings.hide_wave = fps == 60;
        saw_bands = false;
        r.settings.fast_gpu = fps == 120;
        r.settings.standard_fps = fps == 60;
        let mut last = Vec::new();
        let (result, _) = observe(r, false, |u| {
            saw_bands |= u.bands != EMPTY_SPECTRUM;
            if !u.pixels.is_empty() {
                assert_eq!(u.picture_done, u.done);
                if u.picture_done == 91 * 45 {
                    last.clone_from(&u.pixels);
                }
            }
        });
        assert!(!result.error, "{}", result.note);
        assert_eq!(saw_bands, fps != 60);
        assert_eq!(last, image::open(&png).unwrap().to_luma8().into_raw());
        let output = (std::fs::read(audio).unwrap(), std::fs::read(png).unwrap());
        assert!(reference.get_or_insert_with(|| output.clone()) == &output);
    }
}
#[test]
fn invalid_size_and_bad_stream() {
    for (w, h) in [(usize::MAX, 1), (1, 0), (100000, 100000), (40000, 40000)] {
        assert!(
            Meta {
                w,
                h,
                ..Meta::default()
            }
            .validate()
            .is_err()
        );
    }
    let mut msg = &[0u8, 0, 0, 0, 255, 255, 255, 255][..];
    assert!(Update::read(&mut msg).is_err());
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("invalid.flac");
    std::fs::write(&src, b"fLaC").unwrap();
    assert!(run(request(&src, None, false), false).0.error);
}
#[test]
fn cancellation_does_not_publish_partial_output() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("input.png");
    let out = dir.path().join("output.flac");
    image::GrayImage::new(800, 400).save(&src).unwrap();
    let (r, _) = run(request(&src, Some(&out), false), true);
    assert!(r.error && r.note.contains("取消"), "{}", r.note);
    assert!(!out.exists());
}
#[test]
fn scan_and_defaults() {
    let s = Settings::default();
    assert_eq!(s.mode, 0);
    assert_eq!(s.theme, 0);
    assert!(!s.fast_gpu);
    let m = Meta {
        w: 3,
        h: 2,
        ..s.meta
    };
    assert_eq!(
        (0..6).map(|v| m.index(v)).collect::<Vec<_>>(),
        [0, 3, 1, 4, 2, 5]
    );
    let m = Meta {
        w: 500000,
        h: 1,
        ..m
    };
    m.validate().unwrap();
    assert!(m.thumb().0 <= 1024);
}

// An on-disk 216 MB image, read end to end without allocating its RGB raster.
#[test]
#[ignore = "large-file regression"]
fn huge_bmp_preview() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("9000x8000.bmp");
    let mut hdr = [0u8; 54];
    hdr[..2].copy_from_slice(b"BM");
    for (i, value) in [
        (2, 216000054u32),
        (10, 54),
        (14, 40),
        (18, 9000),
        (22, 8000),
        (28, 24),
        (34, 216000000),
    ] {
        hdr[i..i + 4].copy_from_slice(&value.to_le_bytes());
    }
    hdr[26] = 1;
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(&hdr).unwrap();
    let row = vec![127; 27000];
    for _ in 0..8000 {
        file.write_all(&row).unwrap();
    }
    drop(file);
    let (result, m) = run(request(&path, None, false), false);
    assert!(!result.error, "{}", result.note);
    assert_eq!(m.unwrap().count(), 72000000);
}
#[test]
fn oversized_header_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.png");
    let mut f = std::fs::File::create(&path).unwrap();
    let enc = png::Encoder::new(&mut f, 90000, 90000);
    drop(enc.write_header().unwrap());
    drop(f);
    let (result, m) = run(request(&path, None, false), false);
    assert!(result.error && m.is_none(), "{}", result.note);
}
#[test]
#[ignore = "requires an active audio device; playback is muted"]
fn playback_modes() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("source.png");
    let audio = dir.path().join("source.flac");
    image::GrayImage::new(32, 32).save(&src).unwrap();
    assert!(!run(request(&src, Some(&audio), false), false).0.error);
    for mode in [0, 1] {
        let dest = dir.path().join(format!("mode{mode}.png"));
        let mut r = request(&audio, Some(&dest), false);
        r.settings.mode = mode;
        r.settings.fast_gpu = true;
        let start = std::time::Instant::now();
        let (result, _) = run(r, false);
        assert!(!result.error && dest.exists(), "{}", result.note);
        assert!(start.elapsed().as_millis() > 800);
    }
}
#[test]
fn small_budget_and_format_limits() {
    let mut s = Settings::default();
    s.budget = 128;
    s.threads = 8;
    let p = Plan::new(&s, 4096 * MB);
    assert_eq!(p.threads, 1);
    let m = Meta {
        w: 30000,
        h: 30000,
        ..s.meta
    };
    m.validate().unwrap();
    assert_eq!(p.cache(m), 900_000_000);
    assert_eq!(p.cache(Meta { rows: true, ..m }), 0);
    assert!(Meta { spp: 96, ..m }.validate().is_err());
    s.budget = 2048;
    assert_eq!(Plan::new(&s, 900 * MB).cap, 300 * MB);
}
#[test]
fn jpeg_strip_decode() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("彩色.jpg");
    image::RgbImage::from_pixel(2079, 805, image::Rgb([94, 127, 66]))
        .save(&src)
        .unwrap();
    let mut req = request(&src, None, false);
    req.settings.budget = 128;
    let (r, m) = run(req, false);
    assert!(!r.error, "{}", r.note);
    assert_eq!(m.unwrap().count(), 2079 * 805);
}
#[test]
fn disk_and_memory_match() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("non_square.png");
    let img = image::GrayImage::from_fn(131, 87, |x, y| {
        image::Luma([((19 * x + 3 * y) % 256) as u8])
    });
    img.save(&src).unwrap();
    let mut results = Vec::new();
    for spill in [false, true] {
        let audio = dir.path().join(format!("audio-{spill}.flac"));
        let png = dir.path().join(format!("out-{spill}.png"));
        for (mut req, is_encode) in [
            (request(&src, Some(&audio), false), true),
            (request(&audio, Some(&png), false), false),
        ] {
            req.settings.prefer_disk = spill;
            req.settings.budget = if spill { 128 } else { 512 };
            let r = run(req, false).0;
            assert!(!r.error, "encode={is_encode}, {}", r.note);
        }
        results.push((std::fs::read(audio).unwrap(), std::fs::read(png).unwrap()));
    }
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 5);
    assert!(results[0] == results[1]);
}
#[test]
#[ignore = "streaming preview above the old 320 Mi-pixel limit"]
fn preview_400_megapixels() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("huge.png");
    let mut enc = png::Encoder::new(
        std::io::BufWriter::new(std::fs::File::create(&src).unwrap()),
        20000,
        20000,
    );
    enc.set_color(png::ColorType::Grayscale);
    enc.set_compression(png::Compression::Fast);
    let mut png = enc.write_header().unwrap();
    let mut stream = png.stream_writer_with_size(65536).unwrap();
    let row = vec![37; 20000];
    for _ in 0..20000 {
        stream.write_all(&row).unwrap();
    }
    stream.finish().unwrap();
    png.finish().unwrap();
    let mut req = request(&src, None, false);
    req.settings.budget = 128;
    let (r, m) = run(req, false);
    assert!(!r.error, "{}", r.note);
    assert_eq!(m.unwrap().count(), 400000000);
}

#[test]
#[ignore = "crosses 2 MiB disk slabs with partial right and bottom edges"]
fn multi_slab_transpose() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("large.png");
    let audio = dir.path().join("large.flac");
    let img = image::GrayImage::from_fn(2049, 1087, |x, y| {
        image::Luma([((x * 101 + y * 17) % 256) as u8])
    });
    img.save(&src).unwrap();
    let mut encode = request(&src, Some(&audio), false);
    encode.settings.budget = 128;
    encode.settings.prefer_disk = true;
    let (r, _) = run(encode, false);
    assert!(!r.error, "{}", r.note);
    let mut outputs = Vec::new();
    for spill in [false, true] {
        let out = dir.path().join(format!("decoded-{spill}.png"));
        let mut d = request(&audio, Some(&out), false);
        d.settings.budget = 128;
        d.settings.prefer_disk = spill;
        let (r, _) = run(d, false);
        assert!(!r.error, "{}", r.note);
        outputs.push(image::open(out).unwrap().into_luma8());
    }
    assert!(outputs[0] == outputs[1]);
    let mae = outputs[0]
        .iter()
        .zip(img.iter())
        .map(|(a, b)| a.abs_diff(*b) as usize)
        .sum::<usize>() as f64
        / img.len() as f64;
    assert!(mae < 10., "{mae}");
}
