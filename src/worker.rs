use crate::{codec, model::*};
use anyhow::{Context, Result, ensure};
use std::{
    io::{BufRead, BufReader, Read, Write},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, Ordering::Relaxed},
    },
    thread,
    time::Duration,
};
use windows_sys::Win32::System::{
    JobObjects::*, SystemInformation::*, Threading::GetCurrentProcess,
};

pub fn available() -> Result<usize> {
    let mut s = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as _,
        ..Default::default()
    };
    // SAFETY: the initialized structure stays writable for the duration of the call.
    ensure!(
        unsafe { GlobalMemoryStatusEx(&mut s) } != 0,
        "无法读取系统内存"
    );
    Ok(s.ullAvailPhys.min(s.ullAvailPageFile) as usize)
}
fn limit(cap: usize) -> Result<()> {
    // SAFETY: an anonymous job is retained by this short-lived process until exit.
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        ensure!(!job.is_null(), "无法创建内存保护");
        let mut cfg = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        cfg.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        cfg.ProcessMemoryLimit = cap;
        ensure!(
            SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                (&cfg as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                std::mem::size_of_val(&cfg) as _
            ) != 0
                && AssignProcessToJobObject(job, GetCurrentProcess()) != 0,
            "无法启用 Windows 内存保护，已停止"
        );
    }
    Ok(())
}
#[derive(Default)]
pub struct Control {
    pub paused: AtomicBool,
    pub cancel: AtomicBool,
    pub volume: AtomicU8,
    pub pressure: AtomicBool,
}
impl Control {
    pub fn check(&self) -> Result<()> {
        thread_local! {static NEXT:std::cell::Cell<Option<std::time::Instant>>=const{std::cell::Cell::new(None)};}
        if NEXT.with(|n| {
            n.get()
                .is_none_or(|t| t.elapsed() >= Duration::from_millis(200))
        }) {
            self.wait_memory(512 * MB)?;
            NEXT.with(|n| n.set(Some(std::time::Instant::now())));
        }
        while self.paused.load(Relaxed) && !self.cancel.load(Relaxed) {
            thread::sleep(Duration::from_millis(20));
        }
        ensure!(!self.cancel.load(Relaxed), "任务已取消");
        Ok(())
    }
    fn wait_memory(&self, threshold: usize) -> Result<()> {
        if available()? >= threshold {
            return Ok(());
        }
        self.pressure.store(true, Relaxed);
        Update {
            pressure: true,
            note: "可用内存偏低，已暂停，等待内存恢复…".into(),
            ..Default::default()
        }
        .send(&[])?;
        let start = std::time::Instant::now();
        while available()? < threshold + 128 * MB {
            ensure!(!self.cancel.load(Relaxed), "任务已取消");
            ensure!(
                start.elapsed() < Duration::from_secs(60),
                "可用内存持续不足，已安全停止"
            );
            thread::sleep(Duration::from_millis(250));
        }
        self.pressure.store(false, Relaxed);
        Update {
            note: "内存已恢复，继续处理".into(),
            ..Default::default()
        }
        .send(&[])
    }
}
fn work() -> Result<()> {
    let mut line = String::new();
    std::io::stdin().lock().take(65536).read_line(&mut line)?;
    let req: Request = serde_json::from_str(&line)?;
    req.settings.check()?;
    let ctrl = Arc::new(Control::default());
    ctrl.volume.store(req.volume, Relaxed);
    let c = ctrl.clone();
    thread::spawn(move || {
        for b in std::io::stdin().lock().bytes().map_while(Result::ok) {
            match b {
                201 => c.paused.store(true, Relaxed),
                202 => c.paused.store(false, Relaxed),
                203 => break,
                0..=100 => c.volume.store(b, Relaxed),
                _ => {}
            }
        }
        c.cancel.store(true, Relaxed);
    });
    ctrl.wait_memory(768 * MB)?;
    let plan = Plan::new(&req.settings, available()?);
    ensure!(plan.cap >= 128 * MB, "安全内存额度不足");
    limit(plan.cap)?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(plan.threads)
        .build_global()?;
    codec::run(req, ctrl, plan)
}
pub fn entry() {
    let result = work();
    let _ = Update {
        end: true,
        error: result.is_err(),
        note: match result {
            Ok(_) => String::new(),
            Err(e) => format!("{e:#}"),
        },
        ..Default::default()
    }
    .send(&[]);
}

pub struct Task {
    pub latest: Arc<Mutex<Option<Update>>>,
    pub sender: std::sync::mpsc::Sender<u8>,
}
impl Drop for Task {
    fn drop(&mut self) {
        let _ = self.sender.send(203);
    }
}
impl Task {
    pub fn start(req: Request) -> Self {
        let latest = Arc::new(Mutex::new(None::<Update>));
        let slot = latest.clone();
        let (sender, rx) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let run = || -> Result<()> {
                let mut child = Command::new(std::env::current_exe()?)
                    .env("PIV_ISOLATED_TASK", "1")
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()?;
                let mut tx = child.stdin.take().unwrap();
                let mut r = BufReader::new(child.stdout.take().unwrap());
                writeln!(tx, "{}", serde_json::to_string(&req)?)?;
                let (finished, done) = std::sync::mpsc::channel();
                thread::spawn(move || {
                    loop {
                        if done.try_recv().is_ok() {
                            break;
                        }
                        match rx.recv_timeout(Duration::from_millis(80)) {
                            Ok(b) => {
                                if tx.write_all(&[b]).is_err() {
                                    break;
                                }
                                if b == 203 {
                                    if done.recv_timeout(Duration::from_secs(3)).is_err() {
                                        let _ = child.kill();
                                    }
                                    break;
                                }
                            }
                            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                                let _ = child.kill();
                                break;
                            }
                            _ => {}
                        }
                    }
                    drop(tx);
                    let _ = child.wait();
                });
                loop {
                    let mut u = Update::read(&mut r)
                        .context("处理进程已退出，可能触及内存上限或文件损坏")?;
                    let end = u.end;
                    let mut guard = slot.lock().unwrap();
                    if let Some(prev) = guard.take() {
                        if u.meta.is_none() {
                            u.meta = prev.meta;
                            u.done = prev.done;
                        }
                        if u.pixels.is_empty() {
                            u.pixels = prev.pixels;
                            u.picture_done = prev.picture_done;
                        }
                        if end && !u.error {
                            u.done = prev.done;
                            if u.note.is_empty() {
                                u.note = prev.note;
                            }
                        }
                    }
                    *guard = Some(u);
                    if end {
                        let _ = finished.send(());
                        break;
                    }
                }
                Ok(())
            };
            if let Err(e) = run() {
                *slot.lock().unwrap() = Some(Update {
                    end: true,
                    error: true,
                    note: format!("{e:#}"),
                    ..Default::default()
                });
            }
        });
        Self { latest, sender }
    }
}
