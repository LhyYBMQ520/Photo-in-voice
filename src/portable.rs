use crate::model::Settings;
use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

pub fn directory() -> io::Result<PathBuf> {
    let mut path = env::current_exe()?;
    if !path.pop() || !path.is_absolute() {
        return Err(io::Error::other("无法定位程序目录"));
    }
    Ok(path)
}

pub fn load(dir: &Path) -> Settings {
    fs::read(dir.join("settings.json"))
        .ok()
        .and_then(|data| serde_json::from_slice::<Settings>(&data).ok())
        .filter(|s| s.check().is_ok())
        .unwrap_or_default()
}

pub fn save(dir: &Path, data: &[u8]) -> io::Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(data)?;
    tmp.persist(dir.join("settings.json"))
        .map_err(|e| e.error)?;
    Ok(())
}

// Keep at most one queued snapshot, even if the volume is temporarily stalled.
// Only the worker and the final flush on close may wait for filesystem I/O.
#[derive(Default)]
pub struct Writer {
    pending: std::sync::Mutex<Option<Vec<u8>>>,
    writing: std::sync::Mutex<()>,
}

impl Writer {
    pub fn queue(&self, data: Vec<u8>) {
        *self.pending.lock().unwrap() = Some(data);
    }
    pub fn pending(&self) -> bool {
        self.pending.lock().unwrap().is_some()
    }
    pub fn flush(&self, dir: &Path) -> io::Result<()> {
        let _guard = self.writing.lock().unwrap();
        let next = self.pending.lock().unwrap().take();
        if let Some(data) = next {
            save(dir, &data)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesced_settings() {
        let root = tempfile::tempdir().unwrap();
        let writer = Writer::default();
        for n in 1..=8 {
            writer.queue(format!(r#"{{"threads":{n}}}"#).into_bytes());
        }
        writer.flush(root.path()).unwrap();
        assert_eq!(load(root.path()).threads, 8);
        assert!(!writer.pending());
    }

    #[test]
    fn portable_settings() {
        assert_eq!(
            directory().unwrap(),
            env::current_exe().unwrap().parent().unwrap()
        );
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("便携版");
        assert!(save(&dir, b"{}").is_err());
        fs::create_dir(&dir).unwrap();
        save(&dir, br#"{"threads":8}"#).unwrap();
        assert_eq!(load(&dir).threads, 8);
        save(&dir, br#"{"threads":2}"#).unwrap();
        let moved = root.path().join("moved");
        fs::rename(&dir, &moved).unwrap();
        assert_eq!(load(&moved).threads, 2);
        assert_eq!(load(&dir).threads, Settings::default().threads);
        assert_eq!(fs::read_dir(moved).unwrap().count(), 1);
    }
}
