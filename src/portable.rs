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

#[cfg(test)]
mod tests {
    use super::*;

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
