//! Bounded persistent log file sink for `tracing_subscriber`.
//!
//! Windows GUI builds (`#![windows_subsystem = "windows"]`) discard `stderr`
//! when launched from Explorer, so writing to a rotating log file under the
//! app data directory ensures disconnects and stream stalls always leave a
//! trace without requiring a terminal.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use tracing_subscriber::fmt::MakeWriter;

/// Rotate `rv.log` -> `rv.log.1` once the active file reaches 5 MiB (10 MiB max).
const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;

#[derive(Clone)]
pub struct RotatingLogWriter {
    inner: Arc<Mutex<RotatingInner>>,
}

struct RotatingInner {
    path: PathBuf,
    backup: PathBuf,
    max_bytes: u64,
    next_rotate_at: u64,
    written: u64,
    file: Option<File>,
}

/// Buffers one formatted tracing event and writes it atomically on flush/drop
/// so concurrent threads (or sibling `rv` processes) never interleave mid-line
/// and rotation never splits an event across `rv.log.1` and `rv.log`.
pub struct RotatingLogGuard<'a> {
    inner: &'a Mutex<RotatingInner>,
    buf: Vec<u8>,
}

impl RotatingLogWriter {
    pub fn open(path: PathBuf) -> io::Result<Self> {
        Self::open_with_limit(path, MAX_LOG_BYTES)
    }

    fn open_with_limit(path: PathBuf, max_bytes: u64) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let backup = backup_path(&path);
        if fs::metadata(&path).is_ok_and(|meta| meta.len() >= max_bytes) {
            let _ = rotate_files(&path, &backup);
        }
        let file = open_append(&path)?;
        let written = file.metadata().map(|meta| meta.len()).unwrap_or(0);
        let next_rotate_at = if written >= max_bytes {
            written.saturating_add(max_bytes)
        } else {
            max_bytes
        };
        Ok(Self {
            inner: Arc::new(Mutex::new(RotatingInner {
                path,
                backup,
                max_bytes,
                next_rotate_at,
                written,
                file: Some(file),
            })),
        })
    }
}

impl<'a> MakeWriter<'a> for RotatingLogWriter {
    type Writer = RotatingLogGuard<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        RotatingLogGuard {
            inner: &self.inner,
            buf: Vec::with_capacity(256),
        }
    }
}

impl RotatingLogGuard<'_> {
    fn commit(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let result = guard.write_event(&self.buf);
        self.buf.clear();
        result
    }
}

impl Write for RotatingLogGuard<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.commit()
    }
}

impl Drop for RotatingLogGuard<'_> {
    fn drop(&mut self) {
        let _ = self.commit();
    }
}

impl RotatingInner {
    fn write_event(&mut self, event: &[u8]) -> io::Result<()> {
        if self.written > 0 && self.written.saturating_add(event.len() as u64) > self.next_rotate_at
        {
            self.rotate();
        }
        if self.file.is_none() {
            self.file = Some(open_append(&self.path)?);
        }
        let file = self.file.as_mut().expect("opened above");
        file.write_all(event)?;
        self.written = self.written.saturating_add(event.len() as u64);
        Ok(())
    }

    fn rotate(&mut self) {
        if let Some(mut file) = self.file.take() {
            let _ = file.flush();
        }
        let rotated = rotate_files(&self.path, &self.backup).is_ok();
        match open_append(&self.path) {
            Ok(file) => {
                self.written = file.metadata().map(|meta| meta.len()).unwrap_or(0);
                self.next_rotate_at = if rotated && self.written < self.max_bytes {
                    self.max_bytes
                } else {
                    // Another rv instance may hold the file open on Windows;
                    // back off rotation attempts instead of retrying every line.
                    self.written.saturating_add(self.max_bytes)
                };
                self.file = Some(file);
            }
            Err(_) => {
                self.next_rotate_at = self.written.saturating_add(self.max_bytes);
            }
        }
    }
}

fn backup_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".1");
    PathBuf::from(name)
}

fn open_append(path: &Path) -> io::Result<File> {
    OpenOptions::new().create(true).append(true).open(path)
}

fn rotate_files(active: &Path, backup: &Path) -> io::Result<()> {
    let _ = fs::remove_file(backup);
    fs::rename(active, backup)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_parent_directories_and_rotates_on_event_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("rv.log");
        let backup = backup_path(&path);

        let writer = RotatingLogWriter::open_with_limit(path.clone(), 32).unwrap();
        // Multi-fragment event 1 stays intact in the backup once event 2 rotates.
        {
            let mut w = writer.make_writer();
            w.write_all(b"first-").unwrap();
            w.write_all(b"line-0123456789\n").unwrap();
        }
        // Multi-fragment event 2 crosses the cap, so rotation happens before
        // event 2 rather than splitting it across files.
        {
            let mut w = writer.make_writer();
            w.write_all(b"second-line-").unwrap();
            w.write_all(b"triggers-rotation\n").unwrap();
        }

        assert!(backup.exists(), "expected rotated backup file");
        assert_eq!(
            fs::read_to_string(&backup).unwrap(),
            "first-line-0123456789\n"
        );
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "second-line-triggers-rotation\n"
        );
    }

    #[test]
    fn startup_rotates_oversized_existing_log() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rv.log");
        let backup = backup_path(&path);
        fs::write(&path, "old-oversized-content-1234567890\n").unwrap();

        let writer = RotatingLogWriter::open_with_limit(path.clone(), 16).unwrap();
        {
            let mut w = writer.make_writer();
            w.write_all(b"fresh\n").unwrap();
        }

        assert_eq!(
            fs::read_to_string(&backup).unwrap(),
            "old-oversized-content-1234567890\n"
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), "fresh\n");
    }
}
