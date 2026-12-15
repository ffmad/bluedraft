//! Only the automatic PNG cache is managed. Record new files made during a
//! bake, never adopt a pre-existing directory or a file found by a glob.
use super::{sha256_hex, Sha256};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{self, BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::SystemTime,
};

const MAGIC: &[u8] = b"bluedraft-automatic-atlas-v1\n";
const MIB: u64 = 1 << 20;

pub(super) fn limit(value: Option<&str>) -> Option<u64> {
    value
        .unwrap_or("1024")
        .parse::<u64>()
        .ok()?
        .checked_mul(MIB)
        .filter(|n| *n > 0)
}

fn hex(key: &str) -> bool {
    key.len() == 64
        && key
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn regular(path: &Path) -> io::Result<fs::Metadata> {
    let m = fs::symlink_metadata(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if m.nlink() != 1 {
            return Err(io::ErrorKind::InvalidData.into());
        }
    }
    if !m.is_file() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(m)
}

// Both the shared namespace and each private project directory carry an
// ownership marker. Never follow a redirected cache or overwrite foreign data.
fn owned(dir: &Path, create: bool) -> io::Result<File> {
    let mut fresh = false;
    if create {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(dir) {
            Ok(()) => fresh = true,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    if dir.canonicalize()? != dir || !fs::symlink_metadata(dir)?.is_dir() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if dir.metadata()?.permissions().mode() & 0o077 != 0 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
    }
    let marker = dir.join(".bluedraft-owner");
    if !fresh {
        regular(&marker)?;
    }
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(fresh)
        .open(marker)?;
    if fresh {
        file.write_all(MAGIC)?;
        file.write_all(b"[]")?;
    } else {
        let mut header = [0; MAGIC.len()];
        file.read_exact(&mut header)?;
        if header != MAGIC {
            return Err(io::ErrorKind::InvalidData.into());
        }
    }
    Ok(file)
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Entry {
    project: String,
    key: String,
    size: u64,
    modified: SystemTime,
    #[cfg(unix)]
    inode: u64,
    checksum: String,
}

impl Entry {
    fn inspect(project: &str, key: &str, file: &Path) -> io::Result<Self> {
        let meta = regular(file)?;
        let mut f = File::open(file)?;
        let mut head = [0; 76];
        f.read_exact(&mut head)?;
        let mut tail = [0; 64];
        f.seek(SeekFrom::End(-64))?;
        f.read_exact(&mut tail)?;
        let checksum = String::from_utf8_lossy(&tail).into_owned();
        if &head[..64] != key.as_bytes() || &head[68..] != b"\x89PNG\r\n\x1a\n" || !hex(&checksum) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(Self {
            project: project.into(),
            key: key.into(),
            size: meta.len(),
            modified: meta.modified()?,
            #[cfg(unix)]
            inode: std::os::unix::fs::MetadataExt::ino(&meta),
            checksum,
        })
    }

    // Baker v1 writes a SHA-256 tree over 512 KiB leaves and a final hex
    // checksum. Verify only eviction candidates, with constant scratch space.
    fn intact(&self, file: &Path) -> io::Result<bool> {
        let mut input = File::open(file)?;
        let mut left = self.size - 64;
        // An owned v1 entry contains exactly three or four length-prefixed PNGs.
        let mut cursor = 64u64;
        let mut maps = 0;
        while cursor < left && maps < 4 {
            input.seek(SeekFrom::Start(cursor))?;
            let mut header = [0; 12];
            input.read_exact(&mut header)?;
            let size = u32::from_le_bytes(header[..4].try_into().unwrap()) as u64;
            if size < 8 || &header[4..] != b"\x89PNG\r\n\x1a\n" {
                return Ok(false);
            }
            cursor += 4 + size;
            maps += 1;
        }
        if cursor != left || maps < 3 {
            return Ok(false);
        }
        input.rewind()?;
        let mut digest = Sha256::new();
        digest.update(&left.to_le_bytes());
        let mut buf = vec![0; 512 * 1024];
        while left > 0 {
            let n = left.min(buf.len() as u64) as usize;
            input.read_exact(&mut buf[..n])?;
            digest.update(sha256_hex(&buf[..n]).as_bytes());
            left -= n as u64;
        }
        Ok(digest.finish_hex() == self.checksum)
    }
}

pub(super) struct Store {
    dir: PathBuf,
    project: String,
    limit: u64,
    ledger: File,
    _lease: File,
    before: BTreeSet<std::ffi::OsString>,
}

impl Store {
    pub(super) fn start(dir: &Path, limit: u64) -> io::Result<Self> {
        let project = dir.file_name().unwrap().to_string_lossy().into_owned();
        let root = dir.parent().unwrap();
        let base = root.parent().unwrap();
        fs::create_dir_all(base)?;
        if base.canonicalize()? != base || !hex(&project) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut ledger = owned(root, true)?;
        // Never claim a damaged or manually replaced ledger.
        ledger.lock_shared()?;
        ledger.seek(SeekFrom::Start(MAGIC.len() as u64))?;
        let _: Vec<Entry> = serde_json::from_reader(BufReader::new(&ledger))?;
        ledger.unlock()?;
        let lease = owned(dir, true)?;
        lease.try_lock()?;
        let before = fs::read_dir(dir)?
            .map(|e| e.map(|e| e.file_name()))
            .collect::<io::Result<_>>()?;
        Ok(Self {
            dir: dir.into(),
            project,
            limit,
            ledger,
            _lease: lease,
            before,
        })
    }

    // No shared lock during the bake. Only the short accounting pass is
    // serialized. A busy project, damaged record or foreign path is left alone.
    pub(super) fn finish(mut self) -> io::Result<usize> {
        self.ledger.lock()?;
        self.ledger.seek(SeekFrom::Start(MAGIC.len() as u64))?;
        let mut entries: Vec<Entry> = serde_json::from_reader(BufReader::new(&self.ledger))?;
        let mut changed = false;
        for child in fs::read_dir(&self.dir)? {
            let child = child?;
            let name = child.file_name();
            if self.before.contains(&name) {
                continue;
            }
            let Some(key) = name
                .to_str()
                .and_then(|s| s.strip_suffix(".bda"))
                .filter(|s| hex(s))
            else {
                continue;
            };
            if let Ok(record) = Entry::inspect(&self.project, key, &child.path()) {
                entries.retain(|e| e.project != record.project || e.key != record.key);
                entries.push(record);
                changed = true;
            }
        }
        let mut bytes = entries.iter().fold(0u64, |n, e| n.saturating_add(e.size));
        if !changed && bytes <= self.limit {
            return Ok(0);
        }
        let mut pruned = 0;
        if bytes > self.limit {
            entries.sort_by(|a, b| a.modified.cmp(&b.modified).then(a.key.cmp(&b.key)));
            entries.retain(|e| {
                if bytes <= self.limit {
                    return true;
                }
                if !hex(&e.key) || !hex(&e.project) {
                    bytes = bytes.saturating_sub(e.size);
                    return false;
                }
                let dir = self.dir.parent().unwrap().join(&e.project);
                let lease = match owned(&dir, false) {
                    Ok(file) => file,
                    Err(err)
                        if matches!(
                            err.kind(),
                            io::ErrorKind::NotFound | io::ErrorKind::InvalidData
                        ) =>
                    {
                        // A directory removed or repurposed outside BlueDraft
                        // no longer counts against the active budget.
                        bytes = bytes.saturating_sub(e.size);
                        return false;
                    }
                    Err(_) => return true,
                };
                if e.project != self.project && lease.try_lock().is_err() {
                    return true;
                }
                let file = dir.join(format!("{}.bda", e.key));
                let matches = || Entry::inspect(&e.project, &e.key, &file).is_ok_and(|v| v == *e);
                if matches() && e.intact(&file).unwrap_or(false) && matches() {
                    if fs::remove_file(&file).is_err() {
                        return true;
                    }
                    pruned += 1;
                }
                // Forget missing or externally modified records without deleting them.
                bytes = bytes.saturating_sub(e.size);
                false
            });
        }
        let data = serde_json::to_vec(&entries)?;
        self.ledger.seek(SeekFrom::Start(MAGIC.len() as u64))?;
        self.ledger.write_all(&data)?;
        self.ledger.set_len((MAGIC.len() + data.len()) as u64)?;
        Ok(pruned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);
    impl Scratch {
        fn new(label: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "bd-store-{label}-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir.canonicalize().unwrap())
        }
        fn dir(&self, c: char) -> PathBuf {
            self.0.join("managed-v1").join(c.to_string().repeat(64))
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sample(dir: &Path, c: char, epoch: u64) -> PathBuf {
        let key = c.to_string().repeat(64);
        let path = dir.join(format!("{key}.bda"));
        let mut body = key.into_bytes();
        for _ in 0..3 {
            body.extend_from_slice(&8u32.to_le_bytes());
            body.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        }
        let mut h = Sha256::new();
        h.update(&(body.len() as u64).to_le_bytes());
        h.update(sha256_hex(&body).as_bytes());
        body.extend_from_slice(h.finish_hex().as_bytes());
        let mut f = File::create_new(&path).unwrap();
        f.write_all(&body).unwrap();
        f.set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(epoch))
            .unwrap();
        path
    }

    #[test]
    fn oldest_owned_entry_goes_first_across_projects() {
        let tmp = Scratch::new("global");
        let a = tmp.dir('a');
        let b = tmp.dir('b');
        let one = Store::start(&a, 328).unwrap();
        let first = sample(&a, '1', 1);
        assert_eq!(one.finish().unwrap(), 0);
        let two = Store::start(&b, 328).unwrap();
        let second = sample(&b, '2', 2);
        let third = sample(&b, '3', 3);
        assert_eq!(two.finish().unwrap(), 1);
        assert!(!first.exists() && second.exists() && third.exists());
        assert_eq!(Store::start(&a, 164).unwrap().finish().unwrap(), 1);
        assert!(!second.exists() && third.exists());
    }

    #[test]
    fn only_new_records_with_original_identity_can_be_removed() {
        let tmp = Scratch::new("safety");
        let dir = tmp.dir('a');
        let lease = Store::start(&dir, 1024).unwrap();
        let changed = sample(&dir, '1', 1);
        let corrupt = sample(&dir, '2', 2);
        let modified = sample(&dir, '3', 3);
        let outside = tmp.0.join("asset.glb");
        fs::write(&outside, b"original").unwrap();
        let hard = sample(&dir, '4', 4);
        assert_eq!(lease.finish().unwrap(), 0);
        let foreign = sample(&dir, '5', 5);
        let temp = dir.join("incomplete.tmp");
        fs::write(&temp, b"tmp").unwrap();
        fs::write(&changed, b"replacement").unwrap();
        #[cfg(unix)]
        fs::hard_link(&hard, tmp.0.join("other")).unwrap();
        #[cfg(not(unix))]
        fs::write(&hard, b"changed").unwrap();
        let mut f = OpenOptions::new().write(true).open(&corrupt).unwrap();
        f.seek(SeekFrom::Start(90)).unwrap();
        f.write_all(b"x").unwrap();
        f.set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(2))
            .unwrap();
        #[cfg(unix)]
        {
            fs::remove_file(&modified).unwrap();
            std::os::unix::fs::symlink(&outside, &modified).unwrap();
        }
        #[cfg(not(unix))]
        fs::write(&modified, b"changed").unwrap();
        let active = Store::start(&dir, 1).unwrap();
        let generated = sample(&dir, '6', 6);
        assert_eq!(active.finish().unwrap(), 1);
        assert!(!generated.exists());
        for entry in [foreign, changed, corrupt, hard, temp, modified] {
            assert!(entry.exists());
        }
        assert_eq!(fs::read(outside).unwrap(), b"original");
    }

    #[test]
    fn dropping_ownership_releases_space_without_touching_foreign_data() {
        let tmp = Scratch::new("revoked");
        let a = tmp.dir('a');
        let b = tmp.dir('b');
        let initial = Store::start(&a, 164).unwrap();
        let first = sample(&a, '1', 1);
        initial.finish().unwrap();
        fs::remove_file(a.join(".bluedraft-owner")).unwrap();
        let next = Store::start(&b, 164).unwrap();
        let second = sample(&b, '2', 2);
        assert_eq!(next.finish().unwrap(), 0);
        assert!(first.exists() && second.exists());
        assert_eq!(Store::start(&b, 1).unwrap().finish().unwrap(), 1);
        assert!(first.exists() && !second.exists());
    }

    #[test]
    fn a_busy_project_keeps_its_records_until_the_next_bake() {
        let tmp = Scratch::new("lease");
        let a = tmp.dir('a');
        let b = tmp.dir('b');
        let initial = Store::start(&a, 500).unwrap();
        let first = sample(&a, '1', 1);
        initial.finish().unwrap();
        let busy = Store::start(&a, 1).unwrap();
        let other = Store::start(&b, 1).unwrap();
        let second = sample(&b, '2', 2);
        assert_eq!(other.finish().unwrap(), 1);
        assert!(first.exists() && !second.exists());
        assert_eq!(busy.finish().unwrap(), 1);
        assert!(!first.exists());
    }

    #[test]
    fn disabled_invalid_busy_and_unmarked_caches_do_not_evict() {
        assert_eq!(limit(None), Some(1024 * MIB));
        assert_eq!(limit(Some("5")), Some(5 * MIB));
        for s in ["0", "-1", "invalid", "18446744073709551615"] {
            assert_eq!(limit(Some(s)), None);
        }
        let tmp = Scratch::new("manual");
        let a = tmp.dir('a');
        let b = tmp.dir('b');
        let lease = Store::start(&a, 1).unwrap();
        assert!(Store::start(&a, 1).is_err());
        fs::create_dir(&b).unwrap();
        let foreign = sample(&b, 'b', 1);
        assert!(Store::start(&b, 1).is_err());
        lease.finish().unwrap();
        assert!(foreign.exists());
        #[cfg(unix)]
        {
            let dest = tmp.dir('c');
            std::os::unix::fs::symlink(&a, &dest).unwrap();
            assert!(Store::start(&dest, 1).is_err());
        }
    }
}
