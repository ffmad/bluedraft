//! Optional cross-directory cache for trusted, self-contained native recipes.
//! Stores *only* the Sculta output. Assembly, kinematics and PBR checks still run.
use super::sha256_hex;
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub fn compiler_id() -> Option<String> {
    let compiler = bluedraft_toolchain::find_in_path("sculta")?;
    Some(sha256_hex(&fs::read(compiler).ok()?))
}

pub fn entry(root: &Path, compiler: &str, source: &str) -> PathBuf {
    let key = sha256_hex(format!("sculta:strict:scene:v2:{compiler}:{source}").as_bytes());
    root.join(format!("{key}.bdmesh"))
}

pub fn restore(entry: &Path, output: &Path) -> bool {
    let Ok(bytes) = fs::read(entry) else {
        return false;
    };
    // Bind bytes to their requested compiler/source key as well as the GLB.
    if bytes.len() < 84
        || &bytes[64..68] != b"glTF"
        || checksum(entry, &bytes[64..]).as_bytes() != &bytes[..64]
    {
        return false;
    }
    write_file(output, &[], &bytes[64..]).is_ok()
}

pub fn store(entry: &Path, output: &Path) -> io::Result<()> {
    let data = fs::read(output)?;
    fs::create_dir_all(entry.parent().unwrap())?;
    write_file(entry, checksum(entry, &data).as_bytes(), &data)
}

fn checksum(entry: &Path, data: &[u8]) -> String {
    let key = entry.file_name().unwrap_or_default().to_string_lossy();
    sha256_hex(format!("{key}:{}", sha256_hex(data)).as_bytes())
}

fn write_file(path: &Path, header: &[u8], data: &[u8]) -> io::Result<()> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = fs::File::create_new(&tmp)?;
    let result = (|| {
        file.write_all(header)?;
        file.write_all(data)?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}
