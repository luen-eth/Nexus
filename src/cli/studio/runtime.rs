use super::*;
#[cfg(windows)]
use sha2::{Digest, Sha256};
#[cfg(windows)]
use std::io::{Read, Seek, SeekFrom};

// GGUF requires no interpreter. An optional local environment can supply OpenVINO.
#[cfg(target_os = "macos")]
pub fn python(home: &Path) -> Result<PathBuf> {
    Ok(std::env::var_os("NEXUS_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("runtime/bin/python3")))
}

#[cfg(windows)]
/// Package layout: signed-off CLI bytes, runtime ZIP, u64 length, SHA256, magic.
/// Each distinct payload gets its own directory. Concurrent extractions use atomic rename.
pub fn python(home: &Path) -> Result<PathBuf> {
    let executable = std::env::current_exe()?;
    // Installer layout. Keep the immutable runtime separate from the user's model library.
    if let Some(dir) = executable.parent() {
        let installed = dir.join("runtime/python.exe");
        if dir.join("nexus-installed.txt").is_file() {
            ensure!(
                installed.is_file(),
                "Missing runtime. Repair the Nexus installation."
            );
            return Ok(std::env::var_os("NEXUS_PYTHON")
                .map(PathBuf::from)
                .unwrap_or(installed));
        }
    }
    let mut exe = fs::File::open(executable)?;
    let len = exe.seek(SeekFrom::End(-48))?;
    let mut footer = [0; 48];
    exe.read_exact(&mut footer)?;
    if &footer[40..] != b"NEXUSOV1" {
        return Ok(std::env::var_os("NEXUS_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("runtime/python.exe")));
    }
    let size = u64::from_le_bytes(footer[..8].try_into()?);
    ensure!(
        size <= len && size < 2_147_483_648,
        "Invalid embedded package"
    );
    let key = footer[8..40]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let root = home.join("runtime");
    fs::create_dir_all(&root)?;
    let dest = root.join(key);
    let python = dest.join("python.exe");
    if python.is_file() && dest.join(".ready").exists() {
        return Ok(python);
    }
    exe.seek(SeekFrom::Start(len - size))?;
    let mut data = vec![0; size as usize];
    exe.read_exact(&mut data)?;
    ensure!(
        Sha256::digest(&data)[..] == footer[8..40],
        "Runtime checksum mismatch"
    );
    let stage = root.join(uuid::Uuid::new_v4().to_string());
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(data))?;
    zip.extract(&stage)?;
    ensure!(
        stage.join("python.exe").is_file(),
        "Missing inference runtime"
    );
    fs::write(stage.join(".ready"), b"1")?;
    if let Err(e) = fs::rename(&stage, &dest) {
        if !dest.join(".ready").exists() {
            return Err(e.into());
        }
        let _ = fs::remove_dir_all(stage);
    }
    Ok(python)
}

pub fn app_home() -> Result<PathBuf> {
    let root = std::env::var_os("NEXUS_HOME").map(PathBuf::from).unwrap_or(
        dirs::data_local_dir()
            .context("No local data folder")?
            .join("Nexus"),
    );
    fs::create_dir_all(root.join("models"))?;
    Ok(root)
}
