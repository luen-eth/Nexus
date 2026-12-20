use super::*;
use sha2::{Digest, Sha256};
use std::io::ErrorKind;
use subtle::ConstantTimeEq;

#[derive(Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    pub expires: i64,
    digest: [u8; 32],
}
#[derive(Default)]
pub struct List {
    pub protected: bool,
    pub entries: Vec<Entry>,
}
impl List {
    pub fn read(home: &Path) -> Result<Self> {
        let dir = home.join("api-keys");
        let files = match fs::read_dir(dir) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            other => other?,
        };
        let mut entries = Vec::new();
        for file in files {
            let path = file?.path();
            if path.extension().is_some_and(|e| e == "json") {
                let entry: Entry = serde_json::from_slice(&fs::read(&path)?)?;
                ensure!(path == entry.path(home), "Invalid API key record");
                entries.push(entry);
            }
        }
        entries.sort_by_key(|e| e.expires);
        Ok(Self {
            protected: true,
            entries,
        })
    }
    pub fn accepts(&self, secret: &str, now: i64) -> bool {
        let digest = Sha256::digest(secret.as_bytes());
        self.entries
            .iter()
            .any(|e| e.expires > now && bool::from(e.digest.ct_eq(&digest[..])))
    }
    pub fn generate(home: &Path, name: &str, hours: u32) -> Result<String> {
        let name = name.trim();
        ensure!(
            !name.is_empty() && name.chars().count() <= 64 && !name.chars().any(char::is_control),
            "Enter a name of 1–64 characters"
        );
        ensure!(
            (1..=8760).contains(&hours),
            "Choose a lifetime of 1 hour to 365 days"
        );
        let list = Self::read(home)?;
        ensure!(
            !list
                .entries
                .iter()
                .any(|e| e.name.eq_ignore_ascii_case(name)),
            "Choose a unique key name"
        );
        let secret = format!(
            "nx_{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        );
        let entry = Entry {
            name: name.into(),
            expires: chrono::Utc::now().timestamp() + i64::from(hours) * 3600,
            digest: Sha256::digest(secret.as_bytes()).into(),
        };
        let dir = home.join("api-keys");
        fs::create_dir_all(&dir)?;
        let tmp = dir.join(format!("{}.tmp", uuid::Uuid::new_v4()));
        fs::write(&tmp, serde_json::to_vec(&entry)?)?;
        fs::rename(tmp, entry.path(home))?;
        Ok(secret)
    }
    pub fn allow_local(home: &Path) -> Result<()> {
        // Removing the empty directory is explicit. Expiration and revocation never open access.
        fs::remove_dir(home.join("api-keys"))?;
        Ok(())
    }
}
impl Entry {
    fn path(&self, home: &Path) -> PathBuf {
        home.join("api-keys")
            .join(format!("{:x}.json", Sha256::digest(self.digest)))
    }
    pub fn revoke(&self, home: &Path) -> Result<()> {
        fs::remove_file(self.path(home))?;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expiry_revoke_and_persistence() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let home = dir.path();
        assert!(!List::read(home)?.protected);
        let a = List::generate(home, "Laptop", 1)?;
        let b = List::generate(home, "Agent", 48)?;
        assert!(List::generate(home, "laptop", 1).is_err());
        assert!(List::generate(home, "", 1).is_err());
        let list = List::read(home)?;
        let ends = list.entries[0].expires;
        assert!(list.accepts(&a, ends - 1) && !list.accepts(&a, ends));
        assert!(list.accepts(&b, ends));
        assert!(!fs::read_to_string(list.entries[0].path(home))?.contains(&a));
        assert!(List::allow_local(home).is_err());
        for e in list.entries {
            e.revoke(home)?
        }
        let empty = List::read(home)?;
        assert!(empty.protected && !empty.accepts(&a, ends - 1));
        List::allow_local(home)?;
        assert!(!List::read(home)?.protected);
        Ok(())
    }
}
