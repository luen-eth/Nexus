use super::*;
use chrono::{DateTime, Local, Utc};
use semver::Version;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

#[cfg(windows)]
mod npu_driver;
#[cfg(windows)]
mod win_update;
const REPO: &str = "https://github.com/luen-eth/Nexus/releases";
const API: &str = "https://api.github.com/repos/luen-eth/Nexus/releases?per_page=100";
const CURRENT: &str = env!("CARGO_PKG_VERSION");
const MAX: u64 = 512 * 1024 * 1024;

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    draft: bool,
    assets: Vec<Asset>,
}
#[derive(Deserialize)]
struct Asset {
    name: String,
    digest: Option<String>,
    size: u64,
}
#[derive(Clone, Deserialize, Serialize)]
struct Package {
    version: Version,
    digest: String,
    size: u64,
}

fn filename(v: &Version) -> String {
    #[cfg(windows)]
    return format!("Nexus-{v}-Windows-x64-WebSetup.zip");
    #[cfg(target_os = "macos")]
    return format!(
        "Nexus-{v}-macOS-{}.dmg",
        if cfg!(target_arch = "aarch64") {
            "arm64"
        } else {
            "x86_64"
        }
    );
}

fn latest(releases: Vec<Release>, current: &Version) -> Result<Package> {
    let (version, asset) = releases
        .into_iter()
        .filter(|r| !r.draft)
        .filter_map(|r| {
            let version = Version::parse(r.tag_name.strip_prefix('v')?).ok()?;
            if !version.build.is_empty() || (current.pre.is_empty() && !version.pre.is_empty()) {
                return None;
            }
            let name = filename(&version);
            let asset = r.assets.into_iter().find(|a| a.name == name)?;
            Some((version, asset))
        })
        .max_by(|a, b| a.0.cmp(&b.0))
        .context("No compatible release found for this platform.")?;
    let digest = asset
        .digest
        .and_then(|s| s.strip_prefix("sha256:").map(str::to_owned))
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .context("GitHub did not provide a valid SHA-256 digest.")?;
    ensure!(
        (1..=MAX).contains(&asset.size),
        "Unexpected installer size."
    );
    Ok(Package {
        version,
        digest,
        size: asset.size,
    })
}

fn fetch(url: &str, limit: u64, seconds: u64, mut report: impl FnMut(u64)) -> Result<Vec<u8>> {
    let client = reqwest::blocking::Client::builder()
        .user_agent(concat!("Nexus/", env!("CARGO_PKG_VERSION")))
        .https_only(true)
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(seconds))
        .build()?;
    let mut bytes = Vec::new();
    let mut response = client.get(url).send()?.error_for_status()?.take(limit + 1);
    let mut buf = [0u8; 65536];
    loop {
        let n = response.read(&mut buf)?;
        if n == 0 {
            break;
        }
        bytes.extend_from_slice(&buf[..n]);
        report(bytes.len() as u64);
    }
    ensure!(bytes.len() as u64 <= limit, "Response too large.");
    Ok(bytes)
}
fn check() -> Result<Package> {
    latest(
        serde_json::from_slice(&fetch(API, 8 * 1024 * 1024, 25, |_| {})?)?,
        &Version::parse(CURRENT)?,
    )
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
struct Installer {
    path: PathBuf,
    digest: String,
}
fn download(pkg: &Package, dir: &Path, report: impl FnMut(u64)) -> Result<Installer> {
    let name = filename(&pkg.version);
    ensure!(pkg.size <= MAX, "Installer too large.");
    let bytes = fetch(
        &format!("{REPO}/download/v{}/{name}", pkg.version),
        pkg.size,
        300,
        report,
    )?;
    ensure!(
        bytes.len() as u64 == pkg.size && hash(&bytes) == pkg.digest,
        "Package verification failed."
    );
    #[cfg(windows)]
    let (name, bytes) = {
        let exe = name.replace(".zip", ".exe");
        let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes))?;
        let mut payload = Vec::new();
        archive
            .by_name(&exe)?
            .take(MAX + 1)
            .read_to_end(&mut payload)?;
        ensure!(
            payload.len() as u64 <= MAX && payload.starts_with(b"MZ"),
            "Invalid Windows installer."
        );
        let mut checksum = String::new();
        archive
            .by_name(&format!("{exe}.sha256"))?
            .take(512)
            .read_to_string(&mut checksum)?;
        ensure!(
            checksum.split_whitespace().next() == Some(hash(&payload).as_str()),
            "Installer verification failed."
        );
        (exe, payload)
    };
    fs::create_dir_all(dir)?;
    let path = dir.join(name);
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(&bytes)?;
    temp.persist(&path)?;
    Ok(Installer {
        path,
        digest: hash(&bytes),
    })
}
impl Installer {
    fn verify(&self) -> Result<()> {
        ensure!(
            hash(&fs::read(&self.path)?) == self.digest,
            "Installer changed. Download again."
        );
        Ok(())
    }
    #[cfg(target_os = "macos")]
    fn launch(&self) -> Result<()> {
        self.verify()?;
        #[cfg(target_os = "macos")]
        std::process::Command::new("open").arg(&self.path).spawn()?;
        Ok(())
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Settings {
    auto: bool,
    #[cfg(windows)]
    #[serde(default)]
    skip_startup_driver_check: bool,
    last: Option<i64>,
    latest: Option<Package>,
}
enum Done {
    Checked(Package),
    #[cfg(target_os = "macos")]
    Downloaded(Installer),
    #[cfg(windows)]
    Restart,
}
pub(super) struct Updates {
    dir: PathBuf,
    settings: Settings,
    worker: Option<mpsc::Receiver<Result<Done>>>,
    #[cfg(target_os = "macos")]
    ready: Option<Installer>,
    #[cfg(windows)]
    progress: Option<win_update::Progress>,
    #[cfg(windows)]
    restarting: bool,
    #[cfg(windows)]
    drivers: npu_driver::Drivers,
    error: String,
    retry: Option<Instant>,
}
impl Updates {
    pub fn open(home: &Path) -> Self {
        let dir = home.join("updates");
        let settings = fs::read(dir.join("settings.json"))
            .ok()
            .and_then(|s| serde_json::from_slice(&s).ok())
            .unwrap_or_default();
        Self {
            dir,
            settings,
            worker: None,
            #[cfg(target_os = "macos")]
            ready: None,
            #[cfg(windows)]
            progress: None,
            #[cfg(windows)]
            restarting: false,
            #[cfg(windows)]
            drivers: Default::default(),
            error: String::new(),
            retry: None,
        }
    }
    #[cfg(windows)]
    pub fn with_driver_check(mut self) -> Self {
        if !self.settings.skip_startup_driver_check {
            self.drivers.startup();
        }
        self
    }
    #[cfg(windows)]
    pub fn driver_notice(&mut self, ctx: &eg::Context, viewing_updates: bool) -> bool {
        self.drivers.notice(ctx, viewing_updates)
    }
    fn save(&mut self) {
        let result = (|| -> Result<()> {
            fs::create_dir_all(&self.dir)?;
            let mut file = tempfile::NamedTempFile::new_in(&self.dir)?;
            serde_json::to_writer(&mut file, &self.settings)?;
            file.persist(self.dir.join("settings.json"))?;
            Ok(())
        })();
        if let Err(e) = result {
            self.error = format!("Could not save update preferences · {e}");
        }
    }
    pub fn available(&self) -> bool {
        self.settings
            .latest
            .as_ref()
            .is_some_and(|p| p.version > Version::parse(CURRENT).unwrap())
    }
    fn start(&mut self, job: impl FnOnce() -> Result<Done> + Send + 'static) {
        if self.worker.is_some() {
            return;
        }
        self.error.clear();
        let (tx, rx) = mpsc::channel();
        self.worker = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(job());
        });
    }
    pub fn badge(&self) -> bool {
        #[cfg(windows)]
        if self.drivers.available() {
            return true;
        }
        self.available()
    }
    fn check_all(&mut self) {
        #[cfg(windows)]
        self.drivers.start(true);
        self.start(|| check().map(Done::Checked));
    }
    pub fn tick(&mut self) {
        #[cfg(windows)]
        self.drivers.tick();
        if let Some(rx) = &self.worker {
            let result = match rx.try_recv() {
                Ok(r) => r,
                Err(mpsc::TryRecvError::Empty) => return,
                Err(_) => Err(anyhow::anyhow!("Update worker stopped.")),
            };
            self.worker = None;
            match result {
                Ok(Done::Checked(pkg)) => {
                    #[cfg(target_os = "macos")]
                    if self.settings.latest.as_ref().map(|p| &p.digest) != Some(&pkg.digest) {
                        self.ready = None;
                    }
                    self.settings.latest = Some(pkg);
                    self.settings.last = Some(Utc::now().timestamp());
                    self.retry = None;
                    self.save();
                }
                #[cfg(windows)]
                Ok(Done::Restart) => self.restarting = true,
                #[cfg(target_os = "macos")]
                Ok(Done::Downloaded(installer)) => self.ready = Some(installer),
                Err(e) => {
                    #[cfg(windows)]
                    {
                        self.progress = None;
                    }
                    self.error = format!("{e:#}");
                    self.retry = Some(Instant::now());
                }
            }
        }
        if self.settings.auto
            && self
                .settings
                .last
                .is_none_or(|t| !(0..86400).contains(&Utc::now().timestamp().saturating_sub(t)))
            && self
                .retry
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(3600))
            && self.idle()
        {
            self.check_all();
        }
    }
    fn idle(&self) -> bool {
        #[cfg(windows)]
        return self.progress.is_none();
        #[cfg(target_os = "macos")]
        return self.ready.is_none();
    }
    pub fn show(&mut self, ui: &mut Ui, blocked: bool) {
        let busy = self.worker.is_some();
        panel(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                title(ui, &format!("Nexus  v{CURRENT}"));
                label(
                    ui,
                    if CURRENT.contains('-') {
                        "Beta channel"
                    } else {
                        "Stable channel"
                    },
                );
            });
            ui.add_space(8.);
            if self.available() {
                let pkg = self.settings.latest.as_ref().unwrap().clone();
                title(ui, &format!("Update available  ·  v{}", pkg.version));
                ui.hyperlink_to("Release notes", format!("{REPO}/tag/v{}", pkg.version));
                #[cfg(windows)]
                self.update_button(ui, &pkg, busy, blocked);
                #[cfg(target_os = "macos")]
                if let Some(installer) = &self.ready {
                    label(
                        ui,
                        "Verified with SHA-256. Save your work before restarting.",
                    );
                    if blocked {
                        label(
                            ui,
                            "Finish active tasks and stop the local server before installing.",
                        );
                    }
                    if ui
                        .add_enabled_ui(!blocked && !busy, |ui| {
                            primary(ui, "Close Nexus & open installer")
                        })
                        .inner
                    {
                        match installer.launch() {
                            Ok(()) => ui.ctx().send_viewport_cmd(eg::ViewportCommand::Close),
                            Err(e) => {
                                self.error = e.to_string();
                                self.ready = None;
                            }
                        }
                    }
                } else if ui
                    .add_enabled_ui(!busy, |ui| {
                        primary(
                            ui,
                            &format!("Download update  ·  {:.1} MB", pkg.size as f64 / 1e6),
                        )
                    })
                    .inner
                {
                    let dir = self.dir.clone();
                    self.start(move || download(&pkg, &dir, |_| {}).map(Done::Downloaded));
                }
            } else if let Some(pkg) = &self.settings.latest {
                if pkg.version == Version::parse(CURRENT).unwrap() {
                    title(ui, "Installed and published versions match");
                    ui.hyperlink_to(
                        format!("View or reinstall v{} on GitHub", pkg.version),
                        format!("{REPO}/tag/v{}", pkg.version),
                    );
                } else {
                    title(ui, "Your installed version is newer");
                    label(
                        ui,
                        format!("Latest compatible release on GitHub  ·  v{}", pkg.version),
                    );
                }
            }
            ui.add_space(6.);
            ui.horizontal_wrapped(|ui| {
                if busy {
                    ui.spinner();
                    label(ui, "Contacting GitHub…");
                } else if primary(ui, "Check for updates") {
                    self.check_all();
                }
                label(
                    ui,
                    self.settings
                        .last
                        .and_then(|t| DateTime::from_timestamp(t, 0))
                        .map(|d| {
                            format!(
                                "Last checked  ·  {}",
                                d.with_timezone(&Local).format("%d %b %Y, %H:%M")
                            )
                        })
                        .unwrap_or("Not checked yet".into()),
                );
            });
            if !self.error.is_empty() {
                ui.colored_label(ui.visuals().error_fg_color, &self.error);
            }
        });
        #[cfg(windows)]
        self.drivers.show(ui);
        panel(ui, |ui| {
            title(ui, "Update preferences");
            ui.add_space(6.);
            if ui
                .checkbox(&mut self.settings.auto, "Automatically check for updates")
                .changed()
            {
                self.save();
            }
            #[cfg(windows)]
            label(ui,"Check GitHub and Windows Update daily while Nexus is running. Windows manages driver installation.");
            #[cfg(windows)]
            {
                let mut startup = !self.settings.skip_startup_driver_check;
                if ui.checkbox(&mut startup, "Check Windows Update for NPU drivers at startup").changed() {
                    self.settings.skip_startup_driver_check = !startup;
                    self.save();
                }
            }
            #[cfg(target_os="macos")]
            label(ui,"Check GitHub once a day while Nexus is running. Updates start only when you choose to install them.");
            ui.add_space(8.);
            ui.hyperlink_to("View all releases on GitHub", REPO);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn item(v: &str) -> Release {
        Release {
            tag_name: format!("v{v}"),
            draft: false,
            assets: vec![Asset {
                name: filename(&v.parse().unwrap()),
                digest: Some(format!("sha256:{}", "a".repeat(64))),
                size: 10,
            }],
        }
    }
    #[test]
    fn compatible_releases() {
        let mut draft = item("3.0.0");
        draft.draft = true;
        let mut wrong = item("2.0.0");
        wrong.assets[0].name.push_str(".other");
        let p = latest(
            vec![draft, wrong, item("1.0.0-beta.9"), item("1.0.0-beta.10")],
            &"1.0.0-beta.1".parse().unwrap(),
        )
        .unwrap();
        assert_eq!(p.version.to_string(), "1.0.0-beta.10");
        assert!(latest(vec![item("2.0.0-beta.1")], &"1.0.0".parse().unwrap()).is_err());
        let mut bad = item("2.0.0");
        bad.assets[0].digest = None;
        assert!(latest(vec![bad], &"1.0.0".parse().unwrap()).is_err());
    }
    #[test]
    fn upgrade_from_beta_10_even_when_github_returns_older_tags_first() {
        let installed: Version = "0.3.0-beta.10".parse().unwrap();
        let found = latest(
            vec![
                item("0.3.0-beta.9"),
                item("0.3.0-beta.11"),
                item("0.3.0-beta.10"),
            ],
            &installed,
        )
        .unwrap();
        assert!(found.version > installed);
        assert_eq!(found.version.to_string(), "0.3.0-beta.11");
    }
    #[test]
    fn opt_in_and_daily_cache() {
        let dir = tempfile::tempdir().unwrap();
        let mut u = Updates::open(dir.path());
        u.tick();
        assert!(!u.settings.auto && u.worker.is_none());
        u.settings.auto = true;
        u.settings.last = Some(Utc::now().timestamp());
        u.save();
        let mut u = Updates::open(dir.path());
        u.tick();
        assert!(u.settings.auto && u.worker.is_none());
    }
    #[test]
    #[ignore = "downloads the public installer from GitHub without executing it"]
    fn live_release() {
        let dir = tempfile::tempdir().unwrap();
        let pkg = check().unwrap();
        let installer = download(&pkg, dir.path(), |_| {}).unwrap();
        assert!(installer.path.is_file());
        fs::write(&installer.path, b"changed").unwrap();
        assert!(installer.verify().is_err());
    }
}
