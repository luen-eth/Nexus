use super::*;
mod progress_view;
use progress_view::Phase;
use std::os::windows::process::CommandExt;
use std::process::Command;

#[derive(Clone, Default)]
pub(super) struct Progress(Arc<Mutex<Phase>>);
impl Progress {
    fn set(&self, phase: Phase) {
        *self.0.lock().unwrap() = phase;
    }
    fn read_status(&self, file: &Path) {
        let Ok(line) = fs::read_to_string(file) else {
            return;
        };
        let Some((stage, value)) = line.split_once(' ') else {
            return;
        };
        let Ok(percent) = value.parse::<u8>() else {
            return;
        };
        let pct = percent.min(100);
        self.set(match stage {
            "component" => Phase::Component(pct),
            "verify" => Phase::Verify(pct),
            "patch" => Phase::Install(pct),
            _ => return,
        });
    }
}

fn apply(installer: &Installer, dest: &Path, version: &Version, progress: &Progress) -> Result<()> {
    installer.verify()?;
    ensure!(
        dest.join("nexus-installed.txt").is_file() && dest.join("nexus.exe").is_file(),
        "Update requires an installed copy of Nexus."
    );
    let folder = tempfile::tempdir()?;
    let status = folder.path().join("progress");
    progress.set(Phase::Prepare);
    let mut command = Command::new(&installer.path);
    command
        .arg("/S")
        .env("NEXUS_UPDATE_PROGRESS", &status)
        .creation_flags(0x08000000);
    if !dest.join("Uninstall.exe").is_file() {
        command.arg("/LAYOUT");
    }
    // NSIS requires /D to be the final argument, unquoted even for spaces.
    let mut target = std::ffi::OsString::from("/D=");
    target.push(dest);
    let mut child = command.raw_arg(target).spawn()?;
    let result = loop {
        progress.read_status(&status);
        if let Some(code) = child.try_wait()? {
            break code;
        }
        std::thread::sleep(Duration::from_millis(80));
    };
    ensure!(result.success(),"Update failed. Close other Nexus or MCP processes and check your connection and disk space before retrying.");
    ensure!(
        fs::read_to_string(dest.join("nexus-installed.txt"))?.trim() == version.to_string()
            && dest.join("nexus.exe").is_file(),
        "Installed version could not be verified."
    );
    progress.set(Phase::Install(100));
    Ok(())
}

fn run(pkg: Package, progress: Progress) -> Result<Done> {
    let exe = std::env::current_exe()?;
    let dest = exe.parent().context("Missing application folder")?;
    ensure!(
        exe.file_name() == Some(std::ffi::OsStr::new("nexus.exe"))
            && dest.join("nexus-installed.txt").is_file(),
        "Use the installed Windows version to update."
    );
    // Never authorize execution from cached settings alone.
    let fresh = check()?;
    ensure!(
        fresh.version == pkg.version
            && fresh.digest == pkg.digest
            && fresh.version > Version::parse(CURRENT)?,
        "Release changed. Check for updates again."
    );
    let temp = tempfile::tempdir()?;
    progress.set(Phase::Download(0, fresh.size));
    let installer = download(&fresh, temp.path(), |n| {
        progress.set(Phase::Download(n, fresh.size))
    })?;
    progress.set(Phase::Verified);
    std::thread::sleep(Duration::from_millis(300));
    apply(&installer, dest, &fresh.version, &progress)?;
    progress.set(Phase::Restart);
    std::thread::sleep(Duration::from_millis(450));
    Command::new(&exe)
        .current_dir(dest)
        .env("NEXUS_RESTART_PARENT", std::process::id().to_string())
        .spawn()
        .context("Update installed. Please reopen Nexus manually.")?;
    Ok(Done::Restart)
}

impl Updates {
    pub(super) fn update_button(&mut self, ui: &mut Ui, pkg: &Package, busy: bool, blocked: bool) {
        if blocked {
            label(
                ui,
                "Finish active tasks, clear chat drafts and stop the local server before updating.",
            );
        }
        if ui
            .add_enabled_ui(!busy && !blocked, |ui| {
                primary(
                    ui,
                    &format!("Update & restart  ·  {:.1} MB", pkg.size as f64 / 1e6),
                )
            })
            .inner
        {
            let progress = Progress::default();
            progress.set(Phase::Check);
            self.progress = Some(progress.clone());
            let pkg = pkg.clone();
            self.start(move || run(pkg, progress));
        }
        label(
            ui,
            "Nexus will install the update in the background and reopen automatically.",
        );
    }

    pub(in crate::studio::ui) fn progress_page(
        &self,
        ctx: &eg::Context,
        logo: eg::TextureId,
    ) -> bool {
        let Some(progress) = &self.progress else {
            return false;
        };
        if self.restarting {
            ctx.send_viewport_cmd(eg::ViewportCommand::Close);
        } else if ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(eg::ViewportCommand::CancelClose);
        }
        ctx.request_repaint_after(Duration::from_millis(50));
        let phase = *progress.0.lock().unwrap();
        let target = self.settings.latest.as_ref().map(|p| p.version.to_string());
        progress_view::draw(ctx, logo, CURRENT, target.as_deref(), phase);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "Run a copy of the test binary as nexus.exe in an isolated layout with NEXUS_TEST_WEBSETUP"]
    fn silent_self_update() -> Result<()> {
        let exe = std::env::current_exe()?;
        let dest = exe.parent().unwrap();
        ensure!(
            dest.join("isolated-update-test").is_file()
                && !dest.join("Uninstall.exe").exists()
                && exe.ends_with("nexus.exe"),
            "Requires isolated layout"
        );
        let path = PathBuf::from(std::env::var_os("NEXUS_TEST_WEBSETUP").unwrap());
        let installer = Installer {
            digest: hash(&fs::read(&path)?),
            path,
        };
        let before = hash(&fs::read(&exe)?);
        let progress = Progress::default();
        apply(&installer, dest, &CURRENT.parse()?, &progress)?;
        assert_eq!(*progress.0.lock().unwrap(), Phase::Install(100));
        assert_eq!(hash(&fs::read(dest.join(".nexus-previous.exe"))?), before);
        assert_ne!(hash(&fs::read(&exe)?), before);
        let probe = Command::new(&exe)
            .arg("probe")
            .env("NEXUS_HOME", dest.join("test-home"))
            .output()?;
        ensure!(probe.status.success(), "Updated Nexus failed to start");
        Ok(())
    }
}
