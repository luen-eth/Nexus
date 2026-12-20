use super::*;
use std::os::windows::process::CommandExt;
use std::process::Command;

#[derive(Clone, Default)]
pub(super) struct Progress(Arc<Mutex<(&'static str, u8)>>);
impl Progress {
    fn set(&self, phase: &'static str, percent: u8) {
        *self.0.lock().unwrap() = (phase, percent.min(100));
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
        let name = match stage {
            "component" => "Downloading runtime components",
            "verify" => "Checking installed components",
            "patch" => "Patching Nexus",
            _ => return,
        };
        self.set(name, percent);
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
    progress.set("Preparing update", 0);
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
    progress.set("Patching Nexus", 100);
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
    progress.set("Downloading update", 0);
    let installer = download(&fresh, temp.path(), |n| {
        progress.set("Downloading update", (n * 100 / fresh.size) as u8)
    })?;
    progress.set("Download verified", 100);
    std::thread::sleep(Duration::from_millis(300));
    apply(&installer, dest, &fresh.version, &progress)?;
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
            progress.set("Checking release", 0);
            self.progress = Some(progress.clone());
            let pkg = pkg.clone();
            self.start(move || run(pkg, progress));
        }
        label(
            ui,
            "Nexus will install the update in the background and reopen automatically.",
        );
    }

    pub(in crate::studio::ui) fn progress_page(&self, ctx: &eg::Context) -> bool {
        let Some(progress) = &self.progress else {
            return false;
        };
        if self.restarting {
            ctx.send_viewport_cmd(eg::ViewportCommand::Close);
        } else if ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(eg::ViewportCommand::CancelClose);
        }
        ctx.request_repaint_after(Duration::from_millis(50));
        let (phase, pct) = *progress.0.lock().unwrap();
        eg::CentralPanel::default().show(ctx, |ui| {
            ui.add_space((ui.available_height() * 0.5 - 100.).max(12.));
            ui.vertical_centered(|ui| {
                ui.set_max_width(460.);
                ui.label(Text::new("Updating Nexus").size(25.).strong());
                ui.add_space(15.);
                ui.label(Text::new(format!("{phase}  ·  {pct}%")).size(16.));
                ui.add_space(6.);
                ui.add(
                    eg::ProgressBar::new(pct as f32 / 100.)
                        .desired_width(440.)
                        .desired_height(10.)
                        .fill(ACC)
                        .animate(pct < 100),
                );
                ui.add_space(10.);
                label(
                    ui,
                    "Keep Nexus open. It will restart when the update is complete.",
                );
            });
        });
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
        assert_eq!(*progress.0.lock().unwrap(), ("Patching Nexus", 100));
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
