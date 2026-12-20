use super::*;
use std::os::windows::process::CommandExt;
use std::process::{Command, Stdio};

#[derive(Deserialize)]
struct Device {
    name: String,
    installed: String,
    state: String,
    offers: Vec<String>,
}

fn version(value: &str) -> Option<[u32; 4]> {
    let mut parts = value.split('.');
    let mut result = [0; 4];
    for part in &mut result {
        *part = parts.next()?.parse().ok()?;
    }
    parts.next().is_none().then_some(result)
}

impl Device {
    fn update(&self) -> Option<&str> {
        let installed = version(&self.installed);
        self.offers
            .iter()
            .filter(|v| match (installed, version(v)) {
                (Some(current), Some(candidate)) => candidate > current,
                _ => true,
            })
            .max_by_key(|v| version(v))
            .map(String::as_str)
    }
}

fn windows_dir() -> Result<PathBuf> {
    Ok(PathBuf::from(
        std::env::var_os("SystemRoot").context("Missing Windows directory")?,
    ))
}
fn scan(online: bool) -> Result<Vec<Device>> {
    let mut child =
        Command::new(windows_dir()?.join(r"System32\WindowsPowerShell\v1.0\powershell.exe"))
            .args([
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                include_str!("npu_driver.ps1"),
            ])
            .env(
                "NEXUS_DRIVER_CHECK",
                if online { "online" } else { "local" },
            )
            .creation_flags(0x08000000)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
    let start = Instant::now();
    while child.try_wait()?.is_none() {
        if start.elapsed() > Duration::from_secs(if online { 120 } else { 30 }) {
            let _ = child.kill();
            let _ = child.wait();
            bail!("Windows Update timed out");
        }
        std::thread::sleep(Duration::from_millis(150));
    }
    let output = child.wait_with_output()?;
    ensure!(output.status.success(), "Windows driver check failed");
    Ok(serde_json::from_slice(&output.stdout)?)
}
fn open_settings() -> Result<()> {
    Command::new(windows_dir()?.join("explorer.exe"))
        .arg("ms-settings:windowsupdate-optionalupdates")
        .spawn()?;
    Ok(())
}

#[derive(Default)]
pub(super) struct Drivers {
    worker: Option<mpsc::Receiver<Result<Vec<Device>>>>,
    devices: Option<Vec<Device>>,
    pending_online: bool,
    startup_pending: bool,
    notice_visible: bool,
    online: bool,
    error: bool,
}
impl Drivers {
    pub fn startup(&mut self) {
        self.startup_pending = true;
        self.start(true);
    }
    fn newer(&self) -> Option<(&Device, &str)> {
        self.devices.iter().flatten().find_map(|d| {
            let offer = d.update()?;
            (d.state == "online" && version(offer)? > version(&d.installed)?).then_some((d, offer))
        })
    }
    pub fn notice(&mut self, ctx: &eg::Context, viewing_updates: bool) -> bool {
        if viewing_updates {
            self.notice_visible = false;
        }
        if !self.notice_visible {
            return false;
        }
        let Some((device, offer)) = self.newer() else {
            return false;
        };
        let mut open = false;
        let mut dismiss = false;
        eg::Area::new("npu startup notice".into())
            .order(eg::Order::Foreground)
            .anchor(eg::Align2::RIGHT_TOP, [-18., 12.])
            .show(ctx, |ui| {
                Frame::popup(ui.style())
                    .inner_margin(16)
                    .corner_radius(12)
                    .show(ui, |ui| {
                        ui.set_width(315.);
                        ui.horizontal(|ui| {
                            let (rect, _) =
                                ui.allocate_exact_size(Vec2::splat(10.), eg::Sense::hover());
                            ui.painter().circle_filled(
                                rect.center(),
                                4.,
                                C::from_rgb(237, 157, 35),
                            );
                            ui.strong("NPU driver update available");
                        });
                        ui.label(&device.name);
                        label(ui, format!("{}  →  {offer}", device.installed));
                        ui.add_space(4.);
                        ui.horizontal(|ui| {
                            open = primary(ui, "View updates");
                            dismiss = ui.button("Dismiss").clicked();
                        });
                    });
            });
        self.notice_visible = !(open || dismiss);
        open
    }
    pub fn start(&mut self, online: bool) {
        if self.worker.is_some() {
            self.pending_online |= online && !self.online;
            return;
        }
        self.online = online;
        self.error = false;
        let (tx, rx) = mpsc::channel();
        self.worker = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(scan(online));
        });
    }
    pub fn tick(&mut self) {
        let Some(rx) = &self.worker else { return };
        match rx.try_recv() {
            Ok(Ok(devices)) => self.devices = Some(devices),
            Err(mpsc::TryRecvError::Empty) => return,
            _ => {
                self.error = true;
                self.devices = None;
            }
        }
        self.worker = None;
        self.notice_visible = std::mem::take(&mut self.startup_pending) && self.newer().is_some();
        if std::mem::take(&mut self.pending_online) {
            self.start(true);
        }
    }
    pub fn available(&self) -> bool {
        self.devices.iter().flatten().any(|d| d.update().is_some())
    }
    pub fn show(&mut self, ui: &mut Ui) {
        if self.devices.is_none() && self.worker.is_none() && !self.error {
            self.start(false);
        }
        panel(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                title(ui, "NPU driver");
                if self.worker.is_some() {
                    ui.spinner();
                    label(
                        ui,
                        if self.online {
                            "Checking Windows Update…"
                        } else {
                            "Checking installed drivers…"
                        },
                    );
                }
            });
            for device in self.devices.iter().flatten() {
                ui.add_space(4.);
                ui.label(Text::new(&device.name).strong());
                label(
                    ui,
                    if device.installed.is_empty() {
                        "Installed version unavailable".into()
                    } else {
                        format!("Installed  ·  {}", device.installed)
                    },
                );
                if let Some(new) = device.update() {
                    let text = if new.is_empty() {
                        "Driver update offered by Windows Update".into()
                    } else {
                        format!("Available on Windows Update  ·  {new}")
                    };
                    ui.colored_label(
                        if ui.visuals().dark_mode {
                            MINT
                        } else {
                            C::from_rgb(0, 110, 84)
                        },
                        text,
                    );
                    label(
                        ui,
                        "Open Optional updates and select the matching NPU under Driver updates.",
                    );
                } else {
                    label(
                        ui,
                        match device.state.as_str() {
                            "online" => "Windows Update offers no newer driver for this device.",
                            "local" => "No update listed locally. Check online for new drivers.",
                            _ => "Windows Update could not confirm driver availability.",
                        },
                    );
                }
            }
            if self.devices.as_ref().is_some_and(Vec::is_empty) {
                label(ui, "No NPU detected by Windows.");
            }
            if self.error {
                label(
                    ui,
                    "Unable to check drivers. Open Windows Update to check manually.",
                );
            }
            ui.add_space(6.);
            ui.horizontal_wrapped(|ui|{
                let open=if self.available(){primary(ui,"Open optional updates")}else{ui.button("Open Windows Update").clicked()};
                if open && open_settings().is_err(){self.error=true;}
                if ui.add_enabled(self.worker.is_none(),Button::new("Check driver")).clicked(){self.start(true);}
                ui.hyperlink_to("Microsoft Support","https://support.microsoft.com/en-gb/windows/hardware/drivers/automatically-get-recommended-and-updated-hardware-drivers");
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn startup_notice_only_once_for_confirmed_newer_driver() {
        for (offer, expected) in [
            ("1.0.0.11", true),
            ("1.0.0.10", false),
            ("1.0.0.9", false),
            ("", false),
        ] {
            let mut drivers = Drivers::default();
            drivers.startup_pending = true;
            for first in [true, false] {
                let (tx, rx) = mpsc::channel();
                drivers.worker = Some(rx);
                tx.send(Ok(vec![Device {
                    name: "NPU".into(),
                    installed: "1.0.0.10".into(),
                    state: "online".into(),
                    offers: vec![offer.into()],
                }]))
                .unwrap();
                drivers.tick();
                assert_eq!(drivers.notice_visible, first && expected);
                drivers.tick();
                assert_eq!(drivers.notice_visible, first && expected);
                assert!(!drivers.notice(&eg::Context::default(), true));
                assert!(!drivers.notice_visible);
            }
        }
    }
    #[test]
    fn newer_driver_only() {
        let mut d = Device {
            name: "NPU".into(),
            installed: "32.0.100.5600".into(),
            state: "online".into(),
            offers: vec!["32.0.99.9999".into(), "32.0.100.5600".into()],
        };
        assert!(d.update().is_none());
        d.offers.extend(["32.0.101.9".into(), "32.0.101.11".into()]);
        assert_eq!(d.update(), Some("32.0.101.11"));
    }
    #[test]
    #[ignore = "Live read-only driver scan on Windows with an NPU"]
    fn live_npu_driver() -> Result<()> {
        let devices = scan(true)?;
        ensure!(!devices.is_empty(), "No NPU detected");
        for d in devices {
            println!(
                "{} installed={} offer={:?}",
                d.name,
                d.installed,
                d.update()
            );
            ensure!(d.state == "online", "No online result");
        }
        Ok(())
    }
}
