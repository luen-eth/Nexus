use super::*;
#[derive(Clone, Copy, Default)]
pub struct Sample {
    pub read_failed: bool,
    pub cpu: f32,
    pub gpu: Option<f32>,
    pub npu: Option<f32>,
    pub ram: u64,
    pub total: u64,
    pub vram: Option<u64>,
    pub vram_total: Option<u64>,
    pub shared: Option<u64>,
    pub process: u64,
}
#[cfg(windows)]
mod windows_counters {
    use super::Sample;
    use std::collections::HashMap;
    use std::ptr::null_mut;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    use windows_sys::Win32::System::Performance::*;
    pub(super) struct Pdh {
        q: isize,
        eng: isize,
        vr: isize,
        sh: isize,
        capacities: HashMap<String, u64>,
    }
    // PDH and DXGI identify the same adapter by its locally unique identifier.
    fn capacities() -> HashMap<String, u64> {
        let mut result = HashMap::new();
        unsafe {
            if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() {
                for index in 0.. {
                    let Ok(adapter) = factory.EnumAdapters1(index) else {
                        break;
                    };
                    if let Ok(desc) = adapter.GetDesc1() {
                        let id = desc.AdapterLuid;
                        if desc.DedicatedVideoMemory > 0 {
                            result.insert(
                                format!("luid_0x{:08x}_0x{:08x}", id.HighPart as u32, id.LowPart),
                                desc.DedicatedVideoMemory as u64,
                            );
                        }
                    }
                }
            }
        }
        result
    }
    impl Pdh {
        pub(super) fn open() -> Self {
            let mut p = Self {
                q: 0,
                eng: 0,
                vr: 0,
                sh: 0,
                capacities: capacities(),
            };
            unsafe {
                if PdhOpenQueryW(std::ptr::null(), 0, &mut p.q) == 0 {
                    for (path, c) in [
                        (r"\GPU Engine(*)\Utilization Percentage", &mut p.eng),
                        (r"\GPU Adapter Memory(*)\Dedicated Usage", &mut p.vr),
                        (r"\GPU Adapter Memory(*)\Shared Usage", &mut p.sh),
                    ] {
                        let w: Vec<u16> = path.encode_utf16().chain([0]).collect();
                        PdhAddEnglishCounterW(p.q, w.as_ptr(), 0, c);
                    }
                    PdhCollectQueryData(p.q);
                }
            }
            p
        }
        fn read(counter: isize) -> Vec<(String, f64)> {
            if counter == 0 {
                return Vec::new();
            }
            let (mut size, mut count) = (0u32, 0u32);
            unsafe {
                PdhGetFormattedCounterArrayW(
                    counter,
                    PDH_FMT_DOUBLE,
                    &mut size,
                    &mut count,
                    null_mut(),
                );
                if size == 0 || size > 32 * 1024 * 1024 {
                    return Vec::new();
                }
                // PDH returns structures followed by UTF-16 instance names in one aligned buffer.
                let mut data = vec![0u64; (size as usize).div_ceil(8)];
                let ptr = data.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
                if PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, &mut size, &mut count, ptr)
                    != 0
                {
                    return Vec::new();
                }
                std::slice::from_raw_parts(ptr, count as usize)
                    .iter()
                    .filter(|v| v.FmtValue.CStatus <= 1 && !v.szName.is_null())
                    .map(|v| {
                        let mut n = 0;
                        while *v.szName.add(n) != 0 {
                            n += 1
                        }
                        (
                            String::from_utf16_lossy(std::slice::from_raw_parts(v.szName, n)),
                            v.FmtValue.Anonymous.doubleValue,
                        )
                    })
                    .collect()
            }
        }
        pub(super) fn sample(&self, s: &mut Sample) {
            if self.q == 0 || unsafe { PdhCollectQueryData(self.q) } != 0 {
                s.read_failed = self.q != 0;
                return;
            }
            let mut engines = HashMap::<String, f64>::new();
            for (key, value) in Self::read(self.eng) {
                if let Some((_, id)) = key.split_once("_luid_") {
                    *engines.entry(id.to_string()).or_default() += value
                }
            }
            let mut npus = vec![];
            for (id, value) in engines {
                let neural = id.to_lowercase().contains("neural");
                if neural {
                    if let Some((prefix, _)) = id.split_once("_eng_") {
                        npus.push(prefix.to_owned())
                    }
                }
                let metric = if neural { &mut s.npu } else { &mut s.gpu };
                *metric = Some(metric.unwrap_or(0.).max(value.min(100.) as f32));
            }
            if let Some((id, used)) = Self::read(self.vr)
                .into_iter()
                .filter(|(id, _)| !npus.iter().any(|n| id.contains(n)))
                .max_by_key(|(_, bytes)| *bytes as u64)
            {
                s.vram = Some(used as u64);
                if let Some((luid, _)) = id.to_ascii_lowercase().split_once("_phys_") {
                    s.vram_total = self.capacities.get(luid).copied();
                }
            }
            s.shared = Self::read(self.sh)
                .into_iter()
                .filter(|(id, _)| npus.iter().any(|n| id.contains(n)))
                .map(|x| x.1 as u64)
                .max();
        }
    }
    impl Drop for Pdh {
        fn drop(&mut self) {
            if self.q != 0 {
                unsafe {
                    PdhCloseQuery(self.q);
                }
            }
        }
    }
}

pub fn monitor() -> Arc<Mutex<Vec<Sample>>> {
    let data = Arc::new(Mutex::new(Vec::new()));
    let weak = Arc::downgrade(&data);
    std::thread::spawn(move || {
        let mut system = sysinfo::System::new();
        #[cfg(windows)]
        let pdh = windows_counters::Pdh::open();
        let pid = sysinfo::Pid::from_u32(std::process::id());
        while let Some(hist) = weak.upgrade() {
            system.refresh_cpu_usage();
            system.refresh_memory();
            system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
            let s = Sample {
                cpu: system.global_cpu_usage(),
                ram: system.used_memory(),
                total: system.total_memory(),
                process: system.process(pid).map_or(0, |p| p.memory()),
                ..Default::default()
            };
            #[cfg(windows)]
            let s = {
                let mut sample = s;
                pdh.sample(&mut sample);
                sample
            };
            {
                let mut h = hist.lock().unwrap();
                h.push(s);
                if h.len() > 60 {
                    h.remove(0);
                }
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    });
    data
}
