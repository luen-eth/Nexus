use super::*;
use rodio::cpal::{
    self,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use std::io::Cursor;

const LIMIT: usize = 60;
#[derive(Default)]
struct Samples {
    mono: Vec<i16>,
    error: Option<String>,
}
pub(super) struct Mic {
    stream: cpal::Stream,
    samples: Arc<Mutex<Samples>>,
    hz: u32,
    started: Instant,
}
fn input<T: cpal::SizedSample>(
    dev: &cpal::Device,
    config: &cpal::StreamConfig,
    buffer: Arc<Mutex<Samples>>,
) -> Result<cpal::Stream>
where
    f32: cpal::FromSample<T>,
{
    use cpal::Sample;
    let channels = config.channels as usize;
    let limit = config.sample_rate.0 as usize * LIMIT;
    let errors = buffer.clone();
    Ok(dev.build_input_stream(
        config,
        move |data: &[T], _| {
            if let Ok(mut state) = buffer.lock() {
                let remaining = limit.saturating_sub(state.mono.len());
                for frame in data.chunks_exact(channels).take(remaining) {
                    let x =
                        frame.iter().map(|&v| f32::from_sample(v)).sum::<f32>() / channels as f32;
                    state.mono.push((x.clamp(-1., 1.) * 32767.) as i16);
                }
            }
        },
        move |e| {
            if let Ok(mut s) = errors.lock() {
                s.error = Some(e.to_string());
            }
        },
        None,
    )?)
}
impl Mic {
    pub(super) fn start() -> Result<Self> {
        let dev = cpal::default_host().default_input_device().context(
            "No default microphone. Check your input device and microphone permissions.",
        )?;
        let config = dev.default_input_config()?;
        let hz = config.sample_rate().0;
        ensure!(
            (8000..=192000).contains(&hz) && config.channels() > 0,
            "Use a microphone with an 8–192 kHz sample rate."
        );
        let samples = Arc::new(Mutex::new(Samples {
            mono: Vec::with_capacity(hz as usize * LIMIT),
            error: None,
        }));
        let stream = match config.sample_format() {
            cpal::SampleFormat::F32 => input::<f32>(&dev, &config.config(), samples.clone())?,
            cpal::SampleFormat::I16 => input::<i16>(&dev, &config.config(), samples.clone())?,
            cpal::SampleFormat::I32 => input::<i32>(&dev, &config.config(), samples.clone())?,
            cpal::SampleFormat::U16 => input::<u16>(&dev, &config.config(), samples.clone())?,
            _ => bail!("Unsupported microphone sample format"),
        };
        stream.play()?;
        Ok(Self {
            stream,
            samples,
            hz,
            started: Instant::now(),
        })
    }
    pub(super) fn seconds(&self) -> f32 {
        self.started.elapsed().as_secs_f32()
    }
    pub(super) fn level(&self) -> Result<f32> {
        let s = self.samples.lock().unwrap();
        if let Some(e) = &s.error {
            bail!("{e}")
        }
        Ok(level(
            &s.mono[s.mono.len().saturating_sub((self.hz / 20) as usize)..],
        ))
    }
    pub(super) fn finish(self) -> Result<Vec<u8>> {
        drop(self.stream);
        let state = self.samples.lock().unwrap();
        if let Some(e) = &state.error {
            bail!("{e}")
        }
        encode(&state.mono, self.hz)
    }
}
fn encode(samples: &[i16], hz: u32) -> Result<Vec<u8>> {
    ensure!(
        samples.len() >= hz as usize / 3,
        "Record at least a short sentence."
    );
    ensure!(
        samples.iter().any(|v| v.unsigned_abs() > 64),
        "No speech detected. Check that your microphone is on."
    );
    let mut data = Cursor::new(Vec::new());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: hz,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(&mut data, spec)?;
    for &s in samples {
        writer.write_sample(s)?;
    }
    writer.finalize()?;
    Ok(data.into_inner())
}
fn level(samples: &[i16]) -> f32 {
    let energy = samples
        .iter()
        .map(|&s| (s as f32 / 32768.).powi(2))
        .sum::<f32>();
    (energy / samples.len().max(1) as f32)
        .sqrt()
        .sqrt()
        .mul_add(1.8, 0.)
        .min(1.)
}

#[cfg(windows)]
pub(super) fn speak(text: &str, lang: &str) -> Result<Vec<u8>> {
    use windows::{
        core::HSTRING, Media::SpeechSynthesis::SpeechSynthesizer, Storage::Streams::DataReader,
        Win32::System::WinRT::*,
    };
    struct Apartment;
    impl Drop for Apartment {
        fn drop(&mut self) {
            unsafe { RoUninitialize() }
        }
    }
    // This worker owns the WinRT apartment for this turn.
    unsafe {
        RoInitialize(RO_INIT_MULTITHREADED)?;
    }
    let _apartment = Apartment;
    let synth = SpeechSynthesizer::new()?;
    let voices = SpeechSynthesizer::AllVoices()?;
    let mut selected = false;
    for i in 0..voices.Size()? {
        let voice = voices.GetAt(i)?;
        if voice.Language()?.to_string().split('-').next() == Some(lang) {
            synth.SetVoice(&voice)?;
            selected = true;
            break;
        }
    }
    if !selected {
        return desktop_voice(text, lang);
    }
    let stream = synth
        .SynthesizeTextToStreamAsync(&HSTRING::from(text))?
        .get()?;
    let len = u32::try_from(stream.Size()?)?;
    ensure!(
        len > 0 && len <= 32 * 1024 * 1024,
        "Invalid speech output size"
    );
    let reader = DataReader::CreateDataReader(&stream.GetInputStreamAt(0)?)?;
    ensure!(
        reader.LoadAsync(len)?.get()? == len,
        "Incomplete speech output"
    );
    let mut bytes = vec![0; len as usize];
    reader.ReadBytes(&mut bytes)?;
    Ok(bytes)
}

#[cfg(target_os = "macos")]
pub(super) fn speak(text: &str, lang: &str) -> Result<Vec<u8>> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let voices = Command::new("/usr/bin/say").args(["-v", "?"]).output()?;
    let list = String::from_utf8_lossy(&voices.stdout);
    let marker = format!(" {lang}_");
    let voice = list
        .lines()
        .find_map(|line| line.split_once(&marker).map(|(name, _)| name.trim()))
        .context("Add a matching voice in macOS System Settings.")?;
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("answer.wav");
    let mut proc = Command::new("/usr/bin/say")
        .args([
            "-v",
            voice,
            "--file-format=WAVE",
            "--data-format=LEI16@22050",
            "-o",
        ])
        .arg(&file)
        .stdin(Stdio::piped())
        .spawn()?;
    proc.stdin
        .take()
        .context("No speech input")?
        .write_all(text.as_bytes())?;
    ensure!(proc.wait()?.success(), "macOS speech failed");
    Ok(fs::read(file)?)
}

pub(super) struct Playback {
    sink: rodio::Sink,
    _device: rodio::OutputStream,
    levels: Vec<f32>,
}
pub(super) fn envelope(bytes: &[u8]) -> Result<Vec<f32>> {
    let mut wav = hound::WavReader::new(Cursor::new(bytes))?;
    let spec = wav.spec();
    let width = (spec.sample_rate as usize / 30).max(1) * spec.channels as usize;
    let pcm = wav
        .samples::<i16>()
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(pcm.chunks(width).map(level).collect())
}
impl Playback {
    pub(super) fn play(bytes: Vec<u8>) -> Result<Self> {
        let levels = envelope(&bytes)?;
        let (device, handle) = rodio::OutputStream::try_default()?;
        let sink = rodio::Sink::try_new(&handle)?;
        sink.append(rodio::Decoder::new_wav(Cursor::new(bytes))?);
        Ok(Self {
            sink,
            _device: device,
            levels,
        })
    }
    pub(super) fn level(&self) -> Option<f32> {
        if self.sink.empty() {
            None
        } else {
            Some(
                self.levels
                    .get((self.sink.get_pos().as_secs_f32() * 30.) as usize)
                    .copied()
                    .unwrap_or(0.),
            )
        }
    }
}
#[test]
fn wav_levels() {
    assert!(encode(&[0; 16000], 16000).is_err());
    let wav = encode(&[3000; 16000], 16000).unwrap();
    assert!(envelope(&wav).unwrap()[0] > 0.1);
    assert_eq!(level(&[]), 0.);
}

#[cfg(windows)]
fn desktop_voice(text: &str, lang: &str) -> Result<Vec<u8>> {
    use windows::{
        core::{GUID, HSTRING, PCWSTR},
        Win32::{
            Media::{Audio::WAVEFORMATEX, Speech::*},
            System::Com::{StructuredStorage::CreateStreamOnHGlobal, *},
        },
    };
    #[link(name = "sapi", kind = "static")]
    extern "C" {
        static SPDFID_WaveFormatEx: GUID;
    }
    let filter = match lang {
        "en" => "Language=409",
        "tr" => "Language=41f",
        "ru" => "Language=419",
        "de" => "Language=407",
        "fr" => "Language=40c",
        _ => bail!("Unsupported language"),
    };
    // Use SAPI only for legacy desktop voices missing from WinRT. Everything
    // stays in the worker's COM apartment and the PCM sink is memory-backed.
    unsafe {
        let category: ISpObjectTokenCategory =
            CoCreateInstance(&SpObjectTokenCategory, None, CLSCTX_INPROC_SERVER)?;
        category.SetId(SPCAT_VOICES, false)?;
        let tokens = category.EnumTokens(&HSTRING::from(filter), PCWSTR::null())?;
        let token = tokens.Item(0).with_context(|| {
            format!("No installed voice for {lang}. Add a voice under Windows Settings > Speech.")
        })?;
        let voice: ISpVoice = CoCreateInstance(&SpVoice, None, CLSCTX_INPROC_SERVER)?;
        voice.SetVoice(&token)?;
        let stream: ISpStream = CoCreateInstance(&SpStream, None, CLSCTX_INPROC_SERVER)?;
        let data = CreateStreamOnHGlobal(Default::default(), true)?;
        let format = WAVEFORMATEX {
            wFormatTag: 1,
            nChannels: 1,
            nSamplesPerSec: 22050,
            nAvgBytesPerSec: 44100,
            nBlockAlign: 2,
            wBitsPerSample: 16,
            cbSize: 0,
        };
        stream.SetBaseStream(&data, &SPDFID_WaveFormatEx, &format)?;
        voice.SetOutput(&stream, false)?;
        voice.Speak(&HSTRING::from(text), SPF_IS_NOT_XML.0 as u32, None)?;
        let mut n = 0;
        data.Seek(0, STREAM_SEEK_END, Some(&mut n))?;
        ensure!(
            n > 0 && n <= 32 * 1024 * 1024 && n % 2 == 0,
            "Invalid speech output"
        );
        data.Seek(0, STREAM_SEEK_SET, None)?;
        let mut samples = vec![0i16; (n / 2) as usize];
        let mut read = 0;
        data.Read(samples.as_mut_ptr().cast(), n as u32, Some(&mut read))
            .ok()?;
        ensure!(read as u64 == n, "Incomplete speech");
        encode(&samples, 22050)
    }
}
