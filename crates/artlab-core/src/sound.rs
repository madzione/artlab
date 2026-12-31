//! Sound files and the Music studio's Finish (docs/music-studio.md): WAV in and out (with a `LIST/INFO` chunk that says what
//! made it), waveform peaks, trim, fades, a seamless loop and loudness after ITU-R BS.1770-4. Plain sample maths, no
//! engine.

use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, bail};

/// Interleaved samples in −1..1.
#[derive(Debug, Clone, PartialEq)]
pub struct Sound {
    pub rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

/// The length of a WAV file in seconds, from its header alone.
pub fn seconds_of(path: &Path) -> Option<f64> {
    let r = hound::WavReader::open(path).ok()?;
    let spec = r.spec();
    if spec.sample_rate == 0 {
        return None;
    }
    Some(r.duration() as f64 / spec.sample_rate as f64)
}

/// Sample rate and channel count of a WAV file, from its header alone.
pub fn format_of(path: &Path) -> Option<(u32, u16)> {
    let r = hound::WavReader::open(path).ok()?;
    let spec = r.spec();
    (spec.sample_rate >= 8_000 && spec.channels >= 1).then_some((spec.sample_rate, spec.channels))
}

impl Sound {
    pub fn read(path: &Path) -> Result<Self> {
        let mut r = hound::WavReader::open(path).with_context(|| format!("reading {}", path.display()))?;
        let spec = r.spec();
        if spec.channels == 0 || spec.sample_rate == 0 {
            bail!("{}: no channels or no sample rate", path.display());
        }
        let samples: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
            hound::SampleFormat::Int => {
                if spec.bits_per_sample == 0 || spec.bits_per_sample > 32 {
                    bail!("{}: unsupported integer bit depth {}", path.display(), spec.bits_per_sample);
                }
                let k = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
                r.samples::<i32>().map(|s| s.map(|v| v as f32 * k)).collect::<Result<_, _>>()?
            }
        };
        Ok(Self { rate: spec.sample_rate, channels: spec.channels, samples })
    }

    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1) as usize
    }

    pub fn seconds(&self) -> f64 {
        self.frames() as f64 / self.rate as f64
    }

    fn frame_at(&self, secs: f64) -> usize {
        ((secs.max(0.0) * self.rate as f64).round() as usize).min(self.frames())
    }

    /// Write as PCM WAV of `bits` (16 with TPDF dither, or 24), with `info` as a `LIST/INFO` chunk (four-letter
    /// ids such as `ISFT`, `ICMT`, `INAM`). The file is written beside `path` and renamed over it.
    pub fn write(&self, path: &Path, bits: u16, info: &[(&str, String)]) -> Result<()> {
        if !matches!(bits, 16 | 24) {
            bail!("WAV files are written with 16 or 24 bits, not {bits}");
        }
        let bytes = bits as usize / 8;
        let mut data = Vec::with_capacity(self.samples.len() * bytes);
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut noise = || {
            // xorshift64*: a uniform number in 0..1.
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
        };
        let full = (1i64 << (bits - 1)) as f32;
        for &s in &self.samples {
            let mut v = s.clamp(-1.0, 1.0) * (full - 1.0);
            if bits == 16 {
                v += noise() - noise();
            }
            let v = (v.round() as i64).clamp(-(full as i64), full as i64 - 1);
            data.extend_from_slice(&v.to_le_bytes()[..bytes]);
        }
        let mut list = Vec::new();
        if !info.is_empty() {
            list.extend_from_slice(b"INFO");
            for (id, text) in info {
                let id = id.as_bytes();
                if id.len() != 4 {
                    bail!("an INFO id has four letters: {}", String::from_utf8_lossy(id));
                }
                let mut t = text.replace('\0', " ").into_bytes();
                t.push(0);
                list.extend_from_slice(id);
                list.extend_from_slice(&(t.len() as u32).to_le_bytes());
                list.extend_from_slice(&t);
                if t.len() % 2 == 1 {
                    list.push(0);
                }
            }
        }
        let block = self.channels as u32 * bytes as u32;
        let mut out = Vec::with_capacity(data.len() + list.len() + 64);
        out.extend_from_slice(b"RIFF");
        let riff = 4 + (8 + 16) + if list.is_empty() { 0 } else { 8 + list.len() } + 8 + data.len() + data.len() % 2;
        out.extend_from_slice(&(riff as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&self.channels.to_le_bytes());
        out.extend_from_slice(&self.rate.to_le_bytes());
        out.extend_from_slice(&(self.rate * block).to_le_bytes());
        out.extend_from_slice(&(block as u16).to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        if !list.is_empty() {
            out.extend_from_slice(b"LIST");
            out.extend_from_slice(&(list.len() as u32).to_le_bytes());
            out.extend_from_slice(&list);
        }
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        if data.len() % 2 == 1 {
            out.push(0);
        }
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let tmp = path.with_extension(format!("wav.{}-{}.tmp", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let written = std::fs::File::create(&tmp).and_then(|mut f| f.write_all(&out)).and_then(|_| std::fs::rename(&tmp, path));
        if let Err(e) = written {
            std::fs::remove_file(&tmp).ok();
            return Err(e).with_context(|| format!("writing {}", path.display()));
        }
        Ok(())
    }

    /// `n` columns of (lowest, highest) of the channels' mean, for drawing the waveform.
    pub fn peaks(&self, n: usize) -> Vec<(f32, f32)> {
        let frames = self.frames();
        let ch = self.channels as usize;
        if n == 0 || frames == 0 {
            return Vec::new();
        }
        (0..n)
            .map(|i| {
                let (a, b) = (i * frames / n, ((i + 1) * frames / n).max(i * frames / n + 1).min(frames));
                let mut lo = f32::MAX;
                let mut hi = f32::MIN;
                for f in a..b {
                    let s = self.samples[f * ch..f * ch + ch].iter().sum::<f32>() / ch as f32;
                    lo = lo.min(s);
                    hi = hi.max(s);
                }
                if lo > hi { (0.0, 0.0) } else { (lo, hi) }
            })
            .collect()
    }

    /// The part from `start` to `end` seconds.
    pub fn trim(&self, start: f64, end: f64) -> Sound {
        let ch = self.channels as usize;
        let (a, b) = (self.frame_at(start), self.frame_at(end));
        let (a, b) = (a.min(b), a.max(b));
        Sound { rate: self.rate, channels: self.channels, samples: self.samples[a * ch..b * ch].to_vec() }
    }

    /// Fade in over the first `secs` (a raised-cosine curve: no click where it starts).
    pub fn fade_in(&mut self, secs: f64) {
        let n = self.frame_at(secs);
        let ch = self.channels as usize;
        for f in 0..n {
            let g = smooth((f as f32 + 0.5) / n as f32);
            self.samples[f * ch..f * ch + ch].iter_mut().for_each(|s| *s *= g);
        }
    }

    /// Fade out over the last `secs`.
    pub fn fade_out(&mut self, secs: f64) {
        let n = self.frame_at(secs);
        let frames = self.frames();
        let ch = self.channels as usize;
        for i in 0..n {
            let f = frames - n + i;
            let g = smooth(1.0 - (i as f32 + 0.5) / n as f32);
            self.samples[f * ch..f * ch + ch].iter_mut().for_each(|s| *s *= g);
        }
    }

    /// A version that loops without a seam: its last `xfade` seconds are the old end cross-faded (equal power) into
    /// the old start, and it begins where that start's cross-fade ended. `xfade` seconds shorter than the sound.
    pub fn make_loop(&self, xfade: f64) -> Result<Sound> {
        let c = self.frame_at(xfade);
        let len = self.frames();
        if c == 0 {
            bail!("the cross-fade is too short");
        }
        if len < 3 * c {
            bail!("a loop needs the sound to be at least three times as long as its cross-fade");
        }
        let ch = self.channels as usize;
        let mut out = Vec::with_capacity((len - c) * ch);
        out.extend_from_slice(&self.samples[c * ch..(len - c) * ch]);
        for j in 0..c {
            let t = (j as f32 + 0.5) / c as f32 * std::f32::consts::FRAC_PI_2;
            let (fade_out, fade_in) = (t.cos(), t.sin());
            let (tail, head) = ((len - c + j) * ch, j * ch);
            for k in 0..ch {
                out.push(self.samples[tail + k] * fade_out + self.samples[head + k] * fade_in);
            }
        }
        Ok(Sound { rate: self.rate, channels: self.channels, samples: out })
    }

    /// The highest sample, as a factor of full scale.
    pub fn peak(&self) -> f32 {
        self.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()))
    }

    pub fn gain_db(&mut self, db: f64) {
        let k = 10f64.powf(db / 20.0) as f32;
        self.samples.iter_mut().for_each(|s| *s *= k);
    }

    /// Sum several phase-aligned tracks (e.g. separated stems) of the same sample rate and channel count.
    /// When lengths differ by a rounding frame, keeps the shortest length.
    pub fn mix(tracks: &[&Sound]) -> Result<Sound> {
        let first = tracks.first().context("need at least one track to mix")?;
        let (rate, channels) = (first.rate, first.channels);
        let mut len = first.samples.len();
        for t in &tracks[1..] {
            if t.rate != rate || t.channels != channels {
                bail!("can't mix tracks with different formats ({} Hz {} ch vs {} Hz {} ch)", rate, channels, t.rate, t.channels);
            }
            len = len.min(t.samples.len());
        }
        let mut samples = vec![0.0f32; len];
        for t in tracks {
            for (dst, &src) in samples.iter_mut().zip(&t.samples[..len]) {
                *dst += src;
            }
        }
        Ok(Sound { rate, channels, samples })
    }

    /// Integrated loudness in LUFS after ITU-R BS.1770-4 (K-weighting, 400 ms blocks with 75 % overlap, the absolute
    /// gate at −70 LUFS and the relative one 10 LU below). None for silence or a sound shorter than one block.
    pub fn loudness(&self) -> Option<f64> {
        let ch = self.channels as usize;
        let frames = self.frames();
        let block = (0.4 * self.rate as f64).round() as usize;
        let step = (0.1 * self.rate as f64).round() as usize;
        if frames < block || block == 0 || step == 0 {
            return None;
        }
        // The squared K-weighted signal of each channel, summed per 100 ms step.
        let mut steps: Vec<f64> = vec![0.0; frames / step];
        for c in 0..ch {
            let mut k = KWeighting::new(self.rate as f64);
            for f in 0..steps.len() * step {
                let y = k.run(self.samples[f * ch + c] as f64);
                steps[f / step] += y * y;
            }
        }
        // Every channel weighs 1 for mono and stereo (surround channels would weigh 1.41).
        let per = block / step;
        let blocks: Vec<f64> =
            (0..=steps.len().saturating_sub(per)).map(|i| steps[i..i + per].iter().sum::<f64>() / (per * step) as f64).collect();
        let lufs = |z: f64| -0.691 + 10.0 * z.log10();
        let above: Vec<f64> = blocks.iter().copied().filter(|z| *z > 0.0 && lufs(*z) > -70.0).collect();
        if above.is_empty() {
            return None;
        }
        let gate = lufs(above.iter().sum::<f64>() / above.len() as f64) - 10.0;
        let kept: Vec<f64> = above.into_iter().filter(|z| lufs(*z) > gate).collect();
        (!kept.is_empty()).then(|| lufs(kept.iter().sum::<f64>() / kept.len() as f64))
    }

    /// Bring the loudness to `target` LUFS, but never let the peaks pass `ceiling_db` dBFS (then it stays quieter).
    /// Returns the loudness reached, or None for silence.
    pub fn normalize(&mut self, target: f64, ceiling_db: f64) -> Option<f64> {
        let now = self.loudness()?;
        let peak = self.peak() as f64;
        let mut gain = target - now;
        if peak > 0.0 {
            gain = gain.min(ceiling_db - 20.0 * peak.log10());
        }
        self.gain_db(gain);
        Some(now + gain)
    }
}

/// 0 → 0, 1 → 1, flat at both ends.
fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    0.5 - 0.5 * (t * std::f32::consts::PI).cos()
}

/// BS.1770's two filters: the head's high shelf, then the high pass (coefficients for any rate, as libebur128 does).
struct KWeighting {
    stages: [Biquad; 2],
}

struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Biquad {
    fn run(&mut self, x: f64) -> f64 {
        // Transposed direct form II.
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

impl KWeighting {
    fn new(rate: f64) -> Self {
        let (f0, g, q) = (1681.974450955533, 3.999843853973347, 0.7071752369554196);
        let k = (std::f64::consts::PI * f0 / rate).tan();
        let vh = 10f64.powf(g / 20.0);
        let vb = vh.powf(0.4996667741545416);
        let a0 = 1.0 + k / q + k * k;
        let shelf = Biquad {
            b: [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
            a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
            z: [0.0; 2],
        };
        let (f0, q) = (38.13547087602444, 0.5003270373238773);
        let k = (std::f64::consts::PI * f0 / rate).tan();
        let a0 = 1.0 + k / q + k * k;
        let high = Biquad { b: [1.0, -2.0, 1.0], a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0], z: [0.0; 2] };
        Self { stages: [shelf, high] }
    }

    fn run(&mut self, x: f64) -> f64 {
        let y = self.stages[0].run(x);
        self.stages[1].run(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, secs: f64, hz: f64, amp: f32) -> Sound {
        let n = (secs * rate as f64) as usize;
        let mut samples = Vec::with_capacity(n * 2);
        for i in 0..n {
            let s = amp * (2.0 * std::f64::consts::PI * hz * i as f64 / rate as f64).sin() as f32;
            samples.extend_from_slice(&[s, s]);
        }
        Sound { rate, channels: 2, samples }
    }

    #[test]
    fn loudness_matches_ebu_tech_3341_case_1() {
        // A 1 kHz stereo sine at −23 dBFS in each channel measures −23.0 LUFS (±0.1); at 44.1 kHz too.
        for rate in [48_000, 44_100] {
            let amp = 10f32.powf(-23.0 / 20.0);
            let l = sine(rate, 20.0, 1000.0, amp).loudness().unwrap();
            assert!((l + 23.0).abs() < 0.1, "{rate} Hz: {l}");
        }
        // The gates leave out silence: half silent, the loudness stays the sine's.
        let mut s = sine(48_000, 10.0, 1000.0, 10f32.powf(-23.0 / 20.0));
        s.samples.extend(std::iter::repeat_n(0.0, 48_000 * 2 * 10));
        assert!((s.loudness().unwrap() + 23.0).abs() < 0.1);
        assert_eq!(Sound { rate: 48_000, channels: 2, samples: vec![0.0; 96_000 * 2] }.loudness(), None);
    }

    #[test]
    fn normalize_reaches_the_target_or_stops_at_the_ceiling() {
        let mut s = sine(48_000, 5.0, 440.0, 0.05);
        let got = s.normalize(-14.0, -1.0).unwrap();
        assert!((got + 14.0).abs() < 0.05, "{got}");
        assert!((s.loudness().unwrap() + 14.0).abs() < 0.1);
        // A stereo sine measures about its peak level: at 0 LUFS it would peak above −1 dBFS, so the ceiling wins.
        let mut s = sine(48_000, 5.0, 440.0, 0.05);
        let got = s.normalize(0.0, -1.0).unwrap();
        assert!(got < -0.5, "{got}");
        assert!((20.0 * (s.peak() as f64).log10() + 1.0).abs() < 0.01);
    }

    #[test]
    fn wav_round_trip_keeps_samples_and_carries_info() {
        let dir = tempfile::tempdir().unwrap();
        let s = sine(48_000, 0.5, 440.0, 0.5);
        for bits in [16u16, 24] {
            let p = dir.path().join(format!("a{bits}.wav"));
            s.write(&p, bits, &[("ISFT", "artlab".into()), ("ICMT", "AI-generated, odd".into())]).unwrap();
            let back = Sound::read(&p).unwrap();
            assert_eq!((back.rate, back.channels, back.frames()), (48_000, 2, s.frames()));
            let worst = s.samples.iter().zip(&back.samples).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < if bits == 16 { 1e-4 } else { 1e-6 }, "{bits}: {worst}");
            let bytes = std::fs::read(&p).unwrap();
            let text = String::from_utf8_lossy(&bytes);
            for t in ["LIST", "INFO", "ISFT", "artlab"] {
                assert!(text.contains(t), "{bits}: {t}");
            }
            assert!(text.contains("AI-generated, odd"));
            assert!((seconds_of(&p).unwrap() - 0.5).abs() < 1e-3);
        }
        assert!(s.write(&dir.path().join("x.wav"), 8, &[]).is_err());
    }

    #[test]
    fn trim_fades_and_peaks() {
        let s = sine(1000, 4.0, 50.0, 1.0);
        let t = s.trim(1.0, 3.0);
        assert_eq!(t.frames(), 2000);
        assert_eq!(s.trim(3.0, 1.0).frames(), 2000, "start and end in either order");
        assert_eq!(s.trim(3.0, 9.0).frames(), 1000, "past the end stops at the end");
        let mut f = Sound { rate: 1000, channels: 1, samples: vec![1.0; 1000] };
        f.fade_in(0.1);
        f.fade_out(0.1);
        assert!(f.samples[0] < 0.01 && f.samples[999] < 0.01 && f.samples[500] == 1.0);
        assert!(f.samples[50] > 0.4 && f.samples[50] < 0.6);
        let p = s.peaks(8);
        assert_eq!(p.len(), 8);
        assert!(p.iter().all(|(lo, hi)| *lo < -0.9 && *hi > 0.9));
    }

    #[test]
    fn a_loop_has_no_seam() {
        // A ramp has a jump of its whole height where it starts again; the loop's end leads into its start.
        let n = 1000;
        let s = Sound { rate: 100, channels: 1, samples: (0..n).map(|i| i as f32 / n as f32).collect() };
        let c = 100;
        let l = s.make_loop(c as f64 / 100.0).unwrap();
        assert_eq!(l.frames(), n - c);
        assert_eq!(l.samples[0], s.samples[c], "it starts where the start's cross-fade ends");
        let last = *l.samples.last().unwrap();
        assert!((last - s.samples[c - 1]).abs() < 0.02, "it ends on the sample before its start: {last}");
        let biggest = l.samples.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        let wrap = (l.samples[0] - last).abs();
        assert!(wrap <= biggest * 2.0 + 0.002, "the seam is no bigger than the steps inside: {wrap} vs {biggest}");
        assert!(s.make_loop(4.0).is_err(), "too long a cross-fade");
        assert!(s.make_loop(0.0).is_err());
    }

    #[test]
    fn rejects_malformed_wav_headers() {
        let dir = tempfile::tempdir().unwrap();
        let make_wav = |name: &str, channels: u16, rate: u32, bits: u16| -> std::path::PathBuf {
            let p = dir.path().join(name);
            let mut b = Vec::new();
            b.extend_from_slice(b"RIFF");
            b.extend_from_slice(&36u32.to_le_bytes());
            b.extend_from_slice(b"WAVEfmt ");
            b.extend_from_slice(&16u32.to_le_bytes());
            b.extend_from_slice(&1u16.to_le_bytes()); // PCM
            b.extend_from_slice(&channels.to_le_bytes());
            b.extend_from_slice(&rate.to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(&0u16.to_le_bytes());
            b.extend_from_slice(&bits.to_le_bytes());
            b.extend_from_slice(b"data");
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&[0u8; 4]);
            std::fs::write(&p, &b).unwrap();
            p
        };
        assert!(Sound::read(&make_wav("zero_rate.wav", 2, 0, 16)).is_err());
        assert!(Sound::read(&make_wav("zero_ch.wav", 0, 44100, 16)).is_err());
        assert!(Sound::read(&make_wav("zero_bits.wav", 2, 44100, 0)).is_err());
        assert!(Sound::read(&make_wav("odd_bits.wav", 2, 44100, 12)).is_err());
        let trunc = dir.path().join("trunc.wav");
        std::fs::write(&trunc, b"RIFF\x04\x00\x00\x00WAVE").unwrap();
        assert!(Sound::read(&trunc).is_err());
    }

    #[test]
    fn mix_sums_stems_and_rejects_mismatched_formats() {
        let a = Sound { rate: 44_100, channels: 2, samples: vec![0.25, -0.5, 0.1, 0.2] };
        let b = Sound { rate: 44_100, channels: 2, samples: vec![0.25, 0.25, -0.1, 0.3, 0.9, 0.9] };
        let m = Sound::mix(&[&a, &b]).unwrap();
        assert_eq!((m.rate, m.channels, m.samples.len()), (44_100, 2, 4));
        assert!((m.samples[0] - 0.5).abs() < 1e-6);
        assert!((m.samples[1] + 0.25).abs() < 1e-6);
        assert!(m.samples[2].abs() < 1e-6);
        assert!((m.samples[3] - 0.5).abs() < 1e-6);
        assert!(Sound::mix(&[]).is_err());
        let mono = Sound { rate: 44_100, channels: 1, samples: vec![0.1, 0.2] };
        assert!(Sound::mix(&[&a, &mono]).is_err());
    }
}
