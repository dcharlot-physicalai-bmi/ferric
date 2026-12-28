//! What Caramel 2's makers do to the samples afterwards: which of several takes is the clearest, and the last polish
//! (a high-pass, a little presence, one loudness, no peaks). Numbers and order are theirs (`_score_candidates` and
//! `_master_audio` in `caramel.py`); the filters are scipy's Butterworth designs and pyloudnorm's meter.
//!
//! One step of theirs is not here: where it finds ffmpeg, their script sends the sound through an Opus encoder and back
//! before the loudness is set. Without ffmpeg it does what this does.

use std::f64::consts::{PI, SQRT_2};

/// One second-order section: `b` then `a`, with `a[0] = 1`.
type Section = ([f64; 3], [f64; 3]);

fn filter(sections: &[Section], x: &[f64]) -> Vec<f64> {
    let mut y = x.to_vec();
    for (b, a) in sections {
        let (mut z1, mut z2) = (0.0, 0.0);
        for v in &mut y {
            let x = *v;
            *v = b[0] * x + z1;
            z1 = b[1] * x - a[1] * *v + z2;
            z2 = b[2] * x - a[2] * *v;
        }
    }
    y
}

#[derive(Clone, Copy)]
struct C(f64, f64);
impl C {
    fn mul(self, o: C) -> C { C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0) }
    fn add(self, o: C) -> C { C(self.0 + o.0, self.1 + o.1) }
    fn by(self, k: f64) -> C { C(self.0 * k, self.1 * k) }
    fn inverse(self) -> C { let n = self.0 * self.0 + self.1 * self.1; C(self.0 / n, -self.1 / n) }
    fn sqrt(self) -> C { let r = self.0.hypot(self.1); C(((r + self.0) / 2.0).max(0.0).sqrt(), ((r - self.0) / 2.0).max(0.0).sqrt().copysign(self.1)) }
}

/// The digital section a pole of the analogue filter (and the one mirrored to it) becomes, with zeros at `z` and
/// scaled to pass the frequency `w` (radians a sample) unchanged.
fn section(pole: C, zeros: [f64; 2], w: f64) -> Section {
    // The bilinear transform, at two samples a second.
    let p = C(4.0 + pole.0, pole.1).mul(C(4.0 - pole.0, -pole.1).inverse());
    let a = [1.0, -2.0 * p.0, p.0 * p.0 + p.1 * p.1];
    let b = [1.0, -(zeros[0] + zeros[1]), zeros[0] * zeros[1]];
    let at = |c: [f64; 3]| { let (re, im) = (c[0] + c[1] * w.cos() + c[2] * (2.0 * w).cos(), c[1] * w.sin() + c[2] * (2.0 * w).sin()); re.hypot(im) };
    let k = at(a) / at(b);
    (b.map(|v| v * k), a)
}

/// `butter(2, hz, "highpass")`.
fn high_pass(hz: f64, rate: f64) -> Section {
    let warped = 4.0 * (PI * hz / rate).tan();
    // Of the prototype's two poles, one stands for both.
    section(C(-1.0 / SQRT_2, 1.0 / SQRT_2).inverse().by(warped), [1.0, 1.0], PI)
}

/// `butter(3, [low, high], "bandpass")`.
fn band_pass(low: f64, high: f64, rate: f64) -> Vec<Section> {
    let warp = |hz: f64| 4.0 * (PI * hz / rate).tan();
    let (lo, hi) = (warp(low), warp(high));
    let (width, middle) = (hi - lo, (lo * hi).sqrt());
    // Where the band is flat: the gain of every section is measured there, so that of the whole is 1 as well.
    let w = 2.0 * (middle / 4.0).atan();
    // Each pole of the prototype becomes two, either side of the middle; those above the axis stand for their mirrors.
    let half = |p: C| p.by(width / 2.0);
    let split = |p: C| { let p = half(p); let r = p.mul(p).add(C(-middle * middle, 0.0)).sqrt(); [p.add(r), p.add(r.by(-1.0))] };
    let mut s: Vec<Section> = split(C(-0.5, 3f64.sqrt() / 2.0)).into_iter().map(|p| section(p, [1.0, -1.0], w)).collect();
    let [a, b] = split(C(-1.0, 0.0));
    s.push(if a.1 != 0.0 { section(a, [1.0, -1.0], w) } else {
        // Two real poles, which are not each other's mirror.
        let z = |p: C| (4.0 + p.0) / (4.0 - p.0);
        let (a, b) = (z(a), z(b));
        let den = [1.0, -(a + b), a * b];
        let at = |c: [f64; 3]| (c[0] + c[1] * w.cos() + c[2] * (2.0 * w).cos()).hypot(c[1] * w.sin() + c[2] * (2.0 * w).sin());
        let k = at(den) / at([1.0, 0.0, -1.0]);
        ([k, 0.0, -k], den)
    });
    s
}

fn over(c: [f64; 6]) -> Section { ([c[0] / c[3], c[1] / c[3], c[2] / c[3]], [1.0, c[4] / c[3], c[5] / c[3]]) }

/// The filters that weigh a sound as an ear does (pyloudnorm's, not the standard's own table).
fn ear(rate: f64) -> [Section; 2] {
    let angle = |hz: f64, q: f64| { let w = 2.0 * PI * hz / rate; (w.cos(), w.sin() / (2.0 * q)) };
    let (c, al) = angle(1500.0, 1.0 / SQRT_2);
    let g = 10f64.powf(4.0 / 40.0);
    let r = 2.0 * g.sqrt() * al;
    let shelf = [g * ((g + 1.0) + (g - 1.0) * c + r), -2.0 * g * ((g - 1.0) + (g + 1.0) * c), g * ((g + 1.0) + (g - 1.0) * c - r),
                 (g + 1.0) - (g - 1.0) * c + r, 2.0 * ((g - 1.0) - (g + 1.0) * c), (g + 1.0) - (g - 1.0) * c - r];
    let (c, al) = angle(38.0, 0.5);
    [over(shelf), over([(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0, 1.0 + al, -2.0 * c, 1.0 - al])]
}

/// Integrated loudness (BS.1770, 400 ms blocks every 100 ms) in LUFS; minus infinity where nothing is loud enough to count.
/// What is shorter than a block is counted as followed by silence.
fn loudness(x: &[f64], rate: f64) -> f64 {
    let block = 0.4 * rate;
    let mut x = x.to_vec();
    x.resize(x.len().max(block.round() as usize), 0.0);
    let y = filter(&ear(rate), &x);
    let seconds = y.len() as f64 / rate;
    let blocks = (((seconds - 0.4) / (0.4 * 0.25)).round_ties_even() + 1.0) as usize;
    let powers: Vec<f64> = (0..blocks).map(|j| {
        let at = |k: f64| (0.4 * (j as f64 * 0.25 + k) * rate) as usize;
        y[at(0.0).min(y.len())..at(1.0).min(y.len())].iter().map(|v| v * v).sum::<f64>() / block
    }).collect();
    let level = |p: f64| -0.691 + 10.0 * p.log10();
    let mean = |over: f64| { let v: Vec<f64> = powers.iter().copied().filter(|p| level(*p) >= -70.0 && level(*p) > over).collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } };
    level(mean(level(mean(f64::NEG_INFINITY)) - 10.0))
}

/// The last polish: a high-pass at 72 Hz, 1 dB at 2.7 kHz, -16 LUFS, and no peak over -1.35 dB.
pub fn master(sound: &[f32], rate: usize) -> Vec<f32> {
    let hz = rate as f64;
    if sound.iter().fold(0f32, |m, v| m.max(v.abs())) < 0.001 { return sound.to_vec(); }
    let x: Vec<f64> = sound.iter().map(|v| *v as f64).collect();
    let (w, g) = (2.0 * PI * 2700.0 / hz, 10f64.powf(1.0 / 40.0));
    let (al, mid) = (w.sin() / 1.6, -2.0 * w.cos());
    let y = filter(&[high_pass(72.0, hz), over([1.0 + al * g, mid, 1.0 - al * g, 1.0 + al / g, mid, 1.0 - al / g])], &x);

    const LUFS: f64 = -16.0;
    let ceiling = 10f64.powf(-1.35 / 20.0);
    let before = loudness(&y, hz);
    let heard = before.is_finite() && before > -55.0;
    let mut gain = if heard { (LUFS - before).min(24.0) } else { 0.0 };
    // The largest sample of every millisecond.
    let size = rate / 1000;
    let peaks: Vec<f64> = y.chunks(size).map(|c| c.iter().fold(0f64, |m, v| m.max(v.abs()))).collect();
    let mut out = Vec::new();
    for _ in 0..3 {
        let factor = 10f64.powf(gain / 20.0);
        let trim: Vec<f64> = peaks.iter().map(|p| (20.0 * (ceiling / (p * factor).max(1e-9)).log10()).min(0.0)).collect();
        out = if trim.iter().any(|t| *t < 0.0) {
            let smooth = blur(&hold(&trim));
            y.iter().enumerate().map(|(i, v)| {
                let at = i as f64 / size as f64;
                let k = (at as usize).min(smooth.len() - 1);
                let next = smooth[(k + 1).min(smooth.len() - 1)];
                v * 10f64.powf((gain + smooth[k] + (next - smooth[k]) * (at - k as f64).min(1.0)) / 20.0)
            }).collect()
        } else { y.iter().map(|v| v * factor).collect() };
        let after = loudness(&out, hz);
        if !heard || !after.is_finite() || gain >= 24.0 || LUFS - after < 0.06 { break; }
        gain = (gain + LUFS - after).min(24.0);
    }
    let peak = out.iter().fold(0f64, |m, v| m.max(v.abs()));
    let down = if peak > ceiling { ceiling / peak } else { 1.0 };
    out.iter().map(|v| (v * down) as f32).collect()
}

/// The least of 45 milliseconds, 12 of them still to come: `minimum_filter1d(size=45, origin=10, mode="nearest")`.
fn hold(x: &[f64]) -> Vec<f64> {
    let last = x.len() as isize - 1;
    (0..x.len() as isize).map(|i| (i - 32..=i + 12).map(|j| x[j.clamp(0, last) as usize]).fold(f64::INFINITY, f64::min)).collect()
}
/// `gaussian_filter1d(sigma=4, truncate=2.5, mode="nearest")`.
fn blur(x: &[f64]) -> Vec<f64> {
    let w: Vec<f64> = (-10..=10).map(|i: i32| (-0.5 * (i * i) as f64 / 16.0).exp()).collect();
    let (all, last) = (w.iter().sum::<f64>(), x.len() as isize - 1);
    (0..x.len() as isize).map(|i| w.iter().enumerate().map(|(k, w)| w * x[(i + k as isize - 10).clamp(0, last) as usize]).sum::<f64>() / all).collect()
}

/// One attempt at a text.
pub struct Take { pub patches: Vec<f32>, pub sound: Vec<f32>, pub ended: bool }

/// numpy's `percentile`, which draws a line between the two nearest.
fn percentile(v: &[f32], p: f64) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f32::total_cmp);
    let at = p / 100.0 * (v.len() - 1) as f64;
    let (a, b) = (v[at as usize] as f64, v[(at as usize + 1).min(v.len() - 1)] as f64);
    a + (b - a) * at.fract()
}

/// Which take is the clearest: how periodic its voiced parts are, how little it creaks, how quiet its pauses, how close
/// it comes to the voice asked for (`voice`), how near its length is to that of the others, and whether it came to an end.
pub fn choose(takes: &[Take], voice: &[f32], width: usize, rate: usize) -> usize {
    if takes.len() == 1 { return 0; }
    let secs = |t: &Take| t.sound.len() as f64 / rate as f64;
    let mut of: Vec<f64> = takes.iter().filter(|t| t.ended).map(secs).collect();
    if of.is_empty() { of = takes.iter().map(secs).collect(); }
    of.sort_by(f64::total_cmp);
    let usual = (of[(of.len() - 1) / 2] + of[of.len() / 2]) / 2.0;
    let scores: Vec<Option<f64>> = std::thread::scope(|s| {
        let all: Vec<_> = takes.iter().map(|t| s.spawn(move || score(t, voice, width, rate, usual))).collect();
        all.into_iter().map(|h| h.join().expect("a take could not be judged")).collect()
    });
    let mut best = (0, -1e9);
    for (i, s) in scores.into_iter().enumerate() { if let Some(s) = s && s > best.1 { best = (i, s); } }
    best.0
}

fn score(t: &Take, voice: &[f32], width: usize, rate: usize, usual: f64) -> Option<f64> {
    let hz = rate as f64;
    let (win, hop) = ((0.030 * hz) as usize, (0.010 * hz) as usize);
    if t.sound.len() < win * 4 { return None; }
    let x: Vec<f64> = t.sound.iter().map(|v| *v as f64).collect();
    let band = |lo: f64| -> Vec<f32> { filter(&band_pass(lo, 3400.0, hz), &x).iter().map(|v| *v as f32).collect() };
    let levels = |y: &[f32]| -> Vec<f32> { y.windows(win).step_by(hop).map(|f| (f.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / win as f64).sqrt() as f32).collect() };

    let y = band(80.0);
    let rms = levels(&y);
    let floor = 0.012f64.max(0.25 * (percentile(&rms, 90.0) + 1e-8));
    let voiced: Vec<&[f32]> = y.windows(win).step_by(hop).zip(&rms).filter(|(_, r)| **r as f64 > floor).map(|(f, _)| f).collect();
    let (clear, creak) = if voiced.len() >= 4 {
        let (lags, low) = ((hz / 400.0) as usize..(hz / 65.0) as usize, (hz / 79.0) as usize);
        let peaks = periods(&voiced, lags);
        let mut h: Vec<f64> = peaks.iter().map(|p| p.0).collect();
        h.sort_by(f64::total_cmp);
        ((h[(h.len() - 1) / 2] + h[h.len() / 2]) / 2.0, peaks.iter().filter(|p| p.1 > low).count() as f64 / peaks.len() as f64)
    } else { (0.0, 1.0) };

    let rms = levels(&band(150.0));
    let inner = if rms.len() > 40 { &rms[15..rms.len() - 15] } else { &rms[..] };
    let edge = percentile(inner, 35.0);
    let quiet: Vec<f32> = inner.iter().copied().filter(|v| *v as f64 <= edge).collect();
    let bleed = if quiet.is_empty() { 0.0 } else { percentile(&quiet, 75.0) / (percentile(inner, 90.0) + 1e-8) };

    let length = |v: &[f32]| v.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
    let rows: Vec<&[f32]> = t.patches.chunks(width).collect();
    let sizes: Vec<f32> = rows.iter().map(|r| length(r) as f32).collect();
    let edge = if rows.len() > 4 { percentile(&sizes, 25.0) } else { f64::NEG_INFINITY };
    let mut mean = vec![0f32; width];
    let kept: Vec<_> = rows.iter().zip(&sizes).filter(|(_, s)| **s as f64 >= edge).map(|(r, _)| r).collect();
    for r in &kept { mean.iter_mut().zip(**r).for_each(|(m, v)| *m += v / kept.len() as f32); }
    let near = mean.iter().zip(voice).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() / (length(voice) + 1e-8) / (length(&mean) + 1e-8);

    let off = (t.sound.len() as f64 / hz - usual).abs() / usual.max(1.0);
    Some(2.6 * clear - 2.2 * creak - 3.5 * (bleed - 0.03).max(0.0) + 1.6 * near - 2.2 * off - if t.ended { 0.0 } else { 3.5 })
}

/// Of every frame, how much of itself it is again after the best of the given lags, and that lag.
fn periods(frames: &[&[f32]], lags: std::ops::Range<usize>) -> Vec<(f64, usize)> {
    const N: usize = 4096;
    let turns: Vec<C> = (0..N / 2).map(|i| { let (s, c) = (2.0 * PI * i as f64 / N as f64).sin_cos(); C(c, -s) }).collect();
    let mut out = Vec::with_capacity(frames.len());
    // Two frames in one transform, the one real, the other imaginary, there and back.
    for two in frames.chunks(2) {
        let mut z = vec![C(0.0, 0.0); N];
        for (which, f) in two.iter().enumerate() {
            let mean = f.iter().map(|v| *v as f64).sum::<f64>() / f.len() as f64;
            for (z, v) in z.iter_mut().zip(*f) { if which == 0 { z.0 = *v as f64 - mean } else { z.1 = *v as f64 - mean } }
        }
        transform(&mut z, &turns);
        let mut p = vec![C(0.0, 0.0); N];
        for (b, p) in p.iter_mut().enumerate() {
            let (a, m) = (z[b], z[(N - b) % N]);
            *p = C(((a.0 + m.0).powi(2) + (a.1 - m.1).powi(2)) / 4.0, ((a.1 + m.1).powi(2) + (m.0 - a.0).powi(2)) / 4.0);
        }
        transform(&mut p, &turns);
        for which in 0..two.len() {
            let at = |l: usize| (if which == 0 { p[l].0 } else { p[l].1 }) / N as f64;
            let whole = at(0) + 1e-8;
            let mut best = (f64::NEG_INFINITY, 0);
            for l in lags.clone() { let r = at(l) / whole; if r > best.0 { best = (r, l); } }
            out.push(best);
        }
    }
    out
}

fn transform(z: &mut [C], turns: &[C]) {
    let n = z.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n / 2;
        while j & bit != 0 { j ^= bit; bit /= 2; }
        j |= bit;
        if i < j { z.swap(i, j); }
    }
    let mut len = 2;
    while len <= n {
        for part in z.chunks_exact_mut(len) {
            let (lo, hi) = part.split_at_mut(len / 2);
            for (k, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                let v = b.mul(turns[k * (n / len)]);
                *b = a.add(v.by(-1.0));
                *a = a.add(v);
            }
        }
        len *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: usize = 48000;
    const AT: [usize; 6] = [1000, 20000, 33333, 50000, 71234, 95999];
    /// A made-up voice: harmonics that swell and stop, and a little hiss.
    fn voice(n: usize, f0: f64, seed: u32) -> Vec<f32> {
        let mut v = seed + 1;
        (0..n).map(|i| {
            let t = i as f64 / RATE as f64;
            let swell = (2.0 * PI * 1.7 * t + seed as f64).sin().max(0.0).sqrt();
            v = v.wrapping_mul(1664525).wrapping_add(1013904223);
            let hiss = (v >> 8) as f64 / (1u32 << 23) as f64 - 1.0;
            ((1..6).map(|k| (2.0 * PI * f0 * k as f64 * t * (1.0 + 0.02 * (3.0 * t).sin())).sin() / k as f64).sum::<f64>() * swell * 0.3 + 0.01 * hiss) as f32
        }).collect()
    }
    fn near(what: &str, got: &[f32], want: [f64; 6]) {
        for (i, w) in AT.iter().zip(want) { assert!((got[*i] as f64 - w).abs() < 2e-5, "{what} at {i}: {} for {w}", got[*i]); }
    }

    /// Against the makers' `_master_audio` without ffmpeg (numpy 2, scipy, pyloudnorm 0.2.0), on a sound that needs only
    /// gain and on one whose peaks must be held.
    #[test]
    fn the_polish_is_the_makers() {
        let x = voice(2 * RATE, 140.0, 1);
        let wide: Vec<f64> = x.iter().map(|v| *v as f64).collect();
        assert!((loudness(&wide, 48000.0) + 17.99108589466015).abs() < 1e-6);
        assert!((loudness(&wide[..9000], 48000.0) + 17.399329005097346).abs() < 1e-6, "less than a block");
        let band: Vec<f32> = filter(&band_pass(80.0, 3400.0, 48000.0), &wide).iter().map(|v| *v as f32).collect();
        near("a band", &band, [-0.09495879591577133, 0.0014436940839906006, -0.08255183006123179, -0.0022959946457776705, -0.002904772589851591, 0.0015285507562800647]);
        near("quiet", &master(&x, RATE), [-0.271889865398407, -0.0132084209471941, -0.25841954350471497, -0.0008515113731846213, 0.004455373622477055, -0.005312100984156132]);
        let loud: Vec<f32> = x.iter().map(|v| (v * 4.0).clamp(-1.0, 1.0)).collect();
        let y = master(&loud, RATE);
        near("loud", &y, [-0.07815971225500107, -0.016095198690891266, -0.0865819975733757, -0.0010376140708103776, 0.005429121665656567, -0.006473091430962086]);
        assert!(y.iter().all(|v| v.abs() <= 0.856), "over the ceiling");
        assert_eq!(master(&[0.0005; 100], RATE), [0.0005; 100], "next to nothing is left alone");
    }

    /// Against the makers' `_score_candidates`.
    #[test]
    fn the_clearest_take_is_the_makers() {
        let some = |s: usize, n: usize| -> Vec<f32> { (0..n).map(|k| ((s * (k + 3) * 7919) % 1000) as f32 / 500.0 - 1.0).collect() };
        let who = some(5, 64);
        let take = |s: usize, secs: f64, f0: f64, ended: bool| Take { ended, sound: voice((RATE as f64 * secs) as usize, f0, s as u32), patches: some(s, 12 * 4 * 64).iter().enumerate().map(|(i, v)| v + 0.3 * who[i % 64]).collect() };
        let takes = [take(1, 1.9, 140.0, true), take(2, 2.0, 75.0, true), take(3, 2.6, 180.0, false)];
        for (t, want) in takes.iter().zip([3.3078234162086093, 0.5974155165044337, -0.7481638987859087]) {
            let got = score(t, &who, 64, RATE, 1.95).unwrap();
            assert!((got - want).abs() < 1e-3, "{got} for {want}");
        }
        assert_eq!(choose(&takes, &who, 64, RATE), 0);
        let [a, b, c] = takes;
        assert_eq!(choose(&[c, b, a], &who, 64, RATE), 2);
    }
}
