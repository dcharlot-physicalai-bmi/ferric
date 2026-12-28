//! **MLX's random numbers**, for models published to run there: threefry bits from a key, and `random.normal`. The same
//! seed then gives the noise the makers' own script would have drawn.

pub type Key = [u32; 2];

/// `random.key(seed)`.
pub fn key(seed: u64) -> Key { [(seed >> 32) as u32, seed as u32] }

/// `random.split(key)`. After `random.seed(s)` a draw without a key takes the second half of `split(key(s))`.
pub fn split(k: Key) -> [Key; 2] { let b = bits(k, 4); [[b[0], b[1]], [b[2], b[3]]] }

fn threefry(key: Key, mut a: u32, mut b: u32) -> (u32, u32) {
    let ks = [key[0], key[1], key[0] ^ key[1] ^ 0x1BD1_1BDA];
    const TURNS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
    a = a.wrapping_add(ks[0]);
    b = b.wrapping_add(ks[1]);
    for i in 0..5 {
        for r in TURNS[i % 2] { a = a.wrapping_add(b); b = b.rotate_left(r) ^ a; }
        a = a.wrapping_add(ks[(i + 1) % 3]);
        b = b.wrapping_add(ks[(i + 2) % 3]).wrapping_add(i as u32 + 1);
    }
    (a, b)
}

/// `n` words of random bits.
fn bits(key: Key, n: usize) -> Vec<u32> {
    let half = n / 2;
    let mut out = vec![0; n];
    let (first, rest) = out.split_at_mut(half);
    // An odd count has a draw of its own in the middle.
    let second = if n % 2 == 1 { rest[0] = threefry(key, half as u32, 0).0; &mut rest[1..] } else { rest };
    let skip = (n - half) as u32;
    for (i, (a, b)) in first.iter_mut().zip(second).enumerate() { (*a, *b) = threefry(key, i as u32, skip + i as u32); }
    out
}

#[allow(clippy::excessive_precision)]
fn inverse_erf(a: f32) -> f32 {
    let t = a.mul_add(-a, 1.0).ln();
    let c: &[f32] = if t.abs() > 6.125 {
        &[3.03697567e-10, 2.93243101e-8, 1.22150334e-6, 2.84108955e-5, 3.93552968e-4, 3.02698812e-3, 4.83185798e-3, -2.64646143e-1, 8.40016484e-1]
    } else {
        &[5.43877832e-9, 1.43285448e-7, 1.22774793e-6, 1.12963626e-7, -5.61530760e-5, -1.47697632e-4, 2.31468678e-3, 1.15392581e-2, -2.32015476e-1, 8.86226892e-1]
    };
    a * c[1..].iter().fold(c[0], |p, k| p.mul_add(t, *k))
}

fn spread(key: Key, n: usize) -> impl Iterator<Item = f32> {
    let below_one = 1f32.next_down();
    let low = (-1f32).next_up();
    bits(key, n).into_iter().map(move |b| inverse_erf((1.0 - low) * (b as f32 / u32::MAX as f32).min(below_one) + low))
}

/// `random.normal((n,), key=key)` in single precision.
pub fn normal(key: Key, n: usize) -> Vec<f32> { spread(key, n).map(|z| std::f32::consts::SQRT_2 * z).collect() }

/// The same with `dtype=bfloat16`: rounded to eight bits before it is scaled, and once more after.
pub fn normal_bf16(key: Key, n: usize) -> Vec<f32> {
    let half = |v: f32| f32::from_bits((((v.to_bits() as u64 + 0x7fff + (v.to_bits() as u64 >> 16 & 1)) >> 16) << 16) as u32);
    spread(key, n).map(|z| half(half(std::f32::consts::SQRT_2) * half(z))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `mx.random.normal((n,), key=mx.random.key(n))`, mlx 0.33.0.
    #[test]
    fn the_noise_is_mlx_s() {
        for (n, want) in NOISE {
            let got = normal(key(*n as u64), *n);
            for (i, w) in want.iter() { assert!((got[*i] - w).abs() <= 1e-6 * w.abs().max(1.0), "n {n} at {i}: {} for {w}", got[*i]); }
        }
    }
    const NOISE: &[(usize, &[(usize, f32)])] = &[
        (6, &[(0, 3.8951412e-01), (1, -1.3675034e+00), (2, -1.3300824e+00), (3, 6.2018806e-01), (4, -9.7854275e-01), (5, -1.2162571e+00)]),
        (7, &[(0, -2.259087e+00), (1, -0.30747372), (2, -0.4251095), (3, 0.27590105), (4, 0.58008486), (6, 1.1208904e+00)]),
        (1001, &[(0, 0.9835823), (1, 1.3961409e+00), (499, 2.2713554e+00), (500, -0.42503828), (501, -0.6624517), (1000, -0.09663426)]),
        (16077, &[(0, -0.60631156), (1, 0.33551225), (8037, 1.2003049e+00), (8038, -0.07166609), (8039, -2.0604577e+00), (16076, -0.4211344)])];

    /// `mx.random.seed(s)`, then `mx.random.normal((76, 1, 4, 64), dtype=mx.bfloat16)`, mlx 0.32.5.
    #[test]
    fn a_seeded_draw_in_half_precision_is_mlx_s() {
        assert_eq!(split(key(697)), [[152936669, 743240861], [1774985583, 4224058799]]);
        for (seed, want) in [(697, [0.8125, -0.20019531, 0.7890625, 0.49414062, 1.859375, -0.69921875]), (698, [1.328125, -1.03125, -2.015625, -1.7421875, -0.69140625, -0.8046875])] {
            let got = normal_bf16(split(key(seed))[1], 76 * 256);
            assert_eq!([0, 1, 2, 255, 256, 19455].map(|i| got[i]), want, "seed {seed}");
        }
    }
}
