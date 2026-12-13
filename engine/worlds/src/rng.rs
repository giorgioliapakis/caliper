//! Random streams for common random numbers.
//!
//! Every random quantity comes from its own ChaCha stream keyed by
//! `(seed, purpose, geo_id, channel_id)`. Ids are hashed (FNV-1a), not indexed,
//! so adding a geo or channel to a config doesn't reshuffle the noise of the
//! others, and an intervention can never change which numbers a stream yields.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use rand_distr::StandardNormal;

/// What a stream is used for. The discriminant is part of the stream key, so
/// never reorder or reuse these values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub enum Purpose {
    GeoMultiplier = 1,
    KpiNoise = 2,
    Latent = 3,
    Flights = 4,
    PolicyNoise = 5,
    GeoAllocation = 6,
    GeoJitter = 7,
    Cpm = 8,
    Ctr = 9,
    Control = 10,
    EffectNoise = 11,
    CountNoise = 12,
    CountDispersion = 13,
    GeoFlights = 14,
    Reporting = 15,
}

pub fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The stream for `(seed, purpose, geo, channel)`. Use `""` for "not per geo"
/// or "not per channel".
pub fn stream(seed: u64, purpose: Purpose, geo: &str, channel: &str) -> ChaCha12Rng {
    let mut state = seed ^ splitmix64(&mut (purpose as u64));
    let parts = [
        splitmix64(&mut state),
        fnv1a(geo) ^ splitmix64(&mut state),
        fnv1a(channel) ^ splitmix64(&mut state),
        purpose as u64 ^ splitmix64(&mut state),
    ];
    let mut key = [0u8; 32];
    for (i, p) in parts.iter().enumerate() {
        key[i * 8..(i + 1) * 8].copy_from_slice(&p.to_le_bytes());
    }
    ChaCha12Rng::from_seed(key)
}

pub fn normal(rng: &mut ChaCha12Rng) -> f64 {
    rng.sample(StandardNormal)
}

pub fn uniform(rng: &mut ChaCha12Rng) -> f64 {
    rng.random::<f64>()
}

pub fn normals(rng: &mut ChaCha12Rng, n: usize) -> Vec<f64> {
    (0..n).map(|_| normal(rng)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_reproducible_and_distinct() {
        let a: Vec<f64> = normals(&mut stream(1, Purpose::KpiNoise, "CA", ""), 5);
        let b: Vec<f64> = normals(&mut stream(1, Purpose::KpiNoise, "CA", ""), 5);
        let c: Vec<f64> = normals(&mut stream(1, Purpose::KpiNoise, "NY", ""), 5);
        let d: Vec<f64> = normals(&mut stream(2, Purpose::KpiNoise, "CA", ""), 5);
        let e: Vec<f64> = normals(&mut stream(1, Purpose::Cpm, "CA", ""), 5);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
        assert_ne!(a, e);
    }
}
