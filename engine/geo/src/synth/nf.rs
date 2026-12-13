// Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Lossless JSON for floats that can be non-finite (a copy of caliper-screen's `nf`, D159).
//!
//! JSON has no infinity or NaN and serde_json writes them as `null`, which
//! would lose Robyn's `DECOMP.RSSD = Inf` (a model with no paid effect). With
//! `#[serde(with = "crate::synth::nf::f")]` (or `nf::vec`) a non-finite value is
//! written as the string `"inf"`, `"-inf"` or `"nan"` (Python's `float()`
//! reads all three); finite values stay numbers. Reading accepts numbers,
//! those strings, and `null` (as NaN).

use serde::de::{self, Deserializer, Visitor};
use serde::ser::{SerializeSeq, Serializer};
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq)]
struct F(f64);

impl Serialize for F {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let v = self.0;
        if v.is_finite() {
            s.serialize_f64(v)
        } else if v.is_nan() {
            s.serialize_str("nan")
        } else if v > 0.0 {
            s.serialize_str("inf")
        } else {
            s.serialize_str("-inf")
        }
    }
}

struct FVisitor;

impl<'de> Visitor<'de> for FVisitor {
    type Value = F;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a number, \"inf\", \"-inf\", \"nan\" or null")
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<F, E> {
        Ok(F(v))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<F, E> {
        Ok(F(v as f64))
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<F, E> {
        Ok(F(v as f64))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<F, E> {
        match v.to_ascii_lowercase().as_str() {
            "inf" | "infinity" | "+inf" => Ok(F(f64::INFINITY)),
            "-inf" | "-infinity" => Ok(F(f64::NEG_INFINITY)),
            "nan" => Ok(F(f64::NAN)),
            _ => Err(E::custom(format!("not a number: {v:?}"))),
        }
    }
    fn visit_unit<E: de::Error>(self) -> Result<F, E> {
        Ok(F(f64::NAN))
    }
    fn visit_none<E: de::Error>(self) -> Result<F, E> {
        Ok(F(f64::NAN))
    }
}

impl<'de> Deserialize<'de> for F {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<F, D::Error> {
        d.deserialize_any(FVisitor)
    }
}

/// One float.
pub mod f {
    use super::*;
    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        F(*v).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        Ok(F::deserialize(d)?.0)
    }
}

/// A vector of floats.
pub mod vec {
    use super::*;
    pub fn serialize<S: Serializer>(v: &[f64], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(v.len()))?;
        for x in v {
            seq.serialize_element(&F(*x))?;
        }
        seq.end()
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        Ok(Vec::<F>::deserialize(d)?.into_iter().map(|x| x.0).collect())
    }
}

#[cfg(test)]
mod tests {
    #[derive(serde::Serialize, serde::Deserialize, Debug)]
    struct T {
        #[serde(with = "super::f")]
        a: f64,
        #[serde(with = "super::vec")]
        b: Vec<f64>,
    }

    #[test]
    fn round_trips_non_finite() {
        let t = T {
            a: f64::INFINITY,
            b: vec![1.5, f64::NAN, f64::NEG_INFINITY],
        };
        let s = serde_json::to_string(&t).unwrap();
        assert_eq!(s, r#"{"a":"inf","b":[1.5,"nan","-inf"]}"#);
        let u: T = serde_json::from_str(&s).unwrap();
        assert_eq!(u.a, f64::INFINITY);
        assert!(u.b[1].is_nan() && u.b[2] == f64::NEG_INFINITY && u.b[0] == 1.5);
        let v: T = serde_json::from_str(r#"{"a":null,"b":[2]}"#).unwrap();
        assert!(v.a.is_nan() && v.b == [2.0]);
    }
}
