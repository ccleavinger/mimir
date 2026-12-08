//! Portable 16-bit floating-point storage and round-to-nearest-even conversion.
//! NaN payloads are retained where possible and always remain NaNs.

fn round_shift(value: u32, shift: u32) -> u32 {
    let truncated = value >> shift;
    let remainder = value & ((1 << shift) - 1);
    let halfway = 1 << (shift - 1);
    truncated + u32::from(remainder > halfway || (remainder == halfway && truncated & 1 != 0))
}

pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 255) as i32;
    let fraction = bits & 0x7fffff;

    if exponent == 255 {
        return sign
            | 0x7c00
            | if fraction == 0 {
                0
            } else {
                ((fraction >> 13) as u16) | 0x200
            };
    }

    let e = exponent - 127;

    if e > 15 {
        return sign | 0x7c00;
    }
    if e < -25 {
        return sign;
    }
    if e < -14 {
        return sign | round_shift(fraction | 0x800000, (-e - 1) as u32) as u16;
    }

    sign | ((((e + 15) as u32) << 10) + round_shift(fraction, 13)) as u16
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exponent = (bits >> 10) & 31;
    let fraction = (bits & 1023) as u32;

    let raw = match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let shift = fraction.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | ((fraction << shift) & 1023) << 13
        }
        31 => sign | 0x7f800000 | (fraction << 13),
        _ => sign | (((exponent as u32) + 112) << 23) | (fraction << 13),
    };

    f32::from_bits(raw)
}

pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if bits & 0x7fffffff > 0x7f800000 {
        return (bits >> 16) as u16 | 0x40;
    }
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

macro_rules! format {
    ($name:ident, $encode:ident, $decode:ident) => {
        #[repr(transparent)]
        #[derive(Clone, Copy, Default)]
        pub struct $name(u16);
        impl $name {
            pub const fn from_bits(bits: u16) -> Self {
                Self(bits)
            }

            pub const fn to_bits(self) -> u16 {
                self.0
            }

            pub fn from_f32(value: f32) -> Self {
                Self($encode(value))
            }

            pub fn to_f32(self) -> f32 {
                $decode(self.0)
            }
        }

        impl std::ops::Add for $name {
            type Output = Self;

            fn add(self, rhs: Self) -> Self {
                Self::from_f32(self.to_f32() + rhs.to_f32())
            }
        }

        impl std::ops::Sub for $name {
            type Output = Self;

            fn sub(self, rhs: Self) -> Self {
                Self::from_f32(self.to_f32() - rhs.to_f32())
            }
        }

        impl std::ops::Mul for $name {
            type Output = Self;

            fn mul(self, rhs: Self) -> Self {
                Self::from_f32(self.to_f32() * rhs.to_f32())
            }
        }

        impl std::ops::Div for $name {
            type Output = Self;

            fn div(self, rhs: Self) -> Self {
                Self::from_f32(self.to_f32() / rhs.to_f32())
            }
        }

        impl std::ops::Rem for $name {
            type Output = Self;

            fn rem(self, rhs: Self) -> Self {
                Self::from_f32(self.to_f32() % rhs.to_f32())
            }
        }

        impl std::ops::Neg for $name {
            type Output = Self;
            fn neg(self) -> Self {
                Self(self.0 ^ 0x8000)
            }
        }

        impl From<f32> for $name {
            fn from(v: f32) -> Self {
                Self::from_f32(v)
            }
        }

        impl From<$name> for f32 {
            fn from(v: $name) -> Self {
                v.to_f32()
            }
        }

        impl PartialEq for $name {
            fn eq(&self, rhs: &Self) -> bool {
                self.to_f32() == rhs.to_f32()
            }
        }

        impl PartialOrd for $name {
            fn partial_cmp(&self, rhs: &Self) -> Option<std::cmp::Ordering> {
                self.to_f32().partial_cmp(&rhs.to_f32())
            }
        }

        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.to_f32().fmt(f)
            }
        }
    };
}

format!(F16, f32_to_f16, f16_to_f32);
format!(BF16, f32_to_bf16, bf16_to_f32);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_encodings_roundtrip() {
        for bits in 0..=u16::MAX {
            let f = f16_to_f32(bits);
            let b = bf16_to_f32(bits);

            if !f.is_nan() {
                assert_eq!(f32_to_f16(f), bits, "f16 {bits:04x}");
            } else {
                assert!(f16_to_f32(f32_to_f16(f)).is_nan());
            }

            if !b.is_nan() {
                assert_eq!(f32_to_bf16(b), bits, "bf16 {bits:04x}");
            } else {
                assert!(bf16_to_f32(f32_to_bf16(b)).is_nan());
            }
        }
    }

    #[test]
    fn rounding_and_boundaries() {
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f16_to_f32(1), 2f32.powi(-24));
        assert_eq!(f32_to_f16(2f32.powi(-25)), 0);
        assert_eq!(f32_to_f16(f32::from_bits(2f32.powi(-25).to_bits() + 1)), 1);
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
        assert_eq!(f32_to_bf16(1.0 + 1.0 / 256.0), 0x3f80);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
    }

    #[test]
    fn every_finite_positive_midpoint_rounds_to_even() {
        for (limit, decode, encode) in [
            (
                0x7bffu16,
                f16_to_f32 as fn(u16) -> f32,
                f32_to_f16 as fn(f32) -> u16,
            ),
            (
                0x7f7fu16,
                bf16_to_f32 as fn(u16) -> f32,
                f32_to_bf16 as fn(f32) -> u16,
            ),
        ] {
            for lower in 0..limit {
                let midpoint = ((decode(lower) as f64 + decode(lower + 1) as f64) * 0.5) as f32;
                assert_eq!(encode(midpoint), lower + (lower & 1));
                assert_eq!(encode(f32::from_bits(midpoint.to_bits() - 1)), lower);
                assert_eq!(encode(f32::from_bits(midpoint.to_bits() + 1)), lower + 1);
            }
        }
    }
}
