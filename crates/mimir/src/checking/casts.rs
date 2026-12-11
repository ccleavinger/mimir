use crate::{BF16, F16};

pub trait Cast<T> {
    fn cast(self) -> T;
}

pub fn cast<T, U: Cast<T>>(value: U) -> T {
    value.cast()
}

macro_rules! casts {
    ($from:ty) => {
        impl Cast<usize> for $from {
            fn cast(self) -> usize {
                self as usize
            }
        }
        impl Cast<u32> for $from {
            fn cast(self) -> u32 {
                self as u32
            }
        }
        impl Cast<i32> for $from {
            fn cast(self) -> i32 {
                self as i32
            }
        }
        impl Cast<f32> for $from {
            fn cast(self) -> f32 {
                self as f32
            }
        }
        impl Cast<F16> for $from {
            fn cast(self) -> F16 {
                F16::from_f32(self as f32)
            }
        }
        impl Cast<BF16> for $from {
            fn cast(self) -> BF16 {
                BF16::from_f32(self as f32)
            }
        }
    };
}

casts!(usize);
casts!(u32);
casts!(i32);
casts!(f32);

macro_rules! low_casts {
    ($from:ty) => {
        impl Cast<usize> for $from {
            fn cast(self) -> usize {
                self.to_f32() as usize
            }
        }
        impl Cast<u32> for $from {
            fn cast(self) -> u32 {
                self.to_f32() as u32
            }
        }
        impl Cast<i32> for $from {
            fn cast(self) -> i32 {
                self.to_f32() as i32
            }
        }
        impl Cast<f32> for $from {
            fn cast(self) -> f32 {
                self.to_f32()
            }
        }
        impl Cast<F16> for $from {
            fn cast(self) -> F16 {
                F16::from_f32(self.to_f32())
            }
        }
        impl Cast<BF16> for $from {
            fn cast(self) -> BF16 {
                BF16::from_f32(self.to_f32())
            }
        }
    };
}

low_casts!(F16);
low_casts!(BF16);
