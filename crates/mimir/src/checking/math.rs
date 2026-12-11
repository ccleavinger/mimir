pub fn inversesqrt(v: f32) -> f32 {
    v.sqrt().recip()
}

pub fn inverse_sqrt(v: f32) -> f32 {
    inversesqrt(v)
}

pub fn atan2(a: f32, b: f32) -> f32 {
    a.atan2(b)
}

pub fn pow(a: f32, b: f32) -> f32 {
    a.powf(b)
}

pub fn min<T: PartialOrd>(a: T, b: T) -> T {
    if a < b { a } else { b }
}

pub fn max<T: PartialOrd>(a: T, b: T) -> T {
    if a > b { a } else { b }
}

pub fn clamp<T: PartialOrd>(v: T, lo: T, hi: T) -> T {
    min(max(v, lo), hi)
}

pub fn mix(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

pub fn rsqrt(v: f32) -> f32 {
    inversesqrt(v)
}

pub fn ln(v: f32) -> f32 {
    v.ln()
}

macro_rules! unary {
    ($($name:ident => $method:ident),* $(,)?) => { $(pub fn $name(v: f32) -> f32 { v.$method() })* }
}

unary!(sin=>sin, cos=>cos, tan=>tan, asin=>asin, acos=>acos, atan=>atan,
    sinh=>sinh, cosh=>cosh, tanh=>tanh, asinh=>asinh, acosh=>acosh, atanh=>atanh,
    exp=>exp, log=>ln, exp2=>exp2, log2=>log2, sqrt=>sqrt, floor=>floor, ceil=>ceil);
