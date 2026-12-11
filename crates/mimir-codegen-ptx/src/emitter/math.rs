//! Self-contained f32 math lowering. Transcendentals use PTX SFU approximations;
//! inverse functions use range reduction and a convergent atan series.
use super::*;

impl Emitter<'_> {
    fn f<const N: usize>(&mut self, op: Op<N>, args: [Value; N]) -> Value {
        self.calc(op, Ty::F32, args)
    }

    fn add(&mut self, a: Value, b: Value) -> Value {
        self.f(ptx::arithmetic(Arithmetic::Add, Ty::F32), [a, b])
    }

    fn sub(&mut self, a: Value, b: Value) -> Value {
        self.f(ptx::arithmetic(Arithmetic::Sub, Ty::F32), [a, b])
    }

    fn mul(&mut self, a: Value, b: Value) -> Value {
        self.f(ptx::arithmetic(Arithmetic::Mul, Ty::F32), [a, b])
    }

    fn div(&mut self, a: Value, b: Value) -> Value {
        self.f(ptx::arithmetic(Arithmetic::Div, Ty::F32), [a, b])
    }

    fn abs(&mut self, a: Value) -> Value {
        self.f(ptx::ABS_F32, [a])
    }

    fn pred(&mut self, comparison: Comparison, a: Value, b: Value) -> Value {
        self.calc(ptx::compare(comparison, Ty::F32), Ty::Pred, [a, b])
    }

    fn select(&mut self, p: Value, a: Value, b: Value) -> Value {
        self.f(ptx::select(Ty::F32), [a, b, p])
    }

    fn sign(&mut self, magnitude: Value, sign: Value) -> Value {
        // PTX copysign takes the sign first, magnitude second.
        self.f(ptx::COPYSIGN_F32, [sign, magnitude])
    }

    fn negative(&mut self, a: Value) -> Value {
        let bits = self.calc(ptx::mov(Ty::B32), Ty::B32, [a]);
        let bits = self.calc(ptx::AND_B32, Ty::B32, [bits, uint(2147483648)]);
        self.calc(
            ptx::compare(Comparison::Ne, Ty::U32),
            Ty::Pred,
            [bits, uint(0)],
        )
    }

    fn exp(&mut self, a: Value) -> Value {
        let x = self.mul(a, float(std::f32::consts::LOG2_E));
        self.f(ptx::EX2_F32, [x])
    }

    fn log(&mut self, a: Value) -> Value {
        let x = self.f(ptx::LG2_F32, [a]);
        self.mul(x, float(std::f32::consts::LN_2))
    }

    // Stable near zero: series through x^9, selected only for |x| < 1/8.
    fn expm1(&mut self, x: Value) -> Value {
        let mut p = float(1.0 / 362880.0);
        for coefficient in [
            1.0 / 40320.0,
            1.0 / 5040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
        ] {
            p = self.f(ptx::FMA_F32, [p, x, float(coefficient)]);
        }
        let small = self.mul(x, p);
        let exponential = self.exp(x);
        let large = self.sub(exponential, float(1.0));
        let abs = self.abs(x);
        let p = self.pred(Comparison::Lt, abs, float(0.125));
        self.select(p, small, large)
    }

    fn log1p(&mut self, x: Value) -> Value {
        // log(1+x) = 2*(z + z^3/3 + ...), z=x/(2+x).
        let denom = self.add(x, float(2.0));
        let z = self.div(x, denom);
        let z2 = self.mul(z, z);
        let mut p = float(1.0 / 13.0);
        for n in [11, 9, 7, 5, 3, 1] {
            p = self.f(ptx::FMA_F32, [p, z2, float(1.0 / n as f32)]);
        }
        let p = self.mul(p, z);
        let small = self.mul(p, float(2.0));
        let one_plus = self.add(x, float(1.0));
        let large = self.log(one_plus);
        let abs = self.abs(x);
        let p = self.pred(Comparison::Lt, abs, float(0.5));
        let result = self.select(p, small, large);
        let tiny = self.pred(Comparison::Lt, abs, float(1e-8));
        self.select(tiny, x, result)
    }

    fn atan(&mut self, x: Value) -> Value {
        let abs = self.abs(x);
        let reciprocal = self.f(ptx::RCP_F32, [abs]);
        let invert = self.pred(Comparison::Gt, abs, float(1.0));
        let reduced = self.select(invert, reciprocal, abs);
        let angle = self.atan_unit(reduced);
        let inverse = self.sub(float(std::f32::consts::FRAC_PI_2), angle);
        let angle = self.select(invert, inverse, angle);
        self.sign(angle, x)
    }

    // Evaluate atan on [0, 1]. atan2 has already reduced its ratio to this range.
    fn atan_unit(&mut self, reduced: Value) -> Value {
        let numerator = self.sub(reduced, float(1.0));
        let denominator = self.add(reduced, float(1.0));
        let shifted = self.div(numerator, denominator);
        let shift = self.pred(
            Comparison::Gt,
            reduced,
            float(std::f32::consts::SQRT_2 - 1.0),
        );
        let z = self.select(shift, shifted, reduced);
        let z2 = self.mul(z, z);
        // |z| <= tan(pi/8). Alternating series truncation < 3e-11.
        let mut p = float(-1.0 / 23.0);
        for n in (0..11).rev() {
            let coefficient = if n % 2 == 0 { 1.0 } else { -1.0 } / (2 * n + 1) as f32;
            p = self.f(ptx::FMA_F32, [p, z2, float(coefficient)]);
        }
        let small = self.mul(z, p);
        let shifted = self.add(small, float(std::f32::consts::FRAC_PI_4));
        self.select(shift, shifted, small)
    }

    pub(crate) fn atan2(&mut self, y: Value, x: Value) -> Value {
        let ax = self.abs(x);
        let ay = self.abs(y);
        let high = self.pred(Comparison::Gt, ay, ax);
        let lo = self.select(high, ax, ay);
        let hi = self.select(high, ay, ax);
        let ratio = self.div(lo, hi);
        let both_inf = self.pred(Comparison::Eq, lo, float(f32::INFINITY));
        let ratio = self.select(both_inf, float(1.0), ratio);
        let both_zero = self.pred(Comparison::Eq, hi, float(0.0));
        let ratio = self.select(both_zero, float(0.0), ratio);
        let angle = self.atan_unit(ratio);
        let inverted = self.sub(float(std::f32::consts::FRAC_PI_2), angle);
        let angle = self.select(high, inverted, angle);
        let negative_x = self.negative(x);
        let quadrant = self.sub(float(std::f32::consts::PI), angle);
        let angle = self.select(negative_x, quadrant, angle);
        let angle = self.sign(angle, y);
        let nan = self.pred(Comparison::Nan, x, y);

        self.select(nan, float(f32::NAN), angle)
    }

    pub(crate) fn unary_math(&mut self, op: UnaryIntrinsic, x: Value) -> Value {
        use UnaryIntrinsic::*;
        match op {
            Sin => self.f(ptx::SIN_F32, [x]),
            Cos => self.f(ptx::COS_F32, [x]),
            Tan => {
                let sin = self.f(ptx::SIN_F32, [x]);
                let cos = self.f(ptx::COS_F32, [x]);
                self.div(sin, cos)
            }
            Atan => self.atan(x),
            Asin | Acos => {
                let a = self.sub(float(1.0), x);
                let b = self.add(float(1.0), x);
                let radicand = self.mul(a, b);
                let root = self.f(ptx::SQRT_F32, [radicand]);
                if op == Asin {
                    self.atan2(x, root)
                } else {
                    self.atan2(root, x)
                }
            }
            Exp => self.exp(x),
            Log => self.log(x),
            Exp2 => self.f(ptx::EX2_F32, [x]),
            Log2 => self.f(ptx::LG2_F32, [x]),
            Sqrt => self.f(ptx::SQRT_F32, [x]),
            InverseSqrt => {
                let root = self.f(ptx::SQRT_F32, [x]);
                self.f(ptx::RCP_F32, [root])
            }
            Floor => self.f(ptx::convert(Rounding::IntegerDown, Ty::F32, Ty::F32), [x]),
            Ceil => self.f(ptx::convert(Rounding::IntegerUp, Ty::F32, Ty::F32), [x]),
            Sinh | Cosh => {
                let abs = self.abs(x);
                let normal = if op == Sinh {
                    let t = self.expm1(abs);
                    let one_plus = self.add(t, float(1.0));
                    let ratio = self.div(t, one_plus);
                    let sum = self.add(t, ratio);
                    self.mul(sum, float(0.5))
                } else {
                    let e = self.exp(abs);
                    let inv = self.f(ptx::RCP_F32, [e]);
                    let sum = self.add(e, inv);
                    self.mul(sum, float(0.5))
                };
                let large = self.half_exp_large(abs);
                let big = self.pred(Comparison::Gt, abs, float(80.0));
                let value = self.select(big, large, normal);
                if op == Sinh {
                    self.sign(value, x)
                } else {
                    value
                }
            }
            Tanh => {
                let abs = self.abs(x);
                let twice = self.mul(abs, float(-2.0));
                let t = self.expm1(twice);
                let numerator = self.f(ptx::neg(Ty::F32), [t]);
                let denominator = self.add(t, float(2.0));
                let value = self.div(numerator, denominator);
                self.sign(value, x)
            }
            Asinh => {
                let a = self.abs(x);
                let square = self.mul(a, a);
                let radicand = self.add(square, float(1.0));
                let root = self.f(ptx::SQRT_F32, [radicand]);
                let denominator = self.add(root, float(1.0));
                let fraction = self.div(square, denominator);
                let argument = self.add(a, fraction);
                let normal = self.log1p(argument);
                let log = self.log(a);
                let large = self.add(log, float(std::f32::consts::LN_2));
                let big = self.pred(Comparison::Gt, a, float(1.0e18));
                let result = self.select(big, large, normal);
                self.sign(result, x)
            }
            Acosh => {
                let lower = self.sub(x, float(1.0));
                let upper = self.add(x, float(1.0));
                let square = self.mul(lower, upper);
                let root = self.f(ptx::SQRT_F32, [square]);
                let argument = self.add(lower, root);
                let normal = self.log1p(argument);
                let log = self.log(x);
                let large = self.add(log, float(std::f32::consts::LN_2));
                let big = self.pred(Comparison::Gt, x, float(1.0e18));
                let result = self.select(big, large, normal);
                let invalid = self.pred(Comparison::Lt, x, float(1.0));
                self.select(invalid, float(f32::NAN), result)
            }
            Atanh => {
                let a = self.abs(x);
                let numerator = self.mul(a, float(2.0));
                let denominator = self.sub(float(1.0), a);
                let fraction = self.div(numerator, denominator);
                let log = self.log1p(fraction);
                let result = self.mul(log, float(0.5));
                self.sign(result, x)
            }
        }
    }

    // For |x| > 80 the omitted exp(-|x|)/2 is far below f32 precision.
    fn half_exp_large(&mut self, x: Value) -> Value {
        const SHIFT: f64 = 128.0 * std::f64::consts::LN_2;
        const HI: f32 = SHIFT as f32;
        const LO: f32 = (SHIFT - HI as f64) as f32;
        // Keep the exponent near zero at the overflow boundary. Scaling after
        // ex2 avoids rounding a large base-2 exponent up to 128.
        let reduced = self.sub(x, float(HI));
        let reduced = self.sub(reduced, float(LO));
        let fraction = self.exp(reduced);
        let scaled = self.mul(fraction, float(f32::from_bits(0x7f00_0000))); // 2^127
        // Resolve overflow by input so the SFU error cannot change whether
        // the result is finite. This is the last f32 below 129 * ln(2).
        let overflow = self.pred(Comparison::Gt, x, float(f32::from_bits(0x42b2_d4fc)));
        let finite = self.f(
            ptx::arithmetic(Arithmetic::Min, Ty::F32),
            [scaled, float(f32::MAX)],
        );
        self.select(overflow, float(f32::INFINITY), finite)
    }

    pub(crate) fn pow(&mut self, x: Value, y: Value) -> Value {
        if matches!(y, Value::Float(bits) if bits == 2.0f32.to_bits()) {
            return self.mul(x, x);
        }
        let abs = self.abs(x);
        let ay = self.abs(y);
        let log = self.f(ptx::LG2_F32, [abs]);
        let exponent = self.mul(y, log);
        let magnitude = self.f(ptx::EX2_F32, [exponent]);
        let truncated = self.f(ptx::convert(Rounding::IntegerZero, Ty::F32, Ty::F32), [y]);
        let integer = self.pred(Comparison::Eq, y, truncated);
        let small = self.pred(Comparison::Lt, ay, float(16777216.0));
        let bits = self.calc(
            ptx::convert(Rounding::IntegerZero, Ty::U32, Ty::F32),
            Ty::U32,
            [ay],
        );
        let bit = self.calc(ptx::AND_B32, Ty::B32, [bits, uint(1)]);
        let odd = self.calc(
            ptx::compare(Comparison::Ne, Ty::U32),
            Ty::Pred,
            [bit, uint(0)],
        );
        let odd = self.calc(ptx::AND_PRED, Ty::Pred, [small, odd]);
        let negative = self.negative(x);
        let signed = self.calc(ptx::AND_PRED, Ty::Pred, [negative, odd]);
        let negated = self.f(ptx::neg(Ty::F32), [magnitude]);
        let mut result = self.select(signed, negated, magnitude);
        let fractional = self.calc(ptx::NOT_PRED, Ty::Pred, [integer]);
        let negative_finite = self.pred(Comparison::Lt, x, float(0.0));
        let invalid = self.calc(ptx::AND_PRED, Ty::Pred, [negative_finite, fractional]);
        result = self.select(invalid, float(f32::NAN), result);
        // Infinite exponents depend solely on |x| relative to one.
        let y_inf = self.pred(Comparison::Eq, ay, float(f32::INFINITY));
        let greater = self.pred(Comparison::Gt, abs, float(1.0));
        let negative_y = self.pred(Comparison::Lt, y, float(0.0));
        let grow = self.calc(ptx::XOR_PRED, Ty::Pred, [greater, negative_y]);
        let infinite_exponent = self.select(grow, float(f32::INFINITY), float(0.0));
        result = self.select(y_inf, infinite_exponent, result);
        // ±0 and ±Inf bases: sign only survives odd integral exponents.
        let zero = self.pred(Comparison::Eq, abs, float(0.0));
        let infinity = self.pred(Comparison::Eq, abs, float(f32::INFINITY));
        let special = self.calc(ptx::OR_PRED, Ty::Pred, [zero, infinity]);
        let grows = self.calc(ptx::XOR_PRED, Ty::Pred, [infinity, negative_y]);
        let value = self.select(grows, float(f32::INFINITY), float(0.0));
        let negated = self.f(ptx::neg(Ty::F32), [value]);
        let value = self.select(signed, negated, value);
        result = self.select(special, value, result);
        let nan = self.pred(Comparison::Nan, x, y);
        result = self.select(nan, float(f32::NAN), result);
        let abs_one = self.pred(Comparison::Eq, abs, float(1.0));
        let one_inf = self.calc(ptx::AND_PRED, Ty::Pred, [abs_one, y_inf]);
        result = self.select(one_inf, float(1.0), result);
        let x_one = self.pred(Comparison::Eq, x, float(1.0));
        let y_zero = self.pred(Comparison::Eq, y, float(0.0));
        let identity = self.calc(ptx::OR_PRED, Ty::Pred, [x_one, y_zero]);
        self.select(identity, float(1.0), result)
    }
    pub(crate) fn remainder(&mut self, a: Value, b: Value) -> Value {
        // Binary long division avoids overflowing a/b or losing the fractional
        // quotient when its magnitude exceeds f32's integer precision.
        let x = self.abs(a);
        let original = self.abs(b);
        let end = self.label();
        let subnormal = self.label();
        let down = self.label();
        let finish = self.label();
        let result = self.f(ptx::mov(Ty::F32), [float(f32::NAN)]);
        let invalid = self.pred(Comparison::Nan, a, b);
        self.branch(end, Some(invalid), false);
        let invalid = self.pred(Comparison::Eq, x, float(f32::INFINITY));
        self.branch(end, Some(invalid), false);
        let invalid = self.pred(Comparison::Eq, original, float(0.0));
        self.branch(end, Some(invalid), false);
        let small = self.pred(Comparison::Lt, x, original);
        self.branch(finish, Some(small), false);
        let tiny_x = self.pred(Comparison::Lt, x, float(f32::MIN_POSITIVE));
        self.branch(subnormal, Some(tiny_x), false);

        // Scale the divisor directly to x's exponent. Multiplying a subnormal
        // by 2^24 first exposes its normalized significand without rounding.
        let tiny_b = self.pred(Comparison::Lt, original, float(f32::MIN_POSITIVE));
        let scaled = self.mul(original, float(16_777_216.0));
        let normalized = self.select(tiny_b, scaled, original);
        let exponent = self.calc(ptx::AND_B32, Ty::B32, [x, uint(0x7f80_0000)]);
        let significand = self.calc(ptx::AND_B32, Ty::B32, [normalized, uint(0x007f_ffff)]);
        let aligned = self.calc(ptx::OR_B32, Ty::B32, [exponent, significand]);
        let aligned = self.f(ptx::mov(Ty::B32), [aligned]);
        let too_big = self.pred(Comparison::Gt, aligned, x);
        let half = self.mul(aligned, float(0.5));
        let divisor = self.select(too_big, half, aligned);
        self.mark(down);
        let subtract = self.pred(Comparison::Ge, x, divisor);
        let difference = self.sub(x, divisor);
        self.emit(
            ptx::select(Ty::F32),
            x.register(),
            [difference, x, subtract],
        );
        let done = self.pred(Comparison::Lt, x, original);
        self.branch(finish, Some(done), false);
        self.emit(
            ptx::arithmetic(Arithmetic::Mul, Ty::F32),
            divisor.register(),
            [divisor, float(0.5)],
        );
        self.branch(down, None, false);

        self.mark(subnormal);
        // Both operands count units of the least positive subnormal.
        let x_bits = self.calc(ptx::mov(Ty::B32), Ty::U32, [x]);
        let b_bits = self.calc(ptx::mov(Ty::B32), Ty::U32, [original]);
        let remainder = self.calc(
            ptx::arithmetic(Arithmetic::Rem, Ty::U32),
            Ty::U32,
            [x_bits, b_bits],
        );
        self.emit(ptx::mov(Ty::B32), x.register(), [remainder]);
        self.mark(finish);
        let signed = self.sign(x, a);
        self.emit(ptx::mov(Ty::F32), result.register(), [signed]);
        self.mark(end);
        result
    }
}
