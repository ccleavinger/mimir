//! Integer-only binary16 conversion. GLSL half unpack may flush subnormals,
//! so it is insufficient for the portable storage/conversion contract.

use mimir_ir::flat::{Literal, ScalarType};
use rspirv::spirv::GlslStd450Op;

use crate::{Compiler, Result, build};

impl Compiler {
    /// Build an exact or round-to-odd f32 intermediate for integer conversion.
    /// Rounding that intermediate to a narrower format avoids double rounding.
    pub(super) fn integer_float_odd(&mut self, value: u32, from: ScalarType) -> Result<u32> {
        let u = self.ty(ScalarType::U32);
        let boolean = self.ty(ScalarType::Bool);

        macro_rules! op {
            ($method:ident, $a:expr, $b:expr) => {
                build(self.b.$method(u, None, $a, $b))?
            };
        }

        let zero = self.literal(Literal::U32(0));
        let one = self.literal(Literal::U32(1));
        let c23 = self.literal(Literal::U32(23));

        let bits = build(self.b.bitcast(u, None, value))?;
        let (magnitude, sign) = if from == ScalarType::I32 {
            let signed_zero = self.literal(Literal::I32(0));
            let negative = build(self.b.s_less_than(boolean, None, value, signed_zero))?;
            let negated = op!(i_sub, zero, bits);
            let magnitude = build(self.b.select(u, None, negative, negated, bits))?;
            let sign = self.literal(Literal::U32(0x80000000));
            let sign = build(self.b.select(u, None, negative, sign, zero))?;
            (magnitude, sign)
        } else {
            (bits, zero)
        };

        let is_zero = build(self.b.i_equal(boolean, None, magnitude, zero))?;

        let msb = build(self.b.ext_inst(
            u,
            None,
            self.ext,
            GlslStd450Op::FindUMsb as u32,
            [rspirv::dr::Operand::IdRef(magnitude)],
        ))?;

        let msb = build(self.b.select(u, None, is_zero, zero, msb))?;

        let large = build(self.b.u_greater_than(boolean, None, msb, c23))?;

        let right = op!(i_sub, msb, c23);
        let right = build(self.b.select(u, None, large, right, zero))?;

        let left = op!(i_sub, c23, msb);
        let left = build(self.b.select(u, None, large, zero, left))?;

        let upper = op!(shift_right_logical, magnitude, right);
        let unit = op!(shift_left_logical, one, right);
        let mask = op!(i_sub, unit, one);
        let remainder = op!(bitwise_and, magnitude, mask);
        let inexact = build(self.b.i_not_equal(boolean, None, remainder, zero))?;

        let odd = op!(bitwise_or, upper, one);
        let upper = build(self.b.select(u, None, inexact, odd, upper))?;

        let lower = op!(shift_left_logical, magnitude, left);
        let mantissa = build(self.b.select(u, None, large, upper, lower))?;

        let fraction_mask = self.literal(Literal::U32(0x7fffff));
        let fraction = op!(bitwise_and, mantissa, fraction_mask);
        let bias = self.literal(Literal::U32(127));
        let exponent = op!(i_add, msb, bias);
        let exponent = op!(shift_left_logical, exponent, c23);
        let bits = op!(bitwise_or, exponent, fraction);
        let bits = op!(bitwise_or, bits, sign);
        let bits = build(self.b.select(u, None, is_zero, zero, bits))?;

        build(self.b.bitcast(self.ty(ScalarType::F32), None, bits))
    }

    pub(super) fn encode_half(&mut self, value: u32) -> Result<u32> {
        let u = self.ty(ScalarType::U32);
        let boolean = self.ty(ScalarType::Bool);

        macro_rules! op {
            ($method:ident, $a:expr, $b:expr) => {
                build(self.b.$method(u, None, $a, $b))?
            };
        }

        macro_rules! cmp {
            ($method:ident, $a:expr, $b:expr) => {
                build(self.b.$method(boolean, None, $a, $b))?
            };
        }

        let zero = self.literal(Literal::U32(0));
        let one = self.literal(Literal::U32(1));
        let c13 = self.literal(Literal::U32(13));
        let c16 = self.literal(Literal::U32(16));
        let c23 = self.literal(Literal::U32(23));
        let c24 = self.literal(Literal::U32(24));

        let bits = build(self.b.bitcast(u, None, value))?;
        let sign_mask = self.literal(Literal::U32(0x8000));
        let sign_bits = op!(shift_right_logical, bits, c16);
        let sign = op!(bitwise_and, sign_bits, sign_mask);
        let magnitude_mask = self.literal(Literal::U32(0x7fffffff));
        let magnitude = op!(bitwise_and, bits, magnitude_mask);
        let exponent = op!(shift_right_logical, magnitude, c23);

        // Round normals using the retained mantissa's low bit as the tie breaker.
        let top = op!(shift_right_logical, magnitude, c13);
        let odd = op!(bitwise_and, top, one);
        let bias = self.literal(Literal::U32(4095));
        let bias = op!(i_add, bias, odd);
        let rounded = op!(i_add, magnitude, bias);
        let rounded = op!(shift_right_logical, rounded, c13);
        let exponent_bias = self.literal(Literal::U32(112 << 10));
        let normal = op!(i_sub, rounded, exponent_bias);

        // Subnormals round the hidden bit along with the fraction.
        let fraction_mask = self.literal(Literal::U32(0x7fffff));
        let fraction = op!(bitwise_and, magnitude, fraction_mask);
        let hidden_bit = self.literal(Literal::U32(0x800000));
        let mantissa = op!(bitwise_or, fraction, hidden_bit);
        let c126 = self.literal(Literal::U32(126));
        let shift = op!(i_sub, c126, exponent);
        let shift = build(self.b.ext_inst(
            u,
            None,
            self.ext,
            GlslStd450Op::UClamp as u32,
            [
                rspirv::dr::Operand::IdRef(shift),
                rspirv::dr::Operand::IdRef(one),
                rspirv::dr::Operand::IdRef(c24),
            ],
        ))?;

        let truncated = op!(shift_right_logical, mantissa, shift);
        let unit = op!(shift_left_logical, one, shift);
        let mask = op!(i_sub, unit, one);
        let remainder = op!(bitwise_and, mantissa, mask);
        let halfway = op!(shift_right_logical, unit, one);
        let above = cmp!(u_greater_than, remainder, halfway);
        let tied = cmp!(i_equal, remainder, halfway);
        let odd = op!(bitwise_and, truncated, one);
        let odd = cmp!(i_not_equal, odd, zero);
        let tie_up = build(self.b.logical_and(boolean, None, tied, odd))?;
        let up = build(self.b.logical_or(boolean, None, above, tie_up))?;
        let increment = build(self.b.select(u, None, up, one, zero))?;
        let subnormal = op!(i_add, truncated, increment);
        let min_subnormal_exp = self.literal(Literal::U32(102));
        let too_small = cmp!(u_less_than, exponent, min_subnormal_exp);
        let subnormal = build(self.b.select(u, None, too_small, zero, subnormal))?;
        let min_normal_exp = self.literal(Literal::U32(113));
        let small = cmp!(u_less_than, exponent, min_normal_exp);
        let result = build(self.b.select(u, None, small, subnormal, normal))?;
        let overflow_threshold = self.literal(Literal::U32(0x477ff000));
        let overflow = cmp!(u_greater_than_equal, magnitude, overflow_threshold);
        let infinity = self.literal(Literal::U32(0x7c00));
        let result = build(self.b.select(u, None, overflow, infinity, result))?;
        let f32_infinity = self.literal(Literal::U32(0x7f800000));
        let nan = cmp!(u_greater_than, magnitude, f32_infinity);
        let quiet_nan = self.literal(Literal::U32(0x7e00));
        let result = build(self.b.select(u, None, nan, quiet_nan, result))?;

        Ok(op!(bitwise_or, result, sign))
    }

    pub(super) fn decode_half(&mut self, value: u32) -> Result<u32> {
        let u = self.ty(ScalarType::U32);
        let boolean = self.ty(ScalarType::Bool);

        macro_rules! op {
            ($method:ident, $a:expr, $b:expr) => {
                build(self.b.$method(u, None, $a, $b))?
            };
        }

        let zero = self.literal(Literal::U32(0));
        let c10 = self.literal(Literal::U32(10));
        let c13 = self.literal(Literal::U32(13));
        let c16 = self.literal(Literal::U32(16));
        let c23 = self.literal(Literal::U32(23));
        let c31 = self.literal(Literal::U32(31));
        let sign_mask = self.literal(Literal::U32(0x8000));

        let sign = op!(bitwise_and, value, sign_mask);
        let sign = op!(shift_left_logical, sign, c16);
        let exponent = op!(shift_right_logical, value, c10);
        let exponent = op!(bitwise_and, exponent, c31);
        let fraction_mask = self.literal(Literal::U32(1023));
        let fraction = op!(bitwise_and, value, fraction_mask);
        let shifted_fraction = op!(shift_left_logical, fraction, c13);
        let bias = self.literal(Literal::U32(112));
        let normal_exp = op!(i_add, exponent, bias);
        let normal_exp = op!(shift_left_logical, normal_exp, c23);
        let normal = op!(bitwise_or, normal_exp, shifted_fraction);
        let special = build(self.b.i_equal(boolean, None, exponent, c31))?;
        let infinity = self.literal(Literal::U32(0x7f800000));
        let exceptional = op!(bitwise_or, infinity, shifted_fraction);
        let normal = build(self.b.select(u, None, special, exceptional, normal))?;
        let is_zero = build(self.b.i_equal(boolean, None, fraction, zero))?;
        let msb = build(self.b.ext_inst(
            u,
            None,
            self.ext,
            GlslStd450Op::FindUMsb as u32,
            [rspirv::dr::Operand::IdRef(fraction)],
        ))?;
        let msb = build(self.b.select(u, None, is_zero, zero, msb))?;
        let sub_bias = self.literal(Literal::U32(103));
        let sub_exp = op!(i_add, msb, sub_bias);
        let sub_exp = op!(shift_left_logical, sub_exp, c23);
        let shift = op!(i_sub, c23, msb);
        let sub_fraction = op!(shift_left_logical, fraction, shift);
        let f32_fraction_mask = self.literal(Literal::U32(0x7fffff));
        let sub_fraction = op!(bitwise_and, sub_fraction, f32_fraction_mask);
        let subnormal = op!(bitwise_or, sub_exp, sub_fraction);
        let subnormal = build(self.b.select(u, None, is_zero, zero, subnormal))?;
        let small = build(self.b.i_equal(boolean, None, exponent, zero))?;
        let result = build(self.b.select(u, None, small, subnormal, normal))?;
        let bits = op!(bitwise_or, result, sign);

        build(self.b.bitcast(self.ty(ScalarType::F32), None, bits))
    }
}

impl Compiler {
    pub(super) fn encode_low(&mut self, value: u32, t: ScalarType) -> Result<u32> {
        if t == ScalarType::F16 && self.options.low_precision.native_f16 {
            return self.native_encode_bits(value, t);
        }

        let u = self.ty(ScalarType::U32);
        if t == ScalarType::F16 {
            return self.encode_half(value);
        }

        let bits = build(self.b.bitcast(u, None, value))?;
        let sixteen = self.literal(Literal::U32(16));
        let top = build(self.b.shift_right_logical(u, None, bits, sixteen))?;
        let one = self.literal(Literal::U32(1));
        let odd = build(self.b.bitwise_and(u, None, top, one))?;
        let bias = self.literal(Literal::U32(0x7fff));
        let bias = build(self.b.i_add(u, None, odd, bias))?;
        let rounded = build(self.b.i_add(u, None, bits, bias))?;
        let rounded = build(self.b.shift_right_logical(u, None, rounded, sixteen))?;
        let mask = self.literal(Literal::U32(0x7fffffff));
        let magnitude = build(self.b.bitwise_and(u, None, bits, mask))?;
        let infinity = self.literal(Literal::U32(0x7f800000));
        let nan =
            build(
                self.b
                    .u_greater_than(self.ty(ScalarType::Bool), None, magnitude, infinity),
            )?;
        let quiet = self.literal(Literal::U32(64));
        let quiet = build(self.b.bitwise_or(u, None, top, quiet))?;

        build(self.b.select(u, None, nan, quiet, rounded))
    }

    pub(super) fn decode_low(&mut self, value: u32, t: ScalarType) -> Result<u32> {
        if self.options.low_precision.native_format(t) {
            return self.native_decode_bits(value, t);
        }
        let f = self.ty(ScalarType::F32);
        if t == ScalarType::F16 {
            return self.decode_half(value);
        }
        let sixteen = self.literal(Literal::U32(16));
        let bits =
            build(
                self.b
                    .shift_left_logical(self.ty(ScalarType::U32), None, value, sixteen),
            )?;
        build(self.b.bitcast(f, None, bits))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use rspirv::{
        dr::Builder,
        spirv::{FunctionControl, Op},
    };

    use crate::CompileOptions;

    use super::*;
    struct Program {
        constants: Vec<u32>,
        code: Vec<rspirv::dr::Instruction>,
        input: u32,
        result: u32,
    }

    impl Program {
        fn new(format: ScalarType, encode: bool) -> Self {
            Self::new_input(format, encode, None)
        }

        fn new_input(format: ScalarType, encode: bool, integer: Option<ScalarType>) -> Self {
            let mut b = Builder::new();
            let scalar = BTreeMap::from([
                (0, b.type_bool()),
                (1, b.type_int(32, 1)),
                (2, b.type_int(32, 0)),
                (3, b.type_float(32, None)),
            ]);

            let ext = b.ext_inst_import("GLSL.std.450");
            let mut c = Compiler {
                b,
                scalar,
                params: BTreeMap::new(),
                values: BTreeMap::new(),
                storage: BTreeMap::new(),
                constants: BTreeMap::new(),
                labels: BTreeMap::new(),
                builtins: BTreeMap::new(),
                workgroup: [1; 3],
                ext,
                options: CompileOptions::default(),
                matrices: Default::default(),
                matrix_types: vec![],
            };

            let u = c.ty(ScalarType::U32);
            let ft = c.b.type_function(u, [u]);

            c.b.begin_function(u, None, FunctionControl::NONE, ft)
                .unwrap();

            let input = c.b.function_parameter(u).unwrap();
            c.b.begin_block(None).unwrap();

            let result = if encode {
                let value = if let Some(from) = integer {
                    let input = c.b.bitcast(c.ty(from), None, input).unwrap();
                    c.integer_float_odd(input, from).unwrap()
                } else {
                    c.b.bitcast(c.ty(ScalarType::F32), None, input).unwrap()
                };
                c.encode_low(value, format).unwrap()
            } else {
                let value = c.decode_low(input, format).unwrap();
                c.b.bitcast(u, None, value).unwrap()
            };
            c.b.ret_value(result).unwrap();
            c.b.end_function().unwrap();

            let module = c.b.module();
            let mut constants = vec![0; module.header.as_ref().unwrap().bound as usize];

            for instruction in &module.types_global_values {
                if instruction.class.opcode == Op::Constant {
                    constants[instruction.result_id.unwrap() as usize] =
                        instruction.operands[0].unwrap_literal_bit32();
                }
            }

            Self {
                constants,
                code: module.functions[0].blocks[0].instructions.clone(),
                input,
                result,
            }
        }

        /// Execute the emitted scalar integer instructions, independently of
        /// the converter's Rust control flow and without a GPU/driver.
        fn run(&self, input: u32) -> u32 {
            let mut values = self.constants.clone();
            values[self.input as usize] = input;

            for inst in &self.code {
                let Some(id) = inst.result_id else {
                    continue;
                };

                let arg = |i: usize| values[inst.operands[i].unwrap_id_ref() as usize];
                let value = match inst.class.opcode {
                    Op::Bitcast | Op::CopyObject => arg(0),
                    Op::IAdd => arg(0).wrapping_add(arg(1)),
                    Op::ISub => arg(0).wrapping_sub(arg(1)),
                    Op::ShiftRightLogical => {
                        assert!(arg(1) < 32);
                        arg(0) >> arg(1)
                    }
                    Op::ShiftLeftLogical => {
                        assert!(arg(1) < 32);
                        arg(0) << arg(1)
                    }
                    Op::BitwiseAnd => arg(0) & arg(1),
                    Op::BitwiseOr => arg(0) | arg(1),
                    Op::IEqual => u32::from(arg(0) == arg(1)),
                    Op::INotEqual => u32::from(arg(0) != arg(1)),
                    Op::SLessThan => u32::from((arg(0) as i32) < (arg(1) as i32)),
                    Op::ULessThan => u32::from(arg(0) < arg(1)),
                    Op::UGreaterThan => u32::from(arg(0) > arg(1)),
                    Op::UGreaterThanEqual => u32::from(arg(0) >= arg(1)),
                    Op::LogicalAnd => u32::from(arg(0) != 0 && arg(1) != 0),
                    Op::LogicalOr => u32::from(arg(0) != 0 || arg(1) != 0),
                    Op::Select => {
                        if arg(0) != 0 {
                            arg(1)
                        } else {
                            arg(2)
                        }
                    }
                    Op::ExtInst => match inst.operands[1].unwrap_literal_ext_inst_integer() {
                        x if x == GlslStd450Op::UClamp as u32 => arg(2).clamp(arg(3), arg(4)),
                        x if x == GlslStd450Op::FindUMsb as u32 => {
                            31u32.wrapping_sub(arg(2).leading_zeros())
                        }
                        other => panic!("unexpected extended instruction {other}"),
                    },
                    other => panic!("unexpected instruction {other:?}"),
                };
                values[id as usize] = value;
            }

            values[self.result as usize]
        }
    }

    #[test]
    fn emitted_decoders_preserve_every_encoding_including_subnormals() {
        for (format, decode) in [
            (
                ScalarType::F16,
                mimir_ir::float::f16_to_f32 as fn(u16) -> f32,
            ),
            (
                ScalarType::BF16,
                mimir_ir::float::bf16_to_f32 as fn(u16) -> f32,
            ),
        ] {
            let program = Program::new(format, false);
            for bits in 0..=u16::MAX {
                assert_eq!(
                    program.run(bits as u32),
                    decode(bits).to_bits(),
                    "{format:?} {bits:04x}"
                );
            }
        }
    }

    #[test]
    fn emitted_encoders_match_reference_at_all_rounding_boundaries() {
        for (format, limit, decode, encode) in [
            (
                ScalarType::F16,
                0x7bffu16,
                mimir_ir::float::f16_to_f32 as fn(u16) -> f32,
                mimir_ir::float::f32_to_f16 as fn(f32) -> u16,
            ),
            (
                ScalarType::BF16,
                0x7f7fu16,
                mimir_ir::float::bf16_to_f32 as fn(u16) -> f32,
                mimir_ir::float::f32_to_bf16 as fn(f32) -> u16,
            ),
        ] {
            let program = Program::new(format, true);
            for low in 0..limit {
                let mid = ((decode(low) as f64 + decode(low + 1) as f64) * 0.5) as f32;

                for bits in [mid.to_bits() - 1, mid.to_bits(), mid.to_bits() + 1] {
                    for bits in [bits, bits | 0x80000000] {
                        assert_eq!(
                            program.run(bits),
                            encode(f32::from_bits(bits)) as u32,
                            "{format:?} {bits:08x}"
                        );
                    }
                }
            }

            for bits in [
                0, 0x80000000, 0x7f800000, 0xff800000, 0x477ff000, 0x7f7fffff,
            ] {
                assert_eq!(program.run(bits), encode(f32::from_bits(bits)) as u32);
            }

            for bits in [0x7f800001, 0x7fffffff, 0xff800001] {
                assert!(decode(program.run(bits) as u16).is_nan());
            }
        }
    }

    #[test]
    fn integer_to_bf16_avoids_double_rounding() {
        let unsigned = Program::new_input(ScalarType::BF16, true, Some(ScalarType::U32));
        let signed = Program::new_input(ScalarType::BF16, true, Some(ScalarType::I32));

        for exponent in 24..=31u16 {
            for fraction in 0..128u16 {
                let lower = ((exponent + 127) << 7) | fraction;
                let a = mimir_ir::float::bf16_to_f32(lower) as f64;
                let b = mimir_ir::float::bf16_to_f32(lower + 1) as f64;
                let midpoint = ((a + b) * 0.5) as u32;

                for (value, expected) in [
                    (midpoint - 1, lower),
                    (midpoint, lower + (lower & 1)),
                    (midpoint + 1, lower + 1),
                ] {
                    assert_eq!(unsigned.run(value), expected as u32, "{value}");
                    if value <= i32::MAX as u32 {
                        assert_eq!(signed.run(value), expected as u32);
                        assert_eq!(
                            signed.run((-(value as i32)) as u32),
                            (expected | 0x8000) as u32
                        );
                    }
                }
            }
        }

        assert_eq!(unsigned.run(0), 0);
        assert_eq!(unsigned.run(u32::MAX), 0x4f80);
        assert_eq!(signed.run(i32::MIN as u32), 0xcf00);
    }
}
