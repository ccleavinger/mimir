use super::*;

impl Compiler {
    pub(super) fn binary(
        &mut self,
        id: u32,
        t: ScalarType,
        op: BinaryOp,
        a: u32,
        b: u32,
        input: ScalarType,
    ) -> Result<()> {
        let rt = self.ty(t);
        let f = input.is_float();
        let s = input == ScalarType::I32;

        macro_rules! emit {
            ($method:ident) => {
                build(self.b.$method(rt, Some(id), a, b))?
            };
        }

        match op {
            BinaryOp::Add => {
                if f {
                    emit!(f_add);
                } else {
                    emit!(i_add);
                }
            }
            BinaryOp::Sub => {
                if f {
                    emit!(f_sub);
                } else {
                    emit!(i_sub);
                }
            }
            BinaryOp::Mul => {
                if f {
                    emit!(f_mul);
                } else {
                    emit!(i_mul);
                }
            }
            BinaryOp::Div => {
                if f {
                    emit!(f_div);
                } else if s {
                    emit!(s_div);
                } else {
                    emit!(u_div);
                }
            }
            BinaryOp::Rem => {
                if f {
                    emit!(f_rem);
                } else if s {
                    emit!(s_rem);
                } else {
                    emit!(u_mod);
                }
            }
            BinaryOp::Eq => {
                if f {
                    emit!(f_ord_equal);
                } else if input == ScalarType::Bool {
                    emit!(logical_equal);
                } else {
                    emit!(i_equal);
                }
            }
            BinaryOp::Ne => {
                if f {
                    emit!(f_unord_not_equal);
                } else if input == ScalarType::Bool {
                    emit!(logical_not_equal);
                } else {
                    emit!(i_not_equal);
                }
            }
            BinaryOp::Lt => {
                if f {
                    emit!(f_ord_less_than);
                } else if s {
                    emit!(s_less_than);
                } else {
                    emit!(u_less_than);
                }
            }
            BinaryOp::Le => {
                if f {
                    emit!(f_ord_less_than_equal);
                } else if s {
                    emit!(s_less_than_equal);
                } else {
                    emit!(u_less_than_equal);
                }
            }
            BinaryOp::Gt => {
                if f {
                    emit!(f_ord_greater_than);
                } else if s {
                    emit!(s_greater_than);
                } else {
                    emit!(u_greater_than);
                }
            }
            BinaryOp::Ge => {
                if f {
                    emit!(f_ord_greater_than_equal);
                } else if s {
                    emit!(s_greater_than_equal);
                } else {
                    emit!(u_greater_than_equal);
                }
            }
            BinaryOp::And => {
                emit!(logical_and);
            }
            BinaryOp::Or => {
                emit!(logical_or);
            }
        }

        Ok(())
    }
}

impl Compiler {
    pub(super) fn instruction(&mut self, i: &Instruction) -> Result<()> {
        if !self.matrices.tiles.is_empty() && self.matrix_instruction(i)? {
            return Ok(());
        }

        match i {
            Instruction::MatStore { .. } => {
                return Err(CompileError("matrix tiles must be lowered".into()));
            }
            Instruction::RequireCudaMma | Instruction::RequireCudaWmma => {
                return Err(CompileError(
                    "explicit CUDA MMA requires the CUDA backend".into(),
                ));
            }
            Instruction::RequireCapability { .. } => {
                return Err(CompileError("unpruned witness requirement".into()));
            }
            Instruction::CopyElement {
                source,
                source_index,
                destination,
                destination_index,
            } => self.copy_element(*source, *source_index, *destination, *destination_index)?,
            Instruction::TileStore { .. } | Instruction::TileCopy { .. } => {
                return Err(CompileError("tile store was not lowered".into()));
            }
            Instruction::Value { result, op } => {
                let (id, t) = self.values[result];
                let Type::Scalar(t) = t else {
                    if let ValueOp::Copy(source) = op {
                        let source = self.operand(*source);
                        self.values.insert(*result, source);
                        return Ok(());
                    }
                    return Err(CompileError("unsupported buffer-valued operation".into()));
                };
                let original = id;
                if let ValueOp::Cast {
                    value: Operand::Literal(Literal::F32(bits)),
                    to,
                } = op
                {
                    if to.is_low_precision() {
                        let value = f32::from_bits(*bits);
                        let rounded = if *to == ScalarType::F16 {
                            mimir_ir::float::f16_to_f32(mimir_ir::float::f32_to_f16(value))
                        } else {
                            mimir_ir::float::bf16_to_f32(mimir_ir::float::f32_to_bf16(value))
                        };
                        let constant = self.literal(Literal::f32(rounded));
                        build(self.b.copy_object(
                            self.ty(ScalarType::F32),
                            Some(original),
                            constant,
                        ))?;
                        return Ok(());
                    }
                }
                if let ValueOp::Cast { value, to } = op {
                    let (source, from) = self.operand(*value);

                    if from == Type::Scalar(*to) {
                        build(self.b.copy_object(self.ty(t), Some(original), source))?;
                        return Ok(());
                    }
                    if *to == ScalarType::F16 && self.options.low_precision.native_f16 {
                        if let Type::Scalar(from) = from {
                            if from.is_integer() {
                                self.native_integer_cast(original, source, from)?;
                                return Ok(());
                            }
                        }
                    }
                }

                if let ValueOp::Unary {
                    op: UnaryOp::Neg,
                    value,
                } = op
                {
                    if t == ScalarType::F16 && self.options.low_precision.native_f16 {
                        let value = self.operand(*value).0;
                        self.native_neg(original, value)?;
                        return Ok(());
                    }
                }

                if self.native_intrinsic(original, t, op)? {
                    return Ok(());
                }

                let needs_rounding = t.is_low_precision()
                    && !matches!(
                        op,
                        ValueOp::Copy(_)
                            | ValueOp::Load { .. }
                            | ValueOp::Unary { .. }
                            | ValueOp::SubgroupShuffle { .. }
                    );

                let id = if needs_rounding { self.b.id() } else { id };
                let rt = self.ty(t);

                match op {
                    ValueOp::MatFill { .. }
                    | ValueOp::MatLoad { .. }
                    | ValueOp::MatMulAdd { .. }
                    | ValueOp::MemTile { .. }
                    | ValueOp::TileSlice { .. }
                    | ValueOp::TileTranspose { .. }
                    | ValueOp::TileLoad { .. } => {
                        return Err(CompileError("memory views were not lowered".into()));
                    }
                    ValueOp::SubgroupShuffle { value, index } => {
                        let scope = self.literal(Literal::U32(Scope::Subgroup as u32));
                        let value = self.operand(*value).0;
                        let index = self.operand(*index).0;

                        build(
                            self.b
                                .group_non_uniform_shuffle(rt, Some(id), scope, value, index),
                        )?;
                    }
                    ValueOp::Copy(a) => {
                        let (a, _) = self.operand(*a);

                        build(self.b.copy_object(rt, Some(id), a))?;
                    }
                    ValueOp::Binary { op, lhs, rhs } => {
                        let (a, at) = self.operand(*lhs);
                        let (b, _) = self.operand(*rhs);

                        let Type::Scalar(input) = at else {
                            unreachable!()
                        };

                        if self.options.low_precision.native_binary(input, *op) {
                            self.native_binary(original, *op, a, b)?;
                            return Ok(());
                        }

                        self.binary(id, t, *op, a, b, input)?;
                    }
                    ValueOp::Unary { op, value } => {
                        let (a, _) = self.operand(*value);

                        match op {
                            UnaryOp::Not => {
                                build(self.b.logical_not(rt, Some(id), a))?;
                            }
                            UnaryOp::Neg => {
                                if t.is_float() {
                                    build(self.b.f_negate(rt, Some(id), a))?;
                                } else {
                                    build(self.b.s_negate(rt, Some(id), a))?;
                                }
                            }
                        }
                    }
                    ValueOp::Load { buffer, index } => {
                        self.load(id, rt, *buffer, *index)?;
                    }
                    ValueOp::Cast { value, to } => {
                        let (a, from) = self.operand(*value);
                        let Type::Scalar(from) = from else {
                            unreachable!()
                        };

                        if from == *to || (from.is_float() && to.is_float()) {
                            build(self.b.copy_object(rt, Some(id), a))?;
                        } else if from.is_float() {
                            if *to == ScalarType::I32 {
                                build(self.b.convert_f_to_s(rt, Some(id), a))?;
                            } else {
                                build(self.b.convert_f_to_u(rt, Some(id), a))?;
                            }
                        } else if to.is_low_precision() && from.is_integer() {
                            let value = self.integer_float_odd(a, from)?;
                            build(self.b.copy_object(rt, Some(id), value))?;
                        } else if to.is_float() {
                            if from == ScalarType::I32 {
                                build(self.b.convert_s_to_f(rt, Some(id), a))?;
                            } else {
                                build(self.b.convert_u_to_f(rt, Some(id), a))?;
                            }
                        } else {
                            build(self.b.bitcast(rt, Some(id), a))?;
                        }
                    }
                    ValueOp::Builtin { builtin, axis } => {
                        if *builtin == Builtin::SubgroupLocalId {
                            build(self.b.load(rt, Some(id), self.builtins[&4], None, []))?;
                            return Ok(());
                        }

                        if *builtin == Builtin::WorkgroupSize {
                            let axis = match axis {
                                Axis::X => 0,
                                Axis::Y => 1,
                                Axis::Z => 2,
                            };
                            let value = self.literal(Literal::U32(self.workgroup[axis]));
                            build(self.b.copy_object(rt, Some(id), value))?;
                            return Ok(());
                        }

                        let k = match builtin {
                            Builtin::GlobalId => 0,
                            Builtin::WorkgroupId => 1,
                            Builtin::LocalId => 2,
                            Builtin::WorkgroupSize => 3,
                            Builtin::SubgroupLocalId => 4,
                        };

                        let vec = self.b.type_vector(self.ty(ScalarType::U32), 3);
                        let v = build(self.b.load(vec, None, self.builtins[&k], None, []))?;
                        let axis = match axis {
                            Axis::X => 0,
                            Axis::Y => 1,
                            Axis::Z => 2,
                        };

                        build(self.b.composite_extract(rt, Some(id), v, [axis]))?;
                    }
                    ValueOp::UnaryIntrinsic { op, value } => {
                        let (a, _) = self.operand(*value);

                        let code = match op {
                            UnaryIntrinsic::Sin => GlslStd450Op::Sin as u32,
                            UnaryIntrinsic::Cos => GlslStd450Op::Cos as u32,
                            UnaryIntrinsic::Tan => GlslStd450Op::Tan as u32,
                            UnaryIntrinsic::Asin => GlslStd450Op::Asin as u32,
                            UnaryIntrinsic::Acos => GlslStd450Op::Acos as u32,
                            UnaryIntrinsic::Atan => GlslStd450Op::Atan as u32,
                            UnaryIntrinsic::Sinh => GlslStd450Op::Sinh as u32,
                            UnaryIntrinsic::Cosh => GlslStd450Op::Cosh as u32,
                            UnaryIntrinsic::Tanh => GlslStd450Op::Tanh as u32,
                            UnaryIntrinsic::Asinh => GlslStd450Op::Asinh as u32,
                            UnaryIntrinsic::Acosh => GlslStd450Op::Acosh as u32,
                            UnaryIntrinsic::Atanh => GlslStd450Op::Atanh as u32,
                            UnaryIntrinsic::Exp => GlslStd450Op::Exp as u32,
                            UnaryIntrinsic::Log => GlslStd450Op::Log as u32,
                            UnaryIntrinsic::Exp2 => GlslStd450Op::Exp2 as u32,
                            UnaryIntrinsic::Log2 => GlslStd450Op::Log2 as u32,
                            UnaryIntrinsic::Sqrt => GlslStd450Op::Sqrt as u32,
                            UnaryIntrinsic::InverseSqrt => GlslStd450Op::InverseSqrt as u32,
                            UnaryIntrinsic::Floor => GlslStd450Op::Floor as u32,
                            UnaryIntrinsic::Ceil => GlslStd450Op::Ceil as u32,
                        };

                        build(self.b.ext_inst(
                            rt,
                            Some(id),
                            self.ext,
                            code,
                            [rspirv::dr::Operand::IdRef(a)],
                        ))?;
                    }
                    ValueOp::BinaryIntrinsic { op, args } => {
                        let (a, _) = self.operand(args[0]);
                        let (b, _) = self.operand(args[1]);

                        let code = match op {
                            BinaryIntrinsic::Atan2 => GlslStd450Op::Atan2,
                            BinaryIntrinsic::Pow => GlslStd450Op::Pow,
                            BinaryIntrinsic::Min => match t {
                                t if t.is_float() => GlslStd450Op::FMin,
                                ScalarType::I32 => GlslStd450Op::SMin,
                                _ => GlslStd450Op::UMin,
                            },
                            BinaryIntrinsic::Max => match t {
                                t if t.is_float() => GlslStd450Op::FMax,
                                ScalarType::I32 => GlslStd450Op::SMax,
                                _ => GlslStd450Op::UMax,
                            },
                        };

                        build(self.b.ext_inst(
                            rt,
                            Some(id),
                            self.ext,
                            code as u32,
                            [rspirv::dr::Operand::IdRef(a), rspirv::dr::Operand::IdRef(b)],
                        ))?;
                    }
                    ValueOp::TernaryIntrinsic { op, args } => {
                        let mut operands = vec![];
                        for a in args {
                            operands.push(rspirv::dr::Operand::IdRef(self.operand(*a).0));
                        }

                        let code = match op {
                            TernaryIntrinsic::Mix => GlslStd450Op::FMix,
                            TernaryIntrinsic::Fma => GlslStd450Op::Fma,
                            TernaryIntrinsic::Clamp => match t {
                                t if t.is_float() => GlslStd450Op::FClamp,
                                ScalarType::I32 => GlslStd450Op::SClamp,
                                _ => GlslStd450Op::UClamp,
                            },
                        };

                        build(
                            self.b
                                .ext_inst(rt, Some(id), self.ext, code as u32, operands),
                        )?;
                    }
                }

                if needs_rounding {
                    let encoded = self.encode_low(id, t)?;
                    let decoded = self.decode_low(encoded, t)?;

                    build(self.b.copy_object(rt, Some(original), decoded))?;
                }
            }
            Instruction::Store {
                buffer,
                index,
                value,
            } => {
                self.store(*buffer, *index, *value)?;
            }
            Instruction::Barrier => self.barrier()?,
            Instruction::Call { .. } => {
                return Err(CompileError(
                    "device calls require function code generation".into(),
                ));
            }
        }
        Ok(())
    }
}
