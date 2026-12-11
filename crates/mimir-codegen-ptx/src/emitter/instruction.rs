//! Lowering flat IR operations that use scalar PTX registers.

use super::*;

impl Emitter<'_> {
    pub(super) fn instruction(&mut self, instruction: &Instruction, block: BlockId, index: usize) {
        match instruction {
            Instruction::RequireCudaMma | Instruction::RequireCudaWmma => {
                unreachable!("explicit MMA was checked before emission")
            }
            Instruction::MatStore { .. } => unreachable!("matrix tiles must be lowered"),
            Instruction::RequireCapability { .. } => unreachable!("unpruned witness requirement"),
            Instruction::TileStore { .. } | Instruction::TileCopy { .. } => {
                unreachable!("tile operation was not lowered")
            }
            Instruction::CopyElement {
                source,
                source_index,
                destination,
                destination_index,
            } => {
                let (src, element) = self.address(*source, *source_index);
                let (dst, _) = self.address(*destination, *destination_index);
                let bits = if element.is_low_precision() {
                    Ty::B16
                } else {
                    Ty::B32
                };
                let value = self.load_value(bits, src, bits);
                self.store(bits, dst, value);
            }
            Instruction::Barrier => self.push(Statement::Barrier),
            Instruction::Value { result, op } => {
                let dest = self.value_register(*result);
                match op {
                    ValueOp::MatFill { .. }
                    | ValueOp::MatLoad { .. }
                    | ValueOp::MatMulAdd { .. }
                    | ValueOp::MemTile { .. }
                    | ValueOp::TileSlice { .. }
                    | ValueOp::TileTranspose { .. }
                    | ValueOp::TileLoad { .. } => unreachable!("memory views were not lowered"),
                    ValueOp::SubgroupShuffle { value, index } => {
                        let (source, _) = self.operand(*value);
                        let (lane, _) = self.operand(*index);
                        self.emit(
                            ptx::SHUFFLE_INDEX,
                            dest,
                            [source, lane, uint(31), uint(u32::MAX)],
                        );
                    }
                    ValueOp::Copy(src) => self.copy(dest, *src),
                    ValueOp::Binary { op, lhs, rhs } => self.binary(dest, *op, *lhs, *rhs),
                    ValueOp::Unary { op, value } => {
                        let (src, _) = self.operand(*value);
                        let code = match op {
                            UnaryOp::Not => ptx::NOT_PRED,
                            UnaryOp::Neg => ptx::neg(dest.ty),
                        };
                        self.emit(code, dest, [src]);
                    }
                    ValueOp::Cast { value, to } => {
                        let (src, from) = self.operand(*value);
                        let Type::Scalar(from) = from else {
                            unreachable!()
                        };
                        self.cast(dest, src, from, *to);
                    }
                    ValueOp::Builtin { builtin, axis } => {
                        let axis = match axis {
                            Axis::X => ptx::Axis::X,
                            Axis::Y => ptx::Axis::Y,
                            Axis::Z => ptx::Axis::Z,
                        };
                        let source = match builtin {
                            Builtin::GlobalId | Builtin::LocalId => Special::Thread(axis),
                            Builtin::WorkgroupId => Special::Block(axis),
                            Builtin::WorkgroupSize => Special::BlockSize(axis),
                            Builtin::SubgroupLocalId => Special::Lane,
                        };
                        self.push(Statement::ReadSpecial(dest, source));
                        if *builtin == Builtin::GlobalId {
                            let group = self.read_special(Special::Block(axis));
                            let size = self.read_special(Special::BlockSize(axis));
                            self.emit(ptx::MAD_LO_U32, dest, [group, size, dest.into()]);
                        }
                    }
                    ValueOp::Load { buffer, index } => {
                        let (address, element) = self.address(*buffer, *index);
                        if element.is_low_precision() {
                            let raw = self.load_value(Ty::B16, address, Ty::B16);
                            let decoded = self.decode_low(raw, element);
                            self.emit(ptx::mov(Ty::F32), dest, [decoded]);
                        } else if element == ScalarType::Bool {
                            let raw = self.load_value(Ty::U32, address, Ty::U32);
                            self.emit(ptx::compare(Comparison::Ne, Ty::U32), dest, [raw, uint(0)]);
                        } else {
                            self.load(suffix(element), address, dest);
                        }
                    }
                    ValueOp::UnaryIntrinsic { op, value } => {
                        let (a, _) = self.operand(*value);
                        let r = self.unary_math(*op, a);
                        self.emit(ptx::mov(Ty::F32), dest, [r]);
                    }
                    ValueOp::BinaryIntrinsic { op, args } => {
                        let (a, _) = self.operand(args[0]);
                        let (b, _) = self.operand(args[1]);
                        let r = match op {
                            BinaryIntrinsic::Min | BinaryIntrinsic::Max => {
                                let operation = if *op == BinaryIntrinsic::Min {
                                    Arithmetic::Min
                                } else {
                                    Arithmetic::Max
                                };
                                self.calc(ptx::arithmetic(operation, dest.ty), dest.ty, [a, b])
                            }
                            BinaryIntrinsic::Atan2 => self.atan2(a, b),
                            BinaryIntrinsic::Pow => self.pow(a, b),
                        };
                        self.emit(ptx::mov(dest.ty), dest, [r]);
                    }
                    ValueOp::TernaryIntrinsic { op, args } => {
                        let (a, _) = self.operand(args[0]);
                        let (b, _) = self.operand(args[1]);
                        let (c, _) = self.operand(args[2]);
                        match op {
                            TernaryIntrinsic::Clamp => {
                                let lo = self.calc(
                                    ptx::arithmetic(Arithmetic::Max, dest.ty),
                                    dest.ty,
                                    [a, b],
                                );
                                self.emit(ptx::arithmetic(Arithmetic::Min, dest.ty), dest, [lo, c]);
                            }
                            TernaryIntrinsic::Fma => self.emit(ptx::FMA_F32, dest, [a, b, c]),
                            TernaryIntrinsic::Mix => {
                                let mul = ptx::arithmetic(Arithmetic::Mul, Ty::F32);
                                let inv = self.calc(
                                    ptx::arithmetic(Arithmetic::Sub, Ty::F32),
                                    Ty::F32,
                                    [float(1.0), c],
                                );
                                let left = self.calc(mul, Ty::F32, [a, inv]);
                                let right = self.calc(mul, Ty::F32, [b, c]);
                                self.emit(
                                    ptx::arithmetic(Arithmetic::Add, Ty::F32),
                                    dest,
                                    [left, right],
                                );
                            }
                        }
                    }
                }
                if let Type::Scalar(ty) = self.types[result] {
                    if ty.is_low_precision()
                        && !matches!(
                            op,
                            ValueOp::Copy(_)
                                | ValueOp::Load { .. }
                                | ValueOp::Unary { .. }
                                | ValueOp::SubgroupShuffle { .. }
                        )
                    {
                        let encoded = self.encode_low(dest.into(), ty);
                        let decoded = self.decode_low(encoded, ty);
                        self.emit(ptx::mov(Ty::F32), dest, [decoded]);
                    }
                }
            }
            Instruction::Store {
                buffer,
                index,
                value,
            } => {
                let (address, element) = self.address(*buffer, *index);
                let (mut src, _) = self.operand(*value);
                let ty = if element.is_low_precision() {
                    src = self.encode_low(src, element);
                    Ty::B16
                } else if element == ScalarType::Bool {
                    src = self.calc(ptx::select(Ty::U32), Ty::U32, [uint(1), uint(0), src]);
                    Ty::U32
                } else {
                    suffix(element)
                };
                self.store(ty, address, src);
            }
            Instruction::Call {
                result, arguments, ..
            } => {
                let instance = &self.spec.calls[&(block, index)];
                let name = self.functions[instance].clone();
                let arguments = arguments
                    .iter()
                    .enumerate()
                    .map(|(i, &argument)| {
                        let start = self.body.statements.len();
                        let ty = self.store_parameter(Parameter::Argument(i), argument);
                        (ty, self.body.statements.split_off(start))
                    })
                    .collect();
                let result = result.map(|id| {
                    let ty = self.types[&id];
                    let start = self.body.statements.len();
                    self.load_parameter(self.value_register(id), Parameter::CallResult, ty);
                    (abi_type(ty), self.body.statements.split_off(start))
                });
                self.push(Statement::Call {
                    name,
                    arguments,
                    result,
                });
            }
        }
    }

    fn cast(&mut self, dest: Register, src: Value, from: ScalarType, to: ScalarType) {
        let source = suffix(from);
        let target = suffix(to);
        if from.is_integer() && to.is_low_precision() {
            // Round the intermediate f32 to odd, avoiding a second-rounding
            // error at a bf16 midpoint.
            let rounded = self.calc(
                ptx::convert(Rounding::Zero, Ty::F32, source),
                Ty::F32,
                [src],
            );
            let back = self.calc(
                ptx::convert(Rounding::IntegerZero, source, Ty::F32),
                source,
                [rounded],
            );
            let inexact = self.calc(ptx::compare(Comparison::Ne, source), Ty::Pred, [src, back]);
            let bits = self.calc(ptx::mov(Ty::B32), Ty::B32, [rounded]);
            let odd = self.calc(ptx::OR_B32, Ty::B32, [bits, uint(1)]);
            let selected = self.calc(ptx::select(Ty::B32), Ty::B32, [odd, bits, inexact]);
            self.emit(ptx::mov(Ty::B32), dest, [selected]);
        } else {
            let code = if from == to
                || (from.is_float() && to.is_float())
                || (from.is_integer() && to.is_integer())
            {
                ptx::mov(target)
            } else {
                let rounding = if to.is_float() {
                    Rounding::Nearest
                } else {
                    Rounding::IntegerZero
                };
                ptx::convert(rounding, target, source)
            };
            self.emit(code, dest, [src]);
        }
    }
}
