use super::*;

impl Emitter<'_> {
    pub(super) fn instruction(&mut self, instruction: &Instruction, block: BlockId, index: usize) {
        match instruction {
            Instruction::RequireCudaMma => unreachable!("explicit MMA was checked before emission"),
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
                let (src, element, src_space) = self.address(*source, *source_index);
                let (dst, _, dst_space) = self.address(*destination, *destination_index);
                let bits = if element.is_low_precision() {
                    "b16"
                } else {
                    "b32"
                };
                let value = self.calc(
                    &format!("ld.{}.{}", space_name(src_space), bits),
                    bits,
                    &[&format!("[{src}]")],
                );
                writeln!(
                    self.out,
                    "    st.{}.{bits} [{dst}], {value};",
                    space_name(dst_space)
                )
                .unwrap();
            }
            Instruction::Barrier => self.out.push_str("    bar.sync 0;\n"),
            Instruction::Value { result, op } => {
                let dest = format!("%v{}", result.0);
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
                            "shfl.sync.idx.b32",
                            &dest,
                            &[&source, &lane, "31", "0xffffffff"],
                        );
                    }
                    ValueOp::Copy(src) => self.copy(&dest, *src),
                    ValueOp::Binary { op, lhs, rhs } => self.binary(&dest, *op, *lhs, *rhs),
                    ValueOp::Unary { op, value } => {
                        let (src, ty) = self.operand(*value);
                        let code = match op {
                            UnaryOp::Not => "not.pred".into(),
                            UnaryOp::Neg => format!("neg.{}", register_type(ty)),
                        };
                        self.emit(&code, &dest, &[&src]);
                    }
                    ValueOp::Cast { value, to } => {
                        let (src, from) = self.operand(*value);
                        let Type::Scalar(from) = from else {
                            unreachable!()
                        };
                        let code = if from == *to
                            || (from.is_float() && to.is_float())
                            || (from.is_integer() && to.is_integer())
                        {
                            format!("mov.{}", suffix(*to))
                        } else {
                            let rounding = if to.is_float() { "rn" } else { "rzi" };
                            format!("cvt.{rounding}.{}.{}", suffix(*to), suffix(from))
                        };
                        if from.is_integer() && to.is_low_precision() {
                            // Round the intermediate f32 to odd, avoiding a
                            // second-rounding error at a bf16 midpoint.
                            let rounded =
                                self.calc(&format!("cvt.rz.f32.{}", suffix(from)), "f32", &[&src]);
                            let back = self.calc(
                                &format!("cvt.rzi.{}.f32", suffix(from)),
                                suffix(from),
                                &[&rounded],
                            );
                            let inexact = self.calc(
                                &format!("setp.ne.{}", suffix(from)),
                                "pred",
                                &[&src, &back],
                            );
                            let bits = self.calc("mov.b32", "b32", &[&rounded]);
                            let odd = self.calc("or.b32", "b32", &[&bits, "1"]);
                            let selected = self.calc("selp.b32", "b32", &[&odd, &bits, &inexact]);
                            self.emit("mov.b32", &dest, &[&selected]);
                        } else {
                            self.emit(&code, &dest, &[&src]);
                        }
                    }
                    ValueOp::Builtin { builtin, axis } => {
                        let axis = match axis {
                            Axis::X => "x",
                            Axis::Y => "y",
                            Axis::Z => "z",
                        };
                        if *builtin == Builtin::SubgroupLocalId {
                            self.emit("mov.u32", &dest, &["%laneid"]);
                            return;
                        }
                        let reg = match builtin {
                            Builtin::GlobalId | Builtin::LocalId => "tid",
                            Builtin::WorkgroupId => "ctaid",
                            Builtin::WorkgroupSize => "ntid",
                            Builtin::SubgroupLocalId => unreachable!(),
                        };
                        self.emit("mov.u32", &dest, &[&format!("%{reg}.{axis}")]);
                        if *builtin == Builtin::GlobalId {
                            let group = self.calc("mov.u32", "u32", &[&format!("%ctaid.{axis}")]);
                            let size = self.calc("mov.u32", "u32", &[&format!("%ntid.{axis}")]);
                            self.emit("mad.lo.u32", &dest, &[&group, &size, &dest]);
                        }
                    }
                    ValueOp::Load { buffer, index } => {
                        let (ptr, element, space) = self.address(*buffer, *index);
                        if element.is_low_precision() {
                            let raw = self.calc(
                                &format!("ld.{}.b16", space_name(space)),
                                "b16",
                                &[&format!("[{ptr}]")],
                            );
                            let decoded = self.decode_low(&raw, element);
                            self.emit("mov.f32", &dest, &[&decoded]);
                        } else if element == ScalarType::Bool {
                            let raw = self.calc(
                                &format!("ld.{}.u32", space_name(space)),
                                "u32",
                                &[&format!("[{ptr}]")],
                            );
                            self.emit("setp.ne.u32", &dest, &[&raw, "0"]);
                        } else {
                            self.emit(
                                &format!("ld.{}.{}", space_name(space), suffix(element)),
                                &dest,
                                &[&format!("[{ptr}]")],
                            );
                        }
                    }
                    ValueOp::UnaryIntrinsic { op, value } => {
                        let (a, _) = self.operand(*value);
                        let r = self.unary_math(*op, &a);
                        self.emit("mov.f32", &dest, &[&r]);
                    }
                    ValueOp::BinaryIntrinsic { op, args } => {
                        let (a, ty) = self.operand(args[0]);
                        let (b, _) = self.operand(args[1]);
                        let r = match op {
                            BinaryIntrinsic::Min | BinaryIntrinsic::Max => self.calc(
                                &format!(
                                    "{}.{}",
                                    if *op == BinaryIntrinsic::Min {
                                        "min"
                                    } else {
                                        "max"
                                    },
                                    register_type(ty)
                                ),
                                register_type(ty),
                                &[&a, &b],
                            ),
                            BinaryIntrinsic::Atan2 => self.atan2(&a, &b),
                            BinaryIntrinsic::Pow => self.pow(&a, &b),
                        };
                        self.emit(&format!("mov.{}", register_type(ty)), &dest, &[&r]);
                    }
                    ValueOp::TernaryIntrinsic { op, args } => {
                        let (a, ty) = self.operand(args[0]);
                        let (b, _) = self.operand(args[1]);
                        let (c, _) = self.operand(args[2]);
                        let ty = register_type(ty);
                        match op {
                            TernaryIntrinsic::Clamp => {
                                let lo = self.calc(&format!("max.{ty}"), ty, &[&a, &b]);
                                self.emit(&format!("min.{ty}"), &dest, &[&lo, &c]);
                            }
                            TernaryIntrinsic::Fma => self.emit("fma.rn.f32", &dest, &[&a, &b, &c]),
                            TernaryIntrinsic::Mix => {
                                let inv = self.calc("sub.rn.f32", "f32", &[&float(1.0), &c]);
                                let left = self.calc("mul.rn.f32", "f32", &[&a, &inv]);
                                let right = self.calc("mul.rn.f32", "f32", &[&b, &c]);
                                self.emit("add.rn.f32", &dest, &[&left, &right]);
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
                        let encoded = self.encode_low(&dest, ty);
                        let decoded = self.decode_low(&encoded, ty);
                        self.emit("mov.f32", &dest, &[&decoded]);
                    }
                }
            }
            Instruction::Store {
                buffer,
                index,
                value,
            } => {
                let (ptr, element, space) = self.address(*buffer, *index);
                let (mut src, _) = self.operand(*value);
                let ty = if element.is_low_precision() {
                    src = self.encode_low(&src, element);
                    "b16"
                } else if element == ScalarType::Bool {
                    src = self.calc("selp.u32", "u32", &["1", "0", &src]);
                    "u32"
                } else {
                    suffix(element)
                };
                writeln!(
                    self.out,
                    "    st.{}.{ty} [{ptr}], {src};",
                    space_name(space)
                )
                .unwrap();
            }
            Instruction::Call {
                result, arguments, ..
            } => {
                let instance = &self.spec.calls[&(block, index)];
                let name = self.functions[instance].clone();
                // A scope gives each call independent parameter storage.
                self.out.push_str("    {\n");
                let mut names = Vec::new();
                for (i, argument) in arguments.iter().enumerate() {
                    let (_, ty) = self.operand(*argument);
                    let name = format!("arg{i}");
                    writeln!(self.out, "    .param .{} {name};", abi_type(ty)).unwrap();
                    self.store_parameter(&name, *argument);
                    names.push(name);
                }
                if let Some(result) = result {
                    let ty = self.types[result];
                    writeln!(self.out, "    .param .{} returned;", abi_type(ty)).unwrap();
                    writeln!(
                        self.out,
                        "    call.uni (returned), {name}, ({});",
                        names.join(", ")
                    )
                    .unwrap();
                    self.load_parameter(&format!("%v{}", result.0), "returned", ty);
                } else {
                    writeln!(self.out, "    call.uni {name}, ({});", names.join(", ")).unwrap();
                }
                self.out.push_str("    }\n");
            }
        }
    }
}
