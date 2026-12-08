use super::*;
use crate::matrix::View;

impl Emitter<'_> {
    pub(super) fn fragment_type(role: MatrixRole) -> (Ty, usize) {
        match role {
            MatrixRole::MatrixA => (Ty::B32, 4),
            MatrixRole::MatrixB => (Ty::B32, 2),
            MatrixRole::Accumulator => (Ty::F32, 4),
        }
    }

    pub(super) fn fragment_register(id: ValueId, role: MatrixRole, slot: usize) -> Register {
        Register {
            id: RegisterId::Fragment(id.0, slot),
            ty: Self::fragment_type(role).0,
        }
    }

    fn fragments<const N: usize>(id: ValueId, role: MatrixRole) -> [Register; N] {
        std::array::from_fn(|slot| Self::fragment_register(id, role, slot))
    }

    fn matrix_address(&mut self, view: &View, row: Value, column: Value) -> Address {
        let mut index = uint(0);
        for (coordinate, stride) in &view.offset {
            let (coordinate, _) = self.operand(*coordinate);
            let (stride, _) = self.operand(*stride);
            index = self.calc(ptx::MAD_LO_U32, Ty::U32, [coordinate, stride, index]);
        }
        for (coordinate, stride) in [row, column].into_iter().zip(view.strides) {
            let (stride, _) = self.operand(stride);
            index = self.calc(ptx::MAD_LO_U32, Ty::U32, [coordinate, stride, index]);
        }
        let (base, ty) = self.operand(view.buffer);
        let Type::Buffer { element, space, .. } = ty else {
            unreachable!("validated tile buffer")
        };
        self.address_of_element(base, index, element, ptx_space(space))
    }

    fn warp_column(&mut self) -> Value {
        if self.matrix.expect("matrix plan").warps == 1 {
            return uint(0);
        }
        let thread = self.read_special(Special::Thread(ptx::Axis::X));
        let warp = self.calc(ptx::SHR_U32, Ty::U32, [thread, uint(5)]);
        self.calc(ptx::SHL_B32, Ty::U32, [warp, uint(3)])
    }

    fn load_multiplicand(&mut self, operand: Operand, id: ValueId, role: MatrixRole) {
        let view = self
            .matrix
            .expect("matrix plan")
            .view(operand)
            .expect("checked view");
        let lane = self.read_special(Special::Lane);
        let row = self.calc(ptx::AND_B32, Ty::U32, [lane, uint(15)]);
        let column = if role == MatrixRole::MatrixA {
            // Lane octets address the top-left, bottom-left, top-right and
            // bottom-right 8×8 matrices, in A fragment register order.
            let half = self.calc(ptx::AND_B32, Ty::U32, [lane, uint(16)]);
            self.calc(ptx::SHR_U32, Ty::U32, [half, uint(1)])
        } else {
            // The two row-major K panels are transposed into B's column
            // fragments. Each warp reads its own eight columns.
            self.warp_column()
        };
        let address = self.matrix_address(&view, row, column);
        let Address::Memory {
            space: Space::Shared,
            base,
            offset,
        } = address
        else {
            unreachable!("validated shared matrix view")
        };
        let base = self.calc(
            ptx::convert(Rounding::None, Ty::U32, Ty::U64),
            Ty::U32,
            [base.into()],
        );
        let address = Address::Memory {
            space: Space::Shared,
            base: base.register(),
            offset,
        };
        self.push(if role == MatrixRole::MatrixA {
            Statement::LoadMatrixX4 {
                result: Self::fragments(id, role),
                address,
            }
        } else {
            Statement::LoadMatrixX2Transpose {
                result: Self::fragments(id, role),
                address,
            }
        });
    }

    fn transfer_accumulator(&mut self, operand: Operand, id: ValueId, store: bool) {
        let view = self
            .matrix
            .expect("matrix plan")
            .view(operand)
            .expect("checked view");
        let lane = self.read_special(Special::Lane);
        let row = self.calc(ptx::SHR_U32, Ty::U32, [lane, uint(2)]);
        let thread = self.calc(ptx::AND_B32, Ty::U32, [lane, uint(3)]);
        let warp_col = self.warp_column();
        let column = self.calc(ptx::MAD_LO_U32, Ty::U32, [thread, uint(2), warp_col]);
        let second_row = self.calc(
            ptx::arithmetic(Arithmetic::Add, Ty::U32),
            Ty::U32,
            [row, uint(8)],
        );
        for (pair, row) in [row, second_row].into_iter().enumerate() {
            let address = self.matrix_address(&view, row, column);
            for slot in 0..2 {
                let register =
                    Self::fragment_register(id, MatrixRole::Accumulator, pair * 2 + slot);
                let address = address.with_offset(slot as u32 * 4);
                if store {
                    self.store(Ty::F32, address, register.into());
                } else {
                    self.load(Ty::F32, address, register);
                }
            }
        }
    }

    pub(super) fn matrix_instruction(&mut self, instruction: &Instruction) -> bool {
        match instruction {
            Instruction::RequireCudaMma => {}
            Instruction::MatStore {
                tile: Operand::Value(id),
                view,
            } => {
                self.transfer_accumulator(*view, *id, true);
            }
            Instruction::TileCopy {
                source,
                destination,
            } if self.matrix.is_some_and(|p| p.vectorized) => {
                self.vector_copy(*source, *destination);
            }
            Instruction::Value { result, op } => match self.types[result] {
                Type::MemTile { .. } => {}
                Type::RegTile { role, .. } => match op {
                    ValueOp::MatFill { value, .. } => {
                        let (value, _) = self.operand(*value);
                        for slot in 0..4 {
                            self.emit(
                                ptx::mov(Ty::F32),
                                Self::fragment_register(*result, role, slot),
                                [value],
                            );
                        }
                    }
                    ValueOp::MatLoad { view, .. } if role == MatrixRole::Accumulator => {
                        self.transfer_accumulator(*view, *result, false);
                    }
                    ValueOp::MatLoad { view, .. } => self.load_multiplicand(*view, *result, role),
                    ValueOp::MatMulAdd {
                        a: Operand::Value(a),
                        b: Operand::Value(b),
                        accumulator: Operand::Value(c),
                    } => {
                        self.push(Statement::MmaM16N8K16F16 {
                            result: Self::fragments(*result, MatrixRole::Accumulator),
                            a: Self::fragments(*a, MatrixRole::MatrixA),
                            b: Self::fragments(*b, MatrixRole::MatrixB),
                            c: Self::fragments(*c, MatrixRole::Accumulator),
                        });
                    }
                    ValueOp::Copy(Operand::Value(src)) => {
                        let (ty, slots) = Self::fragment_type(role);
                        for slot in 0..slots {
                            self.emit(
                                ptx::mov(ty),
                                Self::fragment_register(*result, role, slot),
                                [Self::fragment_register(*src, role, slot).into()],
                            );
                        }
                    }
                    _ => unreachable!("validated matrix operation"),
                },
                _ => return false,
            },
            _ => return false,
        }
        true
    }

    fn vector_copy(&mut self, source: Operand, destination: Operand) {
        let plan = self.matrix.expect("matrix plan");
        let source = plan.view(source).expect("checked vector source");
        let destination = plan.view(destination).expect("checked vector destination");
        let (rows, _) = self.operand(source.shape[0]);
        let (columns, _) = self.operand(source.shape[1]);
        let source_base = self.matrix_address(&source, uint(0), uint(0)).base();
        let destination_base = self.matrix_address(&destination, uint(0), uint(0)).base();
        let mask = self.calc(
            ptx::OR_B64,
            Ty::U64,
            [source_base.into(), destination_base.into()],
        );
        let low_bits = self.calc(ptx::AND_B64, Ty::U64, [mask, uint(15)]);
        let bad_base = self.calc(
            ptx::compare(Comparison::Ne, Ty::U64),
            Ty::Pred,
            [low_bits, uint(0)],
        );
        let scalar = self.label();
        let done = self.label();
        self.branch(scalar, Some(bad_base), true);
        for value in [source.strides[0], destination.strides[0], source.shape[1]] {
            let (value, _) = self.operand(value);
            let bits = self.calc(ptx::AND_B32, Ty::U32, [value, uint(7)]);
            let unaligned = self.calc(
                ptx::compare(Comparison::Ne, Ty::U32),
                Ty::Pred,
                [bits, uint(0)],
            );
            self.branch(scalar, Some(unaligned), true);
        }
        for value in [source.strides[1], destination.strides[1]] {
            let (value, _) = self.operand(value);
            let noncontiguous = self.calc(
                ptx::compare(Comparison::Ne, Ty::U32),
                Ty::Pred,
                [value, uint(1)],
            );
            self.branch(scalar, Some(noncontiguous), true);
        }
        let vectors = self.calc(ptx::SHR_U32, Ty::U32, [columns, uint(3)]);
        self.copy_loop(&source, &destination, rows, vectors, true);
        self.branch(done, None, true);
        self.mark(scalar);
        self.copy_loop(&source, &destination, rows, columns, false);
        self.mark(done);
    }

    fn copy_loop(
        &mut self,
        source: &View,
        destination: &View,
        rows: Value,
        columns: Value,
        vector: bool,
    ) {
        let head = self.label();
        let done = self.label();
        let total = self.calc(
            ptx::arithmetic(Arithmetic::Mul, Ty::U32),
            Ty::U32,
            [rows, columns],
        );
        let index = self.read_special(Special::Thread(ptx::Axis::X));
        let threads = self.read_special(Special::BlockSize(ptx::Axis::X));
        self.mark(head);
        let finished = self.calc(
            ptx::compare(Comparison::Ge, Ty::U32),
            Ty::Pred,
            [index, total],
        );
        self.branch(done, Some(finished), false);
        let row = self.calc(
            ptx::arithmetic(Arithmetic::Div, Ty::U32),
            Ty::U32,
            [index, columns],
        );
        let col = self.calc(
            ptx::arithmetic(Arithmetic::Rem, Ty::U32),
            Ty::U32,
            [index, columns],
        );
        let col = if vector {
            self.calc(ptx::SHL_B32, Ty::U32, [col, uint(3)])
        } else {
            col
        };
        let src = self.matrix_address(source, row, col);
        let dst = self.matrix_address(destination, row, col);
        if vector {
            let words = std::array::from_fn(|_| self.temp(Ty::B32));
            self.push(Statement::LoadVector {
                result: words,
                address: src,
            });
            self.push(Statement::StoreVector {
                address: dst,
                value: words,
            });
        } else {
            let value = self.load_value(Ty::B16, src, Ty::B16);
            self.store(Ty::B16, dst, value);
        }
        let left = self.calc(
            ptx::arithmetic(Arithmetic::Sub, Ty::U32),
            Ty::U32,
            [total, index],
        );
        let step = self.calc(
            ptx::arithmetic(Arithmetic::Min, Ty::U32),
            Ty::U32,
            [left, threads],
        );
        self.emit(
            ptx::arithmetic(Arithmetic::Add, Ty::U32),
            index.register(),
            [index, step],
        );
        self.branch(head, None, false);
        self.mark(done);
    }
}
