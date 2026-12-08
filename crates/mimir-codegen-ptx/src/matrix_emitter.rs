use super::*;
use crate::matrix::View;

impl Emitter<'_> {
    pub(super) fn fragment_type(role: MatrixRole) -> (&'static str, u32) {
        match role {
            MatrixRole::MatrixA => ("b32", 4),
            MatrixRole::MatrixB => ("b32", 2),
            MatrixRole::Accumulator => ("f32", 4),
        }
    }

    pub(super) fn fragment_register(id: ValueId, slot: u32) -> String {
        format!("%v{}_{slot}", id.0)
    }

    fn fragment_tuple(id: ValueId, slots: u32) -> String {
        let registers: Vec<_> = (0..slots)
            .map(|slot| Self::fragment_register(id, slot))
            .collect();
        format!("{{{}}}", registers.join(", "))
    }

    fn matrix_view_index(&mut self, view: &View, row: &str, column: &str) -> String {
        let mut index = "0".to_string();
        for (coordinate, stride) in &view.offset {
            let (coordinate, _) = self.operand(*coordinate);
            let (stride, _) = self.operand(*stride);
            index = self.calc("mad.lo.u32", "u32", &[&coordinate, &stride, &index]);
        }
        for (coordinate, stride) in [row, column].into_iter().zip(view.strides) {
            let (stride, _) = self.operand(stride);
            index = self.calc("mad.lo.u32", "u32", &[coordinate, &stride, &index]);
        }
        index
    }

    fn matrix_address(&mut self, view: &View, row: &str, column: &str) -> (String, AddressSpace) {
        let index = self.matrix_view_index(view, row, column);
        let (base, ty) = self.operand(view.buffer);
        let Type::Buffer { element, space, .. } = ty else {
            unreachable!("validated tile buffer")
        };
        let offset = self.calc(
            "mul.wide.u32",
            "u64",
            &[&index, &element.storage_bytes().to_string()],
        );
        let generic = self.calc("add.u64", "u64", &[&base, &offset]);
        (
            self.calc(
                &format!("cvta.to.{}.u64", space_name(space)),
                "u64",
                &[&generic],
            ),
            space,
        )
    }

    fn warp_column(&mut self) -> String {
        if self.matrix.expect("matrix plan").warps == 1 {
            return "0".to_string();
        }
        let thread = self.calc("mov.u32", "u32", &["%tid.x"]);
        let warp = self.calc("shr.u32", "u32", &[&thread, "5"]);
        self.calc("shl.b32", "u32", &[&warp, "3"])
    }

    fn load_multiplicand(&mut self, operand: Operand, id: ValueId, role: MatrixRole) {
        let view = self
            .matrix
            .expect("matrix plan")
            .view(operand)
            .expect("checked view");
        let lane = self.calc("mov.u32", "u32", &["%laneid"]);
        let row = self.calc("and.b32", "u32", &[&lane, "15"]);
        let (column, opcode, slots) = if role == MatrixRole::MatrixA {
            // Lane octets address the top-left, bottom-left, top-right and
            // bottom-right 8×8 matrices, in A fragment register order.
            let half = self.calc("and.b32", "u32", &[&lane, "16"]);
            (
                self.calc("shr.u32", "u32", &[&half, "1"]),
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
                4,
            )
        } else {
            // The two row-major K panels are transposed into B's column
            // fragments. Each warp reads its own eight columns.
            (
                self.warp_column(),
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16",
                2,
            )
        };
        let (address, _) = self.matrix_address(&view, &row, &column);
        let address = self.calc("cvt.u32.u64", "u32", &[&address]);
        self.emit(
            opcode,
            &Self::fragment_tuple(id, slots),
            &[&format!("[{address}]")],
        );
    }

    fn transfer_accumulator(&mut self, operand: Operand, id: ValueId, store: bool) {
        let view = self
            .matrix
            .expect("matrix plan")
            .view(operand)
            .expect("checked view");
        let lane = self.calc("mov.u32", "u32", &["%laneid"]);
        let row = self.calc("shr.u32", "u32", &[&lane, "2"]);
        let thread = self.calc("and.b32", "u32", &[&lane, "3"]);
        let warp_col = self.warp_column();
        let column = self.calc("mad.lo.u32", "u32", &[&thread, "2", &warp_col]);
        let second_row = self.calc("add.u32", "u32", &[&row, "8"]);
        for (pair, row) in [row, second_row].into_iter().enumerate() {
            let (address, space) = self.matrix_address(&view, &row, &column);
            for slot in 0..2 {
                let register = Self::fragment_register(id, (pair * 2 + slot) as u32);
                let offset = slot * 4;
                let space = space_name(space);
                if store {
                    writeln!(
                        self.out,
                        "    st.{space}.f32 [{address}+{offset}], {register};"
                    )
                    .unwrap();
                } else {
                    self.emit(
                        &format!("ld.{space}.f32"),
                        &register,
                        &[&format!("[{address}+{offset}]")],
                    );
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
                                "mov.f32",
                                &Self::fragment_register(*result, slot),
                                &[&value],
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
                        self.emit(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
                            &Self::fragment_tuple(*result, 4),
                            &[
                                &Self::fragment_tuple(*a, 4),
                                &Self::fragment_tuple(*b, 2),
                                &Self::fragment_tuple(*c, 4),
                            ],
                        );
                    }
                    ValueOp::Copy(Operand::Value(src)) => {
                        let (ty, slots) = Self::fragment_type(role);
                        for slot in 0..slots {
                            self.emit(
                                &format!("mov.{ty}"),
                                &Self::fragment_register(*result, slot),
                                &[&Self::fragment_register(*src, slot)],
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
        let (source_base, _) = self.matrix_address(&source, "0", "0");
        let (destination_base, _) = self.matrix_address(&destination, "0", "0");
        let mask = self.calc("or.b64", "u64", &[&source_base, &destination_base]);
        let low_bits = self.calc("and.b64", "u64", &[&mask, "15"]);
        let bad_base = self.calc("setp.ne.u64", "pred", &[&low_bits, "0"]);
        let scalar = self.label();
        let done = self.label();
        writeln!(self.out, "    @{bad_base} bra.uni {scalar};").unwrap();
        for value in [source.strides[0], destination.strides[0], source.shape[1]] {
            let (value, _) = self.operand(value);
            let bits = self.calc("and.b32", "u32", &[&value, "7"]);
            let unaligned = self.calc("setp.ne.u32", "pred", &[&bits, "0"]);
            writeln!(self.out, "    @{unaligned} bra.uni {scalar};").unwrap();
        }
        for value in [source.strides[1], destination.strides[1]] {
            let (value, _) = self.operand(value);
            let noncontiguous = self.calc("setp.ne.u32", "pred", &[&value, "1"]);
            writeln!(self.out, "    @{noncontiguous} bra.uni {scalar};").unwrap();
        }
        let vectors = self.calc("shr.u32", "u32", &[&columns, "3"]);
        self.copy_loop(&source, &destination, &rows, &vectors, true);
        writeln!(self.out, "    bra.uni {done};\n{scalar}:").unwrap();
        self.copy_loop(&source, &destination, &rows, &columns, false);
        writeln!(self.out, "{done}:").unwrap();
    }

    fn copy_loop(
        &mut self,
        source: &View,
        destination: &View,
        rows: &str,
        columns: &str,
        vector: bool,
    ) {
        let head = self.label();
        let done = self.label();
        let total = self.calc("mul.lo.u32", "u32", &[rows, columns]);
        let index = self.calc("mov.u32", "u32", &["%tid.x"]);
        let threads = self.calc("mov.u32", "u32", &["%ntid.x"]);
        writeln!(self.out, "{head}:").unwrap();
        let finished = self.calc("setp.ge.u32", "pred", &[&index, &total]);
        writeln!(self.out, "    @{finished} bra {done};").unwrap();
        let row = self.calc("div.u32", "u32", &[&index, columns]);
        let col = self.calc("rem.u32", "u32", &[&index, columns]);
        let col = if vector {
            self.calc("shl.b32", "u32", &[&col, "3"])
        } else {
            col
        };
        let (src, _) = self.matrix_address(source, &row, &col);
        let (dst, _) = self.matrix_address(destination, &row, &col);
        if vector {
            let words: Vec<_> = (0..4).map(|_| self.temp("b32")).collect();
            let registers = format!("{{{}}}", words.join(", "));
            self.emit("ld.global.v4.b32", &registers, &[&format!("[{src}]")]);
            writeln!(self.out, "    st.shared.v4.b32 [{dst}], {registers};").unwrap();
        } else {
            let value = self.calc("ld.global.b16", "b16", &[&format!("[{src}]")]);
            writeln!(self.out, "    st.shared.b16 [{dst}], {value};").unwrap();
        }
        let left = self.calc("sub.u32", "u32", &[&total, &index]);
        let step = self.calc("min.u32", "u32", &[&left, &threads]);
        self.emit("add.u32", &index, &[&index, &step]);
        writeln!(self.out, "    bra {head};\n{done}:").unwrap();
    }
}
