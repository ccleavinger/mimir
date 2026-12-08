//! Erase non-owning tile values into element addressing before backend emission.
use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
struct View {
    buffer: Operand,
    offset: Operand,
    shape: [Operand; 2],
    strides: [Operand; 2],
}
struct Lower {
    definitions: BTreeMap<ValueId, ValueOp>,
    constants: BTreeMap<ConstantId, u32>,
    storage_lengths: BTreeMap<StorageId, ConstantOperand>,
    next: u32,
    variables: Vec<Variable>,
    instructions: Vec<Instruction>,
}
fn number(o: Operand) -> Option<u32> {
    if let Operand::Literal(Literal::U32(n)) = o {
        Some(n)
    } else {
        None
    }
}
fn u(n: u32) -> Operand {
    Operand::Literal(Literal::U32(n))
}
impl Lower {
    fn literal(&self, o: Operand, depth: usize) -> Option<u32> {
        if depth > 64 {
            return None;
        }
        match o {
            Operand::Literal(Literal::U32(n)) => Some(n),
            Operand::Constant(id) => self.constants.get(&id).copied(),
            Operand::Value(id) => match self.definitions.get(&id)? {
                ValueOp::Copy(source) => self.literal(*source, depth + 1),
                ValueOp::Binary { op, lhs, rhs } => {
                    let a = self.literal(*lhs, depth + 1)?;
                    let b = self.literal(*rhs, depth + 1)?;
                    match op {
                        BinaryOp::Add => a.checked_add(b),
                        BinaryOp::Sub => a.checked_sub(b),
                        BinaryOp::Mul => a.checked_mul(b),
                        BinaryOp::Div => a.checked_div(b),
                        BinaryOp::Rem => a.checked_rem(b),
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }
    fn resolve(&self, o: Operand) -> Operand {
        self.literal(o, 0).map_or(o, u)
    }
    fn binary(
        &mut self,
        op: BinaryOp,
        lhs: Operand,
        rhs: Operand,
    ) -> Result<Operand, ValidationError> {
        let (lhs, rhs) = (self.resolve(lhs), self.resolve(rhs));
        if let (Some(a), Some(b)) = (number(lhs), number(rhs)) {
            let n = match op {
                BinaryOp::Add => a.checked_add(b),
                BinaryOp::Mul => a.checked_mul(b),
                _ => unreachable!(),
            };
            return n
                .map(u)
                .ok_or_else(|| ValidationError("memory tile element addressing overflow".into()));
        }
        if rhs == u(0) && op == BinaryOp::Add || rhs == u(1) && op == BinaryOp::Mul {
            return Ok(lhs);
        }
        if lhs == u(0) && op == BinaryOp::Add || lhs == u(1) && op == BinaryOp::Mul {
            return Ok(rhs);
        }
        if op == BinaryOp::Mul && (lhs == u(0) || rhs == u(0)) {
            return Ok(u(0));
        }
        let id = ValueId(self.next);
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| ValidationError("too many tile addressing values".into()))?;
        self.variables.push(Variable::Value {
            id,
            ty: Type::Scalar(ScalarType::U32),
        });
        self.instructions.push(Instruction::Value {
            result: id,
            op: ValueOp::Binary { op, lhs, rhs },
        });
        Ok(Operand::Value(id))
    }
    fn allocate(&mut self, ty: Type) -> Result<ValueId, ValidationError> {
        let id = ValueId(self.next);
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| ValidationError("too many tile copy values".into()))?;
        self.variables.push(Variable::Value { id, ty });
        Ok(id)
    }
    fn value(&mut self, ty: ScalarType, op: ValueOp) -> Result<Operand, ValidationError> {
        let result = self.allocate(Type::Scalar(ty))?;
        self.instructions.push(Instruction::Value { result, op });
        Ok(Operand::Value(result))
    }
    /// Build a structured, workgroup-strided scalar transfer loop. The incoming
    /// instructions remain the prelude; only the returned blocks own loop work.
    fn copy(
        &mut self,
        source: Operand,
        destination: Operand,
        next_block: &mut u32,
    ) -> Result<Option<(Operand, [Block; 3], BlockId)>, ValidationError> {
        let source = self.view(source)?;
        let destination = self.view(destination)?;
        for axis in 0..2 {
            if let (Some(a), Some(b)) = (
                self.literal(source.shape[axis], 0),
                self.literal(destination.shape[axis], 0),
            ) {
                if a != b {
                    return Err(ValidationError("tile copy shapes must match".into()));
                }
            }
        }
        let total = self.binary(BinaryOp::Mul, source.shape[0], source.shape[1])?;
        if total == u(0) {
            return Ok(None);
        }
        let mut local = [u(0); 3];
        let mut size = [u(0); 3];
        for (i, axis) in [Axis::X, Axis::Y, Axis::Z].into_iter().enumerate() {
            local[i] = self.value(
                ScalarType::U32,
                ValueOp::Builtin {
                    builtin: Builtin::LocalId,
                    axis,
                },
            )?;
            size[i] = self.value(
                ScalarType::U32,
                ValueOp::Builtin {
                    builtin: Builtin::WorkgroupSize,
                    axis,
                },
            )?;
        }
        let yz = self.binary(BinaryOp::Mul, size[1], local[2])?;
        let yz = self.binary(BinaryOp::Add, local[1], yz)?;
        let yz = self.binary(BinaryOp::Mul, size[0], yz)?;
        let rank = self.binary(BinaryOp::Add, local[0], yz)?;
        let lanes = self.binary(BinaryOp::Mul, size[0], size[1])?;
        let lanes = self.binary(BinaryOp::Mul, lanes, size[2])?;
        let first = *next_block;
        *next_block = next_block
            .checked_add(4)
            .ok_or_else(|| ValidationError("too many tile copy blocks".into()))?;
        let (header, body, continuing, merge) = (
            BlockId(first),
            BlockId(first + 1),
            BlockId(first + 2),
            BlockId(first + 3),
        );
        let prelude = std::mem::take(&mut self.instructions);
        let index_id = self.allocate(Type::Scalar(ScalarType::U32))?;
        let index = Operand::Value(index_id);
        let condition = self.value(
            ScalarType::Bool,
            ValueOp::Binary {
                op: BinaryOp::Lt,
                lhs: index,
                rhs: total,
            },
        )?;
        let edge = |target| Edge {
            target,
            arguments: vec![],
        };
        let header_block = Block {
            id: header,
            arguments: vec![index_id],
            instructions: std::mem::take(&mut self.instructions),
            merge: Some(Merge::Loop { merge, continuing }),
            terminator: Terminator::Conditional {
                condition,
                then_edge: edge(body),
                else_edge: edge(merge),
            },
        };
        // Division/remainder only execute for a nonempty tile, so columns != 0.
        let row = self.value(
            ScalarType::U32,
            ValueOp::Binary {
                op: BinaryOp::Div,
                lhs: index,
                rhs: source.shape[1],
            },
        )?;
        let col = self.value(
            ScalarType::U32,
            ValueOp::Binary {
                op: BinaryOp::Rem,
                lhs: index,
                rhs: source.shape[1],
            },
        )?;
        let source_index = self.index(source, [row, col])?;
        let destination_index = self.index(destination, [row, col])?;
        self.instructions.push(Instruction::CopyElement {
            source: source.buffer,
            source_index,
            destination: destination.buffer,
            destination_index,
        });
        let body_block = Block {
            id: body,
            arguments: vec![],
            instructions: std::mem::take(&mut self.instructions),
            merge: None,
            terminator: Terminator::Branch(edge(continuing)),
        };
        // Clamp the final increment to total, preventing wraparound even near
        // u32::MAX. No active invocation can evaluate total-index with index>total.
        let remaining = self.value(
            ScalarType::U32,
            ValueOp::Binary {
                op: BinaryOp::Sub,
                lhs: total,
                rhs: index,
            },
        )?;
        let step = self.value(
            ScalarType::U32,
            ValueOp::BinaryIntrinsic {
                op: BinaryIntrinsic::Min,
                args: [lanes, remaining],
            },
        )?;
        let next = self.binary(BinaryOp::Add, index, step)?;
        let continuing_block = Block {
            id: continuing,
            arguments: vec![],
            instructions: std::mem::take(&mut self.instructions),
            merge: None,
            terminator: Terminator::Branch(Edge {
                target: header,
                arguments: vec![next],
            }),
        };
        self.instructions = prelude;
        Ok(Some((
            rank,
            [header_block, body_block, continuing_block],
            merge,
        )))
    }
    fn index(&mut self, view: View, index: [Operand; 2]) -> Result<Operand, ValidationError> {
        for axis in 0..2 {
            if let (Some(i), Some(n)) = (
                number(self.resolve(index[axis])),
                number(self.resolve(view.shape[axis])),
            ) {
                if i >= n {
                    return Err(ValidationError(
                        "memory tile access is out of bounds".into(),
                    ));
                }
            }
        }
        let row = self.binary(BinaryOp::Mul, index[0], view.strides[0])?;
        let col = self.binary(BinaryOp::Mul, index[1], view.strides[1])?;
        let offset = self.binary(BinaryOp::Add, row, col)?;
        self.binary(BinaryOp::Add, view.offset, offset)
    }
    fn view(&mut self, operand: Operand) -> Result<View, ValidationError> {
        let Operand::Value(id) = operand else {
            return Err(ValidationError("expected tile SSA value".into()));
        };
        // Address expressions are emitted at each consumer, so no cached view may
        // contain temporaries emitted in another control-flow branch.
        let op = self
            .definitions
            .get(&id)
            .cloned()
            .ok_or_else(|| ValidationError("missing tile definition".into()))?;
        Ok(match op {
            ValueOp::MemTile {
                buffer,
                shape,
                strides,
                ..
            } => {
                if let (Some(rows), Some(cols), Some(rs), Some(cs)) = (
                    self.literal(shape[0], 0),
                    self.literal(shape[1], 0),
                    self.literal(strides[0], 0),
                    self.literal(strides[1], 0),
                ) {
                    if rows != 0 && cols != 0 {
                        let last = u64::from(rows - 1)
                            .checked_mul(u64::from(rs))
                            .and_then(|n| n.checked_add(u64::from(cols - 1) * u64::from(cs)))
                            .ok_or_else(|| {
                                ValidationError("memory tile element addressing overflow".into())
                            })?;
                        if last > u64::from(u32::MAX) {
                            return Err(ValidationError(
                                "memory tile element addressing overflow".into(),
                            ));
                        }
                        if let Operand::Storage(id) = buffer {
                            let length =
                                self.storage_lengths
                                    .get(&id)
                                    .and_then(|length| match length {
                                        ConstantOperand::Literal(n) => Some(*n),
                                        ConstantOperand::Constant(id) => {
                                            self.constants.get(id).copied()
                                        }
                                    });
                            if length.is_some_and(|n| last >= u64::from(n)) {
                                return Err(ValidationError(
                                    "memory tile view exceeds its backing storage".into(),
                                ));
                            }
                        }
                    }
                }
                View {
                    buffer,
                    shape,
                    strides,
                    offset: u(0),
                }
            }
            ValueOp::Copy(source) => self.view(source)?,
            ValueOp::TileTranspose { view } => {
                let mut v = self.view(view)?;
                v.shape.swap(0, 1);
                v.strides.swap(0, 1);
                v
            }
            ValueOp::TileSlice {
                view,
                origin,
                shape,
            } => {
                let mut v = self.view(view)?;
                for axis in 0..2 {
                    if let (Some(start), Some(size), Some(parent)) = (
                        number(self.resolve(origin[axis])),
                        number(self.resolve(shape[axis])),
                        number(self.resolve(v.shape[axis])),
                    ) {
                        if start > parent || size > parent - start {
                            return Err(ValidationError(
                                "memory tile slice is out of bounds".into(),
                            ));
                        }
                    }
                }
                let row = self.binary(BinaryOp::Mul, origin[0], v.strides[0])?;
                let col = self.binary(BinaryOp::Mul, origin[1], v.strides[1])?;
                let extra = self.binary(BinaryOp::Add, row, col)?;
                v.offset = self.binary(BinaryOp::Add, v.offset, extra)?;
                v.shape = shape;
                v
            }
            _ => return Err(ValidationError("invalid memory tile definition".into())),
        })
    }
}

impl ValidatedModule {
    /// Lower local memory views to ordinary loads, stores and element-address
    /// arithmetic. Returns None for modules without views. The output uses the
    /// same IR schema and does not re-run full validation in production.
    /// The selected kernel is returned at index zero with its reachable callees.
    /// Constant metadata of the selected kernel is folded using its kernel constant inputs.
    pub fn lower_mem_tiles(
        &self,
        kernel_index: usize,
        constant_values: &[u32],
    ) -> Result<Option<Self>, ValidationError> {
        self.lower_mem_tiles_impl(kernel_index, constant_values, false, false)
    }
    /// Preserve view definitions consumed by native matrix operations while
    /// lowering scalar view accesses and collective synchronous copies.
    pub fn lower_mem_tiles_for_matrices(
        &self,
        kernel_index: usize,
        constant_values: &[u32],
    ) -> Result<Option<Self>, ValidationError> {
        self.lower_mem_tiles_impl(kernel_index, constant_values, true, false)
    }
    /// Preserve matrix views and collective copies for target-specific emission.
    pub fn lower_scalar_mem_tile_accesses(
        &self,
        kernel_index: usize,
        constant_values: &[u32],
    ) -> Result<Option<Self>, ValidationError> {
        self.lower_mem_tiles_impl(kernel_index, constant_values, true, true)
    }
    fn lower_mem_tiles_impl(
        &self,
        kernel_index: usize,
        constant_values: &[u32],
        preserve: bool,
        preserve_copies: bool,
    ) -> Result<Option<Self>, ValidationError> {
        let has_views = self
            .module
            .kernels
            .iter()
            .map(|k| &k.routine)
            .chain(self.module.functions.iter().map(|f| &f.routine))
            .any(|r| {
                r.header.variables.iter().any(|v| {
                    matches!(
                        v,
                        Variable::Value {
                            ty: Type::MemTile { .. },
                            ..
                        }
                    )
                })
            });
        if !has_views {
            return Ok(None);
        }
        let specialized = self
            .specialize_kernel(kernel_index, constant_values)
            .map_err(|e| ValidationError(e.to_string()))?;
        let mut module = Module {
            kernels: vec![self.module.kernels[kernel_index].clone()],
            functions: self
                .module
                .functions
                .iter()
                .filter(|f| {
                    specialized
                        .functions
                        .keys()
                        .any(|instance| instance.function == f.id)
                })
                .cloned()
                .collect(),
        };
        lower_routine(
            &mut module.kernels[0].routine,
            specialized.kernel.constants.clone(),
            preserve,
            preserve_copies,
        )?;
        for function in &mut module.functions {
            lower_routine(
                &mut function.routine,
                BTreeMap::new(),
                preserve,
                preserve_copies,
            )?;
        }
        let lowered = Self { module };
        #[cfg(debug_assertions)]
        lowered.module.clone().validate()?;
        Ok(Some(lowered))
    }
}
fn lower_routine(
    r: &mut Routine,
    constants: BTreeMap<ConstantId, u32>,
    preserve: bool,
    preserve_copies: bool,
) -> Result<(), ValidationError> {
    if !r.header.variables.iter().any(|v| {
        matches!(
            v,
            Variable::Value {
                ty: Type::MemTile { .. },
                ..
            }
        )
    }) {
        return Ok(());
    }
    let definitions = r
        .body
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|i| {
            if let Instruction::Value { result, op } = i {
                Some((*result, op.clone()))
            } else {
                None
            }
        })
        .collect();
    let next = r
        .header
        .variables
        .iter()
        .filter_map(|v| {
            if let Variable::Value { id, .. } = v {
                Some(id.0)
            } else {
                None
            }
        })
        .max();
    let storage_lengths = r
        .header
        .variables
        .iter()
        .filter_map(|v| {
            if let Variable::Storage { id, length, .. } = v {
                Some((*id, *length))
            } else {
                None
            }
        })
        .collect();
    let mut l = Lower {
        definitions,
        constants,
        storage_lengths,
        next: next
            .map_or(Some(0), |n| n.checked_add(1))
            .ok_or_else(|| ValidationError("no room for tile addressing values".into()))?,
        variables: vec![],
        instructions: vec![],
    };
    let tile_ids: std::collections::BTreeSet<_> = r
        .header
        .variables
        .iter()
        .filter_map(|v| {
            if let Variable::Value {
                id,
                ty: Type::MemTile { .. },
            } = v
            {
                Some(*id)
            } else {
                None
            }
        })
        .collect();
    let mut next_block = r
        .body
        .blocks
        .iter()
        .map(|b| b.id.0)
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or_else(|| ValidationError("no room for tile copy blocks".into()))?;
    let mut blocks = vec![];
    for mut block in std::mem::take(&mut r.body.blocks) {
        let mut current = block.id;
        let mut arguments = std::mem::take(&mut block.arguments);
        for instruction in std::mem::take(&mut block.instructions) {
            match instruction {
                Instruction::Value { result, op } if tile_ids.contains(&result) => {
                    // Check static slice legality even for an unused view, but
                    // keep addressing fused into consumers rather than view construction.
                    let checkpoint = (l.instructions.len(), l.variables.len(), l.next);
                    l.view(Operand::Value(result))?;
                    l.instructions.truncate(checkpoint.0);
                    l.variables.truncate(checkpoint.1);
                    l.next = checkpoint.2;
                    if preserve {
                        l.instructions.push(Instruction::Value { result, op })
                    }
                }
                Instruction::Value {
                    result,
                    op: ValueOp::TileLoad { view, index },
                } => {
                    let view = l.view(view)?;
                    let index = l.index(view, index)?;
                    l.instructions.push(Instruction::Value {
                        result,
                        op: ValueOp::Load {
                            buffer: view.buffer,
                            index,
                        },
                    });
                }
                Instruction::TileCopy {
                    source,
                    destination,
                } if !preserve_copies => {
                    if matches!(block.merge, Some(Merge::Loop { .. })) {
                        return Err(ValidationError(
                            "tile copy in a loop header must be moved into the loop body".into(),
                        ));
                    }
                    if let Some((start, loop_blocks, merge)) =
                        l.copy(source, destination, &mut next_block)?
                    {
                        blocks.push(Block {
                            id: current,
                            arguments: std::mem::take(&mut arguments),
                            instructions: std::mem::take(&mut l.instructions),
                            merge: None,
                            terminator: Terminator::Branch(Edge {
                                target: loop_blocks[0].id,
                                arguments: vec![start],
                            }),
                        });
                        blocks.extend(loop_blocks);
                        current = merge;
                    }
                }
                Instruction::TileStore { view, index, value } => {
                    let view = l.view(view)?;
                    let index = l.index(view, index)?;
                    l.instructions.push(Instruction::Store {
                        buffer: view.buffer,
                        index,
                        value,
                    });
                }
                other => l.instructions.push(other),
            }
        }
        blocks.push(Block {
            id: current,
            arguments,
            instructions: std::mem::take(&mut l.instructions),
            merge: block.merge,
            terminator: block.terminator,
        });
    }
    r.body.blocks = blocks;
    r.header
        .variables
        .retain(|v| preserve || !matches!(v, Variable::Value { id, .. } if tile_ids.contains(id)));
    r.header.variables.extend(l.variables);
    Ok(())
}
