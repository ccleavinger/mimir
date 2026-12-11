//! Statically assigned scalar SSA fragments for a proven full subgroup.
//! Operand snapshots stay owning values; shuffles fetch those snapshots even
//! after their source buffers change. All lanes run every reduction iteration.
use super::*;
impl Lower {
    fn lane(&mut self) -> Operand {
        self.value(
            ScalarType::U32,
            ValueOp::Builtin {
                builtin: Builtin::SubgroupLocalId,
                axis: Axis::X,
            },
        )
    }
    fn predicate(&mut self, op: BinaryOp, lhs: Operand, rhs: Operand) -> Operand {
        self.value(ScalarType::Bool, ValueOp::Binary { op, lhs, rhs })
    }
    fn conditional_value(
        &mut self,
        condition: Operand,
        ty: ScalarType,
        otherwise: Operand,
        body: impl FnOnce(&mut Self) -> Result<Operand, ValidationError>,
    ) -> Result<Operand, ValidationError> {
        let run = self.block();
        let merge = self.block();
        let id = ValueId(self.next_value);
        self.next_value += 1;
        self.variables.push(Variable::Value {
            id,
            ty: Type::Scalar(ty),
        });
        self.blocks[merge].arguments.push(id);
        let mut no = self.edge(merge);
        no.arguments.push(otherwise);
        self.blocks[self.current].merge = Some(Merge::Selection {
            merge: self.blocks[merge].id,
        });
        self.blocks[self.current].terminator = Terminator::Conditional {
            condition,
            then_edge: self.edge(run),
            else_edge: no,
        };
        self.current = run;
        let value = body(self)?;
        let mut edge = self.edge(merge);
        edge.arguments.push(value);
        self.blocks[self.current].terminator = Terminator::Branch(edge);
        self.current = merge;
        Ok(Operand::Value(id))
    }
    /// Keep the running f32 reduction in an SSA loop argument instead of a
    /// dynamically indexed private array load/store on every K iteration.
    pub(super) fn fold_for(
        &mut self,
        end: u32,
        initial: Operand,
        body: impl FnOnce(&mut Self, Operand, Operand) -> Result<Operand, ValidationError>,
    ) -> Result<Operand, ValidationError> {
        let head = self.block();
        let run = self.block();
        let cont = self.block();
        let merge = self.block();
        let index_id = ValueId(self.next_value);
        let acc_id = ValueId(self.next_value + 1);
        self.next_value += 2;
        for (id, ty) in [(index_id, ScalarType::U32), (acc_id, ScalarType::F32)] {
            self.variables.push(Variable::Value {
                id,
                ty: Type::Scalar(ty),
            });
        }
        let mut start = self.edge(head);
        start.arguments = vec![u(0), initial];
        self.blocks[self.current].terminator = Terminator::Branch(start);
        self.blocks[head].arguments = vec![index_id, acc_id];
        self.current = head;
        let index = Operand::Value(index_id);
        let accumulator = Operand::Value(acc_id);
        let condition = self.predicate(BinaryOp::Lt, index, u(end));
        self.blocks[head].merge = Some(Merge::Loop {
            merge: self.blocks[merge].id,
            continuing: self.blocks[cont].id,
        });
        self.blocks[head].terminator = Terminator::Conditional {
            condition,
            then_edge: self.edge(run),
            else_edge: self.edge(merge),
        };
        self.current = run;
        let value = body(self, index, accumulator)?;
        self.branch(cont);
        self.current = cont;
        let next = self.binary(BinaryOp::Add, index, u(1));
        let mut back = self.edge(head);
        back.arguments = vec![next, value];
        self.blocks[cont].terminator = Terminator::Branch(back);
        self.current = merge;
        Ok(accumulator)
    }
    fn fragment_read(&mut self, tile: Tile, index: Operand) -> Result<Operand, ValidationError> {
        debug_assert!(tile.fragment);
        let shuffled = |lower: &mut Self, value, index| {
            lower.value(tile.element, ValueOp::SubgroupShuffle { value, index })
        };
        let Some(extra) = tile.extra else {
            return Ok(shuffled(self, tile.storage, index));
        };
        let size = u(self
            .subgroup
            .expect("fragment lowering has a subgroup size"));
        let lane = self.binary(BinaryOp::Rem, index, size);
        let low = shuffled(self, tile.storage, lane);
        let high = shuffled(self, extra, lane);
        let in_second = self.predicate(BinaryOp::Ge, index, size);
        self.conditional_value(in_second, tile.element, low, |_| Ok(high))
    }

    fn fragment_index(&mut self, offset: u32) -> Operand {
        let lane = self.lane();
        if offset == 0 {
            lane
        } else {
            self.binary(BinaryOp::Add, lane, u(offset))
        }
    }

    fn load_fragment(
        &mut self,
        view: Operand,
        shape: [u32; 2],
        element: ScalarType,
        offset: u32,
    ) -> Result<Operand, ValidationError> {
        let index = self.fragment_index(offset);
        let valid = self.predicate(BinaryOp::Lt, index, u(shape[0] * shape[1]));
        let zero = Operand::Literal(match element {
            ScalarType::F32 => Literal::F32(0),
            ScalarType::F16 => Literal::F16(0),
            ScalarType::BF16 => Literal::BF16(0),
            _ => unreachable!(),
        });
        self.conditional_value(valid, element, zero, |lower| {
            let row = lower.binary(BinaryOp::Div, index, u(shape[1]));
            let col = lower.binary(BinaryOp::Rem, index, u(shape[1]));
            Ok(lower.value(
                element,
                ValueOp::TileLoad {
                    view,
                    index: [row, col],
                },
            ))
        })
    }

    fn multiply_fragment(
        &mut self,
        a: Tile,
        b: Tile,
        c: Tile,
        initial: Operand,
        offset: u32,
    ) -> Result<Operand, ValidationError> {
        let index = self.fragment_index(offset);
        // Surplus lanes execute shuffles and later skip their stores.
        let index = self.value(
            ScalarType::U32,
            ValueOp::BinaryIntrinsic {
                op: BinaryIntrinsic::Min,
                args: [index, u(c.shape[0] * c.shape[1] - 1)],
            },
        );
        let row = self.binary(BinaryOp::Div, index, u(c.shape[1]));
        let col = self.binary(BinaryOp::Rem, index, u(c.shape[1]));
        let base = self.binary(BinaryOp::Mul, row, u(a.shape[1]));
        self.fold_for(a.shape[1], initial, |lower, k, acc| {
            let ai = lower.binary(BinaryOp::Add, base, k);
            let bi = lower.binary(BinaryOp::Mul, k, u(b.shape[1]));
            let bi = lower.binary(BinaryOp::Add, bi, col);
            let av = lower.fragment_read(a, ai)?;
            let av = lower.cast(av, a.element);
            let bv = lower.fragment_read(b, bi)?;
            let bv = lower.cast(bv, b.element);
            let product = lower.value(
                ScalarType::F32,
                ValueOp::Binary {
                    op: BinaryOp::Mul,
                    lhs: av,
                    rhs: bv,
                },
            );
            Ok(lower.value(
                ScalarType::F32,
                ValueOp::Binary {
                    op: BinaryOp::Add,
                    lhs: acc,
                    rhs: product,
                },
            ))
        })
    }

    fn store_fragment(&mut self, tile: Tile, view: Operand, value: Operand, offset: u32) {
        let index = self.fragment_index(offset);
        let valid = self.predicate(BinaryOp::Lt, index, u(tile.shape[0] * tile.shape[1]));
        let run = self.block();
        let merge = self.block();
        self.blocks[self.current].merge = Some(Merge::Selection {
            merge: self.blocks[merge].id,
        });
        self.blocks[self.current].terminator = Terminator::Conditional {
            condition: valid,
            then_edge: self.edge(run),
            else_edge: self.edge(merge),
        };
        self.current = run;
        let row = self.binary(BinaryOp::Div, index, u(tile.shape[1]));
        let col = self.binary(BinaryOp::Rem, index, u(tile.shape[1]));
        self.emit(Instruction::TileStore {
            view,
            index: [row, col],
            value,
        });
        self.branch(merge);
        self.current = merge;
    }

    pub(super) fn subgroup_instruction(
        &mut self,
        i: &Instruction,
        types: &BTreeMap<ValueId, Type>,
    ) -> Result<bool, ValidationError> {
        let size = self
            .subgroup
            .expect("fragment lowering has a subgroup size");
        match i {
            Instruction::Value { result, op }
                if matches!(types.get(result), Some(Type::RegTile { .. })) =>
            {
                let Type::RegTile { element, .. } = types[result] else {
                    unreachable!()
                };
                let (shape, storage, extra) = match op {
                    ValueOp::Copy(_) => return Ok(false),
                    ValueOp::MatFill { shape, value } => {
                        let shape = self.shape(*shape)?;
                        (
                            shape,
                            *value,
                            (shape[0] * shape[1] > size).then_some(*value),
                        )
                    }
                    ValueOp::MatLoad { shape, view, .. } => {
                        let shape = self.shape(*shape)?;
                        self.check_view(*view, shape)?;
                        let storage = self.load_fragment(*view, shape, element, 0)?;
                        let extra = (shape[0] * shape[1] > size)
                            .then(|| self.load_fragment(*view, shape, element, size))
                            .transpose()?;
                        (shape, storage, extra)
                    }
                    ValueOp::MatMulAdd { a, b, accumulator } => {
                        let a = self.tile(*a)?;
                        let b = self.tile(*b)?;
                        let c = self.tile(*accumulator)?;
                        if a.shape[1] != b.shape[0] || c.shape != [a.shape[0], b.shape[1]] {
                            return Err(err("matrix multiply dimensions must be A[M,K], B[K,N], accumulator[M,N]"));
                        }
                        let storage = self.multiply_fragment(a, b, c, c.storage, 0)?;
                        let extra = c
                            .extra
                            .map(|initial| self.multiply_fragment(a, b, c, initial, size))
                            .transpose()?;
                        (c.shape, storage, extra)
                    }
                    _ => return Err(err("invalid register tile definition")),
                };
                self.tiles.insert(
                    *result,
                    Tile {
                        storage,
                        extra,
                        shape,
                        element,
                        fragment: true,
                    },
                );
                Ok(true)
            }
            Instruction::MatStore { tile, view } => {
                let tile = self.tile(*tile)?;
                self.check_view(*view, tile.shape)?;
                self.store_fragment(tile, *view, tile.storage, 0);
                if let Some(extra) = tile.extra {
                    self.store_fragment(tile, *view, extra, size);
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}
