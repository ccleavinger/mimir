use super::*;

type Locals = std::collections::BTreeMap<LocalId, (ir::Operand, ir::Type)>;

fn assigned_tiles(body: &MimirKernelBlock) -> std::collections::BTreeSet<LocalId> {
    let mut result = std::collections::BTreeSet::new();
    let mut pending = vec![body];
    while let Some(body) = pending.pop() {
        for statement in body {
            match &statement.stmt {
                MimirKernelStmt::RegTile {
                    binding,
                    declaration: None,
                    ..
                } => {
                    result.insert(binding.id);
                }
                MimirKernelStmt::RangeFor { body, .. } | MimirKernelStmt::Block(body) => {
                    pending.push(body)
                }
                MimirKernelStmt::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    pending.push(then_branch);
                    pending.extend(else_branch);
                }
                MimirKernelStmt::Capability {
                    capable, fallback, ..
                } => {
                    pending.extend([capable, fallback]);
                }
                _ => {}
            }
        }
    }
    result
}

// Explicit continuations preserve lexical control flow without recursive
// statement lowering. A return terminates its sequence but still executes the
// structural continuation responsible for merge/continue placeholders.
enum Work<'a> {
    Next(&'a [RichKernelStmt]),
    Then {
        otherwise: &'a [RichKernelStmt],
        no: usize,
        merge: usize,
        before: Locals,
    },
    Else {
        then_end: Option<(usize, Locals)>,
        before: Locals,
        merge: usize,
    },
    Continue {
        header: usize,
        continuing: usize,
        merge: usize,
        index: ir::Operand,
        buffer: ir::Operand,
        step: ir::Operand,
        ty: ir::Type,
        carried: Vec<LocalId>,
        header_locals: Locals,
    },
}

impl RoutineBuilder {
    fn tile_argument(&mut self, block: usize, ty: ir::Type) -> ir::Operand {
        let id = ir::ValueId(self.next_value);
        self.next_value += 1;
        self.header.variables.push(ir::Variable::Value { id, ty });
        self.blocks[block].arguments.push(id);
        ir::Operand::Value(id)
    }

    fn branch_with(&mut self, from: usize, target: usize, arguments: Vec<ir::Operand>) {
        self.blocks[from].terminator = ir::Terminator::Branch(ir::Edge {
            target: ir::BlockId(target as u32),
            arguments,
        });
    }

    pub(super) fn statements(&mut self, stmts: &MimirKernelBlock) -> Result<bool, LoweringError> {
        let mut work = vec![Work::Next(stmts)];
        let mut live = true;

        while let Some(next) = work.pop() {
            match next {
                Work::Next(stmts) => {
                    if !live {
                        continue;
                    }

                    let Some((s, rest)) = stmts.split_first() else {
                        continue;
                    };

                    work.push(Work::Next(rest));
                    match &s.stmt {
                        MimirKernelStmt::Capability {
                            capability,
                            witness,
                            capable,
                            fallback,
                        } => {
                            let header = self.current;
                            let yes = self.block();
                            let no = self.block();
                            let merge = self.block();

                            self.blocks[header].merge = Some(ir::Merge::Selection {
                                merge: ir::BlockId(merge as u32),
                            });

                            self.blocks[header].terminator = ir::Terminator::SwitchCap {
                                capability: *capability,
                                capable: Self::edge(yes),
                                fallback: Self::edge(no),
                            };

                            let id = ir::ValueId(self.next_value);
                            self.next_value += 1;

                            let ty = ir::Type::Capability(*capability);

                            self.header.variables.push(ir::Variable::Value { id, ty });
                            self.blocks[yes].arguments.push(id);
                            let before = self.locals.clone();
                            self.locals.insert(witness.id, (ir::Operand::Value(id), ty));
                            self.current = yes;

                            work.push(Work::Then {
                                otherwise: fallback,
                                no,
                                merge,
                                before,
                            });
                            work.push(Work::Next(capable));
                        }
                        MimirKernelStmt::CapabilityAlias {
                            binding,
                            capability,
                            source,
                        } => {
                            let ty = ir::Type::Capability(*capability);
                            let value = self.value(ty, ir::ValueOp::Copy(self.locals[source].0));

                            self.locals.insert(binding.id, (value, ty));
                        }
                        MimirKernelStmt::RequireCapability {
                            capability,
                            witness,
                        } => self.emit(ir::Instruction::RequireCapability {
                            capability: *capability,
                            witness: self.locals[witness].0,
                        }),
                        MimirKernelStmt::CompileError(message) => {
                            self.blocks[self.current].terminator =
                                ir::Terminator::CompileError(message.clone());
                            live = false;
                        }
                        MimirKernelStmt::RegTile {
                            binding,
                            element,
                            role,
                            value,
                            ..
                        } => {
                            let op = match value {
                                RegTileExpr::Fill { shape, value } => ir::ValueOp::MatFill {
                                    shape: [self.expr(&shape[0])?.0, self.expr(&shape[1])?.0],
                                    value: self.expr(value)?.0,
                                },
                                RegTileExpr::Load { shape, view } => ir::ValueOp::MatLoad {
                                    role: *role,
                                    shape: [self.expr(&shape[0])?.0, self.expr(&shape[1])?.0],
                                    view: self.locals[view].0,
                                },
                                RegTileExpr::MulAdd {
                                    a,
                                    b,
                                    accumulator,
                                    cuda_witness,
                                } => {
                                    if let Some((witness, capability)) = cuda_witness {
                                        self.emit(ir::Instruction::RequireCapability {
                                            capability: *capability,
                                            witness: self.locals[witness].0,
                                        });
                                        self.emit(match capability {
                                            ir::CapabilityKind::MmaSync => {
                                                ir::Instruction::RequireCudaMma
                                            }
                                            ir::CapabilityKind::Wmma => {
                                                ir::Instruction::RequireCudaWmma
                                            }
                                            _ => unreachable!("checked CUDA matrix witness"),
                                        });
                                    }
                                    mimir_ir::operations::matmul_add(
                                        self.locals[a].into(),
                                        self.locals[b].into(),
                                        self.locals[accumulator].into(),
                                    )
                                    .map_err(|error| LoweringError {
                                        span: s.span.clone(),
                                        message: error.to_string(),
                                    })?
                                    .0
                                }
                                RegTileExpr::Alias(source) => {
                                    ir::ValueOp::Copy(self.locals[source].0)
                                }
                            };

                            let ty = ir::Type::RegTile {
                                element: scalar(*element),
                                role: *role,
                            };
                            let value = self.value(ty, op);

                            self.locals.insert(binding.id, (value, ty));
                        }
                        MimirKernelStmt::MatStore { tile, view } => {
                            self.emit(ir::Instruction::MatStore {
                                tile: self.locals[tile].0,
                                view: self.locals[view].0,
                            })
                        }
                        MimirKernelStmt::MemTile {
                            binding,
                            element,
                            access,
                            view,
                        } => {
                            let (op, source) = match view {
                                MemTileExpr::FromBuffer {
                                    buffer,
                                    shape,
                                    strides,
                                    layout,
                                } => {
                                    let buffer = self.locals[buffer].0;
                                    let shape = [self.expr(&shape[0])?.0, self.expr(&shape[1])?.0];
                                    let strides = match layout {
                                        ir::TileLayout::RowMajor => {
                                            [shape[1], ir::Operand::Literal(ir::Literal::U32(1))]
                                        }
                                        ir::TileLayout::ColMajor => {
                                            [ir::Operand::Literal(ir::Literal::U32(1)), shape[0]]
                                        }
                                        ir::TileLayout::Strided => {
                                            [self.expr(&strides[0])?.0, self.expr(&strides[1])?.0]
                                        }
                                    };

                                    (
                                        ir::ValueOp::MemTile {
                                            buffer,
                                            shape,
                                            strides,
                                            layout: *layout,
                                            access: if *access == Mutability::Mutable {
                                                ir::Access::ReadWrite
                                            } else {
                                                ir::Access::Read
                                            },
                                        },
                                        buffer,
                                    )
                                }
                                MemTileExpr::Slice {
                                    view,
                                    origin,
                                    shape,
                                } => {
                                    let view = self.locals[view].0;

                                    (
                                        ir::ValueOp::TileSlice {
                                            view,
                                            origin: [
                                                self.expr(&origin[0])?.0,
                                                self.expr(&origin[1])?.0,
                                            ],
                                            shape: [
                                                self.expr(&shape[0])?.0,
                                                self.expr(&shape[1])?.0,
                                            ],
                                        },
                                        view,
                                    )
                                }
                                MemTileExpr::Transpose { view } => {
                                    let view = self.locals[view].0;

                                    (ir::ValueOp::TileTranspose { view }, view)
                                }
                            };

                            let source_type =
                                self.locals.values().find(|(o, _)| *o == source).unwrap().1;

                            let space = match source_type {
                                ir::Type::Buffer { space, .. }
                                | ir::Type::MemTile { space, .. } => space,
                                _ => unreachable!(),
                            };

                            let ty = ir::Type::MemTile {
                                element: scalar(*element),
                                space,
                                access: if *access == Mutability::Mutable {
                                    ir::Access::ReadWrite
                                } else {
                                    ir::Access::Read
                                },
                            };

                            let value = self.value(ty, op);

                            self.locals.insert(binding.id, (value, ty));
                        }
                        MimirKernelStmt::TileCopy {
                            source,
                            destination,
                        } => {
                            let copy = mimir_ir::operations::tile_copy(
                                self.locals[source].into(),
                                self.locals[destination].into(),
                            )
                            .map_err(|error| LoweringError {
                                span: s.span.clone(),
                                message: error.to_string(),
                            })?;
                            self.emit(copy);
                        }
                        MimirKernelStmt::TileStore { view, index, value } => {
                            let view = self.locals[view].0;
                            let index = [self.expr(&index[0])?.0, self.expr(&index[1])?.0];
                            let value = self.expr(value)?.0;

                            self.emit(ir::Instruction::TileStore { view, index, value });
                        }
                        MimirKernelStmt::Let {
                            binding, ty, value, ..
                        } => {
                            let (value, _) = self.expr(value)?;
                            let t = scalar(*ty);
                            let buffer = self.storage(
                                t,
                                ir::AddressSpace::Local,
                                ir::ConstantOperand::Literal(1),
                            );

                            self.emit(ir::Instruction::Store {
                                buffer,
                                index: ir::Operand::Literal(ir::Literal::U32(0)),
                                value,
                            });
                            self.locals
                                .insert(binding.id, (buffer, ir::Type::Scalar(t)));
                        }
                        MimirKernelStmt::SharedMem {
                            binding,
                            element,
                            length,
                        } => {
                            let length = self.constant(length)?;
                            let element = scalar(*element);
                            let buffer = self.storage(element, ir::AddressSpace::Workgroup, length);

                            self.locals.insert(
                                binding.id,
                                (
                                    buffer,
                                    ir::Type::Buffer {
                                        element,
                                        space: ir::AddressSpace::Workgroup,
                                        access: ir::Access::ReadWrite,
                                    },
                                ),
                            );
                        }
                        MimirKernelStmt::Assign { target, value } => {
                            let (value, _) = self.expr(value)?;
                            let (buffer, index) = match target {
                                AssignTarget::Var(id) => {
                                    (self.locals[id].0, ir::Operand::Literal(ir::Literal::U32(0)))
                                }
                                AssignTarget::Index { array, index } => {
                                    let (index, _) = self.expr(index)?;
                                    (self.locals[array].0, index)
                                }
                            };

                            self.emit(ir::Instruction::Store {
                                buffer,
                                index,
                                value,
                            });
                        }
                        MimirKernelStmt::Syncthreads => self.emit(ir::Instruction::Barrier),
                        MimirKernelStmt::ReturnValue(v) => {
                            let (value, _) = self.expr(v)?;
                            self.blocks[self.current].terminator =
                                ir::Terminator::Return(Some(value));

                            live = false;
                        }
                        MimirKernelStmt::Return => {
                            self.blocks[self.current].terminator = ir::Terminator::Return(None);

                            live = false;
                        }
                        MimirKernelStmt::Block(body) => work.push(Work::Next(body)),
                        MimirKernelStmt::If {
                            condition,
                            then_branch,
                            else_branch,
                        } => {
                            let (condition, _) = self.expr(condition)?;
                            let header = self.current;
                            let yes = self.block();
                            let no = self.block();
                            let merge = self.block();

                            self.blocks[header].merge = Some(ir::Merge::Selection {
                                merge: ir::BlockId(merge as u32),
                            });
                            self.blocks[header].terminator = ir::Terminator::Conditional {
                                condition,
                                then_edge: Self::edge(yes),
                                else_edge: Self::edge(no),
                            };
                            self.current = yes;

                            work.push(Work::Then {
                                otherwise: else_branch.as_deref().unwrap_or(&[]),
                                no,
                                merge,
                                before: self.locals.clone(),
                            });
                            work.push(Work::Next(then_branch));
                        }
                        MimirKernelStmt::RangeFor {
                            binding,
                            start,
                            end,
                            step,
                            body,
                        } => {
                            let (start, t) = self.expr(start)?;
                            let (end, _) = self.expr(end)?;
                            let step = if let Some(step) = step {
                                self.expr(step)?.0
                            } else {
                                ir::Operand::Literal(match t {
                                    ir::Type::Scalar(ir::ScalarType::I32) => ir::Literal::I32(1),
                                    _ => ir::Literal::U32(1),
                                })
                            };

                            let ir::Type::Scalar(element) = t else {
                                return self.fail(&s.span, "loop index must be scalar");
                            };
                            let buffer = self.storage(
                                element,
                                ir::AddressSpace::Local,
                                ir::ConstantOperand::Literal(1),
                            );
                            let zero = ir::Operand::Literal(ir::Literal::U32(0));

                            self.emit(ir::Instruction::Store {
                                buffer,
                                index: zero,
                                value: start,
                            });

                            self.locals.insert(binding.id, (buffer, t));

                            let header = self.block();
                            let run = self.block();
                            let continuing = self.block();
                            let merge = self.block();

                            let carried: Vec<_> = assigned_tiles(body)
                                .into_iter()
                                .filter(|id| self.locals.contains_key(id))
                                .collect();
                            let initial = carried.iter().map(|id| self.locals[id].0).collect();
                            self.branch_with(self.current, header, initial);
                            for id in &carried {
                                let ty = self.locals[id].1;
                                let value = self.tile_argument(header, ty);
                                self.locals.insert(*id, (value, ty));
                            }
                            let header_locals = self.locals.clone();
                            self.current = header;

                            let index = self.value(
                                t,
                                ir::ValueOp::Load {
                                    buffer,
                                    index: zero,
                                },
                            );

                            let condition = self.value(
                                ir::Type::Scalar(ir::ScalarType::Bool),
                                ir::ValueOp::Binary {
                                    op: ir::BinaryOp::Lt,
                                    lhs: index,
                                    rhs: end,
                                },
                            );

                            self.blocks[header].merge = Some(ir::Merge::Loop {
                                merge: ir::BlockId(merge as u32),
                                continuing: ir::BlockId(continuing as u32),
                            });
                            self.blocks[header].terminator = ir::Terminator::Conditional {
                                condition,
                                then_edge: Self::edge(run),
                                else_edge: Self::edge(merge),
                            };
                            self.current = run;

                            work.push(Work::Continue {
                                header,
                                continuing,
                                merge,
                                index,
                                buffer,
                                step,
                                ty: t,
                                carried,
                                header_locals,
                            });
                            work.push(Work::Next(body));
                        }
                    }
                }
                Work::Then {
                    otherwise,
                    no,
                    merge,
                    before,
                } => {
                    let then_end = live.then(|| (self.current, self.locals.clone()));
                    self.current = no;
                    self.locals = before.clone();
                    live = true;

                    work.push(Work::Else {
                        then_end,
                        before,
                        merge,
                    });
                    work.push(Work::Next(otherwise));
                }
                Work::Else {
                    then_end,
                    mut before,
                    merge,
                } => {
                    let else_end = live.then(|| (self.current, self.locals.clone()));
                    if let (Some((yes, then_locals)), Some((no, else_locals))) =
                        (&then_end, &else_end)
                    {
                        let mut yes_args = vec![];
                        let mut no_args = vec![];
                        for (id, (value, ty)) in &mut before {
                            let a = then_locals[id].0;
                            let b = else_locals[id].0;
                            *value = if a == b {
                                a
                            } else {
                                yes_args.push(a);
                                no_args.push(b);
                                self.tile_argument(merge, *ty)
                            };
                        }
                        self.branch_with(*yes, merge, yes_args);
                        self.branch_with(*no, merge, no_args);
                    } else if let Some((from, locals)) = then_end.as_ref().or(else_end.as_ref()) {
                        self.branch_with(*from, merge, vec![]);
                        for (id, value) in &mut before {
                            *value = locals[id];
                        }
                    }
                    self.locals = before;
                    self.current = merge;
                    live = then_end.is_some() || else_end.is_some();
                }
                Work::Continue {
                    header,
                    continuing,
                    merge,
                    index,
                    buffer,
                    step,
                    ty,
                    carried,
                    header_locals,
                } => {
                    if live {
                        self.branch(continuing);
                        self.current = continuing;

                        let next = self.value(
                            ty,
                            ir::ValueOp::Binary {
                                op: ir::BinaryOp::Add,
                                lhs: index,
                                rhs: step,
                            },
                        );

                        self.emit(ir::Instruction::Store {
                            buffer,
                            index: ir::Operand::Literal(ir::Literal::U32(0)),
                            value: next,
                        });
                        let arguments = carried.iter().map(|id| self.locals[id].0).collect();
                        self.branch_with(self.current, header, arguments);
                    }

                    self.current = merge;
                    self.locals = header_locals;
                    live = true;
                }
            }
        }
        Ok(live)
    }
}
