//! Routine declarations and control flow.

use super::*;

impl Emitter<'_> {
    pub(crate) fn routine(mut self, routine: &Routine) -> ptx::Body {
        for parameter in &routine.header.parameters {
            self.parameters.insert(parameter.id, parameter.ty);
            let register = Register {
                id: RegisterId::Parameter(parameter.id.0),
                ty: register_type(parameter.ty),
            };
            self.declare(register);
            self.load_parameter(register, Parameter::Formal(parameter.id.0), parameter.ty);
        }
        for variable in &routine.header.variables {
            match *variable {
                Variable::Value { id, ty } => {
                    self.types.insert(id, ty);
                    match ty {
                        Type::MemTile { .. } => {}
                        Type::RegTile { role, .. } => {
                            let (_, slots) = self.fragment_type(id, role);
                            for slot in 0..slots {
                                self.declare(self.fragment_register(id, role, slot));
                            }
                        }
                        _ => self.declare(self.value_register(id)),
                    }
                }
                Variable::Storage {
                    id, element, space, ..
                } => {
                    let allocation = self.spec.allocations.iter().find(|a| a.id == id).unwrap();
                    self.storage.insert(
                        id,
                        Type::Buffer {
                            element,
                            space,
                            access: Access::ReadWrite,
                        },
                    );
                    let alignment = if let Some(plan) =
                        self.matrix.filter(|_| space == AddressSpace::Workgroup)
                    {
                        if plan.form == crate::matrix::CudaMatrixForm::Wmma {
                            32
                        } else {
                            16
                        }
                    } else {
                        4
                    };
                    let space = ptx_space(space);
                    self.body.declarations.push(ptx::Declaration::Storage {
                        space,
                        alignment,
                        id: id.0,
                        bytes: allocation.bytes,
                    });
                    let generic = Register {
                        id: RegisterId::Storage(id.0),
                        ty: Ty::U64,
                    };
                    self.declare(generic);
                    let address = self.temp(Ty::U64);
                    self.push(Statement::StorageAddress {
                        result: address,
                        storage: id.0,
                    });
                    self.push(Statement::ConvertAddress {
                        result: generic,
                        address: address.into(),
                        space,
                        to_space: false,
                    });
                }
            }
        }
        let body = &routine.body;
        self.branch(Label::Block(body.entry.0), None, false);
        for block in &body.blocks {
            self.mark(Label::Block(block.id.0));
            for (i, instruction) in block.instructions.iter().enumerate() {
                if self.matrix.is_some() && self.matrix_instruction(instruction) {
                    continue;
                }
                self.instruction(instruction, block.id, i);
            }
            match &block.terminator {
                Terminator::SwitchCap { .. } | Terminator::CompileError(_) => {
                    unreachable!("unpruned target terminator")
                }
                Terminator::Branch(edge) => self.edge(edge, body),
                Terminator::Conditional {
                    condition,
                    then_edge,
                    else_edge,
                } => {
                    let (condition, _) = self.operand(*condition);
                    let then_label = Label::Then(block.id.0);
                    self.branch(then_label, Some(condition), false);
                    self.edge(else_edge, body);
                    self.mark(then_label);
                    self.edge(then_edge, body);
                }
                Terminator::Return(value) => {
                    if let Some(value) = value {
                        self.store_parameter(Parameter::Return, *value);
                    }
                    self.push(Statement::Return);
                }
                Terminator::Unreachable => self.push(Statement::Trap),
            }
        }
        self.body
    }

    pub(super) fn edge(&mut self, edge: &Edge, body: &Body) {
        let target = body.blocks.iter().find(|b| b.id == edge.target).unwrap();
        let mut staged = Vec::new();
        // Snapshot the sources of the parallel assignment before writing any destinations.
        for (&dest, &source) in target.arguments.iter().zip(&edge.arguments) {
            if let Type::RegTile { role, .. } = self.types[&dest] {
                let Operand::Value(source) = source else {
                    unreachable!("validated tile")
                };
                let (ty, slots) = self.fragment_type(dest, role);
                for slot in 0..slots {
                    let temp = self.temp(ty);
                    self.emit(
                        ptx::mov(ty),
                        temp,
                        [self.fragment_register(source, role, slot).into()],
                    );
                    staged.push((self.fragment_register(dest, role, slot), temp));
                }
            } else {
                let dest = self.value_register(dest);
                let temp = self.temp(dest.ty);
                self.copy(temp, source);
                staged.push((dest, temp));
            }
        }
        for (dest, temp) in staged {
            self.emit(ptx::mov(dest.ty), dest, [temp.into()]);
        }
        self.branch(Label::Block(edge.target.0), None, false);
    }
}
