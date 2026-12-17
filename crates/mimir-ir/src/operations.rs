//! Shared contracts for operations in the frontend registry.
use crate::flat::{Access, AddressSpace, MatrixRole, Operand, ScalarType, Type};

mod builder;
pub use builder::{matmul_add, tile_copy};

#[derive(Clone, Copy, Debug)]
pub enum OperandType {
    /// The Rust resolver does not track address spaces. Flat IR always has one.
    MemoryTile {
        element: ScalarType,
        access: Access,
        space: Option<AddressSpace>,
    },
    RegisterTile {
        element: ScalarType,
        role: MatrixRole,
    },
    Other,
}

impl From<Type> for OperandType {
    fn from(ty: Type) -> Self {
        match ty {
            Type::MemTile {
                element,
                access,
                space,
            } => Self::MemoryTile {
                element,
                access,
                space: Some(space),
            },
            Type::RegTile { element, role } => Self::RegisterTile { element, role },
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TypedOperand {
    pub operand: Operand,
    pub ty: Type,
}

impl From<(Operand, Type)> for TypedOperand {
    fn from((operand, ty): (Operand, Type)) -> Self {
        Self { operand, ty }
    }
}

#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("{message}")]
pub struct OperationError {
    /// Argument to highlight, if the error concerns one operand.
    pub operand: Option<usize>,
    pub message: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Collective {
    Workgroup,
}

/// Rust surface syntax and its adapter from GPU source expressions.
#[derive(Clone, Copy, Debug)]
pub struct Checking {
    pub visibility: CheckingVisibility,
    pub element_bound: ElementBound,
    pub argument_passing: &'static [ArgumentPassing],
    pub trap: &'static str,
    pub docs: &'static [&'static str],
    pub export_in_checking: bool,
    pub export_at_root: bool,
}

#[derive(Clone, Copy, Debug)]
pub enum CheckingVisibility {
    Public,
    Crate,
    Private,
}

#[derive(Clone, Copy, Debug)]
pub enum ElementBound {
    Unbounded,
    Copy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgumentPassing {
    Value,
    Borrow,
    BorrowMut,
}

#[derive(Clone, Copy, Debug)]
pub enum CheckingAccess {
    Generic,
    ReadOnly,
    ReadWrite,
}

#[derive(Clone, Copy)]
pub struct Operation {
    pub name: &'static str,
    pub result_from: Option<usize>,
    pub collective: Option<Collective>,
    pub arity_error: &'static str,
    pub checking: Checking,
    operands: &'static [OperandRule],
    space_error: Option<&'static str>,
}

impl Operation {
    pub const fn arity(self) -> usize {
        self.operands.len()
    }

    pub fn check(self, operands: &[OperandType]) -> Result<Option<OperandType>, OperationError> {
        if operands.len() != self.arity() {
            return Err(OperationError {
                operand: None,
                message: self.arity_error,
            });
        }
        let mut generic = None;
        for (index, (rule, operand)) in self.operands.iter().zip(operands).enumerate() {
            let element = rule
                .kind
                .check(*operand, self.space_error)
                .map_err(|message| OperationError {
                    operand: Some(index),
                    message,
                })?;
            let expected = match rule.element {
                Element::T => *generic.get_or_insert(element),
                Element::F32 => ScalarType::F32,
            };
            if element != expected {
                return Err(OperationError {
                    operand: Some(index),
                    message: match rule.element {
                        Element::T => "operation operand element types must match",
                        Element::F32 => "operation operand requires f32 elements",
                    },
                });
            }
        }
        Ok(self.result_from.map(|index| operands[index]))
    }

    pub fn operand_name(self, index: usize) -> &'static str {
        self.operands[index].name
    }

    pub const fn operands(self) -> &'static [OperandRule] {
        self.operands
    }
}

#[derive(Clone, Copy)]
pub struct OperandRule {
    pub name: &'static str,
    pub element: Element,
    pub kind: Kind,
}

#[derive(Clone, Copy)]
pub enum Element {
    T,
    F32,
}

#[derive(Clone, Copy)]
pub enum Permission {
    Read,
    Write,
}

#[derive(Clone, Copy)]
pub enum Kind {
    MemoryTile {
        access: Permission,
        space: AddressSpace,
        checking_access: CheckingAccess,
    },
    RegisterTile {
        role: MatrixRole,
        float: bool,
        role_error: &'static str,
    },
}

impl Kind {
    fn check(
        self,
        operand: OperandType,
        space_error: Option<&'static str>,
    ) -> Result<ScalarType, &'static str> {
        match (self, operand) {
            (
                Self::MemoryTile { access, space, .. },
                OperandType::MemoryTile {
                    element,
                    access: actual,
                    space: actual_space,
                },
            ) => {
                if actual_space.is_some_and(|actual| actual != space) {
                    return Err(space_error.unwrap_or("memory tile is in the wrong address space"));
                }
                match access {
                    Permission::Read if !actual.can_read() => {
                        Err("operation requires a readable tile")
                    }
                    Permission::Write if !actual.can_write() => {
                        Err("operation requires a writable destination")
                    }
                    _ => Ok(element),
                }
            }
            (
                Self::RegisterTile {
                    role,
                    float,
                    role_error,
                },
                OperandType::RegisterTile {
                    element,
                    role: actual,
                },
            ) => {
                if role != actual {
                    return Err(role_error);
                }
                if float && !element.is_float() {
                    return Err("register tile requires floating-point elements");
                }
                Ok(element)
            }
            (Self::MemoryTile { .. }, _) => Err("expected memory tile"),
            (Self::RegisterTile { .. }, _) => Err("expected register tile"),
        }
    }
}

include!(concat!(env!("OUT_DIR"), "/operations.rs"));
