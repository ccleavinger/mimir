//! Ampere warp fragments for mma.sync.m16n8k16 with FP16 inputs.
use crate::{CompileError, Result};
use mimir_ir::flat::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixMode {
    Scalar,
    Auto,
    Native,
    Vectorized,
}

#[derive(Clone, Copy, Debug)]
pub struct CudaTarget {
    pub compute_capability: [u32; 2],
    pub driver_version: i32,
    pub workgroup: [u32; 3],
}

impl CudaTarget {
    pub fn supports_mma(self) -> bool {
        self.compute_capability >= [8, 0] && self.driver_version >= 11000
    }
}

#[derive(Debug)]
pub struct CudaCode {
    pub ptx: String,
    pub native_matrix: bool,
}

#[derive(Clone)]
pub(super) struct View {
    pub buffer: Operand,
    pub shape: [Operand; 2],
    pub strides: [Operand; 2],
    pub offset: Vec<(Operand, Operand)>,
}

pub(super) struct Plan {
    definitions: BTreeMap<ValueId, ValueOp>,
    pub warps: u32,
    pub vectorized: bool,
}

pub(super) fn requires_mma(module: &ValidatedModule, spec: &SpecializedKernel) -> bool {
    let has_marker = |routine: &Routine| {
        routine
            .body
            .blocks
            .iter()
            .any(|block| block.instructions.contains(&Instruction::RequireCudaMma))
    };
    has_marker(&module.module().kernels[spec.kernel_index].routine)
        || module.module().functions.iter().any(|function| {
            spec.functions
                .keys()
                .any(|instance| instance.function == function.id)
                && has_marker(&function.routine)
        })
}

impl Plan {
    pub fn view(&self, operand: Operand) -> Option<View> {
        self.view_at(operand, 0)
    }

    fn view_at(&self, operand: Operand, depth: usize) -> Option<View> {
        let Operand::Value(id) = operand else {
            return None;
        };
        if depth > 64 {
            return None;
        }
        match self.definitions.get(&id)? {
            ValueOp::MemTile {
                buffer,
                shape,
                strides,
                ..
            } => Some(View {
                buffer: *buffer,
                shape: *shape,
                strides: *strides,
                offset: vec![],
            }),
            ValueOp::TileSlice {
                view,
                origin,
                shape,
            } => {
                let mut view = self.view_at(*view, depth + 1)?;
                view.offset.extend(origin.iter().copied().zip(view.strides));
                view.shape = *shape;
                Some(view)
            }
            ValueOp::TileTranspose { view } => {
                let mut view = self.view_at(*view, depth + 1)?;
                view.shape.swap(0, 1);
                view.strides.swap(0, 1);
                Some(view)
            }
            ValueOp::Copy(source) => self.view_at(*source, depth + 1),
            _ => None,
        }
    }

    fn literal(
        &self,
        operand: Operand,
        constants: &BTreeMap<ConstantId, u32>,
        depth: usize,
    ) -> Option<u32> {
        if depth > 64 {
            return None;
        }
        match operand {
            Operand::Constant(id) => constants.get(&id).copied(),
            Operand::Literal(Literal::U32(v)) => Some(v),
            Operand::Value(id) => match self.definitions.get(&id)? {
                ValueOp::Copy(source) => self.literal(*source, constants, depth + 1),
                ValueOp::Binary { op, lhs, rhs } => {
                    let a = self.literal(*lhs, constants, depth + 1)?;
                    let b = self.literal(*rhs, constants, depth + 1)?;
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

    pub fn select(
        routine: &Routine,
        spec: &SpecializedRoutine,
        workgroup: [u32; 3],
        vectorized: bool,
    ) -> Result<Self> {
        let [threads, 1, 1] = workgroup else {
            return Err(CompileError(
                "CUDA MMA needs a one-dimensional workgroup".into(),
            ));
        };
        let warps = match threads {
            32 | 64 | 128 => threads / 32,
            _ => {
                return Err(CompileError(
                    "CUDA MMA needs one, two or four full warps".into(),
                ));
            }
        };
        if !subgroup_matrices_are_uniform(routine) {
            return Err(CompileError(
                "CUDA MMA requires convergent workgroup control and uniform tile operands".into(),
            ));
        }
        let instructions = || {
            routine
                .body
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
        };
        if instructions().any(|i| matches!(i, Instruction::Call { .. })) {
            return Err(CompileError(
                "CUDA MMA currently requires a kernel without device calls".into(),
            ));
        }
        if warps != 1 && instructions().any(|i| matches!(i, Instruction::RequireCudaMma)) {
            return Err(CompileError(
                "explicit m16n8k16 MMA requires a single warp".into(),
            ));
        }
        let plan = Self {
            definitions: instructions()
                .filter_map(|i| match i {
                    Instruction::Value { result, op } => Some((*result, op.clone())),
                    _ => None,
                })
                .collect(),
            warps,
            vectorized,
        };
        let shapes =
            matrix_shapes(routine, &spec.constants).map_err(|e| CompileError(e.to_string()))?;
        let types: BTreeMap<_, _> = routine
            .header
            .variables
            .iter()
            .filter_map(|v| match v {
                Variable::Value {
                    id,
                    ty: Type::RegTile { element, role },
                } => Some((*id, (*element, *role))),
                _ => None,
            })
            .collect();
        for (&id, &(element, role)) in &types {
            let expected = match role {
                MatrixRole::MatrixA => (ScalarType::F16, [16, 16]),
                MatrixRole::MatrixB => (ScalarType::F16, [16, 8 * warps]),
                MatrixRole::Accumulator => (ScalarType::F32, [16, 8 * warps]),
            };
            if (element, shapes[&id]) != expected {
                return Err(CompileError(
                    "CUDA MMA needs FP16 A[16,16], B[16,8 × warps] and FP32 C[16,8 × warps]".into(),
                ));
            }
        }
        let literal = |o| plan.literal(o, &spec.constants, 0);
        let mut has_mma = false;
        for instruction in instructions() {
            let (id, view, load) = match instruction {
                Instruction::Value {
                    result,
                    op: ValueOp::MatLoad { view, .. },
                } => (*result, *view, true),
                Instruction::MatStore {
                    tile: Operand::Value(id),
                    view,
                } => (*id, *view, false),
                Instruction::Value {
                    op: ValueOp::MatMulAdd { .. },
                    ..
                } => {
                    has_mma = true;
                    continue;
                }
                Instruction::TileCopy {
                    source,
                    destination,
                } if vectorized => {
                    plan.check_copy(*source, *destination, routine, &spec.constants)?;
                    continue;
                }
                _ => continue,
            };
            let view = plan
                .view(view)
                .ok_or_else(|| CompileError("CUDA MMA needs a concrete matrix view".into()))?;
            if view.shape.map(literal) != shapes[&id].map(Some)
                || literal(view.strides[1]) != Some(1)
            {
                return Err(CompileError(
                    "CUDA MMA requires a matching row-major view".into(),
                ));
            }
            if load && types[&id].1 != MatrixRole::Accumulator {
                let shared = matches!(view.buffer, Operand::Storage(id)
                    if spec.allocations.iter().any(|a| a.id == id && a.space == AddressSpace::Workgroup && a.element == ScalarType::F16));
                let aligned = literal(view.strides[0])
                    .is_some_and(|stride| stride >= shapes[&id][1] && stride % 8 == 0)
                    && view.offset.iter().all(|&(coordinate, stride)| {
                        literal(coordinate).is_some_and(|v| v % 8 == 0)
                            || literal(stride).is_some_and(|v| v % 8 == 0)
                    });
                if !shared || !aligned {
                    return Err(CompileError("ldmatrix requires aligned FP16 workgroup storage with a stride divisible by eight".into()));
                }
            } else if literal(view.strides[0]).is_some_and(|stride| stride < shapes[&id][1]) {
                return Err(CompileError(
                    "CUDA accumulator view rows must not overlap".into(),
                ));
            }
        }
        if !has_mma {
            return Err(CompileError("kernel has no CUDA MMA operation".into()));
        }
        Ok(plan)
    }

    fn check_copy(
        &self,
        source: Operand,
        destination: Operand,
        routine: &Routine,
        constants: &BTreeMap<ConstantId, u32>,
    ) -> Result<()> {
        let source = self
            .view(source)
            .ok_or_else(|| CompileError("vectorized copy needs a concrete source".into()))?;
        let destination = self
            .view(destination)
            .ok_or_else(|| CompileError("vectorized copy needs a concrete destination".into()))?;
        let fp16 = |buffer| {
            match buffer {
            Operand::Parameter(id) => routine.header.parameters.iter().any(|p| {
                p.id == id && matches!(p.ty, Type::Buffer { element: ScalarType::F16, space: AddressSpace::Global, .. })
            }),
            Operand::Storage(id) => routine.header.variables.iter().any(|v| {
                matches!(v, Variable::Storage { id: storage, element: ScalarType::F16, space: AddressSpace::Workgroup, .. } if *storage == id)
            }),
            _ => false,
        }
        };
        if !fp16(source.buffer) || !fp16(destination.buffer) {
            return Err(CompileError(
                "vectorized CUDA copy needs FP16 global-to-shared tiles".into(),
            ));
        }
        for (a, b) in source.shape.into_iter().zip(destination.shape) {
            let a_len = self.literal(a, constants, 0);
            let b_len = self.literal(b, constants, 0);
            if a != b && (a_len.is_none() || a_len != b_len) {
                return Err(CompileError(
                    "vectorized CUDA copy requires matching tile dimensions".into(),
                ));
            }
        }
        Ok(())
    }
}
