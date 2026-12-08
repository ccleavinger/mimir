//! CUDA warp matrix schedules and their legality checks.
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
    pub fn supports_wmma(self) -> bool {
        self.compute_capability >= [7, 0] && self.driver_version >= 10000
    }

    pub fn supports_mma(self) -> bool {
        self.compute_capability >= [8, 0] && self.driver_version >= 11000
    }
}

#[derive(Debug)]
pub struct CudaCode {
    pub ptx: String,
    pub native_matrix: bool,
    pub matrix_form: Option<CudaMatrixForm>,
}

#[derive(Clone)]
pub(super) struct View {
    pub buffer: Operand,
    pub shape: [Operand; 2],
    pub strides: [Operand; 2],
    pub offset: Vec<(Operand, Operand)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaMatrixForm {
    Mma,
    Wmma,
}

pub(super) struct Plan {
    pub form: CudaMatrixForm,
    definitions: BTreeMap<ValueId, ValueOp>,
    pub warps: u32,
    pub vectorized: bool,
}

pub(super) fn requires_native_matrix(module: &ValidatedModule, spec: &SpecializedKernel) -> bool {
    let has_marker = |routine: &Routine| {
        routine.body.blocks.iter().any(|block| {
            block.instructions.iter().any(|i| {
                matches!(
                    i,
                    Instruction::RequireCudaMma | Instruction::RequireCudaWmma
                )
            })
        })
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
    pub fn constant(&self, operand: Operand, spec: &SpecializedRoutine) -> Option<u32> {
        self.literal(operand, &spec.constants, 0)
    }

    pub fn shared_rows_aligned(
        &self,
        view: &View,
        spec: &SpecializedRoutine,
        element: ScalarType,
        columns: u32,
        multiple: u32,
    ) -> bool {
        let shared = matches!(view.buffer, Operand::Storage(id)
            if spec.allocations.iter().any(|a| a.id == id && a.space == AddressSpace::Workgroup && a.element == element));
        shared
            && self
                .constant(view.strides[0], spec)
                .is_some_and(|stride| stride >= columns && stride % multiple == 0)
            && view.offset.iter().all(|&(coordinate, stride)| {
                let coordinate = self.constant(coordinate, spec);
                let stride = self.constant(stride, spec);
                coordinate.is_some_and(|v| v % multiple == 0)
                    || stride.is_some_and(|v| v % multiple == 0)
                    || coordinate
                        .zip(stride)
                        .is_some_and(|(c, s)| (c % multiple * (s % multiple)) % multiple == 0)
            })
    }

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
        target: CudaTarget,
        vectorized: bool,
    ) -> Result<Self> {
        let [threads, 1, 1] = target.workgroup else {
            return Err(CompileError(
                "CUDA matrix lowering needs a one-dimensional workgroup".into(),
            ));
        };
        let warps = match threads {
            32 | 64 | 128 => threads / 32,
            _ => {
                return Err(CompileError(
                    "CUDA matrix lowering needs one, two or four full warps".into(),
                ));
            }
        };
        if !subgroup_matrices_are_uniform(routine) {
            return Err(CompileError(
                "CUDA matrix lowering requires convergent workgroup control and uniform tile operands".into(),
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
                "CUDA matrix lowering currently requires a kernel without device calls".into(),
            ));
        }
        let explicit_mma = instructions().any(|i| matches!(i, Instruction::RequireCudaMma));
        let explicit_wmma = instructions().any(|i| matches!(i, Instruction::RequireCudaWmma));
        if explicit_mma && explicit_wmma {
            return Err(CompileError(
                "CUDA kernel mixes explicit MMA and WMMA fragments".into(),
            ));
        }
        if warps != 1 && (explicit_mma || explicit_wmma) {
            return Err(CompileError(
                "explicit CUDA matrix instructions require a single warp".into(),
            ));
        }
        let mut plan = Self {
            definitions: instructions()
                .filter_map(|i| match i {
                    Instruction::Value { result, op } => Some((*result, op.clone())),
                    _ => None,
                })
                .collect(),
            form: CudaMatrixForm::Mma,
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
        let shape_matches = |form| {
            types.iter().all(|(id, &(element, role))| {
                let width = if form == CudaMatrixForm::Mma {
                    8 * warps
                } else {
                    16
                };
                let shape = if role == MatrixRole::MatrixA {
                    [16, 16]
                } else {
                    [16, width]
                };
                let supported = if role == MatrixRole::Accumulator {
                    element == ScalarType::F32
                } else {
                    element == ScalarType::F16
                        || (element == ScalarType::BF16 && target.supports_mma())
                };
                supported && shapes[id] == shape
            })
        };
        plan.form = if !explicit_wmma && target.supports_mma() && shape_matches(CudaMatrixForm::Mma)
        {
            CudaMatrixForm::Mma
        } else if !explicit_mma
            && target.supports_wmma()
            && warps == 1
            && shape_matches(CudaMatrixForm::Wmma)
        {
            CudaMatrixForm::Wmma
        } else {
            return Err(CompileError("CUDA needs compatible FP16 or BF16 matrix fragments and FP32 accumulation (MMA 16×8×16 per warp or single-warp WMMA 16×16×16)".into()));
        };
        if plan.form == CudaMatrixForm::Wmma {
            let mut inputs = types
                .values()
                .filter(|(_, role)| *role != MatrixRole::Accumulator)
                .map(|(ty, _)| *ty);
            if let Some(first) = inputs.next() {
                if inputs.any(|ty| ty != first) {
                    return Err(CompileError(
                        "WMMA fragments require a single multiplicand type in the kernel".into(),
                    ));
                }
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
            if plan.form == CudaMatrixForm::Wmma
                || (load && types[&id].1 != MatrixRole::Accumulator)
            {
                let (element, _) = types[&id];
                // The shared symbol alignment is set in the emitter. External
                // pointers carry no alignment guarantee in the current ABI.
                let multiple = if plan.form == CudaMatrixForm::Wmma {
                    32 / element.storage_bytes() as u32
                } else {
                    8
                };
                if !plan.shared_rows_aligned(&view, spec, element, shapes[&id][1], multiple) {
                    return Err(CompileError(if plan.form == CudaMatrixForm::Wmma {
                        "WMMA requires aligned workgroup storage and row strides in multiples of 32 bytes"
                    } else {
                        "ldmatrix requires aligned 16-bit workgroup storage with a stride divisible by eight"
                    }.into()));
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
        let source_type = match source.buffer {
            Operand::Parameter(id) => routine.header.parameters.iter().find_map(|p| match p.ty {
                Type::Buffer {
                    element,
                    space: AddressSpace::Global,
                    ..
                } if p.id == id => Some(element),
                _ => None,
            }),
            _ => None,
        };
        let destination_type = match destination.buffer {
            Operand::Storage(id) => routine.header.variables.iter().find_map(|v| match *v {
                Variable::Storage {
                    id: storage,
                    element,
                    space: AddressSpace::Workgroup,
                    ..
                } if storage == id => Some(element),
                _ => None,
            }),
            _ => None,
        };
        if !source_type.is_some_and(ScalarType::is_low_precision) || source_type != destination_type
        {
            return Err(CompileError(
                "vectorized CUDA copy needs matching 16-bit global-to-shared tiles".into(),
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
