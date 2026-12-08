#[derive(Clone, Copy)]
pub enum Capability<T> {
    Capable(T),
    Fallback,
}

pub(super) mod sealed {
    pub trait Instruction {}
}

pub trait CopyInstruction: sealed::Instruction {}
pub trait MatrixInstruction: sealed::Instruction {}

macro_rules! instructions {
    ($trait:ident: $($name:ident),* $(,)?) => { $(
        #[derive(Clone, Copy)]
        pub struct $name { _private: () }
        impl sealed::Instruction for $name {}
        impl $trait for $name {}
        impl $name { pub fn require(&self) { unimplemented!("GPU capability witness") } }
    )* };
}

instructions!(CopyInstruction: TileCopy, CpAsync, Tma);
instructions!(MatrixInstruction: Wmma, MmaSync, Wgmma, Tcgen05, CooperativeMatrix);

macro_rules! matrix_intrinsic {
    ($name:ident, $input:ty) => {
        pub fn $name(
            &self,
            _a: &crate::RegTile<crate::MatrixA, $input>,
            _b: &crate::RegTile<crate::MatrixB, $input>,
            _accumulator: &crate::RegTile<crate::Accumulator, f32>,
        ) -> crate::RegTile<crate::Accumulator, f32> {
            unimplemented!("CUDA warp matrix intrinsic")
        }
    };
}

impl MmaSync {
    matrix_intrinsic!(mma_f16_m16n8k16, crate::F16);
    matrix_intrinsic!(mma_bf16_m16n8k16, crate::BF16);
}

impl Wmma {
    matrix_intrinsic!(mma_f16_m16n16k16, crate::F16);
}

pub struct CopyEngine;
pub struct MatrixEngine;

#[allow(non_upper_case_globals)]
pub const copy_engine: CopyEngine = CopyEngine;

#[allow(non_upper_case_globals)]
pub const matrix_engine: MatrixEngine = MatrixEngine;

impl CopyEngine {
    pub fn capability<I: CopyInstruction>(&self) -> Capability<I> {
        unimplemented!("GPU capability query")
    }
}

impl MatrixEngine {
    pub fn capability<I: MatrixInstruction>(&self) -> Capability<I> {
        unimplemented!("GPU capability query")
    }
}

pub fn unsupported(_message: &str) -> ! {
    unimplemented!("GPU specialization failure")
}
