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
