use std::marker::PhantomData;

use crate::checking::tile::{MemTile, mem::ReadWrite};

pub struct MatrixA;
pub struct MatrixB;
pub struct Accumulator;

/// Immutable, owning logical matrix value; its physical lane layout is opaque.
/// Kernel-local only: not a function argument, return value, or buffer element.
/// A mutable binding can carry snapshots across control flow. Incoming values
/// at a join must agree on role, element type, and specialized shape.
/// Current operands are f32/f16/bf16, with f32 accumulation. Scalar emulation
/// widens operands to f32, then multiplies and accumulates in increasing K order.
pub struct RegTile<Role, T> {
    _marker: PhantomData<(Role, T)>,
}

impl<R, T> Copy for RegTile<R, T> {}
impl<R, T> Clone for RegTile<R, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> RegTile<MatrixA, T> {
    pub fn load_a<A>(_view: &MemTile<'_, T, A>, _rows: usize, _cols: usize) -> Self {
        unimplemented!("GPU matrix intrinsic")
    }
}

impl<T> RegTile<MatrixB, T> {
    pub fn load_b<A>(_view: &MemTile<'_, T, A>, _rows: usize, _cols: usize) -> Self {
        unimplemented!("GPU matrix intrinsic")
    }
}

impl RegTile<Accumulator, f32> {
    pub fn fill(_rows: usize, _cols: usize, _value: f32) -> Self {
        unimplemented!("GPU matrix intrinsic")
    }

    pub fn load_acc<A>(_view: &MemTile<'_, f32, A>, _rows: usize, _cols: usize) -> Self {
        unimplemented!("GPU matrix intrinsic")
    }

    pub fn store(&self, _view: &MemTile<'_, f32, ReadWrite>) {
        unimplemented!("GPU matrix intrinsic")
    }
}

pub fn matmul_add<T>(
    _a: &RegTile<MatrixA, T>,
    _b: &RegTile<MatrixB, T>,
    _accumulator: &RegTile<Accumulator, f32>,
) -> RegTile<Accumulator, f32> {
    unimplemented!("GPU matrix intrinsic")
}
