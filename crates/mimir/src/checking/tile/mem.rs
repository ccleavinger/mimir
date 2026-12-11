use std::marker::PhantomData;

pub use mimir_ir::flat::TileLayout as Layout;

pub struct ReadOnly;
pub struct ReadWrite;

/// A non-owning two-dimensional kernel memory view. Metadata bindings are
/// immutable; writable views can store through their underlying buffer.
///
/// Strides and coordinates are measured in elements. All accesses are strict:
/// the caller of the unsafe GPU launch must ensure bounds, representable u32
/// element offsets, and freedom from races. There is no implicit tail masking.
/// These intrinsic methods cannot execute on the host.
pub struct MemTile<'a, T, Access = ReadOnly> {
    _borrow: PhantomData<(&'a T, Access)>,
}

impl<'a, T> MemTile<'a, T> {
    pub fn from_slice(_buffer: &'a [T], _rows: usize, _cols: usize, _layout: Layout) -> Self {
        unimplemented!("GPU memory view intrinsic")
    }

    pub fn from_slice_mut(
        _buffer: &'a mut [T],
        _rows: usize,
        _cols: usize,
        _layout: Layout,
    ) -> MemTile<'a, T, ReadWrite> {
        unimplemented!("GPU memory view intrinsic")
    }

    pub fn from_strided(
        _buffer: &'a [T],
        _rows: usize,
        _cols: usize,
        _row_stride: usize,
        _col_stride: usize,
    ) -> Self {
        unimplemented!("GPU memory view intrinsic")
    }

    pub fn from_strided_mut(
        _buffer: &'a mut [T],
        _rows: usize,
        _cols: usize,
        _row_stride: usize,
        _col_stride: usize,
    ) -> MemTile<'a, T, ReadWrite> {
        unimplemented!("GPU memory view intrinsic")
    }
}

impl<T: Copy, A> MemTile<'_, T, A> {
    pub fn slice(&self, _row: usize, _col: usize, _rows: usize, _cols: usize) -> MemTile<'_, T, A> {
        unimplemented!("GPU memory view intrinsic")
    }
    pub fn transpose(&self) -> MemTile<'_, T, A> {
        unimplemented!("GPU memory view intrinsic")
    }
    pub fn load(&self, _row: usize, _col: usize) -> T {
        unimplemented!("GPU memory view intrinsic")
    }
}

impl<T> MemTile<'_, T, ReadWrite> {
    pub fn store(&self, _row: usize, _col: usize, _value: T) {
        unimplemented!("GPU memory view intrinsic")
    }
}

/// Distribute a global-to-shared copy over every invocation of the workgroup.
/// Each invocation completes its own stores before returning. All invocations
/// must call with identical views/shapes. Use an explicit `syncthreads()` before
/// cross-invocation consumption or shared-stage reuse. Bounds are strict and
/// destination element addresses must be distinct. Shapes/types must match.
/// The logical element count and element-address arithmetic must fit u32.
/// This intrinsic preserves storage bits and does not perform type conversion.
pub fn tile_copy<T: Copy, A>(
    _source: &MemTile<'_, T, A>,
    _destination: &MemTile<'_, T, ReadWrite>,
) {
    unimplemented!("GPU synchronous tile copy intrinsic")
}
