//! Portable subgroup matrix tiles with explicit staging and tail padding.
//!
//! Each workgroup owns one BM-by-BN output tile. Host code in this example
//! chooses a native or distributed scalar schedule with one full subgroup.
//! A loop-carried RegTile holds the accumulator. Shared memory stages the
//! inputs and holds the final tile for masked output stores.
use mimir::mimir_global;

#[mimir_global]
pub fn f32<const BM: usize, const BN: usize, const BK: usize>(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    #[shared]
    let mut a_stage = [0.0f32 as f32; BM * BK];
    #[shared]
    let mut b_stage = [0.0f32 as f32; BK * BN];
    #[shared]
    let mut c_stage = [0.0f32; BM * BN];

    let av = MemTile::from_slice(a, m, k, Layout::RowMajor);
    let bv = MemTile::from_slice(b, k, n, Layout::RowMajor);
    let cv = MemTile::from_slice_mut(c, m, n, Layout::RowMajor);

    let at = MemTile::from_slice_mut(a_stage, BM, BK, Layout::RowMajor);
    let bt = MemTile::from_slice_mut(b_stage, BK, BN, Layout::RowMajor);
    let ct = MemTile::from_slice_mut(c_stage, BM, BN, Layout::RowMajor);

    let row = block_idx.y * BM;
    let col = block_idx.x * BN;

    let rows = min(BM, m - row);
    let cols = min(BN, n - col);

    let mut acc = RegTile::fill(BM, BN, 0.0);

    let panels = k / BK + min(k % BK, 1usize);

    for panel in 0usize..panels {
        let inner = panel * BK;
        let depth = min(BK, k - inner);

        if rows == BM && depth == BK {
            let src = av.slice(row, inner, BM, BK);
            tile_copy(src, at);
        } else {
            for i in (thread_idx.x..BM * BK).step_by(block_dim.x) {
                let y = i / BK;
                let x = i % BK;
                if y < rows && x < depth {
                    at.store(y, x, av.load(row + y, inner + x));
                } else {
                    at.store(y, x, 0.0f32 as f32);
                }
            }
        }

        if depth == BK && cols == BN {
            let src = bv.slice(inner, col, BK, BN);
            tile_copy(src, bt);
        } else {
            for i in (thread_idx.x..BK * BN).step_by(block_dim.x) {
                let y = i / BN;
                let x = i % BN;

                if y < depth && x < cols {
                    bt.store(y, x, bv.load(inner + y, col + x));
                } else {
                    bt.store(y, x, 0.0f32 as f32);
                }
            }
        }

        syncthreads();

        let ar = RegTile::load_a(at, BM, BK);
        let br = RegTile::load_b(bt, BK, BN);
        acc = matmul_add(ar, br, acc);

        syncthreads();
    }

    acc.store(ct);
    syncthreads();

    for i in (thread_idx.x..BM * BN).step_by(block_dim.x) {
        let y = i / BN;
        let x = i % BN;
        if y < rows && x < cols {
            cv.store(row + y, col + x, ct.load(y, x));
        }
    }
}

macro_rules! fp16_gemm {
    ($name:ident, $direct:literal, $acc:ident, $ar:ident, $br:ident, $math:block) => {
        #[mimir_global]
        pub fn $name<const BM: usize, const BN: usize, const BK: usize>(
            a: &[F16],
            b: &[F16],
            c: &mut [f32],
            m: usize,
            n: usize,
            k: usize,
        ) {
            #[shared]
            let mut a_stage = [0.0f32 as F16; BM * BK];
            #[shared]
            let mut b_stage = [0.0f32 as F16; BK * BN];
            #[shared]
            let mut c_stage = [0.0f32; BM * BN];
            let av = MemTile::from_slice(a, m, k, Layout::RowMajor);
            let bv = MemTile::from_slice(b, k, n, Layout::RowMajor);
            let cv = MemTile::from_slice_mut(c, m, n, Layout::RowMajor);
            let at = MemTile::from_slice_mut(a_stage, BM, BK, Layout::RowMajor);
            let bt = MemTile::from_slice_mut(b_stage, BK, BN, Layout::RowMajor);
            let ct = MemTile::from_slice_mut(c_stage, BM, BN, Layout::RowMajor);
            let row = block_idx.y * BM;
            let col = block_idx.x * BN;
            let rows = min(BM, m - row);
            let cols = min(BN, n - col);
            let mut $acc = RegTile::fill(BM, BN, 0.0);
            let panels = k / BK + min(k % BK, 1usize);
            for panel in 0usize..panels {
                let inner = panel * BK;
                let depth = min(BK, k - inner);
                if rows == BM && depth == BK {
                    let src = av.slice(row, inner, BM, BK);
                    tile_copy(src, at);
                } else {
                    for i in (thread_idx.x..BM * BK).step_by(block_dim.x) {
                        let y = i / BK;
                        let x = i % BK;
                        if y < rows && x < depth {
                            at.store(y, x, av.load(row + y, inner + x));
                        } else {
                            at.store(y, x, 0.0f32 as F16);
                        }
                    }
                }
                if depth == BK && cols == BN {
                    let src = bv.slice(inner, col, BK, BN);
                    tile_copy(src, bt);
                } else {
                    for i in (thread_idx.x..BK * BN).step_by(block_dim.x) {
                        let y = i / BN;
                        let x = i % BN;
                        if y < depth && x < cols {
                            bt.store(y, x, bv.load(inner + y, col + x));
                        } else {
                            bt.store(y, x, 0.0f32 as F16);
                        }
                    }
                }
                syncthreads();
                let $ar = RegTile::load_a(at, BM, BK);
                let $br = RegTile::load_b(bt, BK, BN);
                $math
                syncthreads();
            }
            if $direct {
                let output = cv.slice(row, col, BM, BN);
                $acc.store(output);
            } else {
                $acc.store(ct);
                syncthreads();

                for i in (thread_idx.x..BM * BN).step_by(block_dim.x) {
                    let y = i / BN;
                    let x = i % BN;
                    if y < rows && x < cols {
                        cv.store(row + y, col + x, ct.load(y, x));
                    }
                }
            }
        }
    };
}

fp16_gemm!(fp16, false, acc, ar, br, {
    acc = matmul_add(ar, br, acc);
});
fp16_gemm!(fp16_direct, true, acc, ar, br, {
    acc = matmul_add(ar, br, acc);
});
fp16_gemm!(fp16_mma_sync, false, acc, ar, br, {
    match matrix_engine.capability::<MmaSync>() {
        Capability::Capable(native) => {
            acc = native.mma_f16_m16n8k16(ar, br, acc);
        }
        Capability::Fallback => {
            acc = matmul_add(ar, br, acc);
        }
    }
});

#[mimir_global]
pub fn bf16<const BM: usize, const BN: usize, const BK: usize>(
    a: &[BF16],
    b: &[BF16],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    #[shared]
    let mut a_stage = [0.0f32 as BF16; BM * BK];
    #[shared]
    let mut b_stage = [0.0f32 as BF16; BK * BN];
    #[shared]
    let mut c_stage = [0.0f32; BM * BN];
    let av = MemTile::from_slice(a, m, k, Layout::RowMajor);
    let bv = MemTile::from_slice(b, k, n, Layout::RowMajor);
    let cv = MemTile::from_slice_mut(c, m, n, Layout::RowMajor);
    let at = MemTile::from_slice_mut(a_stage, BM, BK, Layout::RowMajor);
    let bt = MemTile::from_slice_mut(b_stage, BK, BN, Layout::RowMajor);
    let ct = MemTile::from_slice_mut(c_stage, BM, BN, Layout::RowMajor);
    let row = block_idx.y * BM;
    let col = block_idx.x * BN;
    let rows = min(BM, m - row);
    let cols = min(BN, n - col);
    let mut acc = RegTile::fill(BM, BN, 0.0);
    let panels = k / BK + min(k % BK, 1usize);
    for panel in 0usize..panels {
        let inner = panel * BK;
        let depth = min(BK, k - inner);
        if rows == BM && depth == BK {
            let src = av.slice(row, inner, BM, BK);
            tile_copy(src, at);
        } else {
            for i in (thread_idx.x..BM * BK).step_by(block_dim.x) {
                let y = i / BK;
                let x = i % BK;
                if y < rows && x < depth {
                    at.store(y, x, av.load(row + y, inner + x));
                } else {
                    at.store(y, x, 0.0f32 as BF16);
                }
            }
        }
        if depth == BK && cols == BN {
            let src = bv.slice(inner, col, BK, BN);
            tile_copy(src, bt);
        } else {
            for i in (thread_idx.x..BK * BN).step_by(block_dim.x) {
                let y = i / BN;
                let x = i % BN;
                if y < depth && x < cols {
                    bt.store(y, x, bv.load(inner + y, col + x));
                } else {
                    bt.store(y, x, 0.0f32 as BF16);
                }
            }
        }
        syncthreads();
        let ar = RegTile::load_a(at, BM, BK);
        let br = RegTile::load_b(bt, BK, BN);
        acc = matmul_add(ar, br, acc);
        syncthreads();
    }
    acc.store(ct);
    syncthreads();

    for i in (thread_idx.x..BM * BN).step_by(block_dim.x) {
        let y = i / BN;
        let x = i % BN;
        if y < rows && x < cols {
            cv.store(row + y, col + x, ct.load(y, x));
        }
    }
}
