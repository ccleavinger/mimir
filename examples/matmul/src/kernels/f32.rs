//! Handwritten scalar f32 input kernels with f32 accumulation and output.
use mimir::mimir_global;

/// One invocation computes one output dot product directly from global memory.
#[mimir_global]
pub fn naive(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    let row = global_id.y;
    let col = global_id.x;

    if row < m && col < n {
        let mut acc = 0.0f32;

        for inner in 0usize..k {
            let av = a[row * k + inner];
            let bv = b[inner * n + col];

            acc = fma(av, bv, acc);
        }

        c[row * n + col] = acc;
    }
}

/// Cooperatively stage operand panels, then compute scalar dot products.
/// The workgroup must be [TILE, TILE, 1]; every invocation reaches both barriers.
#[mimir_global]
pub fn shared<const TILE: usize>(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    #[shared]
    let mut a_stage = [0.0f32; TILE * TILE];
    #[shared]
    let mut b_stage = [0.0f32; TILE * TILE];

    let x = thread_idx.x;
    let y = thread_idx.y;

    let row = block_idx.y * TILE + y;
    let col = block_idx.x * TILE + x;

    let mut acc = 0.0f32;

    let panels = k / TILE + min(k % TILE, 1usize);

    for panel in 0usize..panels {
        let ak = panel * TILE + x;
        let bk = panel * TILE + y;

        if row < m && ak < k {
            a_stage[y * TILE + x] = a[row * k + ak];
        } else {
            a_stage[y * TILE + x] = 0.0f32;
        }

        if bk < k && col < n {
            b_stage[y * TILE + x] = b[bk * n + col];
        } else {
            b_stage[y * TILE + x] = 0.0f32;
        }

        syncthreads();

        for inner in 0usize..TILE {
            let av = a_stage[y * TILE + inner];
            let bv = b_stage[inner * TILE + x];
            acc = fma(av, bv, acc);
        }
        // All readers finish before any invocation overwrites the next panel.
        syncthreads();
    }

    if row < m && col < n {
        c[row * n + col] = acc;
    }
}
