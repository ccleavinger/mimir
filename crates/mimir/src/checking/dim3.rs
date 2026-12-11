#![allow(non_upper_case_globals)]

#[derive(Clone, Copy)]
pub struct Dim3 {
    pub x: usize,
    pub y: usize,
    pub z: usize,
}

pub const global_id: Dim3 = Dim3 { x: 0, y: 0, z: 0 };
pub const thread_idx: Dim3 = global_id;
pub const block_idx: Dim3 = global_id;
pub const block_dim: Dim3 = global_id;
