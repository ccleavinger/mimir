//! Real Rust usize checking alongside erased U32 IR: sizes and indices are
//! checked before lowering, and host launches still use the fixed-width ABI.
use mimir::{Runtime, ir::*, mimir_global};
#[mimir_global]
fn idiomatic<const N: usize>(input: &[usize], out: &mut [usize], offset: usize) {
    #[shared]
    let mut stage = [0usize; N];
    let start: usize = global_id.x + offset;
    let mut total: usize = 0usize;
    for i in (0usize..N).step_by(1usize) {
        stage[i] = input[start + i];
        total += stage[i];
    }
    let value: usize = total + (2i32 as usize);
    out[global_id.x] = value + 1usize;
}
#[mimir::mimir_module]
mod helpers {
    #[device]
    fn next(value: usize) -> usize {
        return value + 1usize;
    }
    #[kernel]
    pub fn limits(out: &mut [usize], value: usize) {
        out[0usize] = usize::BITS as usize;
        out[1usize] = usize::MAX;
        out[2usize] = usize::MIN;
        out[3usize] = next(value);
        out[4usize] = (-1i32) as usize;
    }
}
#[mimir_global]
fn tile_indices<const N: usize>(input: &[f32], output: &mut [f32]) {
    let source = MemTile::from_slice(input, N, N, Layout::RowMajor);
    let destination = MemTile::from_slice_mut(output, N, N, Layout::RowMajor);
    let tile = RegTile::load_acc(source, N, N);
    tile.store(destination);
}
#[test]
fn usize_kernels_keep_a_u32_abi_and_compile_with_real_rust_checking() {
    let runtime = Runtime::new().unwrap();
    for (hash, constant_values) in [
        (idiomatic, vec![4]),
        (helpers::limits, vec![]),
        (tile_indices, vec![2]),
    ] {
        let k = runtime.kernel(hash).unwrap();
        let spec = k.ir().specialize_kernel(k.index(), &constant_values).unwrap();
        assert!(
            k.ir().module().kernels[k.index()]
                .routine
                .header
                .parameters
                .iter()
                .all(|p| matches!(
                    p.ty,
                    Type::Scalar(ScalarType::U32)
                        | Type::Buffer {
                            element: ScalarType::U32 | ScalarType::F32,
                            ..
                        }
                ))
        );
        mimir_codegen_ptx::compile(k.ir(), &spec).unwrap();
        mimir_codegen_spirv::compile(k.ir(), &spec, [1; 3]).unwrap();
    }
}

#[mimir_global]
fn numeric_words(input: &[u32], out: &mut [u32], offset: u32) {
    let index: usize = global_id.x + offset as usize;
    let word: u32 = input[index];
    out[global_id.x] = word + 1u32;
}
#[test]
fn unsigned_data_stays_numeric_with_explicit_index_conversion() {
    let runtime = Runtime::new().unwrap();
    let k = runtime.kernel(numeric_words).unwrap();
    let spec = k.ir().specialize_kernel(k.index(), &[]).unwrap();
    mimir_codegen_ptx::compile(k.ir(), &spec).unwrap();
    mimir_codegen_spirv::compile(k.ir(), &spec, [1; 3]).unwrap();
}

#[test]
#[ignore = "requires a CUDA or Vulkan compute device"]
fn gpu_source_index_types_preserve_the_fixed_width_abi() {
    let runtime = Runtime::new().unwrap();
    let device = runtime
        .devices()
        .unwrap()
        .into_iter()
        .next()
        .expect("compute device");
    let input = device.buffer_from_slice(&[10u32, 20, 30, 40, 50]).unwrap();
    let out = device.buffer_from_slice(&[0u32; 4]).unwrap();
    unsafe {
        device.launch(
            &runtime.kernel(numeric_words).unwrap(),
            &[],
            [1; 3],
            [4, 1, 1],
            &[
                mimir::Argument::Buffer(&input),
                mimir::Argument::Buffer(&out),
                mimir::Argument::Scalar(Literal::U32(1)),
            ],
        )
    }
    .unwrap();
    assert_eq!(device.read_typed::<u32>(&out).unwrap(), [21, 31, 41, 51]);
    let out = device.buffer_from_slice(&[0u32; 5]).unwrap();
    unsafe {
        device.launch(
            &runtime.kernel(helpers::limits).unwrap(),
            &[],
            [1; 3],
            [1; 3],
            &[
                mimir::Argument::Buffer(&out),
                mimir::Argument::Scalar(Literal::U32(u32::MAX)),
            ],
        )
    }
    .unwrap();
    assert_eq!(
        device.read_typed::<u32>(&out).unwrap(),
        [32, u32::MAX, 0, 0, u32::MAX]
    );
}
