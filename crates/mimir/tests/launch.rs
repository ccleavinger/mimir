use mimir::{KernelHash, Runtime, launch, mimir_global};

#[mimir_global]
fn add(values: &mut [usize], amount: usize) {
    let i: usize = global_id.x;
    values[i] = values[i] + amount;
}

#[mimir_global]
fn same_ir_different_name(values: &mut [usize], amount: usize) {
    let i: usize = global_id.x;
    values[i] = values[i] + amount;
}

#[mimir_global]
fn add_constant<const N: usize>(values: &mut [usize]) {
    let i: usize = global_id.x;
    values[i] = values[i] + N;
}

#[test]
fn generated_bindings_are_semantic_hashes_and_deduplicate() {
    let _: KernelHash = add;
    assert_eq!(add, same_ir_different_name);

    let runtime = Runtime::new().unwrap();

    assert_eq!(runtime.kernel_count(), 2);
    assert_eq!(runtime.kernel(add).unwrap().semantic_hash(), add);

    let module = runtime.kernel(add).unwrap().ir().module().clone();
    let uploaded = Runtime::default();

    assert_eq!(uploaded.register(add, module).unwrap().semantic_hash(), add);
}

// Compile the macro on backend-free builds and exercise missing-hash errors
// without submitting any GPU work.
#[allow(dead_code)]
unsafe fn compile_shapes(runtime: &Runtime, device: &mimir::Device, buffer: &mimir::Buffer) {
    let _ = unsafe { launch!(runtime, device; add<<<[1,1,1], [4,1,1]>>>(buffer, 3usize)) };
    let _ = unsafe { launch!(runtime, device; add_constant<4><<<[1,1,1], [4,1,1]>>>(&buffer);) };
}

macro_rules! hygienic_launch {
    ($r:expr,$d:expr,$k:expr,$b:expr)=>{{
        let runtime=$r;let device=$d;let kernel=$k;let buffer=$b;
        mimir::launch!(runtime,device;kernel<<<[1,1,1],[4,1,1]>>>(buffer,1u32))
    }};
}

#[test]
#[ignore = "requires a Vulkan compute device"]
fn cuda_launch_executes_once_and_preserves_hygiene() {
    let runtime = Runtime::new().unwrap();
    let devices = runtime.devices().unwrap();
    let device = &devices[0];
    let buffer = device.buffer_from_slice(&[1u32, 2, 3, 4]).unwrap();

    let mut evaluations = 0;
    unsafe {
        launch!(&runtime,device;add<<<[1,1,1],[4,1,1]>>>(&buffer,{evaluations+=1;3usize})).unwrap();
        launch!(&runtime,device;add_constant<2+2><<<[1,1,1],[4,1,1]>>>(buffer.clone());).unwrap();
        hygienic_launch!(&runtime, device, add, &buffer).unwrap();
    }

    assert_eq!(evaluations, 1);
    assert_eq!(device.read_typed::<u32>(&buffer).unwrap(), [9, 10, 11, 12]);
}

#[test]
#[cfg(target_pointer_width = "64")]
fn usize_constant_overflow_returns_a_launch_error_before_device_discovery() {
    let too_large = u32::MAX as usize + 1;
    let evaluations = std::cell::Cell::new(0);
    let constant_value = || {
        evaluations.set(evaluations.get() + 1);
        too_large
    };
    let buffer: Option<mimir::Buffer> = None;

    // Give the kernel a correctly typed argument, but ensure kernel constant validation
    // rejects the launch before default GPU lookup or argument evaluation.
    let result = unsafe {
        launch!(add_constant<constant_value()><<<[1,1,1],[1,1,1]>>>(
            buffer.as_ref().expect("arguments must not be evaluated")
        ))
    };

    assert_eq!(evaluations.get(), 1);
    assert!(
        matches!(result,Err(mimir::LaunchError::Execution(ref e)) if e.kind==mimir::ExecutionErrorKind::InvalidRequest && e.to_string().contains("kernel constant value"))
    );
}
