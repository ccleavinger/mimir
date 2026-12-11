# Mimir

Mimir is named after the Norse god of wisdom, who happens to be a floating head in a well.

GPU Kernel programming has historically been unecessarily difficult and tied to specific platforms, whilst offering
immense computational power. Which if you think about it is just like trying to learn from a floating disembodied head. (kinda)

Mimir aims to make GPU kernel programming easier and platform agnostic. No more talking to disembodied Norse gods
and more problem solving.

## A first kernel

This kernel and corresponding kernel launch add `3` to each value in a GPU array:

```rust
use mimir::{launch, mimir_global, GpuArray};

#[mimir_global]
fn add(values: &mut [u32], amount: u32) {
    let i: usize = global_id.x;
    values[i] += amount;
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let values = GpuArray::from_slice(&[1u32, 2, 3, 4])?;

    // Four GPU threads, one for each value.
    unsafe { launch!(add<<<[1, 1, 1], [4, 1, 1]>>>(&values, 3u32))?; }

    assert_eq!(values.to_vec()?, [4, 5, 6, 7]);
    Ok(())
}
```

The Rust function add is reinterpreted by Mimir to be launchable and compiled to
whatever is best for the current Mimir device. This function is known as a Mimir
Kernel.

Each thread has an index in `global_id.x`. The launch describes the number of
workgroups and the number of threads in each workgroup. The caller must ensure
that threads only access valid array elements; that is why launching a kernel is
`unsafe`.

## Try an example

From a checkout of this repository, run some of the examples:

```sh
cargo run -p matmul --release
cargo run -p mnist --release
```

The MNIST demo will train a small ML model to identify handwritten digits. The matmul
demo on the other hand will demonstrate various optimizations and data formats supported on Mimir compared
to a naive CPU baseline.

## Hardware support

Mimir currently has Vulkan and CUDA enabled by default.

### Vulkan

It supports Vulkan 1.1 compute devices on Linux,
Android, and Windows, due to Vulkan being a common standard this enables
simple GPU kernel programming on Vulkan 1.1 compute devices (support and mileage will vary).
The GPU must have a valid Vulkan driver installed however.

Vulkan has currently been tested on an NVIDIA Jetson Orin Nano Super 8gb and an AMD Radeon 760M Graphics
both with Windows and Linux (CachyOS).


### CUDA

CUDA is enabled for NVIDIA GPUs with compute capability 5.0 or newer
on 64-bit Linux and Windows. CUDA is loaded at runtime, so building Mimir does
not require the CUDA Toolkit or `nvcc`; running on a CUDA device does require an
NVIDIA driver.

CUDA has been tested on an NVIDIA Jetson Orin Nano Super 8gb.

## Planned hardware backends

These are all planned and in the works. Please leave issues and pull requests for
hardware backends you wish to have support for as well!

### Metal

Supporting Apple devices is a high priority currently and is the largest mismatch Mimir has for supporting
consumer devices in an optimal manner.
Apple currently can work (theoretically) via MoltenVK but would most definetly leave performance on the table.

### AMD ROCm SPIR-V

AMD is the second largest server GPU vendor and will be fairly easy to support considering
[SPIR-V on ROCm](https://rocm.blogs.amd.com/software-tools-optimization/spir-v-rocm/README.html).
A lot of the existing SPIR-V codegen will carry over but will require using SPIR-V kernels not SPIR-V compute shaders
like the Vulkan backend uses.

### OpenCL?

Targeting generating SPIR-V kernels for ROCm SPIR-V should also carry over for OpenCL.
OpenCL hasn't been updated as frequently as CUDA, Vulkan, Metal, or ROCm but OpenCL does have wide accelerator support
including CPU execution which is rather compelling for fallbacks and supporting more esoteric hardware.

## Contributing

Mimir is actively developing GPU backends and kernel support. Contributions are
welcome, especially new examples, tests, documentation, and work on planned
backends such as Metal and ROCm.

For larger changes, open an issue first so we can agree on the approach. When
submitting a pull request, describe what changed and how you checked it. If you
tested on a GPU, include its model, operating system, and backend. GPU hardware
isn't required for every contribution.

See [open issues](https://github.com/ccleavinger/mimir/issues) for current work, or open an issue to suggest an idea.
