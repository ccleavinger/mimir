# mimir-codegen-ptx

Generate self-contained PTX text directly from validated and specialized Mimir
flat IR. The crate depends only on `mimir-ir` and `thiserror`; generating code
requires no CUDA toolkit, driver, GPU, LLVM, or libdevice.

```rust
use mimir_codegen_ptx::{compile, CompileError};
use mimir_ir::flat::ValidatedModule;

fn generate(module: &ValidatedModule) -> Result<String, Box<dyn std::error::Error>> {
    let specialized = module.specialize_kernel(0, &[])?;
    Ok(compile(module, &specialized)?)
}
```

The compiler covers every current flat IR instruction and value operation:
scalar and buffer copies; integer, float and boolean operations; numeric casts;
all built-ins and math intrinsics; global, local and workgroup memory; barriers;
branches, loop-carried values and parallel edge assignments; and specialized,
transitive device calls with scalar or void returns. Calls use native PTX
functions and are supported in loop headers. Unreachable structural blocks emit
`trap`. Specializations are checked against the module before emission.

The internal `ptx` module builds functions, declarations, and instructions before
serializing them to PTX. Scalar forms in `ptx/scalar.rs` encode the operand count
and types for the subset Mimir emits. Matrix instructions use fixed-size register
tuples and check the target and operand classes. CUDA reports the matrix form
from the emitted multiply-accumulate instruction.

## Output and ABI

- Scalar `compile` emits deterministic PTX 6.0 targeting `sm_50`.
  `compile_cuda` selects the scalar module target from the device and driver:
  PTX 7.0 for `sm_75` or `sm_80` with CUDA 11, PTX 6.3 for `sm_70`
  with CUDA 10, and PTX 6.0 for the baseline. Native matrix lowering emits
  PTX 6.3 for Volta-class WMMA or PTX 7.0 for Ampere-class MMA and WMMA.
  The ABI uses 64-bit
  addresses and the visible entry name `mimir_kernel` (`ENTRY_NAME`).
- Kernel arguments follow `Header::parameters` order. Buffers are 64-bit generic
  device pointers, without slice lengths. Scalars occupy 32 bits; bool parameters
  accept zero/nonzero, and bool returns/stores use 0/1.
- FP16 and BF16 buffer elements occupy two bytes. Other scalars, including bool,
  occupy four bytes. Local storage is private
  to a thread; shared storage is owned by the kernel's block. Storage is uninitialized.
  Storage pointers are converted to/from generic addresses when passed to functions.
- Scalar workgroup size comes from `%ntid`, so scalar code is reusable across
  launch block sizes. Native matrix lowering specializes for the supplied
  launch geometry.
  Global IDs are `block_id * block_size + thread_id` on each axis.
- `bar.sync 0` supplies block synchronization and shared-memory visibility.
  Callers must ensure barriers are encountered uniformly, as with the IR itself.
- The returned `String` has no trailing NUL. Use `CString` before passing it to
  `cuModuleLoadDataEx`. Loading, launches, device limits and buffer ownership belong
  to the runtime; this crate does not implement a CUDA runtime.

## CUDA matrix tiles

- `mma.sync` uses FP16 or BF16 inputs and FP32 accumulation on Ampere-class
  targets. Each warp computes a 16×8 output tile with K=16. Portable kernels can
  span one, two, or four warps by widening the output tile.
- `wmma` uses a single warp for 16×16 output with K=16 and FP32 accumulation.
  FP16 is supported on SM 7.0+ with a CUDA 10+ driver. Portable BF16 WMMA
  requires SM 8.0+ and a CUDA 11+ driver. Its row-major tile loads and stores
  require shared views with 32-byte-aligned row addresses.
- `matrix_engine` exposes `mma_bf16_m16n8k16` through `MmaSync` and
  `mma_f16_m16n16k16` through `Wmma`. Portable `matmul_add` can use either
  instruction family or scalar lowering. Explicit operations use the
  `Capability::Fallback` arm when the device lacks the requested capability.
- Vectorized staging moves 16 bytes per lane when the tile layout and runtime
  addresses allow it. Static copies of up to two vectors per lane avoid the
  copy loop on that path. Unaligned or noncontiguous views use scalar copies.
  Aligned shared MMA accumulators also use paired FP32 loads and stores.

## Floating-point behavior

Basic arithmetic uses explicit round-to-nearest instructions, division uses
`div.rn`, and FMA uses `fma.rn`. Integer casts preserve bits; integer/float casts
use PTX conversion instructions (float-to-integer truncates toward zero).
Overflow, invalid casts, and integer division by zero follow PTX behavior.
Floating remainder uses binary long division rather than a rounded quotient,
including for subnormal divisors and very large quotients. Float inequality
includes unordered (NaN) comparisons. Min/max use native PTX NaN behavior.

Transcendentals are **approximations**, not correctly rounded libm replacements.
Sin/cos, base-2 exponential and logarithm use PTX SFU instructions; other functions
use generated arithmetic, range reduction, and series. Trigonometric accuracy
outside ±100π follows PTX's best-effort behavior; tangent also magnifies error near
its poles. Compositions such as pow and hyperbolic functions accumulate SFU and
rounding error. Domain errors produce NaNs; sign-sensitive operations handle
signed zeros and infinities. No external math symbols or linking step is needed.
The [PTX instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/)
describes instruction-specific precision and exceptional-value behavior.

## Validation

`cargo test -p mimir-codegen-ptx` runs numerical checks using a CPU interpreter of
the generated scalar instructions, CFG copy-cycle regressions, specialization
checks, and coverage kernels for all IR operations. CPU numerical checks validate
the lowering algorithms; they do not model hardware SFU approximation errors.

To also assemble the coverage kernels without a GPU, put `ptxas` on `PATH` or set:

```sh
PTXAS=/path/to/ptxas cargo test -p mimir-codegen-ptx
```

Assembly checks are skipped if the tool is absent. Actual GPU execution still
requires a compatible NVIDIA driver and GPU.
