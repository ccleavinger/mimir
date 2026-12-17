# Mimir engineering handoff

This document captures the proposed direction from the design discussion. The sections distinguish features to add, architectural improvements that support them, and experiments that still need evidence. Names in API sketches and examples are provisional. Check the current tree before implementing, since capabilities and runtime APIs may have changed since the audit.

## Direction and constraints

- Mimir is a **compute-only** system. Graphics interop means inserting a compute dispatch into a renderer's Vulkan command buffer. Mimir will never generate vertex or fragment shaders.
- Keep portable kernels as the default. Give expert authors explicit control when an algorithm depends on a particular execution scope, memory placement, synchronization protocol, or work distribution mechanism.
- Keep ahead-of-time IR embedding and runtime registration. The Rust frontend contract, flat IR, serialized artifact, and executable variant have distinct responsibilities.
- Preparation may inspect, validate, compile, and select from candidates. GPU execution, profiling, and additional measurement work require the caller's authorization. Higher-level tuners own search policy and the work budget.

## Features to add

### Kernel data and operations

| Feature | Intended behavior |
|---|---|
| **Structs** | Support typed fields and stable layout metadata, including offsets, alignment, and array stride. Carry declarations through compile-time embedding and runtime-loaded IR registration, alongside kernels that use them. |
| **`vec2`, `vec3`, and `vec4`** | Support first-class vector values and buffer elements. Specify memory layout across CUDA and Vulkan, especially the distinction between the size, alignment, and array stride of a three-component vector. Existing vectorized tile transfers are a separate feature. |
| **Atomics** | Prioritize portable 32-bit integer add, exchange, and compare-exchange in supported address spaces. Define scope, ordering, and compare-exchange failure ordering. Add floating-point operations by capability and diagnose unsupported combinations. Existing SPIR-V packing atomics are internal implementation details. |
| **Subgroup operations** | Add portable ballot, vote, reductions, and broadcasts beyond indexed shuffle. Consider keyed grouping and partitioned reductions for histograms, compaction, and sparse workloads. Define participation, subgroup width assumptions, and behavior under divergence. |
| **Low precision and packed formats** | Separate storage, conversions, arithmetic, and accumulation support. Add signed and unsigned INT8, packed dot products, and explicit accumulator types. Add FP8 E4M3 and E5M2 with precise conversion rules. Model NVFP4 as packed block-scaled tile data with scale metadata. |

### Runtime submission and Vulkan interop

- **Application-owned Vulkan recording.** Prepare a Mimir compute pipeline for an existing Vulkan logical device. Bind application buffers and dispatch into an already recording command buffer on a compute-capable queue, outside the rendering scope. The application owns submission and completion.
- **Enabled device features.** Accept the effective Vulkan API version, enabled extensions, and enabled feature bits supplied by the application. Use physical-device queries for limits and hardware support. Only select optional lowerings when the feature is both supported and enabled. Default to the baseline when optional feature information is absent.
- **Resource access and lifetime.** Report buffer ranges and compute read/write access so the caller can place barriers using its knowledge of adjacent commands. Give callers a way to retain pipeline, descriptor, and binding resources until command completion. A useful demonstration is a Mimir cloth update writing positions into a renderer-owned buffer that the next draw reads.
- **Streams and queues.** Expose asynchronous dispatch and transfers with explicit dependencies and completion handles. Retain resources through completion and keep synchronous launch as a convenience. CUDA already uses an internal stream. Vulkan already records and submits compute work internally. The missing piece is caller control and composability across submissions.
- **Replayable graphs.** Support caller-authored sequences of dispatches and copies with dependencies. Lower to CUDA Graphs or recorded Vulkan command buffers and submissions where applicable. Keep host-authored replay distinct from device-side work generation.

### Opt-in profiling and calibration

- Split existing host and device launch durations into useful phases such as compilation or JIT, submission, GPU execution, transfer, and wait. Correlate observations with the same kernel and compiled variant.
- Provide **two independent opt-ins**. Observation instruments the work already requested. Calibration or replay runs explicitly selected extra work, such as multiple counter passes, dependent instruction chains, independent throughput tests, and memory sweeps.
- Return latency and throughput distributions with device and driver identity, selected plan, launch geometry, measurement conditions, and uncertainty. Report effective costs under those conditions. Avoid presenting them as a complete cycle-by-cycle map of the chip.
- Consider CUPTI Activity, range profiling, PC sampling, and SASS metrics on CUDA. Consider calibrated timestamps, performance queries, and shader clocks on Vulkan. PTX clocks can support controlled microbenchmarks. Preserve a mapping from measured code regions to Mimir IR where practical.

## Architectural improvements

### A shared Rust frontend operation spec

The `#[mimir_global]` macro currently emits a ghost body for Rust checking while a separate frontend resolves and lowers the kernel. The checking-only tile methods and the IR builder can therefore disagree about the API.

- Make an executable **Rust frontend operation spec** the source of truth for author-facing operations. Define names, Rust argument and result types, operand constraints, and GPU effects. Derive the ghost signatures and typed IR builder API from it, and route frontend resolution to those builder operations.
- Generate structural checks and documentation where practical. Keep alias analysis, control-flow checks, target legality, and similar context-dependent validation in shared code. A Rust type or borrow check alone cannot establish GPU bounds, race freedom, or collective participation.
- Let the flat IR evolve behind the spec. If an IR change preserves the frontend contract, update the lowering. If the frontend contract changes, update the spec so the ghost API and builder move together. Handle serialized format compatibility through IR artifact versioning.
- Start with `tile_copy` and `matmul_add`. Compare validated IR from macro lowering and direct builder calls. Exercise a contract mismatch through both paths. For `tile_copy`, preserve the existing collective copy semantics and absence of an implicit workgroup barrier.
- Put the typed builder under the existing proc macro first. This gives the lowering code real type safety and centralizes IR construction. A proc macro still sees tokens and cannot resolve and execute arbitrary user-defined Rust trait implementations in the caller's crate.

### Portable tile regions and explicit expert control

The current `*_engine` match is resolved against a target profile before later backend checks establish whether the concrete code is legal. A supported instruction family can fail for a specific workgroup, fragment graph, layout, or resource budget after the fallback arm has been pruned. Existing arms can intentionally compute different results. Preserve that meaning.

- **Select a coherent schedule over a tile region.** Plan staging, the matrix mainloop, and output together. Check geometry, alignment, tails, uniform participation, memory effects, numerical contract, and resource budgets before ranking candidates. Start with a curated recipe catalog and deterministic selection.
- **Expose schedule overrides at preparation.** Allow the caller to select a named region and request a stage count, layout, resource budget, or preferred or required instruction family. Preferences allow an equivalent legal fallback. Requirements fail with a specific reason. Report the chosen schedule and distinguish expected ineligibility from compiler faults. Include code-affecting choices in cache identity and validate binding-dependent assumptions when binding buffers.
- **Add explicit portable async tile dependencies.** Let an author start a copy, perform independent work, then wait before consuming the destination at the declared scope. Track source and destination lifetimes and protect stage reuse until previous consumers finish. A synchronous fallback can return an already-complete dependency with the required visibility semantics. Keep existing synchronous tile-copy semantics.
- **Add native async and matrix lowerings.** Start with `cp.async` and its completion groups. Add TMA bulk tensor copies and `mbarrier`, Hopper `wgmma.mma_async`, and Blackwell `tcgen05` with the relevant storage, lifetime, synchronization, and target checks. Existing capability names do not establish that these lowerings are implemented.
- **Keep engine matches for native algorithms.** Worthwhile examples include distributed shared memory and cluster barriers, multicast TMA with a cluster launch contract, warp-specialized pipelines and `setmaxnreg`, sparse or block-scaled matrix operations with explicit metadata, and Blackwell Cluster Launch Control. Programmatic dependent launch additionally requires a host submission contract. An opcode substitution for equivalent semantics usually belongs in codegen.
- **Use separate kernel candidates for genuinely different algorithms.** Reuse `prepare_first` for variants with different geometry, persistent work distribution, or a different reduction structure. A common launch signature alone does not establish semantic equivalence.

A useful stress test is one tiled GEMM body with a portable plan, an Ampere `cp.async` plus `mma.sync` plan, a Hopper TMA plus WGMMA plan, a Blackwell TMA plus `tcgen05` plan, and a Vulkan cooperative matrix path where supported. Cover a guarded edge path, an automatic fallback from an ineligible schedule, and a strict native request that fails clearly. The portable body should remain usable as hardware recipes are added.

## Possible improvements to evaluate

| Area | Candidates and boundaries |
|---|---|
| **Additional Vulkan compute features** | Consider `VK_EXT_scalar_block_layout` for buffer layouts, `VK_EXT_shader_atomic_float` and `VK_EXT_shader_atomic_float2` for floating atomics, `VK_KHR_shader_subgroup_uniform_control_flow` for reconvergence, `VK_KHR_shader_integer_dot_product` for quantized dot products, and `VK_EXT_shader_float8` for FP8. Query individual features and treat core promotions accordingly. |
| **Advanced Vulkan matrices** | Evaluate `VK_NV_cooperative_matrix2` for workgroup scope, flexible shapes, and matrix operations beyond multiply-add. Evaluate `VK_EXT_cooperative_vector` for per-invocation matrix-vector operations. Cooperative vectors are distinct from ordinary `vec2` through `vec4`. |
| **Vulkan submission and profiling extensions** | Investigate timeline semaphores and synchronization2 for async submission. Investigate `VK_KHR_calibrated_timestamps`, `VK_KHR_performance_query`, `VK_KHR_shader_clock`, and debug labels for profiling. |
| **Native Vulkan interop variants** | Explore `VK_NV_cuda_kernel_launch` for recording a CUDA launch into a Vulkan command buffer as a separate optional path. Consider image and sampler resources for compute postprocessing. Evaluate external memory and semaphore handles only if cross-API resource sharing is needed. |
| **Device-generated work** | Keep provisional `VK_AMDX_shader_enqueue` and device-side work generation separate from host graph replay. These paths should require an explicit kernel and launch contract. |
| **PTX instruction selection** | Evaluate `atom`/`red`, `vote.sync`, `match.sync`, `redux.sync`, and `dp4a` where they implement portable operations. Use measured workloads to guide bit-pattern lowering such as `lop3`, `prmt`, and `shf` and to justify packed arithmetic or wider memory transfers. |
| **More schedule abstraction** | Consider pipeline combinators, contracted region replacements, typed strategy helpers, and bind-time multiversioning once concrete kernels expose a need. Defer a general schedule DSL or unrestricted search. A tuner could eventually store a validated schedule ID and parameters for replay. |
| **Rust-evaluated IR construction** | A narrow stable `const` experiment could emit a bounded embeddable artifact through real builder calls in the same crate. The current heap-backed IR, validation, hashing, and Postcard path complicate this. A Cargo build stage can execute ordinary Rust with user helpers and traits, then embed the existing artifact, at the cost of a separate build-stage boundary. Treat both as optional experiments after the shared frontend spec. |

## Starting points in the tree

- [Kernel macro](crates/mimir-macros/src/lib.rs), [ghost body generation](crates/mimir-rs-compiler/src/checking.rs), and [AST-to-IR builder](crates/mimir-ast/src/to_ir/builder.rs)
- [Flat IR types](crates/mimir-ir/src/flat/types.rs), [artifact encoding](crates/mimir-ir/src/flat/artifact.rs), and [embedding API](crates/mimir/src/lib.rs)
- [Engine witnesses](crates/mimir/src/checking/device/mod.rs), [target specialization](crates/mimir-ir/src/flat/target.rs), and [CUDA matrix planning](crates/mimir-codegen-ptx/src/matrix.rs)
- [Candidate preparation and launch timing](crates/mimir-runtime/src/execution.rs), [Vulkan dispatch](crates/mimir-vulkan-runtime/src/vulkan.rs), and [portable matmul examples](examples/matmul/src/kernels/portable.rs)
