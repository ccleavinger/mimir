# Mimir engineering and product plan

This plan supersedes the engineering handoff. It describes proposed work and qualification criteria. API names in sketches are provisional.

## 1. Product direction

Mimir will become a portable kernel compiler and embeddable compute runtime. Its flagship will be an independent, Python-first ML framework with a Rust core and Mimir as its sole execution backend. Framework authors should be able to assemble operators from kernels, generate fused kernels, tune the generated implementations, and submit whole training steps as executable graphs. Model authors should be able to define and train a model with a familiar eager API, compile eligible regions, choose a precision policy, resume training, and investigate failures from Python through to the device invocation.

Train a small decoder-only transformer from scratch as the flagship demonstration. Exercise variable batch and sequence lengths, causal attention, normalization, embeddings, gradient accumulation, optimizer state, fixed-seed repeatability, and saved checkpoints. Compare eager and compiled runs. Offer representative BF16 training with FP32 accumulation, qualify FP8 training on a supporting device, and qualify packed low-precision inference separately. Keep the existing MNIST workload for fast iteration and regression coverage. The transformer decides whether the pieces compose well enough for a framework release.

Mimir remains compute-only. A renderer can consume data produced by compute kernels and record them in its own command sequence. Vulkan and CUDA are the initial qualification targets. New backend development is outside this roadmap. Portable semantics are the default. Authors can request explicitly scoped native algorithms or require a particular legal implementation. Preparation may validate, specialize, select deterministically, and compile. Dispatch, extra benchmarking work, and diagnostic replay each require an explicit caller action.

### Other products this work enables

| Product | First credible demonstration | Additional dependency |
|---|---|---|
| Python and Kotlin kernel SDK | Define the same guarded kernel from Rust, Python, and Kotlin, package it as an artifact, and consume it through the runtime | Shared typed builder, source diagnostics, bindings, and artifact compatibility |
| Inference package | Save a transformer with weights, shape constraints, and reusable execution plans, then measure cold and warm inference in a fresh process | Portable artifact packaging, model serialization, precision policies, and predictable preparation |
| Kernel debugger and tuner | Explain a fused kernel’s source, selected lowering, tuning history, failed guard, and device assertion in one view | Stable correlation IDs, structured telemetry, source mapping, and replay controls |
| Creative compute plugin | Run terrain erosion in a Blender add-on and prove a zero-copy compute-to-draw handoff separately in a Vulkan cloth sample | Host buffer and command recording contracts, packaged language binding, and a supported host integration point |
| Simulation components | Run a GPU-resident erosion, particle, or mesh pipeline using reusable scans, compaction, and a replayable step | Atomics, subgroup collectives, structured buffers, allocation reuse, and command graphs |

## 2. Current tree and gaps

| Area | Existing foothold | Gap before framework qualification |
|---|---|---|
| Frontend | Rust kernel and module macros, ghost checking, separate parsing and lowering | Shared operation contracts, reusable builder, and source provenance across generated kernels |
| Artifacts | Validated flat IR, semantic kernel identities, embedded modules, explicit runtime registration, v7 and v8 input support | Data declarations, digestor registration, namespaced schema and layout identities, and clear supported-version policy |
| Runtime | Explicit devices, context-owned buffers, candidate preparation, in-process executable caching, synchronous launches | Buffer views, device allocation independent of upload, async dependencies, completion, deferred failure, and resource recycling |
| Tuning | Scratch arguments, reset and validation hooks, candidate reports, in-memory winner selection | Schedule families, enforceable budgets, reusable correctness contracts, persistent validated selection, and whole-region timing |
| Numerics | FP16 and BF16 representations and backend-dependent storage, conversion, scalar, and matrix lowerings | Full format contracts, inspectable precision policy, portable reference paths, and scaled packed formats |
| Examples | Handwired MNIST forward/backward/Adam, portable matmul, terrain erosion, tuning demo | General operator composition, differentiation, replay, language packaging, and measured end-to-end releases |
| Diagnostics | Lowering and fallback reports, host and optional device timing, source-level Rust diagnostics | Device-side records, source maps through fusion, graph correlation, per-phase timing, and fault isolation |

Read the current [runtime registry](crates/mimir-runtime/src/registry.rs), [preparation and launch path](crates/mimir-runtime/src/execution.rs), [tuning API](crates/mimir-runtime/src/tuning.rs), [flat IR](crates/mimir-ir/src/flat/types.rs), [portable matmul](examples/matmul/src/kernels/portable.rs), and [MNIST training loop](examples/mnist/src/mnist_nn.rs) before implementing their respective milestones.

## 3. Architecture and ownership

| Layer | Owns |
|---|---|
| Host bindings and digestors | Host-language type discovery or explicit declarations, value extraction, byte-safe direct spans, and batch packing or unpacking |
| Tensor library and autograd | Shapes, tensor views, dtype policies, parameter and optimizer state, eager dispatch, and differentiation rules |
| Tensor graph compiler | Capture, symbolic shape constraints, effect and alias tracking, fusion, memory planning, and selection of kernel families |
| Kernel frontend and typed builder | Kernel operations, types, memory effects, structured control, source provenance, and validation inputs |
| Flat IR and artifact registry | Validated kernel semantics, device functions, data schemas, declarative digestor metadata, transport, and identity |
| Preparation and code generation | Target legality, specialization, lowering, schedule selection, code-affecting cache keys, and reflected binding requirements |
| Runtime and backend | Allocations, bound views, dispatch, transfers, dependencies, executable graphs, completion, and driver errors |

Keep three graphs distinct. The **autograd graph** records differentiation dependencies and saved values. The **tensor graph** describes mathematical operations with shapes, layout, numerical, and effect contracts for optimization. The **execution graph** describes already-planned work and its resource dependencies. An eager implementation can submit into an execution graph, and a compiled tensor region can run through an ordinary queue. Replay must remain useful for callers who author kernels directly.

The intended public lifecycle is:

```text
declare host data and kernels
    -> link or upload a module artifact
    -> resolve validated schema and kernel handles
    -> prepare a kernel and its layout/schedule requirements
    -> bind values and buffers into an owned dispatch
    -> submit a dispatch or instantiate and run an execution graph
    -> inspect completion, diagnostics, and optional timing
```

A model author typically enters at the tensor API. A kernel author can enter at the artifact, preparation, or graph API. Preserve the convenience of existing synchronous Rust launches using the same validated binding and submission contracts.

## 4. Data-only records, digestors, and the module registry

### 4.1 Record and vector semantics

Support runtime-declared structs and data-only classes through a common record schema. The logical schema describes ordered fields, named or explicitly identified fields, scalar and vector formats, fixed-length arrays, and nested records. Dimensions, strides, scale values, offsets, and lengths can be ordinary runtime field values. Record structure is fixed for a compiled variant. Altering a field type or storage layout invalidates the corresponding preparation.

Keep methods, object identity, inheritance, private runtime descriptors, host references, and vtables in the host language. Dynamic collections and ragged data use a fixed record header containing offsets and lengths and separately bound payloads. Validate each referenced range against its payload before dispatch where the arguments are available to the host. For device-produced headers, define producer preconditions and offer instrumented device checks. Bound record sizes and nesting depth and reject recursive value layouts, size arithmetic overflow, overlapping fields, malformed strides, and missing declarations.

Add first-class `vec2`, `vec3`, and `vec4`. Start with construction and splats, lane access, lane-wise arithmetic and conversions, and loads/stores as buffer and record values. Define how comparisons and masks represent lanes before exposing comparison results through the public ABI. Specify payload size, required alignment, and array stride independently, especially for `vec3`. Keep vector values compatible with scalarized lowerings that preserve their semantics. Codegen can choose wider memory transactions where alignment and access permit them. Existing vectorized tile transfers remain a useful optimization.

### 4.2 Shared linked buffer and runtime upload

Extend the versioned IR module carried by the existing `LinkedModule.bytes` descriptor. Include a declaration table for records and serializable digestor descriptors. The descriptor contains only declarative metadata. A Python callable, a C function pointer, or a Rust packing implementation belongs to the host adapter and has a lifetime owned by that adapter.

- Use the existing `LINKED_MODULES` distributed slice for link-time embedding. The same descriptor shape can carry schema-only modules with an empty kernel export hash list. A linked module with kernels or device functions carries its record declarations alongside them.
- Add a module upload entry point on the existing `Runtime`. It accepts the same byte format and returns handles for the validated exports and declarations. Preserve the existing kernel-specific registration interface and its supplied-kernel-hash checks. Device functions remain module-scoped and follow their kernel through validation and semantic hashing.
- Use the same decode, validation, and canonicalization before admitting either linked or uploaded data. Validate declared references against the complete module. Modules can carry their complete declaration dependency set so load order across linked crates or runtime packages does not affect successful validation.
- Extend the runtime registry behind its `RwLock` to hold kernel and schema/digestor registrations. Decode, validate, compute canonical identities, and construct immutable handles before acquiring the write lock. Resolve duplicates and check for inconsistent declarations before publishing the complete registration under one write lock. Failed validation or identity verification leaves no partial exports. Readers clone existing handles under a read lock. A duplicate linked or uploaded artifact preserves the existing registration.
- Resolve handles during registration, preparation, or binding setup. Prepared kernels, bound dispatches, and graph instances retain what they use. Keep compilation, packers, user callbacks, driver calls, waits, and warmed dispatch outside the registry lock. Avoid registry reentry during callbacks and avoid a second, language-specific asset registry.
- Add an artifact version that carries the declaration tables. Continue loading supported legacy v7 and v8 kernel-only artifacts. Keep legacy kernel semantic identities stable when their declarations and semantics are unchanged. A kernel using a record includes the semantics of its reachable declarations in canonical identity. Optional debug names and source paths remain diagnostic metadata unless a name is part of the logical schema contract.

### 4.3 Layout binding and conversion

Use a logical schema ID for cross-language type agreement, a layout ID for the exact byte contract, and a digestor descriptor for the information needed to prepare a conversion or direct binding. Keep source host field order and representation hints distinct from the resulting GPU layout. Exclude language identity and host object addresses from kernel cache keys. Include the actual GPU layout, storage use, and any relevant feature enablement in preparation and executable identity.

Start with one portable storage-buffer layout emitted by both current backends. Add target-specific or foreign layouts where the backend can enforce the layout and measurements show a benefit. Treat inline parameters, storage buffers, and shared memory as distinct uses when their layout rules differ. A record argument can begin as a buffer view, which avoids needing a by-value aggregate ABI for the first deliverable.

| Prepared binding | Requirements | Cost and behavior |
|---|---|---|
| Direct host upload | Matching recursive field encoding, byte order, offsets, valid alignment, stride, extent, and an initialized byte-safe span | One normal host-to-device upload through the runtime. No digestor pass over the data and no extra digestor staging allocation |
| Direct device view | Compatible layout, bounds, access, context, and retained owner | Bind resident storage. Physical memory import and synchronization follow the owning backend contract |
| Packed host upload | Known source format or field extractors and a legal destination layout | Prepare a batched conversion once. Pack into reusable staging storage and retain it until the transfer completes |
| Readback | Completion, expected layout, and a host representation that can safely accept the resulting values | Read as verified bytes or unpack into host values. Check validity before constructing host values with restricted representations |

For Rust, use explicit generated metadata or an adapter contract that describes size, alignment, and offsets. A `repr(C)` declaration does not establish that nested fields, bool or enum encodings, pointer-width fields, or implicit padding can be copied to the GPU. Require explicit fixed-width portable field encodings for the initial direct path and verify that exposed bytes are initialized. C and C++ use explicit layout descriptors derived from compiler layout information with the same checks. A C++ object with non-data state can provide a projection into a plain record. Python and Kotlin can supply a schema plus a field extractor, bulk buffer, or already-packed byte representation. Check layout once per prepared binding and check actual pointer alignment and extent when binding a new span. Provide a direct-required mode that reports the first incompatible field or layout constraint.

### 4.4 Qualification

Link a schema-only module and a module with a kernel, device helper, and structured buffer argument. Upload identical artifacts concurrently and verify canonical deduplication, stable handles, one admission per identity, and no partial publication on errors. Verify malformed and truncated artifacts, corrupted identities, unknown fields or declarations in references, version rejection, and legacy v7/v8 loading. Exercise reordered module declarations, layout mismatches, unaligned subviews, wrong-context buffers, zero-length ranges, nested records, and arrays of `vec3` on CUDA and Vulkan. Pass the same logical record from Rust, C, and Python. Check packing outputs against a reference codec. Benchmark registration, binding reuse, packing, and transfer independently. Warm direct dispatch should perform neither registry lookup nor digestor repacking.

## 5. Kernel construction, collectives, and scheduling

### 5.1 Shared operation specification

Move author-facing operations to an executable specification. Describe operand and result kinds, shape and layout constraints, address spaces, memory effects, participation requirements, and numerical behavior. Generate or derive Rust ghost signatures and builder operations where practical. Route the existing macro lowering through the builder. Keep control-flow legality, alias analysis, race preconditions, and target checks in shared semantic passes. The proc macro continues to receive syntax and token information under the current integration model.

Use the JSON operation registry for the `tile_copy` and `matmul_add` pilot. Generate constant operation metadata in `mimir-ir`. Have the direct IR builder and frontend resolver consume that metadata, and have `mimir-macros` emit the complete pilot Rust checking declarations, documentation, and exports from it. Derive checking signatures from the operand kinds, element relationships, result rule, and explicit Rust visibility, passing modes, and bounds. Use each passing mode for both the signature and the call adapter. Generate checker-only trap bodies from diagnostic metadata. Use the same operand contracts in the frontend, AST validation, and the flat IR verifier. Keep language syntax and contextual GPU checks in Rust. Compare validated IR produced through the Rust macro and direct builder calls, including a case rejected in both routes. Preserve the collective behavior of `tile_copy` and the caller's ownership of the workgroup barrier. Carry frontend source spans and stable operation IDs through specialization and inlining, then attach generated source provenance when the tensor compiler synthesizes a kernel. Give backend diagnostics enough provenance to identify the original region and operation. [Operation registry](crates/mimir-ir/operations.spec.json)

The tile checking type spec defines `MemTile`, `RegTile`, their markers, generic bounds, phantom storage, and method signatures. Mimir’s tile modules instantiate these declarations through the proc macro. The checking call adapter derives slice and reference borrowing from the same parameter types. GPU lowering still owns address-space, access, shape, and target legality. [Tile type specification](crates/mimir-ir/tiles.spec.json)

Distinguish semantic preconditions, facts proved by validation, and assumptions checked at binding. For example, an index can be typed correctly while its range remains unknown. Report each obligation to the appropriate layer. The framework can expose safe high-level operators by validating inputs and selecting kernels whose launch preconditions it can establish.

Keep engine names, capability membership, Rust checking types and traits, and typed witness methods in the engine specification. Generate engine metadata in `mimir-ir`. The resolver looks up the metadata directly, and `mimir-macros` uses it to generate the Rust checking interface. Derive native matrix method signatures from the portable matrix operation contract and the input format declared for the method. The engine specification declares the capability and witness names, receiver modes, input formats, export policy, and checking trap messages as structured data. The macro emits Rust syntax from those fields. Use its token names in the parser and resolver, with match grammar, lexical witness rules, and target support in the compiler and runtime. The engine registry maps onto existing IR capability variants so changes to frontend spelling or membership do not renumber serialized values. [Engine specification](crates/mimir-ir/engines.spec.json)

### 5.2 Atomics, subgroup operations, and reusable parallel primitives

Start with portable integer add, exchange, and compare-exchange on 32-bit values. Define supported address spaces, memory scopes, ordering, return values, and legal failure orderings. Gate floating-point atomics by both numerical policy and supported native or equivalent portable behavior. Treat packing atomics already used in a backend as lowering details. Use atomics for histograms and bounded logging as early conformance workloads.

Add subgroup ballot, vote, reductions, broadcast, and defined active-lane behavior. Make dependencies on subgroup width explicit. Specify legal divergent participation and mask interpretation per operation, including empty masks and invalid source lanes. Use a shader/compiler validation path and real devices with differing subgroup capabilities. Build reusable reductions, prefix scans, histograms, and compaction from these primitives. Evaluate keyed grouping or partitioned reductions against irregular workloads once the core contracts are stable.

### 5.3 Portable tile regions and expert kernels

Represent staging, matrix mainloop, and output as a coherent tile region. Enumerate a curated set of schedules and check geometry, resource limits, layout, alignment, masked tails, aliasing, participation, and the numerical contract before ranking candidates. Bind-time checks must cover facts that depend on the actual buffers. Preserve algorithm-level engine matches whose arms intentionally compute differently. Use separate candidates for different algorithms such as persistent work distribution or a different reduction tree. A shared signature alone establishes no result equivalence.

Support preferred and required schedule families plus overrides for tile geometry, stage count, layout, and resource limits. Preferences allow an equivalent legal fallback with a reported reason. Requirements fail specifically when unavailable. Expose selected plan, declared and compiled resource usage, and rejected candidates. Split expected target or schedule ineligibility from unexpected codegen or driver faults. The current preparation fallback includes generic compiler errors in candidate rejection, so introduce a narrower expected failure category before using fallback to qualify optimized kernels.

Add portable async tile dependencies with explicit start and wait, visibility scope, and ownership of source/destination stages through completion. Check that a stage is safe to consume and safe to reuse after preceding consumers finish. A synchronous portable lowering can produce a completed dependency with the same visibility guarantee. Keep existing synchronous tile operations intact.

Use one tiled GEMM family with a scalar or portable tiled path, an Ampere `cp.async` plus `mma.sync` recipe, a Hopper TMA plus WGMMA recipe, a Blackwell TMA plus `tcgen05` recipe, and a Vulkan cooperative matrix recipe where legal and supported. Add the native recipes incrementally, with explicit completion groups, shared-memory and barrier contracts, and target requirements. Capability advertisement is one input to legality. Each recipe requires implemented lowering and conformance evidence. Add cluster-scoped memory, multicast, warp specialization, sparse and scaled instructions, and dependent launch as explicit native mechanisms when a workload demonstrates their value.

Qualification covers odd and rectangular sizes, masked tails, alignment and layout rejection, strict native requirements, portable fallback, collective uniformity, and reference comparison. Track records of expected native ineligibility separately from compiler defects.

## 6. Runtime execution, graph replay, and host integration

### 6.1 Allocation, views, and submission

Introduce device allocation that does not depend on uploading a host-initialized vector. Expose initialization through explicit upload, fill, or a writer that covers the required range. Track allocation identity, owning device/context, extent, element or layout contract, and usage. Buffer views carry byte range and access. Use checked arithmetic for offsets and sizes. Reuse scratch storage only after its last device use has completed.

Separate device and kernel preparation from argument binding. Prepared entries capture static kernel constraints. Binding checks scalar kind, actual variant layout, extent, alignment, access, and context, then owns or retains the submission arguments. Make optional external allocations explicit in the backend API, with a retained owner and a synchronization contract. Leave ordinary `GpuArray` ergonomics available.

Provide queues or streams, async transfer and dispatch, events or completion tokens, and explicit dependencies. Start with one queue per session and allow more queues once hazard and ownership tests cover their interactions. Completion records success or a deferred execution error and retains pipelines, imported resources, copies, and staging until they are safe to release. Dropping a user handle can discard observation of completion. Runtime ownership keeps in-flight resources alive. Define device loss as a terminal failure for dependent work and invalidate affected executables and allocation reuse state. Reuse of the session after loss requires explicit device reinitialization.

Use exact or conservative buffer range effects to derive or validate ordering for overlapping reads and writes. Under conservative alias uncertainty, serialize the affected operations or reject a strict request. Require synchronization for accesses that cross ownership or queue boundaries. Launch validation should fail before side effects where possible. If device work has started and fails, report the affected submission and treat its outputs as unavailable unless a backend can establish a completed subset.

### 6.2 Execution graph

Expose graph templates with typed input and output slots and nodes for dispatch, copy, and fill. Represent dependencies as edges and validate cycles, missing slots, context mismatches, unsafe overlaps, and illegal accesses at construction or instantiation. Derive scratch lifetimes from actual dependency reachability. A topological ordering alone does not prove completion for concurrent nodes. The ordered-queue executor is the semantic reference for native lowering.

An executable graph retains the prepared kernels, binding requirements, resources, and schedule needed for replay. Rebind values and buffers only when layout, access, extent, alignment, shape guards, and topology still satisfy the plan. Otherwise rebuild the affected executable or select another compatible graph. Isolate scratch across overlapping invocations or serialize graph instances that share it. Preserve event and error attribution in native execution. Keep graph construction, instantiation, binding, and replay measurable independently. Native CUDA Graphs and recorded Vulkan command work can be added after regular submission works, with a queue-based path for legal operations the native graph cannot represent.

Qualification includes a multi-pass workload with independent and dependent nodes, a partial final batch, different legal input addresses, invalid rebinding, early handle drops, delayed transfers, concurrent replay, failed submissions, and resource retirement. Verify that existing synchronous operations wait on the same async implementation and expose deferred errors correctly.

### 6.3 Embedding in applications

For a host-owned Vulkan device, accept the application’s effective API version, enabled extensions, feature bits, and required queue information. Use physical-device queries for support and limits. Choose optional lowering only where supported and enabled. Prepare a Mimir compute pipeline for that logical device and record into an application command buffer at a legal compute point. Report the stages, buffer ranges, and read/write effects so the application can place barriers around adjacent work. Provide retained descriptors, buffers, and pipeline state through application-managed completion.

Prove a cloth update writing renderer-owned positions that a subsequent draw reads, with validation enabled and a portable baseline. Demonstrate the unsupported-feature path using a host that leaves an optional feature disabled. For a packaged Blender integration, start by transferring mesh or heightfield data through its exposed scripting interface and measure roundtrip costs. Pursue direct viewport sharing when the host exposes compatible ownership and synchronization. Investigate Maya separately against the SDK and resource types exposed by the intended plugin route. CUDA host-context and stream import use an analogous explicit ownership contract for tensor sharing and integration with other ML libraries.

## 7. Tuning, profiling, and device diagnostics

### 7.1 Schedule discovery and tuning workflow

Give kernel authors a workload-level tune interface with a declarative set of knobs for tile sizes, staging, layout, workgroup, and instruction families. Give Python users a way to tune a model region or representative shape set with an explicit budget. For each workload, prepare candidate plans, reject illegal variants with diagnostic reasons, run legal candidates on scratch resources, validate outputs, and rank only valid candidates. Start with bounded enumeration of curated candidates and deterministic tie-breaking. Validate defaults with portable and native inputs before considering broader search.

Count warmups, samples, candidate compilations, and elapsed budget independently. Stop scheduling extra work when the requested budget is exhausted and report completed samples. Use caller-controlled initializers and resets for stateful candidates. Preserve representative alignment, shape, layout, and aliasing in scratch bindings. If execution fails, surface the error rather than retrying a partially modified input. A strict tuned selection should fail with the rejected requirement. A default selection can choose another legal equivalent schedule and record the reason.

Persist winning plans with source and variant identity, schedule version, target and enabled features, device and driver identity, toolchain, relevant dimensions and alignment, resource limits, precision policy, and measurement environment. Keep tuning results separate from code caches. Revalidate a stored choice after load and reject stale entries that no longer satisfy its guards. Ensure a new process can replay a valid winner without dispatching benchmark work. Correlate the winner with timing distributions and numerical validation evidence. Compare kernel time, whole-region time, and peak memory when changes affect more than local kernel cost.

### 7.2 Profiling and measurement

Expose separate timings for lookup, validation, specialization, JIT or pipeline compilation, host submission, GPU execution, transfers, and waits where measurable. Track preparation cache hits, graph instantiation and replay, candidate decisions, buffer traffic, and peak memory. Reports identify device, driver, schedule, launch geometry, numerical policy, and test conditions. Return distributions for repeated samples and record timing uncertainty or unavailable clocks where applicable.

Use separate opt-ins for observing requested work and executing extra measurement work. Observation can attach markers or timestamps. Calibration, counter replays, microbenchmarks, and extra passes are explicitly scheduled workloads. Evaluate CUDA activity/range profiling, PC sampling, and SASS metrics, and Vulkan timestamps, calibrated clocks, performance queries, and labels. Tie regions to source and IR where tooling permits. Keep hardware calibration tied to the measured conditions.

### 7.3 Device diagnostics and fault propagation

Offer a portable instrumented kernel variant with typed log records and checked assertions. Use bounded record capacity and an overflow counter. Record the operation/source site, kernel and variant, dispatch or graph node, workgroup and lane, and a compact typed payload. Decode records on the host after completion and make them available through Rust and Python error/reporting APIs. Native vendor diagnostics can supplement this contract.

Support bounds, alignment, and non-finite checks at defined points. Suppress unsafe accesses when a check fails and preserve legal subgroup and workgroup participation. Propagate the failure to completion so dependent framework operations cannot treat outputs as valid. For fatal device faults report the driver status and any records still available. Avoid automatic re-execution of failed work. Example release tests should induce a guarded out-of-bounds access and a non-finite value in a fused replayed workload, verify source attribution, exercise log overflow, and verify that instrumented and ordinary variants have separate cache identities.

## 8. Numerical contracts and low precision

Define each supported format as a contract across IR, ABI, codegen, runtime inspection, and the tensor framework. Publish capability by operation and storage use. A device can support a format in memory, conversion, scalar arithmetic, packed dot products, or matrix instructions with different guarantees.

| Area | Required contract |
|---|---|
| Binary representation | Width, packing order, scale metadata, alignment, tail capacity, transport and checkpoint bytes |
| Conversion | Supported rounding modes, saturation, NaNs, infinities, signed zero, subnormals, and reproducibility requirements |
| Computation | Inputs, intermediate and accumulator types, reduction order or tolerance, contraction rules, and output conversion |
| Lowering policy | Native under a compatible contract, conforming portable implementation, explicit caller-approved precision change, or a specific unsupported error |
| Framework training | Operator-level dtype policy, scale placement and update, accumulation and reduction precision, optimizer and master-weight precision, overflow behavior, and checkpoint state |

Qualify FP16 and BF16 storage and conversions first. Check both packed and native storage and exercise F32 accumulation with low-precision operands. Use FP32 for numerically sensitive reductions and optimizer state in the initial transformer profile. Add signed and unsigned INT8 with explicit accumulator widths and packed dot products. Distinguish signedness and define overflow behavior. Add explicit FP8 encodings including E4M3FN and E5M2, quantization and dequantization, and a training recipe with visible scale and overflow reporting. Add NVFP4 as a block-scaled storage format with explicit payload, block scales, and any tensor-level scale. Qualify packed inference first. Consider stochastic rounding and advanced training recipes once deterministic reference paths and random-state replay are available.

Build a reference codec and small reference evaluator. Exhaustively test decoding for small encodings and test encoding around rounding ties, finite limits, subnormals, and special values. Compare matrix, reduction, and fused numerics against per-operation reference tolerances. Exercise odd extents and packed tails without exposing padding as logical elements. Test fallback behavior across devices and expose every precision-changing selection to the caller. Compare training loss and held-out results over repeatable runs and check inference against a higher-precision reference. Publish the support matrix by format, operation, device, and path.

## 9. Framework and generated kernels

### 9.1 Tensor and eager training API

Build the framework in a separate layer over Mimir. Introduce tensors with dtype, sizes, strides, storage offset, device, and owned storage/view identity. Start with a contiguous FP32 eager path and I32 labels, then add only the strided views and dtype combinations the operator library can validate. Keep data and gradients resident across a training step. Support explicit uploads and readback for datasets, metrics, and checkpoints.

Start the operator library with linear, activation, reduction, cross-entropy, elementwise addition, and Adam. Reuse kernels or reference behavior from the existing trainer where contracts fit. Add reshape and transpose views, broadcast rules, safe reduction behavior for empty dimensions, and operator validation as supported layouts expand. Make incompatible devices, invalid shapes, invalid labels, and unsupported layout combinations return actionable errors at the framework boundary. Keep parameter mutation inside explicit optimizer operations while the eager contract matures.

Record first-order differentiation dependencies and saved values. Traverse backwards in dependency order, sum contributions from branches and shared parameters, and accumulate leaf gradients until cleared. Detect mutations that invalidate saved values. Release saved resources at the end of backward and reject reuse of a consumed graph. Connect parameter and optimizer lifetimes to runtime completions. Prove one model that branches and rejoins and one that shares a parameter, in addition to the linear MNIST pipeline.

The first Python interface exposes tensor creation and transfer, common operators and layers, loss, backward, optimizer steps, model loading and saving, and compile, tune, and diagnostics controls as the features qualify. Keep the Rust layer responsible for storage, device execution, graph ownership, and differentiated operations. Use a narrow, versioned native binding contract when publishing external Python and Kotlin consumers. Specify handle lifetimes, thread rules, errors, and native package compatibility before release.

### 9.2 Captured tensor regions and fusion

Capture supported tensor operations into a typed graph. Annotate shapes and symbolic constraints, layout, storage aliasing, mutation, random operations, precision, and saved values. Allow eager execution at unsupported regions. Provide region and guard diagnostics to explain why a workload split or recompiled. Initially make batch and sequence dimensions symbolic with documented bounds. Use guard sets for rank, dimensions, strides, alignment, dtypes, device, and operations that influence generated code. Bound specialization and use a general legal path where further specialization exceeds the budget.

Start with pointwise fusion, then matrix epilogues and reductions, then normalization and attention. Choose generated kernels through the typed builder and use the same artifact, validation, and preparation lifecycle as authored kernels. Include storage conversion and relevant numerical policy in fusion legality. Preserve ordering for side effects and random state. Keep values that backward needs or provide a validated recomputation plan. Where aliasing or synchronization constraints require an intervening boundary, retain separate dispatches.

Keep independent eager and unfused execution modes for comparisons. Show an explanation of fused groups and the launch and temporary-memory effects. Test forward, backward, optimizer changes, dynamic shape guards, and reference errors across eager, unfused, and fused runs. Benchmark cold compile time, steady-state step time, peak memory, bytes moved, and graph replay overhead. Promote a fused schedule using correctness and workload-level evidence.

### 9.3 Transformer and checkpoints

Add embeddings, normalization, masking, stable softmax, attention, and the additional matrix and reduction operations needed for the decoder. Use small checked training runs to validate before optimizing native attention. Demonstrate variable sequence lengths and changing final batches. Track reproducible random streams with explicit seeds and counters, preserving their contracts across eager and compiled execution and resume.

Version checkpoints for model configuration, weights, optimizer state, step counters, precision/scale state, and random state. Keep model state portable across supported devices while qualifying code and tuning caches separately. Load and validate checkpoint structure before allocating device state. Verify inference reload and interrupted-versus-uninterrupted training for a fixed configuration within the numerical contract. Include a short packaged smoke run and an end-to-end qualification recipe with fixed data, configuration, evaluation split, and reference comparisons.

## 10. Sequencing and release gates

Several streams can advance in parallel once the contracts are settled. Treat each gate as evidence for the next layer rather than a calendar commitment.

| Gate | Work to complete | Evidence before promotion |
|---|---|---|
| A. Builder and artifact ABI | Shared tile-operation pilot, source metadata, record and vector IR, digestor registration and direct/packed bindings | Macro/builder parity, legacy artifact compatibility, atomic linked/uploaded admission, Rust/C/Python record parity on CUDA and Vulkan, warmed direct path measurements |
| B. Composable execution | Device allocation, views and effects, async queue and transfers, completion, initial portable collectives, structured logs | Multi-dispatch workload with reused buffers, dependency and failure tests, early-drop lifetime tests, localized GPU assertion, ordinary path free of diagnostic allocation |
| C. Schedules and numerics | Portable tile regions, deterministic fallback, tuning persistence and reports, FP16/BF16 conformance, initial execution graphs | Reference GEMM with tails, valid native and portable cases, fresh-process tune replay, queue/native replay equivalence, shape or layout guard failures explained |
| D. Framework and fusion | Eager Rust core, thin Python interface, general autograd, tensor capture and fusion, versioned checkpoints | Packaged MNIST smoke run, branch/shared-gradient tests, finite differences and reference parity, GPU-resident warmed steps, measurable fused dispatch or memory-traffic reduction |
| E. Flagship and wider qualification | Transformer, variable sequences, compiled step replay, BF16 qualification, FP8 training and packed inference on suitable hardware | Eager/compiled comparisons, checkpoint resume, device-log attribution, accuracy or loss agreement, reproducible timings, feature/device support matrix, install-and-run test |
| F. Additional products | Python/Kotlin kernel authoring, embeddable inference, renderer recording, creative compute | Cross-language artifact conformance, cold/warm inference, validated compute-to-draw handoff, and measured plugin roundtrip |

### Verification and reporting

- Run the normal workspace suite and artifact compatibility checks for each milestone. Add focused regression tests for lifecycle, ABI, and numerical invariants where existing coverage is insufficient.
- Run compiler and validator conformance without hardware where possible. Use mock backends for lifetime and deterministic failure tests, and use real CUDA and Vulkan devices for actual driver, memory model, and numerical behavior. Record the devices, driver versions, features, and paths exercised. Treat hardware-gated skips as pending evidence for their corresponding feature.
- Capture performance baselines before changing the optimization path. Compare warmed steps, peak device memory, transfer volume, and compilation overhead under the same model, shape set, device, precision policy, and input data. Report raw distributions and conditions with the summary.
- Qualify the framework in a clean environment by installing its public package, running the smoke and full recipes, and reloading a checkpoint in a new process. The public demo depends on Mimir and the framework package. External ML libraries can be test references and benchmarks.
- For releases that change artifacts, declare supported readers and writers and verify representative legacy fixtures. For backend changes, report which advertised capabilities are actually implemented and qualified.

## 11. Experiments to prioritize with evidence

| Area | Trigger and candidate work |
|---|---|
| Vulkan layouts and compute | When the portable layout requires material packing, evaluate scalar block layout with effective enabled features. Evaluate floating atomics, subgroup uniform control flow, packed integer dot products, and native float8 at the point the portable operation needs them |
| Matrix and vector extensions | Evaluate cooperative matrix variants for flexible shapes and workgroup scope, and cooperative vectors for per-invocation matrix-vector operations. Keep ordinary first-class vectors available independently |
| Vulkan submission and interop | Evaluate timeline semaphores and synchronization2 for queues and replay, calibrated timestamps and queries for profiling, and image or sampler resources for compute postprocessing. Investigate external memory/semaphores or CUDA launch interop after a concrete host sharing requirement |
| Native device work generation | Evaluate shader enqueue, cluster launch control, or device-generated work after explicit kernel and submission contracts exist. Keep this separate from authored execution graph replay |
| PTX lowering | Evaluate atomics and reductions, subgroup operations, packed dot products, bit-pattern instructions, and wider transactions against representative kernels and verified legality |
| Scheduling abstractions | Consider pipeline combinators, contracted region replacement, bind-time multiversioning, or broader search when curated recipes become difficult to extend or tune for a real workload |
| Rust-evaluated IR construction | After the shared builder pilot, compare a bounded stable const experiment with a Cargo build stage that can execute ordinary Rust. Measure ergonomics, dependency and build-stage cost, and compatibility with validated artifact output |

## 12. First engineering slices and decision checkpoints

1. **Prove shared semantics with existing behavior.** Route `tile_copy` and `matmul_add` through the same operation contracts and compare macro and builder output. Land this independently of user-visible syntax changes. Use mismatch and divergence tests to establish where builder guarantees end and validation begins.
2. **Prove schema registration before growing the type system.** Start with a record containing fixed-width scalars and one vector field. Link it with a kernel and a device function, upload the same module at runtime, and use both routes in the same process. Add one deliberately incompatible host layout and its packed transfer. Promote to nested records and packed formats after validating canonical identity, ABI rules, and the warmed C-layout cost.
3. **Prove asynchronous ownership in a two-kernel workload.** Allocate input, intermediate, and output through the runtime and explicitly transfer only the input and output. Delay completion to exercise early handle drops, overlapping views, and retirement. Attribute an injected checked failure to its producing dispatch. Use the same workload to qualify queue execution before graph replay.
4. **Connect training and optimization with measurable baselines.** Train the existing MNIST topology through the framework’s eager operations and autograd, then compare it against the handwritten trainer on the same device, seed, and data split. Reuse the existing 95% held-out accuracy requirement for the full MNIST qualification. Record warmed step time and allocation pressure before introducing graph replay or fusion. Use the resulting profiles to choose the first fused region and schedule family. [Existing accuracy qualification](examples/mnist/src/mnist_nn.rs#L350)

Keep review decisions tied to the stage that can supply evidence. Choose the public artifact compatibility window when releasing the first external package. Choose any foreign-layout specialization policy after measuring direct transfer and packing on representative workloads. Select native graph and schedule recipes based on correctness and measured costs on available hardware. Choose the first plugin’s zero-copy route only after identifying the resource and synchronization interfaces available on its target host.
