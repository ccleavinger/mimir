use std::io::Write;
use std::process::{Command, Stdio};

use mimir::ir::*;
use mimir::{Runtime, mimir_global};

#[mimir_global]
fn choose<const N: usize>(out: &mut [usize]) {
    match copy_engine.capability::<Tma>() {
        Capability::Capable(tma) => {
            let saved = tma;
            saved.require();

            #[shared]
            let mut scratch = [0usize; N];

            scratch[0] = 17;
            out[0] = scratch[0];
        }
        Capability::Fallback => {
            out[0] = 5;
        }
    }
}

#[mimir_global]
fn portable_available(out: &mut [usize]) {
    match copy_engine.capability::<TileCopy>() {
        Capability::Fallback => {
            device::unsupported("synchronous tile copy is required");
        }
        Capability::Capable(copy) => {
            copy.require();
            out[0] = 42;
        }
    }
}

#[mimir_global]
fn native_required() {
    match matrix_engine.capability::<Wmma>() {
        Capability::Capable(mma) => {
            mma.require();
        }
        Capability::Fallback => {
            device::unsupported("WMMA emitter required");
        }
    }
}

#[mimir_global]
fn fold_conditions<const SELECT: usize>(out: &mut [usize]) {
    match copy_engine.capability::<TileCopy>() {
        Capability::Capable(copy) => {
            copy.require();
            let enabled: bool = true;
            if enabled && SELECT == 1usize {
                out[0] = 7usize + SELECT;
            } else {
                device::unsupported("SELECT must be one");
            }
        }
        Capability::Fallback => {
            out[0] = 3;
        }
    }
}

fn source(hash: mimir::KernelHash) -> mimir::KernelHandle {
    Runtime::new().unwrap().kernel(hash).unwrap()
}

fn prepared(
    hash: mimir::KernelHash,
    constant_values: &[u32],
    features: &[CapabilityKind],
) -> ValidatedModule {
    let source = source(hash);

    let module = source
        .ir()
        .specialize_for_target(
            source.index(),
            constant_values,
            &TargetProfile::new(features.iter().copied()),
        )
        .unwrap();

    module.clone().into_module().validate().unwrap();

    for r in module
        .module()
        .kernels
        .iter()
        .map(|k| &k.routine)
        .chain(module.module().functions.iter().map(|f| &f.routine))
    {
        assert!(!r.header.variables.iter().any(|v| matches!(
            v,
            Variable::Value {
                ty: Type::Capability(_),
                ..
            }
        )));

        for b in &r.body.blocks {
            assert!(!matches!(
                b.terminator,
                Terminator::SwitchCap { .. } | Terminator::CompileError(_)
            ));

            assert!(
                !b.instructions
                    .iter()
                    .any(|i| matches!(i, Instruction::RequireCapability { .. }))
            );
        }
    }

    let spec = module.specialize_kernel(0, constant_values).unwrap();
    mimir_codegen_ptx::compile(&module, &spec).unwrap();

    let words = mimir_codegen_spirv::compile(&module, &spec, [1; 3]).unwrap();

    if let Ok(mut child) = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        child
            .stdin
            .take()
            .unwrap()
            .write_all(
                &words
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    module
}
#[test]
fn prunes_native_branch_before_zero_sized_allocation_is_specialized() {
    let m = prepared(choose, &[0], &[]);

    assert!(
        m.module().kernels[0]
            .routine
            .header
            .variables
            .iter()
            .all(|v| !matches!(v, Variable::Storage { .. }))
    );

    assert!(
        m.module().kernels[0]
            .routine
            .body
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| matches!(
                i,
                Instruction::Store {
                    value: Operand::Literal(Literal::U32(5)),
                    ..
                }
            ))
    );

    prepared(choose, &[1], &[CapabilityKind::Tma]);
}

#[test]
fn supports_both_arm_orders_and_folds_scalar_constants() {
    prepared(portable_available, &[], &[CapabilityKind::TileCopy]);

    let m = prepared(fold_conditions, &[1], &[CapabilityKind::TileCopy]);

    assert!(
        m.module().kernels[0]
            .routine
            .body
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| matches!(
                i,
                Instruction::Store {
                    value: Operand::Literal(Literal::U32(8)),
                    ..
                }
            ))
    );

    let s = source(fold_conditions);
    assert!(matches!(
        s.ir().specialize_for_target(
            s.index(),
            &[2],
            &TargetProfile::new([CapabilityKind::TileCopy])
        ),
        Err(TargetSpecializationError::UnsupportedHardware(_))
    ));

    prepared(fold_conditions, &[2], &[]);
}
#[test]
fn unsupported_is_a_specialization_error_and_backend_rejects_unpruned_ir() {
    let s = source(native_required);

    assert!(
        matches!(s.ir().specialize_for_target(s.index(),&[],&TargetProfile::default()),Err(TargetSpecializationError::UnsupportedHardware(message)) if message=="WMMA emitter required")
    );

    let spec = s.ir().specialize_kernel(s.index(), &[]).unwrap();

    assert!(
        mimir_codegen_ptx::compile(s.ir(), &spec)
            .unwrap_err()
            .to_string()
            .contains("specialize_for_target")
    );

    assert!(
        mimir_codegen_spirv::compile(s.ir(), &spec, [1; 3])
            .unwrap_err()
            .to_string()
            .contains("specialize_for_target")
    );
}

#[mimir::mimir_module]
mod helpers {
    #[device]
    fn native_helper() -> usize {
        match matrix_engine.capability::<Wmma>() {
            Capability::Capable(mma) => {
                mma.require();
                return 23usize;
            }
            Capability::Fallback => {
                device::unsupported("helper requires WMMA");
            }
        }
    }

    #[kernel]
    pub fn selected(out: &mut [usize]) {
        match copy_engine.capability::<TileCopy>() {
            Capability::Capable(copy) => {
                copy.require();
                out[0] = 11;
            }
            Capability::Fallback => {
                out[0] = native_helper();
            }
        }
    }
}

#[test]
fn dead_callees_do_not_leak_requirements_and_live_callees_are_specialized() {
    let m = prepared(helpers::selected, &[], &[CapabilityKind::TileCopy]);
    assert!(m.module().functions.is_empty());

    let m = prepared(helpers::selected, &[], &[CapabilityKind::Wmma]);
    assert_eq!(m.module().functions.len(), 1);

    let s = source(helpers::selected);
    assert!(matches!(
            s.ir()
                .specialize_for_target(
                    s.index(),
                    &[],
                    &TargetProfile::default()
                ),
            Err(TargetSpecializationError::UnsupportedHardware(message)) if message=="helper requires WMMA"
    ));
}

#[test]
fn verifier_rejects_wrong_tokens_escapes_and_forged_origins() {
    let source = source(choose);
    let original = source.ir().module();

    let mut module = original.clone();

    for i in module.kernels[0]
        .routine
        .body
        .blocks
        .iter_mut()
        .flat_map(|b| &mut b.instructions)
    {
        if let Instruction::RequireCapability { capability, .. } = i {
            *capability = CapabilityKind::Wmma;
        }
    }

    assert!(
        module
            .validate()
            .unwrap_err()
            .to_string()
            .contains("matching capability")
    );

    let mut module = original.clone();
    let merge = module.kernels[0].routine.body.blocks[0]
        .merge
        .unwrap()
        .target_for_test();

    let mut requirement = None;
    for b in &mut module.kernels[0].routine.body.blocks {
        let at = b
            .instructions
            .iter()
            .position(|i| matches!(i, Instruction::RequireCapability { .. }));
        if let Some(at) = at {
            requirement = Some(b.instructions.remove(at));
        }
    }

    module.kernels[0]
        .routine
        .body
        .blocks
        .iter_mut()
        .find(|b| b.id == merge)
        .unwrap()
        .instructions
        .push(requirement.unwrap());

    assert!(
        module
            .validate()
            .unwrap_err()
            .to_string()
            .contains("dominated")
    );

    let mut module = original.clone();
    if let Terminator::SwitchCap { capable, .. } =
        module.kernels[0].routine.body.blocks[0].terminator.clone()
    {
        module.kernels[0].routine.body.blocks[0].terminator = Terminator::Branch(capable);
        module.kernels[0].routine.body.blocks[0].merge = None;
    }

    assert!(module.validate().is_err());

    let mut module = original.clone();
    let witness = module.kernels[0]
        .routine
        .body
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .find_map(|i| {
            if let Instruction::RequireCapability { witness, .. } = i {
                Some(*witness)
            } else {
                None
            }
        })
        .unwrap();

    for i in module.kernels[0]
        .routine
        .body
        .blocks
        .iter_mut()
        .flat_map(|b| &mut b.instructions)
    {
        if let Instruction::RequireCapability { .. } = i {
            *i = Instruction::Store {
                buffer: Operand::Parameter(ParameterId(0)),
                index: Operand::Literal(Literal::U32(0)),
                value: witness,
            };
        }
    }

    assert!(
        module
            .validate()
            .unwrap_err()
            .to_string()
            .contains("escape")
    );
}

trait MergeTarget {
    fn target_for_test(self) -> BlockId;
}

impl MergeTarget for Merge {
    fn target_for_test(self) -> BlockId {
        match self {
            Merge::Selection { merge } | Merge::Loop { merge, .. } => merge,
        }
    }
}

mod runtime_tests {
    use super::*;
    use mimir_runtime_core::{
        Argument, BufferBackend, DeviceBackend, DeviceId, ExecutionResult, Launch,
    };
    use std::sync::{Arc, Mutex};

    struct Device {
        id: DeviceId,
        profile: TargetProfile,
        keys: Mutex<Vec<VariantKey>>,
    }

    struct Buffer {
        device: Arc<Device>,
        element: ScalarType,
        len: usize,
    }

    impl BufferBackend for Buffer {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn device(&self) -> Arc<dyn DeviceBackend> {
            self.device.clone()
        }

        fn element_type(&self) -> ScalarType {
            self.element
        }

        fn len(&self) -> usize {
            self.len
        }
    }

    impl DeviceBackend for Device {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn id(&self) -> DeviceId {
            self.id.clone()
        }

        fn name(&self) -> &str {
            "capability-test"
        }

        fn backend_name(&self) -> &'static str {
            "test"
        }

        fn target_profile(&self) -> TargetProfile {
            self.profile.clone()
        }

        fn buffer(
            self: Arc<Self>,
            element: ScalarType,
            values: &[u32],
        ) -> ExecutionResult<Arc<dyn BufferBackend>> {
            Ok(Arc::new(Buffer {
                device: self,
                element,
                len: values.len(),
            }))
        }

        fn read(&self, buffer: &dyn BufferBackend) -> ExecutionResult<Vec<u32>> {
            Ok(vec![0; buffer.len()])
        }

        unsafe fn launch(&self, launch: &Launch<'_>) -> ExecutionResult<()> {
            launch.validate_device(self)?;
            assert_ne!(
                launch.kernel().semantic_hash(),
                launch.execution_kernel().semantic_hash()
            );
            assert_eq!(
                launch.specialized().identity,
                launch.execution_kernel().semantic_hash()
            );
            launch
                .execution_kernel()
                .ir()
                .clone()
                .into_module()
                .validate()
                .unwrap();
            assert!(matches!(launch.arguments()[0], Argument::Buffer(_)));
            self.keys
                .lock()
                .unwrap()
                .push(launch.variant_key(b"same-target", b"same-options"));
            Ok(())
        }
    }

    fn device(features: &[CapabilityKind]) -> Arc<Device> {
        Arc::new(Device {
            id: DeviceId::new(),
            profile: TargetProfile::new(features.iter().copied()),
            keys: Mutex::new(vec![]),
        })
    }

    #[test]
    fn launch_uses_prepared_ir_keeps_source_identity_and_keys_target_facts() {
        let source = source(portable_available);

        let first = device(&[CapabilityKind::TileCopy]);
        let second = device(&[CapabilityKind::TileCopy, CapabilityKind::Tma]);

        for backend in [&first, &second] {
            let d = mimir::Device::from_backend(backend.clone());
            let buffer = d.buffer(ScalarType::U32, &[0]).unwrap();
            unsafe {
                d.launch(
                    &source,
                    &[],
                    [1; 3],
                    [1; 3],
                    &[mimir::Argument::Buffer(&buffer)],
                )
            }
            .unwrap();
        }

        assert_ne!(
            first.keys.lock().unwrap()[0],
            second.keys.lock().unwrap()[0]
        );

        let d = mimir::Device::from_backend(device(&[]));
        let error = unsafe { d.launch(&super::source(native_required), &[], [1; 3], [1; 3], &[]) }
            .unwrap_err();

        assert_eq!(error.kind, mimir::ExecutionErrorKind::Unsupported);
    }
}

#[test]
fn dead_constant_arithmetic_is_not_evaluated_and_witness_parameters_are_rejected() {
    let handle = source(choose);

    let mut module = handle.ir().module().clone();
    let header = &mut module.kernels[0].routine.header;

    header.derived_constants.push(DerivedConstant {
        id: ConstantId(1),
        op: ConstantOp::Div,
        lhs: ConstantOperand::Literal(1),
        rhs: ConstantOperand::Literal(0),
    });

    for v in &mut header.variables {
        if let Variable::Storage {
            space: AddressSpace::Workgroup,
            length,
            ..
        } = v
        {
            *length = ConstantOperand::Constant(ConstantId(1));
        }
    }

    let module = module.validate().unwrap();
    let pruned = module
        .specialize_for_target(0, &[0], &TargetProfile::default())
        .unwrap();

    pruned.clone().into_module().validate().unwrap();
    pruned.specialize_kernel(0, &[0]).unwrap();

    let mut module = handle.ir().module().clone();

    module.functions.push(DeviceFunction {
        id: FunctionId(0),
        returns: None,
        debug: DebugInfo::default(),
        routine: Routine {
            header: Header {
                parameters: vec![Parameter {
                    id: ParameterId(0),
                    ty: Type::Capability(CapabilityKind::Tma),
                }],
                ..Header::default()
            },
            body: Body {
                entry: BlockId(0),
                blocks: vec![Block {
                    id: BlockId(0),
                    arguments: vec![],
                    instructions: vec![],
                    merge: None,
                    terminator: Terminator::Return(None),
                }],
            },
        },
    });

    assert!(
        module
            .validate()
            .unwrap_err()
            .to_string()
            .contains("cannot be function parameters")
    );
}

#[test]
#[ignore = "requires a CUDA or Vulkan compute device"]
fn gpu_runtime_selects_effective_branches_and_reports_clean_unsupported_errors() {
    let runtime = Runtime::new().unwrap();
    let device = runtime
        .devices()
        .unwrap()
        .into_iter()
        .next()
        .expect("compute device");

    eprintln!(
        "capability specialization hardware: {} ({})",
        device.name(),
        device.backend_name()
    );

    let output = device.buffer_from_slice(&[0u32]).unwrap();

    for (hash, constant_values, expected) in [
        (choose, vec![0], 5),
        (portable_available, vec![], 42),
        (fold_conditions, vec![1], 8),
        (helpers::selected, vec![], 11),
    ] {
        let handle = runtime.kernel(hash).unwrap();
        for _ in 0..2 {
            unsafe {
                device.launch(
                    &handle,
                    &constant_values,
                    [1; 3],
                    [1; 3],
                    &[mimir::Argument::Buffer(&output)],
                )
            }
            .unwrap();
            assert_eq!(device.read_typed::<u32>(&output).unwrap(), [expected]);
        }
    }

    let loop_output = device.buffer_from_slice(&[0u32; 4]).unwrap();

    unsafe {
        device.launch(
            &runtime.kernel(loop_query).unwrap(),
            &[],
            [1; 3],
            [1; 3],
            &[mimir::Argument::Buffer(&loop_output)],
        )
    }
    .unwrap();

    assert_eq!(
        device.read_typed::<u32>(&loop_output).unwrap(),
        [9, 10, 11, 12]
    );

    let error = unsafe {
        device.launch(
            &runtime.kernel(native_required).unwrap(),
            &[],
            [1; 3],
            [1; 3],
            &[],
        )
    }
    .unwrap_err();

    assert_eq!(error.kind, mimir::ExecutionErrorKind::Unsupported);
    assert!(error.to_string().contains("WMMA emitter required"));
}

#[mimir_global]
fn loop_query(out: &mut [usize]) {
    for i in 0usize..4usize {
        match copy_engine.capability::<TileCopy>() {
            Capability::Capable(copy) => {
                copy.require();
                out[i] = i + 9usize;
            }
            Capability::Fallback => {
                out[i] = i + 1usize;
            }
        }
    }
}

#[mimir_global]
fn nested_query(out: &mut [usize]) {
    match copy_engine.capability::<TileCopy>() {
        Capability::Capable(copy) => match matrix_engine.capability::<Wmma>() {
            Capability::Capable(mma) => {
                copy.require();
                mma.require();
                out[0] = 9;
            }
            Capability::Fallback => {
                out[0] = 4;
            }
        },
        Capability::Fallback => {
            out[0] = 1;
        }
    }
}

#[test]
fn nested_queries_and_queries_inside_loops_preserve_structured_control_flow() {
    for features in [
        &[][..],
        &[CapabilityKind::TileCopy][..],
        &[CapabilityKind::TileCopy, CapabilityKind::Wmma][..],
    ] {
        prepared(nested_query, &[], features);
        prepared(loop_query, &[], features);
    }
}

#[test]
fn generic_callees_are_cloned_per_surviving_constant_tuple() {
    let source = source(helpers::selected);
    let mut module = source.ir().module().clone();

    let function = &mut module.functions[0];
    function.routine.header.constants = vec![ConstantId(0)];

    for b in &mut function.routine.body.blocks {
        if let Terminator::Return(Some(value)) = &mut b.terminator {
            *value = Operand::Constant(ConstantId(0));
        }
    }

    let r = &mut module.kernels[0].routine;
    let next = r
        .header
        .variables
        .iter()
        .filter_map(|v| {
            if let Variable::Value { id, .. } = v {
                Some(id.0)
            } else {
                None
            }
        })
        .max()
        .unwrap()
        + 1;

    for id in [next, next + 1] {
        r.header.variables.push(Variable::Value {
            id: ValueId(id),
            ty: Type::Scalar(ScalarType::U32),
        });
    }

    for b in &mut r.body.blocks {
        let mut original = None;

        for mut i in std::mem::take(&mut b.instructions) {
            if let Instruction::Call {
                result, constants, ..
            } = &mut i
            {
                *constants = vec![ConstantOperand::Literal(1)];
                original = *result;
                let mut second = i.clone();
                if let Instruction::Call {
                    result, constants, ..
                } = &mut second
                {
                    *result = Some(ValueId(next));
                    *constants = vec![ConstantOperand::Literal(2)];
                }
                b.instructions.push(i);
                b.instructions.push(second);
                b.instructions.push(Instruction::Value {
                    result: ValueId(next + 1),
                    op: ValueOp::Binary {
                        op: BinaryOp::Add,
                        lhs: Operand::Value(original.unwrap()),
                        rhs: Operand::Value(ValueId(next)),
                    },
                });
                continue;
            }

            if let Instruction::Store { value, .. } = &mut i {
                if original.is_some() {
                    *value = Operand::Value(ValueId(next + 1));
                }
            }
            b.instructions.push(i);
        }
    }

    let source = module.validate().unwrap();
    let module = source
        .specialize_for_target(0, &[], &TargetProfile::new([CapabilityKind::Wmma]))
        .unwrap();

    module.clone().into_module().validate().unwrap();
    assert_eq!(module.module().functions.len(), 2);

    assert!(
        module
            .module()
            .functions
            .iter()
            .all(|f| f.routine.header.constants.is_empty())
    );

    let results: std::collections::BTreeSet<_> = module
        .module()
        .functions
        .iter()
        .flat_map(|f| &f.routine.body.blocks)
        .filter_map(|b| {
            if let Terminator::Return(Some(Operand::Literal(Literal::U32(value)))) = b.terminator {
                Some(value)
            } else {
                None
            }
        })
        .collect();

    assert_eq!(results, [1, 2].into_iter().collect());

    let spec = module.specialize_kernel(0, &[]).unwrap();

    mimir_codegen_ptx::compile(&module, &spec).unwrap();
    mimir_codegen_spirv::compile(&module, &spec, [1; 3]).unwrap();
}

#[test]
fn generated_engine_queries_bind_all_builtin_witnesses() {
    // Each kernel goes through Rust checking and the GPU resolver. Inspect
    // unspecialized IR so target capabilities cannot hide a mapping error.
    macro_rules! check {
        ($engine:ident, $kind:ident) => {{
            #[mimir_global]
            fn query() {
                match $engine.capability::<$kind>() {
                    Capability::Capable(witness) => {
                        witness.require();
                    }
                    Capability::Fallback => {}
                }
            }

            let handle = source(query);
            let routine = &handle.ir().module().kernels[handle.index()].routine;
            assert!(routine.body.blocks.iter().any(|block| matches!(
                block.terminator,
                Terminator::SwitchCap { capability: CapabilityKind::$kind, .. }
            )));
            assert!(routine.body.blocks.iter().flat_map(|block| &block.instructions).any(
                |instruction| matches!(instruction, Instruction::RequireCapability {
                    capability: CapabilityKind::$kind, ..
                })
            ));
        }};
    }

    check!(copy_engine, TileCopy);
    check!(copy_engine, CpAsync);
    check!(copy_engine, Tma);
    check!(matrix_engine, Wmma);
    check!(matrix_engine, MmaSync);
    check!(matrix_engine, Wgmma);
    check!(matrix_engine, Tcgen05);
    check!(matrix_engine, CooperativeMatrix);
}
