use std::collections::BTreeSet;

use super::*;

pub(super) struct KernelInterface {
    pub(super) variables: Vec<u32>,
    pub(super) scalar_parameters: Vec<(ParameterId, ScalarType)>,
    pub(super) push: Option<u32>,
}

pub(super) fn declare(
    c: &mut Compiler,
    kernel: &mimir_ir::flat::Kernel,
) -> Result<KernelInterface> {
    if kernel
        .routine
        .body
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .any(|i| {
            matches!(
                i,
                Instruction::Value {
                    op: ValueOp::SubgroupShuffle { .. },
                    ..
                }
            )
        })
    {
        c.b.capability(Capability::GroupNonUniform);
        c.b.capability(Capability::GroupNonUniformShuffle);
    }

    let mut interface = [
        (0, BuiltIn::GlobalInvocationId),
        (1, BuiltIn::WorkgroupId),
        (2, BuiltIn::LocalInvocationId),
    ]
    .map(|(k, builtin)| {
        let v = c.b.type_vector(c.ty(ScalarType::U32), 3);
        let ptr = c.b.type_pointer(None, StorageClass::Input, v);
        let var = c.b.variable(ptr, None, StorageClass::Input, None);

        c.b.decorate(
            var,
            Decoration::BuiltIn,
            [rspirv::dr::Operand::BuiltIn(builtin)],
        );
        c.builtins.insert(k, var);
        var
    })
    .to_vec();

    if kernel
        .routine
        .body
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .any(|i| {
            matches!(
                i,
                Instruction::Value {
                    op: ValueOp::Builtin {
                        builtin: Builtin::SubgroupLocalId,
                        ..
                    },
                    ..
                }
            )
        })
    {
        c.b.capability(Capability::GroupNonUniform);

        let t = c.ty(ScalarType::U32);
        let ptr = c.b.type_pointer(None, StorageClass::Input, t);
        let var = c.b.variable(ptr, None, StorageClass::Input, None);

        c.b.decorate(
            var,
            Decoration::BuiltIn,
            [rspirv::dr::Operand::BuiltIn(
                BuiltIn::SubgroupLocalInvocationId,
            )],
        );

        c.builtins.insert(4, var);
        interface.push(var);
    }

    let mut scalar_params = vec![];
    let mut binding = 0;
    let mut decorated_buffers = BTreeSet::new();

    for p in &kernel.routine.header.parameters {
        match p.ty {
            Type::Buffer {
                element,
                space: AddressSpace::Global,
                ..
            } => {
                let memory_type = c.memory_type(element, AddressSpace::Global);
                let array = c.b.type_runtime_array(memory_type);
                let stride = if c
                    .options
                    .low_precision
                    .native_storage(element, AddressSpace::Global)
                {
                    2
                } else {
                    4
                };

                if decorated_buffers.insert(array) {
                    c.b.decorate(
                        array,
                        Decoration::ArrayStride,
                        [rspirv::dr::Operand::LiteralBit32(stride)],
                    );
                }

                let structure = c.b.type_struct([array]);
                if decorated_buffers.insert(structure) {
                    c.b.decorate(structure, Decoration::Block, []);
                    c.b.member_decorate(
                        structure,
                        0,
                        Decoration::Offset,
                        [rspirv::dr::Operand::LiteralBit32(0)],
                    );
                }

                let ptr =
                    c.b.type_pointer(None, StorageClass::StorageBuffer, structure);
                let var = c.b.variable(ptr, None, StorageClass::StorageBuffer, None);

                c.b.decorate(
                    var,
                    Decoration::DescriptorSet,
                    [rspirv::dr::Operand::LiteralBit32(0)],
                );
                c.b.decorate(
                    var,
                    Decoration::Binding,
                    [rspirv::dr::Operand::LiteralBit32(binding)],
                );
                binding += 1;

                c.params.insert(p.id, (var, p.ty));
            }
            Type::Scalar(t) => scalar_params.push((p.id, t)),
            _ => return Err(CompileError("kernel buffer must be global".into())),
        }
    }

    let push = if scalar_params.is_empty() {
        None
    } else {
        let types = scalar_params
            .iter()
            .map(|(_, t)| {
                c.ty(if *t == ScalarType::Bool || t.is_low_precision() {
                    ScalarType::U32
                } else {
                    *t
                })
            })
            .collect::<Vec<_>>();
        let structure = c.b.type_struct(types);
        c.b.decorate(structure, Decoration::Block, []);
        for i in 0..scalar_params.len() {
            c.b.member_decorate(
                structure,
                i as u32,
                Decoration::Offset,
                [rspirv::dr::Operand::LiteralBit32(i as u32 * 4)],
            );
        }

        let ptr =
            c.b.type_pointer(None, StorageClass::PushConstant, structure);

        Some(c.b.variable(ptr, None, StorageClass::PushConstant, None))
    };

    Ok(KernelInterface {
        variables: interface,
        scalar_parameters: scalar_params,
        push,
    })
}
