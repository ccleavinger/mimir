use super::*;

pub(super) struct Compiler {
    pub(super) b: Builder,
    pub(super) scalar: BTreeMap<u8, u32>,
    pub(super) params: BTreeMap<ParameterId, (u32, Type)>,
    pub(super) values: BTreeMap<ValueId, (u32, Type)>,
    pub(super) storage: BTreeMap<StorageId, (u32, Type)>,
    pub(super) constants: BTreeMap<ConstantId, u32>,
    pub(super) labels: BTreeMap<BlockId, u32>,
    pub(super) builtins: BTreeMap<u8, u32>,
    pub(super) workgroup: [u32; 3],
    pub(super) ext: u32,
    pub(super) options: CompileOptions,
    pub(super) matrices: coop_matrix::NativePlan,
    pub(super) matrix_types: Vec<(coop_matrix::MatrixValue, u32)>,
}

pub(super) fn key(t: ScalarType) -> u8 {
    match t {
        ScalarType::Bool => 0,
        ScalarType::I32 => 1,
        ScalarType::U32 => 2,
        ScalarType::F32 | ScalarType::F16 | ScalarType::BF16 => 3,
    }
}

pub(super) fn storage_class(s: AddressSpace) -> StorageClass {
    match s {
        AddressSpace::Global => StorageClass::StorageBuffer,
        AddressSpace::Local => StorageClass::Function,
        AddressSpace::Workgroup => StorageClass::Workgroup,
    }
}

impl Compiler {
    pub(super) fn ty(&self, t: ScalarType) -> u32 {
        self.scalar[&key(t)]
    }

    pub(super) fn literal(&mut self, l: Literal) -> u32 {
        match l {
            Literal::Bool(true) => self.b.constant_true(self.ty(ScalarType::Bool)),
            Literal::Bool(false) => self.b.constant_false(self.ty(ScalarType::Bool)),
            Literal::I32(v) => self.b.constant_bit32(self.ty(ScalarType::I32), v as u32),
            Literal::U32(v) => self.b.constant_bit32(self.ty(ScalarType::U32), v),
            Literal::F32(v) => self.b.constant_bit32(self.ty(ScalarType::F32), v),
            Literal::F16(v) => self.literal(Literal::f32(mimir_ir::float::f16_to_f32(v))),
            Literal::BF16(v) => self.literal(Literal::f32(mimir_ir::float::bf16_to_f32(v))),
        }
    }

    pub(super) fn operand(&mut self, o: Operand) -> (u32, Type) {
        match o {
            Operand::Parameter(i) => self.params[&i],
            Operand::Value(i) => self.values[&i],
            Operand::Storage(i) => self.storage[&i],
            Operand::Constant(i) => {
                let v = self.constants[&i];
                (self.literal(Literal::U32(v)), Type::Scalar(ScalarType::U32))
            }
            Operand::Literal(l) => (self.literal(l), Type::Scalar(l.ty())),
        }
    }
}

pub(super) fn emit(
    module: &ValidatedModule,
    specialized: &SpecializedKernel,
    workgroup: [u32; 3],
    options: CompileOptions,
    matrices: coop_matrix::NativePlan,
) -> Result<Vec<u32>> {
    if workgroup.contains(&0) {
        return Err(CompileError("workgroup dimensions must be positive".into()));
    }

    let kernel = module
        .module()
        .kernels
        .get(specialized.kernel_index)
        .ok_or_else(|| CompileError("kernel index out of range".into()))?;

    if module
        .kernel_hash(specialized.kernel_index)
        .map_err(|e| CompileError(e.to_string()))?
        != specialized.identity
    {
        return Err(CompileError(
            "specialization belongs to another kernel".into(),
        ));
    }

    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    if matrices.tiles.is_empty() {
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    } else {
        b.extension("SPV_KHR_cooperative_matrix");
        b.capability(Capability::CooperativeMatrixKHR);
        b.extension("SPV_KHR_vulkan_memory_model");
        b.capability(Capability::VulkanMemoryModel);
        if matrices
            .tiles
            .values()
            .any(|v| v.element == ScalarType::BF16)
        {
            b.capability(Capability::BFloat16CooperativeMatrixKHR);
        }
        b.memory_model(AddressingModel::Logical, MemoryModel::Vulkan);
    }

    let ext = b.ext_inst_import("GLSL.std.450");

    let mut scalar = BTreeMap::new();
    scalar.insert(0, b.type_bool());
    scalar.insert(1, b.type_int(32, 1));
    scalar.insert(2, b.type_int(32, 0));
    scalar.insert(3, b.type_float(32, None));

    let mut c = Compiler {
        b,
        scalar,
        params: BTreeMap::new(),
        values: BTreeMap::new(),
        storage: BTreeMap::new(),
        constants: specialized.kernel.constants.clone(),
        labels: BTreeMap::new(),
        builtins: BTreeMap::new(),
        workgroup,
        ext,
        options,
        matrices,
        matrix_types: vec![],
    };

    let interface = interface::declare(&mut c, kernel)?;

    let function = cfg::emit(&mut c, kernel, specialized, &interface)?;
    c.float_controls(function);

    Ok(c.b.module().assemble())
}
