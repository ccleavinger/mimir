//! Native narrow storage and format operations, selected from enabled features.
use super::*;

impl Compiler {
    fn capability_once(&mut self, key: u8, capability: Capability) {
        if self.scalar.insert(key, 0).is_none() {
            self.b.capability(capability);
        }
    }

    pub(super) fn narrow_float(&mut self, t: ScalarType) -> u32 {
        let key = if t == ScalarType::F16 { 4 } else { 5 };

        if let Some(id) = self.scalar.get(&key) {
            return *id;
        }

        let encoding = if t == ScalarType::F16 {
            self.b.capability(Capability::Float16);
            None
        } else {
            self.b.extension("SPV_KHR_bfloat16");
            self.b.capability(Capability::BFloat16TypeKHR);
            Some(FPEncoding::BFloat16KHR)
        };

        let id = self.b.type_float(16, encoding);
        self.scalar.insert(key, id);

        id
    }
    pub(super) fn memory_type(&mut self, t: ScalarType, space: AddressSpace) -> u32 {
        let support = self.options.low_precision;

        if support.native_storage(t, space) {
            if space == AddressSpace::Global {
                self.capability_once(8, Capability::StorageBuffer16BitAccess);
            }
            if support.native_format(t) {
                return self.narrow_float(t);
            }
            if space != AddressSpace::Global {
                self.capability_once(7, Capability::Int16);
            }
            if let Some(id) = self.scalar.get(&6) {
                return *id;
            }

            let id = self.b.type_int(16, 0);
            self.scalar.insert(6, id);

            return id;
        }

        self.ty(if t == ScalarType::Bool || t.is_low_precision() {
            ScalarType::U32
        } else {
            t
        })
    }
    pub(super) fn physical_length(&self, t: ScalarType, space: AddressSpace, length: u32) -> u32 {
        if t.is_low_precision() && !self.options.low_precision.native_storage(t, space) {
            length.div_ceil(2)
        } else {
            length
        }
    }

    fn narrow_value(&mut self, value: u32, t: ScalarType) -> Result<u32> {
        let ty = self.narrow_float(t);
        let value = build(self.b.f_convert(ty, None, value))?;

        // F16 rounding is controlled by the entry point. BF16 stores receive
        // already-rounded logical values, so either native rounding mode is exact.
        Ok(value)
    }

    pub(super) fn native_encode_bits(&mut self, value: u32, t: ScalarType) -> Result<u32> {
        let value = self.narrow_value(value, t)?;
        let ty = self.narrow_float(t);
        let zero = self.b.constant_bit32(ty, 0);
        let vector = self.b.type_vector(ty, 2);
        let pair = build(self.b.composite_construct(vector, None, [value, zero]))?;

        build(self.b.bitcast(self.ty(ScalarType::U32), None, pair))
    }

    pub(super) fn native_decode_bits(&mut self, value: u32, t: ScalarType) -> Result<u32> {
        let ty = self.narrow_float(t);
        let vector = self.b.type_vector(ty, 2);
        let pair = build(self.b.bitcast(vector, None, value))?;
        let value = build(self.b.composite_extract(ty, None, pair, [0]))?;

        build(self.b.f_convert(self.ty(ScalarType::F32), None, value))
    }

    pub(super) fn native_load(
        &mut self,
        ptr: u32,
        t: ScalarType,
        space: AddressSpace,
    ) -> Result<u32> {
        let memory_type = self.memory_type(t, space);
        let loaded = build(
            self.b
                .load(memory_type, None, ptr, self.memory_access(space), []),
        )?;

        if self.options.low_precision.native_format(t) {
            build(self.b.f_convert(self.ty(ScalarType::F32), None, loaded))
        } else {
            let raw = build(self.b.u_convert(self.ty(ScalarType::U32), None, loaded))?;
            self.decode_low(raw, t)
        }
    }

    pub(super) fn native_store(
        &mut self,
        ptr: u32,
        value: u32,
        t: ScalarType,
        space: AddressSpace,
    ) -> Result<()> {
        let stored = if self.options.low_precision.native_format(t) {
            self.narrow_value(value, t)?
        } else {
            let raw = self.encode_low(value, t)?;
            let ty = self.memory_type(t, space);
            build(self.b.u_convert(ty, None, raw))?
        };

        build(self.b.store(ptr, stored, self.memory_access(space), []))
    }

    pub(super) fn native_neg(&mut self, dest: u32, value: u32) -> Result<()> {
        let value = self.narrow_value(value, ScalarType::F16)?;
        let ty = self.narrow_float(ScalarType::F16);
        let value = build(self.b.f_negate(ty, None, value))?;

        build(
            self.b
                .f_convert(self.ty(ScalarType::F32), Some(dest), value),
        )?;
        Ok(())
    }

    pub(super) fn native_integer_cast(
        &mut self,
        dest: u32,
        value: u32,
        from: ScalarType,
    ) -> Result<()> {
        let ty = self.narrow_float(ScalarType::F16);
        let value = if from == ScalarType::I32 {
            build(self.b.convert_s_to_f(ty, None, value))?
        } else {
            build(self.b.convert_u_to_f(ty, None, value))?
        };

        build(
            self.b
                .f_convert(self.ty(ScalarType::F32), Some(dest), value),
        )?;

        Ok(())
    }

    pub(super) fn native_binary(&mut self, dest: u32, op: BinaryOp, a: u32, b: u32) -> Result<()> {
        let a = self.narrow_value(a, ScalarType::F16)?;
        let b = self.narrow_value(b, ScalarType::F16)?;
        let ty = self.narrow_float(ScalarType::F16);
        let result = match op {
            BinaryOp::Add => build(self.b.f_add(ty, None, a, b))?,
            BinaryOp::Sub => build(self.b.f_sub(ty, None, a, b))?,
            BinaryOp::Mul => build(self.b.f_mul(ty, None, a, b))?,
            _ => unreachable!("native operation eligibility"),
        };
        self.b.decorate(result, Decoration::NoContraction, []);

        build(
            self.b
                .f_convert(self.ty(ScalarType::F32), Some(dest), result),
        )?;

        Ok(())
    }

    pub(super) fn native_intrinsic(
        &mut self,
        dest: u32,
        t: ScalarType,
        op: &ValueOp,
    ) -> Result<bool> {
        if t != ScalarType::F16 || !self.options.low_precision.native_f16 {
            return Ok(false);
        }

        let (code, args) = match op {
            ValueOp::BinaryIntrinsic {
                op: BinaryIntrinsic::Min,
                args,
            } => (GlslStd450Op::FMin, args.as_slice()),
            ValueOp::BinaryIntrinsic {
                op: BinaryIntrinsic::Max,
                args,
            } => (GlslStd450Op::FMax, args.as_slice()),
            ValueOp::TernaryIntrinsic {
                op: TernaryIntrinsic::Clamp,
                args,
            } => (GlslStd450Op::FClamp, args.as_slice()),
            _ => return Ok(false),
        };

        let mut operands = Vec::new();
        for arg in args {
            let value = self.operand(*arg).0;
            operands.push(rspirv::dr::Operand::IdRef(self.narrow_value(value, t)?));
        }

        let ty = self.narrow_float(t);
        let value = build(self.b.ext_inst(ty, None, self.ext, code as u32, operands))?;

        build(
            self.b
                .f_convert(self.ty(ScalarType::F32), Some(dest), value),
        )?;

        Ok(true)
    }

    pub(super) fn float_controls(&mut self, function: u32) {
        if !self.scalar.contains_key(&4) || !self.options.low_precision.native_f16 {
            return;
        }
        self.b.extension("SPV_KHR_float_controls");

        for (capability, mode) in [
            (Capability::RoundingModeRTE, ExecutionMode::RoundingModeRTE),
            (Capability::DenormPreserve, ExecutionMode::DenormPreserve),
            (
                Capability::SignedZeroInfNanPreserve,
                ExecutionMode::SignedZeroInfNanPreserve,
            ),
        ] {
            self.b.capability(capability);
            self.b.execution_mode(function, mode, [16]);
        }

        if self.options.preserve_denorm32 {
            self.b
                .execution_mode(function, ExecutionMode::DenormPreserve, [32]);
        }

        if self.options.rounding_rte32 {
            self.b
                .execution_mode(function, ExecutionMode::RoundingModeRTE, [32]);
        }
    }
}
