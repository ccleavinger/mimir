//! Bit-preserving element transport, including mixed native/packed 16-bit storage.

use super::*;

impl Compiler {
    pub(super) fn packed_store_bits(
        &mut self,
        ptr: u32,
        raw: u32,
        shift: u32,
        space: AddressSpace,
    ) -> Result<()> {
        let u = self.ty(ScalarType::U32);
        let mask = self.literal(Literal::U32(65535));
        let raw = build(self.b.bitwise_and(u, None, raw, mask))?;
        let payload = build(self.b.shift_left_logical(u, None, raw, shift))?;
        let mask = build(self.b.shift_left_logical(u, None, mask, shift))?;
        let keep = build(self.b.not(u, None, mask))?;

        if space == AddressSpace::Local {
            let old = self.word_load(ptr, space)?;
            let old = build(self.b.bitwise_and(u, None, old, keep))?;
            let new = build(self.b.bitwise_or(u, None, old, payload))?;
            build(self.b.store(ptr, new, None, []))?;
        } else {
            let scope = self.literal(Literal::U32(self.atomic_scope(space) as u32));
            let relaxed = self.literal(Literal::U32(0));

            // Adjacent halfwords may have different writers. Every access to a
            // packed backing word follows the existing atomic transport protocol.
            build(self.b.atomic_and(u, None, ptr, scope, relaxed, keep))?;
            build(self.b.atomic_or(u, None, ptr, scope, relaxed, payload))?;
        }

        Ok(())
    }

    pub(super) fn copy_element(
        &mut self,
        source: Operand,
        source_index: Operand,
        destination: Operand,
        destination_index: Operand,
    ) -> Result<()> {
        let (src, t, src_shift, src_space) = self.pointer(source, source_index)?;
        let (dst, _, dst_shift, dst_space) = self.pointer(destination, destination_index)?;
        let src_native = self.options.low_precision.native_storage(t, src_space);
        let dst_native = self.options.low_precision.native_storage(t, dst_space);

        if !t.is_low_precision() || (src_native && dst_native) {
            if !self.matrices.tiles.is_empty() {
                let ty = self.memory_type(t, src_space);
                let value = build(
                    self.b
                        .load(ty, None, src, self.memory_access(src_space), []),
                )?;
                return build(self.b.store(dst, value, self.memory_access(dst_space), []));
            }
            return build(self.b.copy_memory(dst, src, None, None, []));
        }

        let u = self.ty(ScalarType::U32);

        let raw = if src_native {
            let ty = self.memory_type(t, src_space);

            let value = build(
                self.b
                    .load(ty, None, src, self.memory_access(src_space), []),
            )?;

            if self.options.low_precision.native_format(t) {
                // Pack without widening the floating point value, so signaling
                // NaNs and all other 16-bit encodings retain their storage bits.
                let zero = self.b.constant_bit32(ty, 0);
                let vector = self.b.type_vector(ty, 2);
                let pair = build(self.b.composite_construct(vector, None, [value, zero]))?;
                build(self.b.bitcast(u, None, pair))?
            } else {
                build(self.b.u_convert(u, None, value))?
            }
        } else {
            let word = self.word_load(src, src_space)?;
            let shifted = build(self.b.shift_right_logical(u, None, word, src_shift))?;
            let mask = self.literal(Literal::U32(65535));

            build(self.b.bitwise_and(u, None, shifted, mask))?
        };

        if dst_native {
            let ty = self.memory_type(t, dst_space);

            let value = if self.options.low_precision.native_format(t) {
                let vector = self.b.type_vector(ty, 2);
                let pair = build(self.b.bitcast(vector, None, raw))?;
                build(self.b.composite_extract(ty, None, pair, [0]))?
            } else {
                build(self.b.u_convert(ty, None, raw))?
            };

            build(self.b.store(dst, value, self.memory_access(dst_space), []))
        } else {
            self.packed_store_bits(dst, raw, dst_shift, dst_space)
        }
    }

    pub(super) fn pointer(
        &mut self,
        buffer: Operand,
        index: Operand,
    ) -> Result<(u32, ScalarType, u32, AddressSpace)> {
        let (buffer, ty) = self.operand(buffer);
        let (mut index, _) = self.operand(index);

        let Type::Buffer { element, space, .. } = ty else {
            return Err(CompileError("expected buffer".into()));
        };

        let mut shift = self.literal(Literal::U32(0));
        if element.is_low_precision() && !self.options.low_precision.native_storage(element, space)
        {
            let one = self.literal(Literal::U32(1));
            let four = self.literal(Literal::U32(4));

            let low = build(
                self.b
                    .bitwise_and(self.ty(ScalarType::U32), None, index, one),
            )?;

            shift = build(
                self.b
                    .shift_left_logical(self.ty(ScalarType::U32), None, low, four),
            )?;

            index = build(
                self.b
                    .shift_right_logical(self.ty(ScalarType::U32), None, index, one),
            )?;
        }

        let memory_type = self.memory_type(element, space);

        let ptr = self.b.type_pointer(None, storage_class(space), memory_type);

        let indices = if space == AddressSpace::Global {
            vec![self.literal(Literal::U32(0)), index]
        } else {
            vec![index]
        };

        Ok((
            build(self.b.access_chain(ptr, None, buffer, indices))?,
            element,
            shift,
            space,
        ))
    }

    pub(super) fn word_load(&mut self, ptr: u32, space: AddressSpace) -> Result<u32> {
        let u = self.ty(ScalarType::U32);

        if space == AddressSpace::Local {
            return build(self.b.load(u, None, ptr, None, []));
        }

        let scope = self.literal(Literal::U32(self.atomic_scope(space) as u32));
        let relaxed = self.literal(Literal::U32(0));

        build(self.b.atomic_load(u, None, ptr, scope, relaxed))
    }

    pub(super) fn memory_access(&self, space: AddressSpace) -> Option<MemoryAccess> {
        (!self.matrices.tiles.is_empty() && space != AddressSpace::Local)
            .then_some(MemoryAccess::NON_PRIVATE_POINTER)
    }

    pub(super) fn atomic_scope(&self, space: AddressSpace) -> Scope {
        if space != AddressSpace::Global {
            Scope::Workgroup
        } else if self.matrices.tiles.is_empty() {
            Scope::Device
        } else {
            Scope::QueueFamily
        }
    }

    pub(super) fn load(
        &mut self,
        id: u32,
        result_type: u32,
        buffer: Operand,
        index: Operand,
    ) -> Result<()> {
        let (ptr, element, shift, space) = self.pointer(buffer, index)?;

        if self.options.low_precision.native_storage(element, space) {
            let value = self.native_load(ptr, element, space)?;
            build(self.b.copy_object(result_type, Some(id), value))?;
        } else if element.is_low_precision() {
            let word = self.word_load(ptr, space)?;
            let shifted =
                build(
                    self.b
                        .shift_right_logical(self.ty(ScalarType::U32), None, word, shift),
                )?;
            let mask = self.literal(Literal::U32(65535));
            let raw = build(
                self.b
                    .bitwise_and(self.ty(ScalarType::U32), None, shifted, mask),
            )?;
            let decoded = self.decode_low(raw, element)?;
            build(self.b.copy_object(result_type, Some(id), decoded))?;
        } else if element == ScalarType::Bool {
            let loaded = build(self.b.load(
                self.ty(ScalarType::U32),
                None,
                ptr,
                self.memory_access(space),
                [],
            ))?;
            let zero = self.literal(Literal::U32(0));
            build(self.b.i_not_equal(result_type, Some(id), loaded, zero))?;
        } else {
            build(
                self.b
                    .load(result_type, Some(id), ptr, self.memory_access(space), []),
            )?;
        }

        Ok(())
    }

    pub(super) fn store(&mut self, buffer: Operand, index: Operand, value: Operand) -> Result<()> {
        let (ptr, element, shift, space) = self.pointer(buffer, index)?;
        let (mut value, _) = self.operand(value);

        if self.options.low_precision.native_storage(element, space) {
            self.native_store(ptr, value, element, space)?;
        } else if element.is_low_precision() {
            let raw = self.encode_low(value, element)?;

            self.packed_store_bits(ptr, raw, shift, space)?;
        } else {
            if element == ScalarType::Bool {
                let one = self.literal(Literal::U32(1));
                let zero = self.literal(Literal::U32(0));

                value = build(
                    self.b
                        .select(self.ty(ScalarType::U32), None, value, one, zero),
                )?;
            }

            build(self.b.store(ptr, value, self.memory_access(space), []))?;
        }

        Ok(())
    }

    pub(super) fn barrier(&mut self) -> Result<()> {
        let scope = self.literal(Literal::U32(Scope::Workgroup as u32));
        let mut flags = MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY;

        if !self.matrices.tiles.is_empty() {
            flags |= MemorySemantics::MAKE_AVAILABLE | MemorySemantics::MAKE_VISIBLE;
        }

        let semantics = self.literal(Literal::U32(flags.bits()));

        build(self.b.control_barrier(scope, scope, semantics))?;
        Ok(())
    }
}
