//! Address calculation, memory access, and parameter encoding.

use super::*;

impl Emitter<'_> {
    pub(super) fn load(&mut self, ty: Ty, address: Address, result: Register) {
        self.push(Statement::Load {
            ty,
            address,
            result,
        });
    }

    pub(super) fn load_value(&mut self, ty: Ty, address: Address, register_type: Ty) -> Value {
        let result = self.temp(register_type);
        self.load(ty, address, result);
        result.into()
    }

    pub(super) fn store(&mut self, ty: Ty, address: Address, value: Value) {
        self.push(Statement::Store { ty, address, value });
    }

    pub(super) fn address_of_element(
        &mut self,
        base: Value,
        index: Value,
        element: ScalarType,
        space: Space,
    ) -> Address {
        let offset = self.calc(
            ptx::MUL_WIDE_U32,
            Ty::U64,
            [index, uint(element.storage_bytes() as u32)],
        );
        let generic = self.calc(
            ptx::arithmetic(Arithmetic::Add, Ty::U64),
            Ty::U64,
            [base, offset],
        );
        let address = self.temp(Ty::U64);
        self.push(Statement::ConvertAddress {
            result: address,
            address: generic,
            space,
            to_space: true,
        });
        Address::Memory {
            space,
            base: address,
            offset: 0,
        }
    }

    pub(super) fn address(&mut self, buffer: Operand, index: Operand) -> (Address, ScalarType) {
        let (base, ty) = self.operand(buffer);
        let Type::Buffer { element, space, .. } = ty else {
            unreachable!("validated buffer")
        };
        let (index, _) = self.operand(index);
        (
            self.address_of_element(base, index, element, ptx_space(space)),
            element,
        )
    }

    pub(super) fn encode_low(&mut self, value: Value, ty: ScalarType) -> Value {
        use ptx::*;
        if ty == ScalarType::F16 {
            return self.calc(
                convert(Rounding::Nearest, Ty::F16, Ty::F32),
                Ty::B16,
                [value],
            );
        }
        let bits = self.calc(mov(Ty::B32), Ty::B32, [value]);
        let top = self.calc(SHR_U32, Ty::U32, [bits, uint(16)]);
        let odd = self.calc(AND_B32, Ty::B32, [top, uint(1)]);
        let bias = self.calc(
            arithmetic(Arithmetic::Add, Ty::U32),
            Ty::U32,
            [odd, uint(32767)],
        );
        let rounded = self.calc(arithmetic(Arithmetic::Add, Ty::U32), Ty::U32, [bits, bias]);
        let rounded = self.calc(SHR_U32, Ty::U32, [rounded, uint(16)]);
        let magnitude = self.calc(AND_B32, Ty::B32, [bits, uint(2147483647)]);
        let nan = self.calc(
            compare(Comparison::Gt, Ty::U32),
            Ty::Pred,
            [magnitude, uint(2139095040)],
        );
        let quiet = self.calc(OR_B32, Ty::B32, [top, uint(64)]);
        let result = self.calc(select(Ty::U32), Ty::U32, [quiet, rounded, nan]);
        self.calc(convert(Rounding::None, Ty::U16, Ty::U32), Ty::B16, [result])
    }

    pub(super) fn decode_low(&mut self, value: Value, ty: ScalarType) -> Value {
        use ptx::*;
        if ty == ScalarType::F16 {
            return self.calc(convert(Rounding::None, Ty::F32, Ty::F16), Ty::F32, [value]);
        }
        let raw = self.calc(convert(Rounding::None, Ty::U32, Ty::U16), Ty::U32, [value]);
        let bits = self.calc(SHL_B32, Ty::B32, [raw, uint(16)]);
        self.calc(mov(Ty::B32), Ty::F32, [bits])
    }

    pub(super) fn load_parameter(&mut self, dest: Register, parameter: Parameter, ty: Type) {
        let address = Address::Parameter(parameter);
        match ty {
            Type::Scalar(t) if t.is_low_precision() => {
                let raw = self.load_value(Ty::U16, address, Ty::B16);
                let decoded = self.decode_low(raw, t);
                self.emit(ptx::mov(Ty::F32), dest, [decoded]);
            }
            Type::Scalar(ScalarType::Bool) => {
                let raw = self.load_value(Ty::U32, address, Ty::U32);
                self.emit(ptx::compare(Comparison::Ne, Ty::U32), dest, [raw, uint(0)]);
            }
            _ => self.load(abi_type(ty), address, dest),
        }
    }

    pub(super) fn store_parameter(&mut self, parameter: Parameter, value: Operand) -> Ty {
        let (mut source, ty) = self.operand(value);
        if let Type::Scalar(t) = ty {
            if t.is_low_precision() {
                let encoded = self.encode_low(source, t);
                source = self.calc(
                    ptx::convert(Rounding::None, Ty::U32, Ty::U16),
                    Ty::U32,
                    [encoded],
                );
            } else if t == ScalarType::Bool {
                source = self.calc(ptx::select(Ty::U32), Ty::U32, [uint(1), uint(0), source]);
            }
        }
        let ty = abi_type(ty);
        self.store(ty, Address::Parameter(parameter), source);
        ty
    }
}
