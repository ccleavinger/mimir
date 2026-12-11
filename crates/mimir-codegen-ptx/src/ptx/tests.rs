use super::*;

fn register(ty: Ty, id: usize) -> Register {
    Register {
        id: RegisterId::Temporary(id),
        ty,
    }
}

#[test]
fn rejects_operand_classes_before_serialization() {
    let mut out = String::new();
    let float_register = register(Ty::F32, 0);
    let int_register = register(Ty::U32, 1);
    assert!(
        SHR_U32
            .instruction(int_register, [float_register.into(), uint(1)])
            .render(&mut out, Target::Baseline)
            .is_err()
    );
    assert!(
        Statement::ReadSpecial(float_register, Special::Lane)
            .render(&mut out, Target::Baseline)
            .is_err()
    );
    let address = Address::Memory {
        space: Space::Global,
        base: float_register,
        offset: 0,
    };
    assert!(
        Statement::Load {
            ty: Ty::U32,
            result: int_register,
            address
        }
        .render(&mut out, Target::Baseline)
        .is_err()
    );
    assert!(out.is_empty());
}

#[test]
fn mma_requires_ampere_and_packed_inputs() {
    let mut out = String::new();
    let mut a = std::array::from_fn(|i| register(Ty::B32, i));
    let b = std::array::from_fn(|i| register(Ty::B32, i + 4));
    let c = std::array::from_fn(|i| register(Ty::F32, i + 6));
    let mma = Statement::MmaM16N8K16 {
        input: MatrixInput16::F16,
        result: c,
        a,
        b,
        c,
    };
    assert!(mma.render(&mut out, Target::Baseline).is_err());
    a[0].ty = Ty::F32;
    let invalid = Statement::MmaM16N8K16 {
        input: MatrixInput16::F16,
        result: c,
        a,
        b,
        c,
    };
    assert!(invalid.render(&mut out, Target::Ampere).is_err());
    assert!(out.is_empty());
    mma.render(&mut out, Target::Ampere).unwrap();
    assert_eq!(
        out,
        "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%t6, %t7, %t8, %t9}, {%t0, %t1, %t2, %t3}, {%t4, %t5}, {%t6, %t7, %t8, %t9};\n"
    );
}
