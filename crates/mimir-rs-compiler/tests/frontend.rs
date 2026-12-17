use mimir_rs_compiler::frontend::{compile_module, parse_kernel};
fn function(source: &str) -> syn::ItemFn {
    syn::parse_str(source).unwrap()
}
#[test]
fn rejects_recursive_and_mistyped_device_calls() {
    let f = function("fn recursive(x:usize)->usize { return recursive(x); }");
    assert!(
        compile_module(&[(f, false)])
            .unwrap_err()
            .to_string()
            .contains("recursive")
    );
    let f = function("fn helper(x:usize)->usize { return x; }");
    let k = function("fn kernel(out:&mut [usize]) { out[0]=helper(true); }");
    assert!(
        compile_module(&[(f, false), (k, true)])
            .unwrap_err()
            .to_string()
            .contains("type mismatch")
    );
}
#[test]
fn preserves_source_ranges_and_lexical_scope() {
    let ast = parse_kernel(&function("fn example(x:usize){ let y:usize=x+1; } ")).unwrap();
    assert!(ast.parameters[0].span.end > ast.parameters[0].span.start);
    assert!(ast.body[0].span.end > ast.body[0].span.start);
}

fn source(source: &str) -> syn::Result<mimir_ast::MimirKernelAst> {
    let function: syn::Result<mimir_rs_compiler::SourceFunction> = syn::parse_str(source);
    mimir_rs_compiler::frontend::parse_kernel_source(&function?)
}
#[test]
fn source_grammar_preserves_precedence() {
    use mimir_ast::*;
    let ast = source("fn example(){let x:i32=1+2*3-4/2;let b:bool=1<2 && !false || false;}")
        .unwrap()
        .validate()
        .unwrap();
    let MimirKernelStmt::Let { value, .. } = &ast.ast().body[0].stmt else {
        panic!()
    };
    let MimirExpr::BinOp(root) = &value.expr else {
        panic!()
    };
    assert_eq!(root.op, MimirBinOp::Sub);
    let MimirExpr::BinOp(left) = &root.lhs.expr else {
        panic!()
    };
    assert_eq!(left.op, MimirBinOp::Add);
    let MimirExpr::BinOp(product) = &left.rhs.expr else {
        panic!()
    };
    assert_eq!(product.op, MimirBinOp::Mul);
    let MimirExpr::BinOp(right) = &root.rhs.expr else {
        panic!()
    };
    assert_eq!(right.op, MimirBinOp::Div);
    let MimirKernelStmt::Let { value, .. } = &ast.ast().body[1].stmt else {
        panic!()
    };
    let MimirExpr::BinOp(or) = &value.expr else {
        panic!()
    };
    assert_eq!(or.op, MimirBinOp::Or);
    let MimirExpr::BinOp(and) = &or.lhs.expr else {
        panic!()
    };
    assert_eq!(and.op, MimirBinOp::And);
}
#[test]
fn source_body_errors_come_from_chumsky_and_have_source_spans() {
    let error = source("fn broken(){let x:usize=;}").unwrap_err();
    assert!(error.to_string().contains("invalid GPU syntax"));
    assert!(error.span().byte_range().start > 0);
    assert!(source("fn broken(){let x:usize=1 let y:usize=2;}").is_err());
}
#[test]
fn source_resolution_preserves_scopes_and_reports_unknown_names() {
    assert!(
        source("fn bad(){{let x:usize=1;}let y:usize=x;}")
            .unwrap_err()
            .to_string()
            .contains("unknown local")
    );
    source("fn ok(x:i32){let y:i32=1;if x<0 {let y:i32=2;}else if x<2 {let y:i32=3;}let z:i32=y;}")
        .unwrap()
        .validate()
        .unwrap();
}
#[test]
fn final_assignment_without_semicolon_and_shared_step_ranges_still_work() {
    source("fn example<const N:usize>(out:&mut [usize]){#[shared] let mut scratch=[0usize;N];for i in (0usize..N).step_by(1usize){scratch[i]=i;}out[0usize]=scratch[0usize]}").unwrap().validate().unwrap().to_ir().unwrap().validate().unwrap();
}
#[test]
fn raw_identifiers_are_preserved_and_keywords_are_not_bindings() {
    source("fn ok(){let r#type:usize=1usize;let value:usize=r#type;}")
        .unwrap()
        .validate()
        .unwrap();
    assert!(source("fn bad(){let if:usize=1usize;}").is_err());
}

#[test]
fn low_precision_formats_are_distinct_and_conversions_are_explicit() {
    for format in ["F16", "BF16"] {
        let program = format!(
            "fn test(a:&[{format}], b:&mut [{format}]) {{ let x = {format}::from_f32(1.0f32); b[0usize] = a[0usize] + x; }}"
        );
        source(&program)
            .unwrap()
            .validate()
            .unwrap()
            .to_ir()
            .unwrap()
            .validate()
            .unwrap();
    }
    assert!(
        source("fn test(a:&[F16], b:&mut [BF16]) { b[0usize]=a[0usize]; }")
            .map(|ast| ast.validate().is_err())
            .unwrap_or(true)
    );
    assert!(
        source("fn test(a:&[F16]) { a[0usize]=a[0usize]; }")
            .unwrap_err()
            .to_string()
            .contains("read-only")
    );
    assert!(
        source("fn test(a:&[F16]) { let value=a+1usize; }")
            .unwrap_err()
            .to_string()
            .contains("buffer")
    );
    assert!(
        source("fn test(a:usize) { let value=a[0usize]+1usize; }")
            .unwrap_err()
            .to_string()
            .contains("buffer")
    );
}

#[test]
fn memory_views_reject_invalid_sources_permissions_and_coordinates() {
    for (source, message) in [
        (
            "fn bad(a:&[usize]){let t=MemTile::from_slice_mut(a,2,2,Layout::RowMajor);}",
            "writable tile",
        ),
        (
            "fn bad(a:&mut[usize]){let t=MemTile::from_slice(a,2,2,Layout::RowMajor);t.store(0,0,1);}",
            "read-only tile",
        ),
        (
            "fn bad(a:&[usize]){let t=MemTile::from_slice(a,2,2,Layout::RowMajor);let x=t.load(-1,0);}",
            "usize",
        ),
        (
            "fn bad(a:&[usize]){let t=MemTile::from_slice(a,2,2,Layout::Strided);}",
            "from_strided",
        ),
        (
            "fn bad(a:usize){let t=MemTile::from_slice(a,2,2,Layout::RowMajor);}",
            "requires a buffer",
        ),
        (
            "fn bad(a:&[usize]){let t=MemTile::from_slice(a,2,2,Layout::RowMajor);let x:usize=t;}",
            "not a scalar",
        ),
        (
            "fn bad(a:&mut[usize]){let t=MemTile::from_slice_mut(a,2,2,Layout::RowMajor);let s=t.slice(0,0,1,1);s.store(0,0,1.0f32);}",
            "type mismatch",
        ),
        (
            "fn bad(a:&[usize]){{let t=MemTile::from_slice(a,2,2,Layout::RowMajor);}let x=t.load(0,0);}",
            "unknown local",
        ),
        (
            "fn bad(a:&[usize]){let mut t=MemTile::from_slice(a,2,2,Layout::RowMajor);}",
            "metadata is immutable",
        ),
    ] {
        let error = compile_module(&[(function(source), true)])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(message),
            "{source}: expected {message}, got {error}"
        );
    }
}

#[test]
fn tile_copy_checks_sources_destination_permissions_and_types() {
    for (source, expected) in [
        (
            "fn bad(a:&[usize],b:&[usize]){let s=MemTile::from_slice(a,1,4,Layout::RowMajor);let d=MemTile::from_slice(b,1,4,Layout::RowMajor);tile_copy(s,d);}",
            "writable destination",
        ),
        (
            "fn bad(a:&[usize]){tile_copy(a,a);}",
            "expected memory tile",
        ),
        (
            "fn bad(a:&[usize],b:&mut[f32]){let s=MemTile::from_slice(a,1,4,Layout::RowMajor);let d=MemTile::from_slice_mut(b,1,4,Layout::RowMajor);tile_copy(s,d);}",
            "element types",
        ),
        (
            "fn bad(a:&[usize],b:&mut[usize]){let s=MemTile::from_slice(a,1,4,Layout::RowMajor);let d=MemTile::from_slice_mut(b,1,4,Layout::RowMajor);tile_copy(s,d);}",
            "global source and shared destination",
        ),
        (
            "fn bad(a:&[usize]){let s=MemTile::from_slice(a,1,4,Layout::RowMajor);tile_copy(s);}",
            "requires source and destination",
        ),
    ] {
        let error = compile_module(&[(function(source), true)])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(expected),
            "{source}: expected {expected}, got {error}"
        );
    }
}

#[test]
fn capability_matches_enforce_engine_scope_alias_rules_and_exhaustiveness() {
    for (text, expected) in [
        (
            "fn bad(){match matrix_engine.capability::<Tma>(){Capability::Capable(t)=>{t.require();},Capability::Fallback=>{}}}",
            "wrong engine",
        ),
        (
            "fn bad(){match copy_engine.capability::<Wmma>(){Capability::Capable(t)=>{t.require();},Capability::Fallback=>{}}}",
            "wrong engine",
        ),
        (
            "fn bad(){match copy_engine.capability::<Unknown>(){Capability::Capable(t)=>{},Capability::Fallback=>{}}}",
            "unknown instruction",
        ),
        (
            "fn bad(){match copy_engine.capability::<Tma>(){Capability::Capable(t)=>{},Capability::Fallback=>{t.require();}}}",
            "unknown local",
        ),
        (
            "fn bad(){match copy_engine.capability::<Tma>(){Capability::Capable(t)=>{let mut saved=t;},Capability::Fallback=>{}}}",
            "immutable inferred",
        ),
        (
            "fn bad(){match copy_engine.capability::<Tma>(){Capability::Capable(t)=>{}}}",
            "invalid GPU syntax",
        ),
        (
            "fn bad(){let copy_engine:usize=1;match copy_engine.capability::<Tma>(){Capability::Capable(t)=>{},Capability::Fallback=>{}}}",
            "builtin engine",
        ),
        (
            "fn bad(){match copy_engine.capability::<Tma>(){Capability::Capable(t)=>{let value:usize=t;},Capability::Fallback=>{}}}",
            "immutable inferred",
        ),
        (
            "fn bad(){let token:usize=1;token.require();}",
            "expected capability",
        ),
    ] {
        let error = compile_module(&[(function(text), true)])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(expected),
            "{text}: expected {expected}, got {error}"
        );
    }
}

#[test]
fn register_tiles_reject_dynamic_shapes_roles_types_and_escapes() {
    for (body, message) in [
        (
            "let x=RegTile::fill(rows,2,0.0);",
            "specialization constants",
        ),
        (
            "let x=RegTile::fill(2,2,0.0); x=RegTile::fill(2,2,1.0);",
            "immutable",
        ),
        ("let x=RegTile::fill(2,2,0.0); let y:f32=x;", "inferred"),
        (
            "let x=RegTile::fill(2,2,0.0); let y=matmul_add(x,x,x);",
            "matching A/B",
        ),
        (
            "let v=MemTile::from_slice(a,2,2,Layout::RowMajor); let x=RegTile::load_a(v,2,2); let z=matmul_add(x,x,x);",
            "matching A/B",
        ),
        (
            "let v=MemTile::from_slice(a,2,2,Layout::RowMajor); let x=RegTile::fill(2,2,0.0); x.store(v);",
            "writable",
        ),
        (
            "let v=MemTile::from_slice(a,2,2,Layout::RowMajor); let x=RegTile::load_a(v,2,2); let v2=MemTile::from_slice_mut(out,2,2,Layout::RowMajor); x.store(v2);",
            "accumulator",
        ),
    ] {
        let input = format!("fn invalid(a:&[f32],out:&mut [f32],rows:usize){{ {body} }}");
        let error = source(&input).unwrap_err().to_string();
        assert!(error.contains(message), "{input}: {error}");
    }
    assert!(source("fn invalid(tile:RegTile){}").is_err());
}

#[test]
fn usize_is_erased_to_u32_after_source_index_checks() {
    let compile = |s: &str| {
        source(s)
            .unwrap()
            .validate()
            .unwrap()
            .to_ir()
            .unwrap()
            .validate()
            .unwrap()
    };
    let unsigned = compile("fn numeric(value:u32){let result:u32=value+1u32;}");
    let index = compile("fn numeric(value:usize){let result:usize=value+1usize;}");
    assert_eq!(
        unsigned.module().kernels[0].routine,
        index.module().kernels[0].routine
    );
    assert_eq!(
        unsigned.kernel_hash(0).unwrap(),
        index.kernel_hash(0).unwrap()
    );
    let indexed = compile(
        "fn index<const N:usize>(out:&mut [usize]){let first=0;for i in first..N {out[i]=i;}}",
    );
    assert!(
        indexed.module().kernels[0]
            .routine
            .header
            .variables
            .iter()
            .filter_map(|v| match v {
                mimir_ir::flat::Variable::Value { ty, .. } => Some(ty),
                _ => None,
            })
            .all(|t| !matches!(
                t,
                mimir_ir::flat::Type::Scalar(mimir_ir::flat::ScalarType::I32)
            ))
    );
}
#[test]
fn usize_constants_and_literals_have_32_bit_gpu_limits() {
    use mimir_ast::*;
    let ast=source("fn limits(){let bits=usize::BITS;let max=usize::MAX;let min=usize::MIN;let literal=0xffffffffusize;}").unwrap().validate().unwrap();
    for (statement, expected) in ast.ast().body.iter().zip([32, u32::MAX, 0, u32::MAX]) {
        let MimirKernelStmt::Let { value, .. } = &statement.stmt else {
            panic!()
        };
        assert_eq!(value.expr, MimirExpr::Literal(Literal::Uint32(expected)));
    }
    assert!(source("fn overflow(){let n:usize=4294967296usize;}").is_err());
}
#[test]
fn usize_source_helper_interfaces_require_explicit_numeric_casts() {
    let helper = function("fn next(value:usize)->usize{return value+1usize;}");
    let kernel = function(
        "fn kernel(out:&mut [usize],value:u32){let index:usize=global_id.x;out[index]=next(value as usize);}",
    );
    let module = compile_module(&[(helper.clone(), false), (kernel, true)])
        .unwrap()
        .validate()
        .unwrap();
    use mimir_ir::flat::{ScalarType, Type};
    assert_eq!(module.module().functions[0].returns, Some(ScalarType::U32));
    assert_eq!(
        module.module().functions[0].routine.header.parameters[0].ty,
        Type::Scalar(ScalarType::U32)
    );
    let bad = function("fn kernel(out:&mut [usize],value:u32){out[0]=next(value);}");
    assert!(
        compile_module(&[(helper, false), (bad, true)])
            .unwrap_err()
            .to_string()
            .contains("explicit cast")
    );
}

#[test]
fn indices_and_sizes_require_usize_without_u32_alias_laundering() {
    for body in [
        "out[0u32]=1u32;",
        "let index:u32=0;out[index]=1u32;",
        "let value:u32=0;let index=value;out[index]=1u32;",
        "let value=words[0];out[value]=1u32;",
        "let index:i32=0;out[index]=1u32;",
        "let n:u32=4;#[shared] let mut stage=[0u32;n];",
        "#[shared] let mut stage=[0u32;4u32];",
        "let v=MemTile::from_slice(words,2u32,2,Layout::RowMajor);",
        "let n:u32=2;let v=MemTile::from_slice(words,n,2,Layout::RowMajor);",
        "let v=MemTile::from_strided(words,2,2,2u32,1);",
        "let v=MemTile::from_slice(words,2,2,Layout::RowMajor);let s=v.slice(0u32,0,1,1);",
        "let v=MemTile::from_slice(words,2,2,Layout::RowMajor);let value=v.load(0,1u32);",
        "let v=MemTile::from_slice_mut(out,2,2,Layout::RowMajor);v.store(0u32,0,1u32);",
        "let acc=RegTile::fill(2u32,2,0.0);",
        "let v=MemTile::from_slice(floats,2,2,Layout::RowMajor);let acc=RegTile::load_acc(v,2u32,2);",
        "for i in (0usize..4usize).step_by(1u32){out[i]=1u32;}",
    ] {
        let text = format!("fn invalid(words:&[u32],floats:&[f32],out:&mut [u32]){{{body}}}");
        let error = source(&text).unwrap_err().to_string();
        assert!(error.contains("require usize"), "{text}: {error}");
    }
    assert!(
        source("fn invalid<const N:u32>(out:&mut [u32]){out[N]=1u32;}")
            .unwrap_err()
            .to_string()
            .contains("require usize")
    );
}
#[test]
fn usize_inference_and_explicit_casts_keep_unsigned_data_operations_valid() {
    for text in [
        "fn valid(words:&[u32],out:&mut [u32]){let index=0;let value:u32=words[index];let alias=value;out[alias as usize]=value+1u32;}",
        "fn valid<const N:usize>(out:&mut [usize]){#[shared] let mut values=[0;N];let start=0;for i in (start..N).step_by(1){values[i]=i;out[i]=values[i];}}",
        "fn valid<const N:u32>(out:&mut [u32]){let count:usize=N as usize;for i in 0..count {out[i]=N+1u32;}}",
        "fn valid(out:&mut [u32]){let n:u32=3u32;let dims:usize=n as usize;let v=MemTile::from_slice_mut(out,dims,1,Layout::RowMajor);v.store(0,0,n+1u32);}",
        "fn valid(out:&mut [i32]){let mut sum:i32=0;for i in (0i32..4i32).step_by(1usize){sum+=i;}out[0]=sum;}",
    ] {
        compile_module(&[(function(text), true)]).unwrap_or_else(|e| panic!("{text}: {e}"));
    }
}
#[test]
fn registered_tile_operations_match_direct_ir_construction() {
    use mimir_ir::{
        flat::{Access, Instruction, Operand, Type, Variable},
        operations::{TypedOperand, matmul_add, tile_copy},
    };

    let kernel = function(
        "fn registry(a: &[f32], b: &[f32]) {
            let source = MemTile::from_slice(a, 2, 2, Layout::RowMajor);
            #[shared]
            let mut shared = [0.0f32; 4];
            let destination = MemTile::from_slice_mut(shared, 2, 2, Layout::RowMajor);
            tile_copy(source, destination);
            syncthreads();
            let bv = MemTile::from_slice(b, 2, 2, Layout::RowMajor);
            let a_tile = RegTile::load_a(destination, 2, 2);
            let b_tile = RegTile::load_b(bv, 2, 2);
            let acc = RegTile::fill(2, 2, 0.0);
            let _result = matmul_add(a_tile, b_tile, acc);
        }",
    );
    let module = compile_module(&[(kernel, true)]).unwrap();
    let validated = module.validate().unwrap();
    let routine = &validated.module().kernels[0].routine;
    let mut views = Vec::new();
    let mut registers = Vec::new();
    for variable in &routine.header.variables {
        if let Variable::Value { id, ty } = variable {
            let typed = TypedOperand {
                operand: Operand::Value(*id),
                ty: *ty,
            };
            match ty {
                Type::MemTile { .. } => views.push(typed),
                Type::RegTile { .. } => registers.push(typed),
                _ => {}
            }
        }
    }
    let copy = tile_copy(views[0], views[1]).unwrap();
    let (matrix, result_type) = matmul_add(registers[0], registers[1], registers[2]).unwrap();
    assert_eq!(result_type, registers[3].ty);
    let instructions: Vec<_> = routine
        .body
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .collect();
    let copy_index = instructions.iter().position(|inst| **inst == copy).unwrap();
    assert_eq!(instructions[copy_index + 1], &Instruction::Barrier);
    assert_eq!(
        instructions
            .iter()
            .filter(|inst| ***inst == Instruction::Barrier)
            .count(),
        1
    );
    assert!(instructions.iter().any(|inst| matches!(
        inst, Instruction::Value { result, op } if Operand::Value(*result) == registers[3].operand && *op == matrix
    )));

    let mut read_only = views[1];
    if let Type::MemTile { access, .. } = &mut read_only.ty {
        *access = Access::Read;
    }
    let error = tile_copy(views[0], read_only).unwrap_err();
    assert_eq!(error.operand, Some(1));
    assert!(error.message.contains("writable destination"));
    let error = matmul_add(registers[1], registers[0], registers[2]).unwrap_err();
    assert_eq!(error.operand, Some(0));
    assert!(error.message.contains("matching A/B"));

    // Round-trip through the existing artifact and compare canonical identity.
    let bytes = validated.module().to_bytes().unwrap();
    let reloaded = mimir_ir::flat::Module::from_bytes(&bytes)
        .unwrap()
        .validate()
        .unwrap();
    assert_eq!(
        validated.kernel_hash(0).unwrap(),
        reloaded.kernel_hash(0).unwrap()
    );
}
