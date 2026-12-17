use serde::Deserialize;
use std::{collections::BTreeSet, fmt::Write};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    checking: Checking,
    engines: Vec<Engine>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Checking {
    module: String,
    capability_type: String,
    capable_variant: String,
    fallback_variant: String,
    query: String,
    query_receiver: super::Passing,
    query_trap: String,
    require: String,
    require_receiver: super::Passing,
    require_trap: String,
    unsupported: String,
    unsupported_trap: String,
    sealed_module: String,
    sealed_trait: String,
    witness_field: String,
    copy_capability: bool,
    copy_witnesses: bool,
    export_symbols: bool,
    export_module: bool,
    matrix_trap: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MethodChecking {
    operation: String,
    receiver: super::Passing,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Engine {
    name: String,
    rust_type: String,
    rust_bound: String,
    family: Family,
    capabilities: Vec<Capability>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
enum Family {
    Copy,
    Matrix,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Capability {
    kind: String,
    #[serde(default)]
    methods: Vec<MatrixMethod>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MatrixMethod {
    name: String,
    input: MatrixInput,
    checking: MethodChecking,
}

#[derive(Clone, Copy, Debug, Deserialize)]
enum MatrixInput {
    F16,
    BF16,
}

pub(super) fn generate(operations: &[super::Operation]) -> String {
    let Spec { checking, engines } = serde_json::from_str(include_str!("../engines.spec.json"))
        .expect("invalid engine registry");
    let mut symbols = BTreeSet::new();
    let mut methods = BTreeSet::new();
    let mut data = String::new();
    let mut capability_engines = String::new();

    for (index, engine) in engines.iter().enumerate() {
        let Engine {
            name,
            rust_type,
            rust_bound,
            family,
            capabilities,
        } = engine;
        assert!(name.ends_with("_engine"), "invalid engine name {name}");
        assert!(
            !capabilities.is_empty(),
            "engine {name} has no capabilities"
        );
        for symbol in [name, rust_type, rust_bound] {
            assert!(symbols.insert(symbol), "duplicate engine symbol {symbol}");
        }
        writeln!(data, "Engine {{ name: {name:?}, rust_type: {rust_type:?}, rust_bound: {rust_bound:?}, family: EngineFamily::{family:?}, witnesses: &[").unwrap();
        for Capability {
            kind,
            methods: witnesses,
        } in capabilities
        {
            assert!(symbols.insert(kind), "duplicate capability symbol {kind}");
            writeln!(
                capability_engines,
                "CapabilityKind::{kind} => ENGINES[{index}],"
            )
            .unwrap();
            writeln!(
                data,
                "Witness {{ name: {kind:?}, kind: CapabilityKind::{kind}, matrix_methods: &["
            )
            .unwrap();
            for MatrixMethod {
                name,
                input,
                checking,
            } in witnesses
            {
                assert!(
                    matches!(family, Family::Matrix),
                    "matrix method {name} belongs to a copy engine"
                );
                assert!(methods.insert(name), "duplicate matrix method {name}");
                let MethodChecking {
                    operation,
                    receiver,
                } = checking;
                assert_eq!(
                    operation, "matmul_add",
                    "the current native matrix IR lowers through matmul_add"
                );
                assert!(
                    operations.iter().any(|op| &op.name == operation),
                    "unknown operation {operation} for {name}"
                );
                writeln!(data,
                    "MatrixMethod {{ name: {name:?}, input: ScalarType::{input:?}, checking: MethodChecking {{ operation: {operation:?}, receiver: ArgumentPassing::{receiver:?} }} }},"
                ).unwrap();
            }
            data.push_str(
                "] },
",
            );
        }
        data.push_str(
            "] },
",
        );
    }
    let Checking {
        module,
        capability_type,
        capable_variant,
        fallback_variant,
        query,
        query_receiver,
        query_trap,
        require,
        require_receiver,
        require_trap,
        unsupported,
        unsupported_trap,
        sealed_module,
        sealed_trait,
        witness_field,
        copy_capability,
        copy_witnesses,
        export_symbols,
        export_module,
        matrix_trap,
    } = checking;
    format!(
        "
        // Generated from engines.spec.json.
        pub const ENGINES: &[Engine] = &[{data}];
        pub const ENGINE_CHECKING: EngineChecking = EngineChecking {{
            module: {module:?},
            capability_type: {capability_type:?},
            capable_variant: {capable_variant:?},
            fallback_variant: {fallback_variant:?},
            query: {query:?},
            query_receiver: ArgumentPassing::{query_receiver:?},
            query_trap: {query_trap:?},
            require: {require:?},
            require_receiver: ArgumentPassing::{require_receiver:?},
            require_trap: {require_trap:?},
            unsupported: {unsupported:?},
            unsupported_trap: {unsupported_trap:?},
            sealed_module: {sealed_module:?},
            sealed_trait: {sealed_trait:?},
            witness_field: {witness_field:?},
            copy_capability: {copy_capability:?},
            copy_witnesses: {copy_witnesses:?},
            export_symbols: {export_symbols:?},
            export_module: {export_module:?},
            matrix_trap: {matrix_trap:?},
        }};

        pub const fn engine_for(capability: CapabilityKind) -> Engine {{
            match capability {{
                {capability_engines}
            }}
        }}
        "
    )
}
