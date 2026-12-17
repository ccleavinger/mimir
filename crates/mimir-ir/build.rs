#[path = "build/engines.rs"]
mod engines;
#[path = "build/tiles.rs"]
mod tiles;

use serde::Deserialize;
use std::{collections::BTreeSet, env, fmt::Write, fs, path::PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Operation {
    name: String,
    operands: Vec<Operand>,
    result_from: Option<String>,
    collective: Option<Collective>,
    arity_error: String,
    space_error: Option<String>,
    checking: Checking,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Checking {
    visibility: Visibility,
    element_bound: ElementBound,
    argument_passing: Vec<Passing>,
    trap: String,
    docs: Vec<String>,
    export_in_checking: bool,
    export_at_root: bool,
}

#[derive(Debug, Deserialize)]
enum Visibility {
    Public,
    Crate,
    Private,
}

#[derive(Debug, Deserialize)]
enum ElementBound {
    Unbounded,
    Copy,
}

#[derive(Debug, Deserialize)]
enum Passing {
    Value,
    Borrow,
    BorrowMut,
}

#[derive(Debug, Deserialize)]
enum CheckingAccess {
    Generic,
    ReadOnly,
    ReadWrite,
}

#[derive(Deserialize)]
struct Operand {
    name: String,
    element: Element,
    #[serde(flatten)]
    kind: Kind,
}

#[derive(Clone, Copy, Debug, Deserialize)]
enum Element {
    T,
    F32,
}

#[derive(Debug, Deserialize)]
enum Scope {
    Global,
    Workgroup,
}

#[derive(Debug, Deserialize)]
enum Collective {
    Workgroup,
}

#[derive(Debug, Deserialize)]
enum Role {
    MatrixA,
    MatrixB,
    Accumulator,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Permission {
    Read,
    Write,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Kind {
    MemoryTile {
        access: Permission,
        space: Scope,
        checking_access: CheckingAccess,
    },
    RegisterTile {
        role: Role,
        #[serde(default)]
        float: bool,
        role_error: String,
    },
}

impl Operand {
    fn rule(&self) -> String {
        let kind = match &self.kind {
            Kind::MemoryTile {
                access,
                space,
                checking_access,
            } => {
                assert!(
                    !matches!(access, Permission::Write)
                        || matches!(checking_access, CheckingAccess::ReadWrite),
                    "writable memory operand {} must expose writable checking access",
                    self.name
                );
                format!(
                    "Kind::MemoryTile {{ access: Permission::{access:?}, space: AddressSpace::{space:?}, checking_access: CheckingAccess::{checking_access:?} }}"
                )
            }
            Kind::RegisterTile {
                role,
                float,
                role_error,
            } => {
                format!(
                    "Kind::RegisterTile {{ role: MatrixRole::{role:?}, float: {float}, role_error: {role_error:?} }}"
                )
            }
        };
        format!(
            "OperandRule {{ name: {:?}, element: Element::{:?}, kind: {kind} }}",
            self.name, self.element,
        )
    }
}

impl Operation {
    fn result_index(&self) -> Option<usize> {
        self.result_from.as_ref().map(|result| {
            self.operands
                .iter()
                .position(|operand| &operand.name == result)
                .expect("result_from must name an operand")
        })
    }

    fn generate(&self, output: &mut String) {
        let Self {
            name,
            operands,
            arity_error,
            ..
        } = self;
        let result = self.result_index();
        let Checking {
            visibility,
            element_bound,
            argument_passing,
            trap,
            docs,
            export_in_checking,
            export_at_root,
        } = &self.checking;
        assert_eq!(
            argument_passing.len(),
            operands.len(),
            "{name}: expected a checking argument mode for each operand"
        );
        assert!(
            matches!(visibility, Visibility::Public) || !(*export_in_checking || *export_at_root),
            "{name}: a checking export requires a public declaration"
        );
        let passing = argument_passing
            .iter()
            .map(|mode| format!("ArgumentPassing::{mode:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let checking = format!(
            "Checking {{ visibility: CheckingVisibility::{visibility:?}, element_bound: ElementBound::{element_bound:?}, argument_passing: &[{passing}], trap: {trap:?}, docs: &{docs:?}, export_in_checking: {export_in_checking}, export_at_root: {export_at_root} }}"
        );
        let space_error = self.space_error.as_deref();
        let rules = operands
            .iter()
            .map(Operand::rule)
            .collect::<Vec<_>>()
            .join(", ");
        let collective = match &self.collective {
            Some(scope) => format!("Some(Collective::{scope:?})"),
            None => "None".to_owned(),
        };
        writeln!(output, "pub const {upper}: Operation = Operation {{ name: {name:?}, operands: &[{rules}], result_from: {result:?}, collective: {collective}, arity_error: {arity_error:?}, space_error: {space_error:?}, checking: {checking} }};", upper = name.to_ascii_uppercase()).unwrap();
    }
}

fn main() {
    println!("cargo:rerun-if-changed=operations.spec.json");
    println!("cargo:rerun-if-changed=engines.spec.json");
    println!("cargo:rerun-if-changed=tiles.spec.json");
    let operations: Vec<Operation> = serde_json::from_str(include_str!("operations.spec.json"))
        .expect("invalid operation registry");
    let mut output = String::from("// Generated from operations.spec.json.\n");
    let mut names = BTreeSet::new();
    for op in &operations {
        assert!(names.insert(&op.name), "duplicate operation {}", op.name);
        let mut operands = BTreeSet::new();
        for operand in &op.operands {
            assert!(
                operands.insert(&operand.name),
                "duplicate operand {}",
                operand.name
            );
        }
        op.generate(&mut output);
    }
    output.push_str("pub fn operation(name: &str) -> Option<Operation> {\n    match name {\n");
    for op in &operations {
        writeln!(
            output,
            "        {:?} => Some({}),",
            op.name,
            op.name.to_ascii_uppercase()
        )
        .unwrap();
    }
    output.push_str("        _ => None,\n    }\n}\n");
    output.push_str("pub const OPERATIONS: &[Operation] = &[");
    for op in &operations {
        write!(output, "{},", op.name.to_ascii_uppercase()).unwrap();
    }
    output.push_str(
        "];
",
    );
    let path = PathBuf::from(env::var_os("OUT_DIR").expect("missing OUT_DIR"));
    fs::write(path.join("operations.rs"), output).expect("cannot write generated operations");
    fs::write(path.join("engines.rs"), engines::generate(&operations))
        .expect("cannot write generated engines");
    fs::write(path.join("tiles.rs"), tiles::generate())
        .expect("cannot write generated tile checking metadata");
}
