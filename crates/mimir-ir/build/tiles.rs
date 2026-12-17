use serde::Deserialize;
use std::{collections::BTreeSet, fmt::Write};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tile {
    module: String,
    name: String,
    markers: Vec<String>,
    imports: Vec<Vec<String>>,
    reexport_layout: bool,
    exports: Vec<String>,
    generics: Vec<Generic>,
    phantom_field: String,
    phantom_types: Vec<Type>,
    copy_without_bounds: bool,
    trap: String,
    docs: Vec<String>,
    impls: Vec<Impl>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Impl {
    target: Type,
    generics: Vec<Generic>,
    methods: Vec<Method>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Method {
    name: String,
    parameters: Vec<Parameter>,
    result: Option<Type>,
    #[serde(default)]
    generics: Vec<Generic>,
    receiver: Option<super::Passing>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameter {
    name: String,
    #[serde(rename = "type")]
    ty: Type,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Generic {
    Lifetime {
        lifetime: String,
    },
    Type {
        #[serde(rename = "type")]
        name: String,
        bound: Option<String>,
        default: Option<Type>,
    },
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Type {
    Name(String),
    Lifetime {
        lifetime: String,
    },
    Apply {
        apply: String,
        arguments: Vec<Type>,
    },
    Reference {
        reference: Box<Type>,
        lifetime: Option<String>,
        #[serde(default)]
        mutable: bool,
    },
    Slice {
        slice: Box<Type>,
    },
}

fn list(items: impl IntoIterator<Item = String>) -> String {
    format!("&[{}]", items.into_iter().collect::<Vec<_>>().join(", "))
}

fn option(value: Option<String>) -> String {
    value.map_or_else(|| "None".into(), |value| format!("Some({value})"))
}

impl Type {
    fn tokens(&self) -> String {
        match self {
            Self::Name(name) => format!("Type::Name({name:?})"),
            Self::Lifetime { lifetime } => format!("Type::Lifetime({lifetime:?})"),
            Self::Apply { apply, arguments } => format!(
                "Type::Apply {{ name: {apply:?}, arguments: {} }}",
                list(arguments.iter().map(Self::tokens))
            ),
            Self::Reference {
                reference,
                lifetime,
                mutable,
            } => format!(
                "Type::Reference {{ target: &{}, lifetime: {:?}, mutable: {mutable} }}",
                reference.tokens(),
                lifetime.as_deref()
            ),
            Self::Slice { slice } => format!("Type::Slice(&{})", slice.tokens()),
        }
    }
}

impl Generic {
    fn tokens(&self) -> String {
        match self {
            Self::Lifetime { lifetime } => format!("Generic::Lifetime({lifetime:?})"),
            Self::Type {
                name,
                bound,
                default,
            } => format!(
                "Generic::Type {{ name: {name:?}, bound: {:?}, default: {} }}",
                bound.as_deref(),
                option(default.as_ref().map(Type::tokens))
            ),
        }
    }
}

impl Method {
    fn tokens(&self) -> String {
        let Self {
            name,
            parameters,
            result,
            generics,
            receiver,
        } = self;
        let parameters = list(
            parameters
                .iter()
                .map(|p| format!("Parameter {{ name: {:?}, ty: {} }}", p.name, p.ty.tokens())),
        );
        let result = option(result.as_ref().map(Type::tokens));
        let generics = list(generics.iter().map(Generic::tokens));
        let receiver = option(
            receiver
                .as_ref()
                .map(|mode| format!("ArgumentPassing::{mode:?}")),
        );
        format!("Method {{ name: {name:?}, parameters: {parameters}, result: {result}, generics: {generics}, receiver: {receiver} }}")
    }
}

impl Impl {
    fn tokens(&self) -> String {
        format!(
            "TileImpl {{ target: {}, generics: {}, methods: {} }}",
            self.target.tokens(),
            list(self.generics.iter().map(Generic::tokens)),
            list(self.methods.iter().map(Method::tokens))
        )
    }
}

pub(super) fn generate() -> String {
    let tiles: Vec<Tile> = serde_json::from_str(include_str!("../tiles.spec.json"))
        .expect("invalid tile checking spec");
    let mut modules = BTreeSet::new();
    let mut instance_calls = BTreeSet::new();
    let mut output =
        String::from("// Generated from tiles.spec.json.\npub const TILES: &[Tile] = &[\n");
    for tile in &tiles {
        let Tile {
            module,
            name,
            markers,
            imports,
            reexport_layout,
            exports,
            generics,
            phantom_field,
            phantom_types,
            copy_without_bounds,
            trap,
            docs,
            impls,
        } = tile;
        assert!(
            modules.insert(module),
            "duplicate tile checking module {module}"
        );
        let mut methods = BTreeSet::new();
        for method in impls
            .iter()
            .flat_map(|implementation| &implementation.methods)
        {
            assert!(
                methods.insert(&method.name),
                "duplicate {name} checking method {}",
                method.name
            );
            if method.receiver.is_some() {
                assert!(
                    instance_calls.insert((&method.name, method.parameters.len())),
                    "ambiguous tile checking method {} with {} arguments",
                    method.name,
                    method.parameters.len()
                );
            }
        }
        assert!(
            !phantom_types.is_empty(),
            "{name}: expected at least one phantom type"
        );
        writeln!(output, "Tile {{ module: {module:?}, name: {name:?}, markers: &{markers:?}, imports: {}, reexport_layout: {reexport_layout}, exports: &{exports:?}, generics: {}, phantom_field: {phantom_field:?}, phantom_types: {}, copy_without_bounds: {copy_without_bounds}, trap: {trap:?}, docs: &{docs:?}, impls: {} }},",
            list(imports.iter().map(|path| format!("&{path:?}"))), list(generics.iter().map(Generic::tokens)), list(phantom_types.iter().map(Type::tokens)), list(impls.iter().map(Impl::tokens))).unwrap();
    }
    output.push_str("];\n");
    output
}
