//! Rust checking surface for tile values, generated from structured spec data.
use crate::operations::ArgumentPassing;

#[derive(Clone, Copy)]
pub struct Tile {
    pub module: &'static str,
    pub name: &'static str,
    pub markers: &'static [&'static str],
    pub imports: &'static [&'static [&'static str]],
    pub reexport_layout: bool,
    pub exports: &'static [&'static str],
    pub generics: &'static [Generic],
    pub phantom_field: &'static str,
    pub phantom_types: &'static [Type],
    pub copy_without_bounds: bool,
    pub trap: &'static str,
    pub docs: &'static [&'static str],
    pub impls: &'static [TileImpl],
}

#[derive(Clone, Copy)]
pub enum Generic {
    Lifetime(&'static str),
    Type {
        name: &'static str,
        bound: Option<&'static str>,
        default: Option<Type>,
    },
}

#[derive(Clone, Copy)]
pub enum Type {
    Name(&'static str),
    Lifetime(&'static str),
    Apply {
        name: &'static str,
        arguments: &'static [Type],
    },
    Reference {
        target: &'static Type,
        lifetime: Option<&'static str>,
        mutable: bool,
    },
    Slice(&'static Type),
}

#[derive(Clone, Copy)]
pub struct TileImpl {
    pub target: Type,
    pub generics: &'static [Generic],
    pub methods: &'static [Method],
}

#[derive(Clone, Copy)]
pub struct Method {
    pub name: &'static str,
    pub parameters: &'static [Parameter],
    pub result: Option<Type>,
    pub generics: &'static [Generic],
    pub receiver: Option<ArgumentPassing>,
}

#[derive(Clone, Copy)]
pub struct Parameter {
    pub name: &'static str,
    pub ty: Type,
}

pub fn associated_method(ty: &str, name: &str) -> Option<&'static Method> {
    TILES
        .iter()
        .find(|tile| tile.name == ty)?
        .impls
        .iter()
        .flat_map(|implementation| implementation.methods)
        .find(|method| method.receiver.is_none() && method.name == name)
}

pub fn instance_method(name: &str, arity: usize) -> Option<&'static Method> {
    TILES
        .iter()
        .flat_map(|tile| tile.impls)
        .flat_map(|implementation| implementation.methods)
        .find(|method| {
            method.receiver.is_some() && method.name == name && method.parameters.len() == arity
        })
}

include!(concat!(env!("OUT_DIR"), "/tiles.rs"));
