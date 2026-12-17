//! Rust declarations for the tile checking surface.
use crate::checking_items::reference_prefix;
use mimir_ir::tiles::{Generic, Method, Tile, Type, TILES};
use proc_macro2::{Ident, Span, TokenStream};
use quote::{format_ident, quote};

pub(crate) fn module(name: Ident) -> syn::Result<TokenStream> {
    let tile = TILES
        .iter()
        .find(|tile| tile.module == name.to_string())
        .ok_or_else(|| syn::Error::new(name.span(), "unknown tile checking module"))?;
    Ok(declaration(tile))
}

fn declaration(tile: &Tile) -> TokenStream {
    let aliases = tile.reexport_layout.then(|| {
        quote!(
            pub use mimir_ir::flat::TileLayout as Layout;
        )
    });
    let imports = tile.imports.iter().map(|path| {
        let segments = path.iter().map(|segment| format_ident!("{segment}"));
        quote!(use #(#segments)::*;)
    });
    let name = format_ident!("{}", tile.name);
    let markers = tile.markers.iter().map(|marker| format_ident!("{marker}"));
    let generics = generic_list(tile.generics);
    let field = format_ident!("{}", tile.phantom_field);
    let phantom = tile.phantom_types.iter().map(ty);
    let docs = tile.docs;
    let trap = tile.trap;
    let implementations = tile.impls.iter().map(|implementation| {
        let generics = generic_list(implementation.generics);
        let target = ty(&implementation.target);
        let methods = implementation
            .methods
            .iter()
            .map(|method| method_tokens(method, trap));
        quote!(impl #generics #target { #(#methods)* })
    });
    // Manual impls preserve Copy/Clone for phantom roles and element types
    // without adding bounds to the generic parameters.
    let copies = tile.copy_without_bounds.then(|| {
        let arguments = tile.generics.iter().map(|param| match param {
            Generic::Lifetime(name) => ty(&Type::Lifetime(name)),
            Generic::Type { name, .. } => ty(&Type::Name(name)),
        });
        let target = quote!(#name<#(#arguments),*>);
        quote! {
            impl #generics Copy for #target {}
            impl #generics Clone for #target {
                fn clone(&self) -> Self { *self }
            }
        }
    });
    quote! {
        #aliases
        #(#imports)*
        #(pub struct #markers;)*
        #(#[doc = #docs])*
        pub struct #name #generics {
            #field: ::std::marker::PhantomData<(#(#phantom,)*)>,
        }
        #copies
        #(#implementations)*
    }
}

fn method_tokens(method: &Method, trap: &str) -> TokenStream {
    let name = format_ident!("{}", method.name);
    let generics = generic_list(method.generics);
    let receiver = method.receiver.map(|passing| {
        let prefix = reference_prefix(passing);
        quote!(#prefix self,)
    });
    let parameters = method.parameters.iter().map(|parameter| {
        let name = format_ident!("_{}", parameter.name);
        let parameter_type = ty(&parameter.ty);
        quote!(#name: #parameter_type)
    });
    let result = method.result.map(|result| {
        let result = ty(&result);
        quote!(-> #result)
    });
    quote! {
        pub fn #name #generics (#receiver #(#parameters),*) #result {
            unimplemented!(#trap)
        }
    }
}

fn generic_list(generics: &[Generic]) -> TokenStream {
    if generics.is_empty() {
        return TokenStream::new();
    }
    let params = generics.iter().map(|param| match param {
        Generic::Lifetime(name) => ty(&Type::Lifetime(name)),
        Generic::Type {
            name,
            bound,
            default,
        } => {
            let name = format_ident!("{name}");
            let bound = bound.map(|bound| {
                let bound = format_ident!("{bound}");
                quote!(: #bound)
            });
            let default = default.map(|default| {
                let default = ty(&default);
                quote!(= #default)
            });
            quote!(#name #bound #default)
        }
    });
    quote!(<#(#params),*>)
}

fn lifetime(name: &str) -> syn::Lifetime {
    syn::Lifetime::new(&format!("'{name}"), Span::call_site())
}

fn ty(spec: &Type) -> TokenStream {
    match spec {
        Type::Name(name) => {
            let name = format_ident!("{name}");
            quote!(#name)
        }
        Type::Lifetime(name) => {
            let name = lifetime(name);
            quote!(#name)
        }
        Type::Apply { name, arguments } => {
            let name = format_ident!("{name}");
            let arguments = arguments.iter().map(ty);
            quote!(#name<#(#arguments),*>)
        }
        Type::Reference {
            target,
            lifetime: name,
            mutable,
        } => {
            let target = ty(target);
            let lifetime = name.map(lifetime);
            let mutable = mutable.then(|| quote!(mut));
            quote!(& #lifetime #mutable #target)
        }
        Type::Slice(element) => {
            let element = ty(element);
            quote!([#element])
        }
    }
}

pub(crate) fn exports(scope: Option<Ident>) -> TokenStream {
    let groups = TILES.iter().map(|tile| {
        let prefix = scope
            .as_ref()
            .map(|scope| quote!(#scope))
            .unwrap_or_else(|| {
                let module = format_ident!("{}", tile.module);
                quote!(#module)
            });
        let names = tile.exports.iter().map(|name| format_ident!("{name}"));
        quote!(pub use #prefix::{#(#names),*};)
    });
    quote!(#(#groups)*)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_view_buffer_type_drives_the_declaration_and_call_adapter() {
        let method = mimir_ir::tiles::associated_method("MemTile", "from_slice_mut").unwrap();
        let declaration = method_tokens(method, "test trap");
        let expected = quote! {
            pub fn from_slice_mut(
                _buffer: &'a mut [T],
                _rows: usize,
                _cols: usize,
                _layout: Layout
            ) -> MemTile<'a, T, ReadWrite> {
                unimplemented!("test trap")
            }
        };
        assert_eq!(declaration.to_string(), expected.to_string());

        let source: mimir_rs_compiler::SourceFunction = syn::parse_quote! {
            fn test(buffer: &mut [f32]) {
                let tile = MemTile::from_slice_mut(buffer, 2, 2, Layout::RowMajor);
            }
        };
        let checked: syn::ItemFn = syn::parse2(crate::checking::function(&source)).unwrap();
        let expected: syn::Block = syn::parse_quote! {{
            use ::mimir::__check::*;
            {
                let tile = MemTile::from_slice_mut(&mut (buffer)[..], 2, 2, Layout::RowMajor);
            }
        }};
        use quote::ToTokens;
        assert_eq!(
            checked.block.to_token_stream().to_string(),
            expected.to_token_stream().to_string()
        );
    }
}
