//! Rust-checkable representation emitted alongside portable IR in every build.
//! This body is for Rust type checking and editor tooling, never host execution.
use crate::SourceFunction;
use proc_macro2::TokenStream;
use quote::{quote, quote_spanned};
use syn::{
    spanned::Spanned,
    visit_mut::{self, VisitMut},
};

struct Normalize;
impl VisitMut for Normalize {
    fn visit_type_mut(&mut self, ty: &mut syn::Type) {
        visit_mut::visit_type_mut(self, ty);
        if let syn::Type::Path(path) = ty {
            if path.path.is_ident("f16") || path.path.is_ident("F16") {
                *ty = syn::parse_quote_spanned!(path.span()=> ::mimir::F16);
            } else if path.path.is_ident("bf16") || path.path.is_ident("BF16") {
                *ty = syn::parse_quote_spanned!(path.span()=> ::mimir::BF16);
            }
        }
    }
    fn visit_local_mut(&mut self, local: &mut syn::Local) {
        local.attrs.retain(|a| !a.path().is_ident("shared"));
        visit_mut::visit_local_mut(self, local);
    }
    fn visit_expr_mut(&mut self, expr: &mut syn::Expr) {
        visit_mut::visit_expr_mut(self, expr);
        match expr {
            syn::Expr::Call(call) => {
                if let syn::Expr::Path(path) = call.func.as_ref() {
                    let names: Vec<_> = path
                        .path
                        .segments
                        .iter()
                        .map(|s| s.ident.to_string())
                        .collect();
                    if names == ["tile_copy"] || names == ["matmul_add"] {
                        for view in &mut call.args {
                            let original = view.clone();
                            *view = syn::parse_quote_spanned!(view.span()=> &(#original));
                        }
                    }
                    if let [name, method] = names.as_slice() {
                        if name == "RegTile" && method.starts_with("load_") {
                            if let Some(view) = call.args.first_mut() {
                                let original = view.clone();
                                *view = syn::parse_quote_spanned!(view.span()=> &(#original));
                            }
                        }
                    }
                    if let [name, method] = names.as_slice() {
                        if name == "MemTile"
                            && matches!(
                                method.as_str(),
                                "from_slice"
                                    | "from_slice_mut"
                                    | "from_strided"
                                    | "from_strided_mut"
                            )
                        {
                            if let Some(buffer) = call.args.first_mut() {
                                let original = buffer.clone();
                                *buffer = if method.ends_with("_mut") {
                                    syn::parse_quote_spanned!(buffer.span()=> &mut (#original)[..])
                                } else {
                                    syn::parse_quote_spanned!(buffer.span()=> &(#original)[..])
                                };
                            }
                        }
                    }
                }
            }
            syn::Expr::Cast(cast) => {
                let value = &cast.expr;
                let ty = &cast.ty;
                *expr = syn::parse_quote_spanned!(cast.span()=> ::mimir::__check::cast::<#ty, _>(#value));
            }
            syn::Expr::Repeat(repeat) => {
                let value = &repeat.expr;
                let len = &repeat.len;
                *expr = syn::parse_quote_spanned!(repeat.span()=> ::std::vec![#value; #len]);
            }
            syn::Expr::MethodCall(call) if call.method == "store" && call.args.len() == 1 => {
                let view = call.args.first_mut().unwrap();
                let original = view.clone();
                *view = syn::parse_quote_spanned!(view.span()=> &(#original));
            }
            syn::Expr::MethodCall(call)
                if ["mma_f16_m16n8k16", "mma_bf16_m16n8k16", "mma_f16_m16n16k16"]
                    .iter()
                    .any(|name| call.method == *name) =>
            {
                for argument in &mut call.args {
                    let original = argument.clone();
                    *argument = syn::parse_quote_spanned!(argument.span()=> &(#original));
                }
            }
            _ => {}
        }
    }
}

/// Preserve original token spans; normalize only the GPU-specific surface syntax.
/// A malformed body is diagnosed by the primary frontend and may have no checking body.
pub fn function(source: &SourceFunction) -> TokenStream {
    let Ok(mut body) = syn::parse2::<syn::Block>(source.body.clone()) else {
        return TokenStream::new();
    };
    let mut sig = source.sig.clone();
    Normalize.visit_signature_mut(&mut sig);
    Normalize.visit_block_mut(&mut body);
    let span = source.sig.ident.span();
    quote_spanned! {span=>
        #[allow(dead_code, unused_imports, unused_variables, unused_mut, unreachable_code, unused_parens, non_snake_case)]
        #sig {
            use ::mimir::__check::*;
            #body
        }
    }
}

/// An anonymous scope keeps original function names (and helper resolution)
/// without changing the public kernel handles or introducing editor-only cfgs.
pub fn scope(functions: impl IntoIterator<Item = TokenStream>) -> TokenStream {
    let functions: Vec<_> = functions.into_iter().collect();
    quote! { const _: () = { #(#functions)* }; }
}
