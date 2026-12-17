//! Rust-checkable representation emitted alongside portable IR in every build.
//! This body is for Rust type checking and editor tooling, never host execution.
use crate::SourceFunction;
use mimir_ir::operations::{self, ArgumentPassing};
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
                    if let [name] = names.as_slice() {
                        if let Some(operation) = operations::operation(name) {
                            rewrite_arguments(&mut call.args, operation.checking.argument_passing);
                        }
                    }
                    if let [name, method] = names.as_slice() {
                        if let Some(method) = mimir_ir::tiles::associated_method(name, method) {
                            rewrite_tile_arguments(&mut call.args, method.parameters);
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
            syn::Expr::MethodCall(call) => {
                if let Some((_, method)) =
                    mimir_ir::engines::matrix_intrinsic(&call.method.to_string())
                {
                    if let Some(operation) = operations::operation(method.checking.operation) {
                        rewrite_arguments(&mut call.args, operation.checking.argument_passing);
                    }
                } else if let Some(method) =
                    mimir_ir::tiles::instance_method(&call.method.to_string(), call.args.len())
                {
                    rewrite_tile_arguments(&mut call.args, method.parameters);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_tile_arguments(
    args: &mut syn::punctuated::Punctuated<syn::Expr, syn::Token![,]>,
    parameters: &[mimir_ir::tiles::Parameter],
) {
    use mimir_ir::tiles::Type;
    for (arg, parameter) in args.iter_mut().zip(parameters) {
        let Type::Reference {
            target, mutable, ..
        } = parameter.ty
        else {
            continue;
        };
        let span = arg.span();
        *arg = match (target, mutable) {
            (Type::Slice(_), false) => syn::parse_quote_spanned!(span=> &(#arg)[..]),
            (Type::Slice(_), true) => syn::parse_quote_spanned!(span=> &mut (#arg)[..]),
            (_, false) => syn::parse_quote_spanned!(span=> &(#arg)),
            (_, true) => syn::parse_quote_spanned!(span=> &mut (#arg)),
        };
    }
}

pub(crate) fn rewrite_arguments(
    args: &mut syn::punctuated::Punctuated<syn::Expr, syn::Token![,]>,
    rewrites: &[ArgumentPassing],
) {
    for (arg, rewrite) in args.iter_mut().zip(rewrites) {
        let span = arg.span();
        match rewrite {
            ArgumentPassing::Value => {}
            ArgumentPassing::Borrow => *arg = syn::parse_quote_spanned!(span=> &(#arg)),
            ArgumentPassing::BorrowMut => *arg = syn::parse_quote_spanned!(span=> &mut (#arg)),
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

#[cfg(test)]
mod tests {
    #[test]
    fn checking_body_preserves_names_and_normalizes_gpu_syntax() {
        let function: mimir_rs_compiler::SourceFunction = syn::parse_str("fn test<const N:usize>(a:&mut [F16]) { #[shared] let mut stage=[0usize;N]; a[0usize]=1.0f32 as F16; }").unwrap();
        let tokens = super::function(&function);
        syn::parse2::<syn::ItemFn>(tokens.clone()).unwrap();
        let expanded = tokens.to_string();
        assert!(!expanded.contains("# [shared]"));
        assert!(expanded.contains(":: std :: vec !"));
        assert!(expanded.contains(":: mimir :: F16"));
        assert!(!expanded.contains("as usize"));
        assert!(expanded.contains(":: mimir :: __check :: cast"));
    }

    #[test]
    fn shadow_function_preserves_rust_usize_and_does_not_insert_index_or_step_casts() {
        let f: syn::Result<mimir_rs_compiler::SourceFunction> = syn::parse_str(
        "fn gpu<const N:usize>(a:&mut [u32]){let i:usize=0usize;a[i]=1u32;for j in (0usize..N).step_by(1usize){a[j]=2u32;}}",
    );
        let expanded = super::function(&f.unwrap()).to_string();
        assert!(expanded.contains("N : usize"));
        assert!(expanded.contains("i : usize"));
        assert!(!expanded.contains("as usize"));
        assert!(expanded.contains("a [i]"));
        assert!(expanded.contains("step_by (1usize)"));
    }
}
