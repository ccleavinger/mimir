//! Reconstruct Rust checking items from the operation and engine metadata.
use mimir_ir::{
    engines::{MatrixMethod, ENGINES, ENGINE_CHECKING},
    flat::{MatrixRole, ScalarType},
    operations::{
        self, ArgumentPassing, CheckingAccess, CheckingVisibility, Element, ElementBound, Kind,
        OperandRule, Operation,
    },
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};

pub(crate) fn intrinsics() -> TokenStream {
    operations::OPERATIONS
        .iter()
        .map(|&operation| {
            let name = format_ident!("{}", operation.name);
            let signature = Signature::new(operation, None);
            let declaration = signature.declaration(&name, None, operation.checking.trap);
            let docs = operation.checking.docs;
            quote! {
                #(#[doc = #docs])*
                #declaration
            }
        })
        .collect()
}

fn operation_exports(
    parent: TokenStream,
    exported: impl Fn(operations::Checking) -> bool,
) -> TokenStream {
    let names = operations::OPERATIONS.iter().filter_map(|operation| {
        exported(operation.checking).then(|| format_ident!("{}", operation.name))
    });
    quote!(#(pub use #parent::#names;)*)
}

pub(crate) fn checking_exports() -> TokenStream {
    operation_exports(quote!(tile), |checking| checking.export_in_checking)
}

struct Signature {
    visibility: TokenStream,
    generics: TokenStream,
    arguments: Vec<TokenStream>,
    result: TokenStream,
}

impl Signature {
    fn new(operation: Operation, specialized_element: Option<ScalarType>) -> Self {
        let visibility = match operation.checking.visibility {
            CheckingVisibility::Public => quote!(pub),
            CheckingVisibility::Crate => quote!(pub(crate)),
            CheckingVisibility::Private => quote!(),
        };
        let element = match specialized_element {
            Some(ScalarType::F16) => quote!(crate::F16),
            Some(ScalarType::BF16) => quote!(crate::BF16),
            Some(_) => unreachable!("engine spec accepts only F16 and BF16 matrix inputs"),
            None => quote!(T),
        };
        let operands = operation.operands();
        let mut generics = Vec::new();
        if specialized_element.is_none()
            && operands
                .iter()
                .any(|rule| matches!(rule.element, Element::T))
        {
            generics.push(match operation.checking.element_bound {
                ElementBound::Unbounded => quote!(T),
                ElementBound::Copy => quote!(T: Copy),
            });
        }

        let arguments = operands
            .iter()
            .zip(operation.checking.argument_passing)
            .enumerate()
            .map(|(index, (rule, passing))| {
                if matches!(
                    rule.kind,
                    Kind::MemoryTile {
                        checking_access: CheckingAccess::Generic,
                        ..
                    }
                ) {
                    let access = format_ident!("A{index}");
                    generics.push(quote!(#access));
                }
                let name = format_ident!("_{}", rule.name);
                let ty = operand_type(rule, index, &element);
                let mode = reference_prefix(*passing);
                quote!(#name: #mode #ty)
            })
            .collect();

        let result = operation
            .result_from
            .map(|index| {
                let ty = operand_type(&operands[index], index, &element);
                quote!(-> #ty)
            })
            .unwrap_or_default();
        let generics = if generics.is_empty() {
            quote!()
        } else {
            quote!(<#(#generics),*>)
        };
        Self {
            visibility,
            generics,
            arguments,
            result,
        }
    }

    fn declaration(
        &self,
        name: &proc_macro2::Ident,
        receiver: Option<ArgumentPassing>,
        trap: &str,
    ) -> TokenStream {
        let Self {
            visibility,
            generics,
            arguments,
            result,
        } = self;
        let receiver = receiver.map(|passing| {
            let mode = reference_prefix(passing);
            quote!(#mode self,)
        });
        quote! {
            #visibility fn #name #generics (#receiver #(#arguments),*) #result {
                unimplemented!(#trap)
            }
        }
    }
}

pub(crate) fn reference_prefix(passing: ArgumentPassing) -> TokenStream {
    match passing {
        ArgumentPassing::Value => quote!(),
        ArgumentPassing::Borrow => quote!(&),
        ArgumentPassing::BorrowMut => quote!(&mut),
    }
}

fn operand_type(rule: &OperandRule, index: usize, generic: &TokenStream) -> TokenStream {
    let element = match rule.element {
        Element::T => generic.clone(),
        Element::F32 => quote!(f32),
    };
    match rule.kind {
        Kind::MemoryTile {
            checking_access, ..
        } => {
            let access = match checking_access {
                CheckingAccess::Generic => {
                    let name = format_ident!("A{index}");
                    quote!(#name)
                }
                CheckingAccess::ReadOnly => quote!(mem::ReadOnly),
                CheckingAccess::ReadWrite => quote!(mem::ReadWrite),
            };
            quote!(MemTile<'_, #element, #access>)
        }
        Kind::RegisterTile { role, .. } => {
            let role = match role {
                MatrixRole::MatrixA => quote!(MatrixA),
                MatrixRole::MatrixB => quote!(MatrixB),
                MatrixRole::Accumulator => quote!(Accumulator),
            };
            quote!(RegTile<#role, #element>)
        }
    }
}

fn matrix_method(method: &MatrixMethod) -> TokenStream {
    let operation = operations::operation(method.checking.operation)
        .expect("engine spec references a known operation");
    let signature = Signature::new(operation, Some(method.input));
    let name = format_ident!("{}", method.name);
    signature.declaration(
        &name,
        Some(method.checking.receiver),
        ENGINE_CHECKING.matrix_trap,
    )
}

pub(crate) fn engines() -> TokenStream {
    let spec = ENGINE_CHECKING;
    let module = format_ident!("{}", spec.module);
    let capability = format_ident!("{}", spec.capability_type);
    let capable = format_ident!("{}", spec.capable_variant);
    let fallback = format_ident!("{}", spec.fallback_variant);
    let query = format_ident!("{}", spec.query);
    let require = format_ident!("{}", spec.require);
    let unsupported = format_ident!("{}", spec.unsupported);
    let sealed = format_ident!("{}", spec.sealed_module);
    let seal = format_ident!("{}", spec.sealed_trait);
    let field = format_ident!("{}", spec.witness_field);
    let query_receiver = reference_prefix(spec.query_receiver);
    let require_receiver = reference_prefix(spec.require_receiver);
    let query_trap = spec.query_trap;
    let require_trap = spec.require_trap;
    let unsupported_trap = spec.unsupported_trap;
    let capability_derives = spec.copy_capability.then(|| quote!(#[derive(Clone, Copy)]));
    let witness_derives = spec.copy_witnesses.then(|| quote!(#[derive(Clone, Copy)]));
    let mut exports = vec![capability.clone()];
    let mut engines = Vec::new();
    for engine in ENGINES {
        let name = format_ident!("{}", engine.name);
        let ty = format_ident!("{}", engine.rust_type);
        let bound = format_ident!("{}", engine.rust_bound);
        exports.extend([name.clone(), ty.clone(), bound.clone()]);
        let witnesses = engine
            .witnesses
            .iter()
            .map(|witness| {
                let ty = format_ident!("{}", witness.name);
                exports.push(ty.clone());
                let methods = witness.matrix_methods.iter().map(matrix_method);
                quote! {
                    #witness_derives
                    pub struct #ty { #field: () }
                    impl #sealed::#seal for #ty {}
                    impl #bound for #ty {}
                    impl #ty {
                        pub fn #require(#require_receiver self) {
                            unimplemented!(#require_trap)
                        }
                        #(#methods)*
                    }
                }
            })
            .collect::<Vec<_>>();
        engines.push(quote! {
            pub trait #bound: #sealed::#seal {}
            pub struct #ty;
            #[allow(non_upper_case_globals)]
            pub const #name: #ty = #ty;
            impl #ty {
                pub fn #query<I: #bound>(#query_receiver self) -> #capability<I> {
                    unimplemented!(#query_trap)
                }
            }
            #(#witnesses)*
        });
    }
    let exports = spec
        .export_symbols
        .then(|| quote!(pub use #module::{#(#exports),*};));
    quote! {
        pub mod #module {
            use crate::{Accumulator, MatrixA, MatrixB, RegTile};
            #capability_derives
            pub enum #capability<T> { #capable(T), #fallback }
            pub(super) mod #sealed { pub trait #seal {} }
            pub fn #unsupported(_message: &str) -> ! {
                unimplemented!(#unsupported_trap)
            }
            #(#engines)*
        }
        #exports
    }
}

pub(crate) fn root_export() -> TokenStream {
    let spec = ENGINE_CHECKING;
    let engine = spec.export_module.then(|| {
        let module = format_ident!("{}", spec.module);
        quote!(pub use checking::#module;)
    });
    let operations = operation_exports(quote!(checking), |checking| checking.export_at_root);
    quote!(#engine #operations)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operand_and_result_metadata_drive_signature_and_call_passthrough() {
        let mut operation = operations::MATMUL_ADD;
        operation.result_from = Some(0);
        operation.checking.visibility = CheckingVisibility::Crate;
        operation.checking.argument_passing = &[
            ArgumentPassing::Value,
            ArgumentPassing::BorrowMut,
            ArgumentPassing::Borrow,
        ];
        operation.checking.trap = "test trap";

        let signature = Signature::new(operation, None);
        let name = format_ident!("{}", operation.name);
        let actual = signature.declaration(&name, None, operation.checking.trap);
        let expected = quote! {
            pub(crate) fn matmul_add<T>(
                _a: RegTile<MatrixA, T>,
                _b: &mut RegTile<MatrixB, T>,
                _accumulator: &RegTile<Accumulator, f32>
            ) -> RegTile<MatrixA, T> {
                unimplemented!("test trap")
            }
        };
        assert_eq!(actual.to_string(), expected.to_string());

        let mut call: syn::ExprCall = syn::parse_quote!(matmul_add(a, b, acc));
        crate::checking::rewrite_arguments(&mut call.args, operation.checking.argument_passing);
        assert_eq!(
            quote!(#call).to_string(),
            quote!(matmul_add(a, &mut (b), &(acc))).to_string()
        );
    }

    #[test]
    fn engine_method_format_drives_both_matrix_input_types() {
        let (_, method) = mimir_ir::engines::matrix_intrinsic("mma_f16_m16n8k16").unwrap();
        let expected = quote! {
            pub fn mma_f16_m16n8k16(
                &self,
                _a: &RegTile<MatrixA, crate::F16>,
                _b: &RegTile<MatrixB, crate::F16>,
                _accumulator: &RegTile<Accumulator, f32>
            ) -> RegTile<Accumulator, f32> {
                unimplemented!("CUDA warp matrix intrinsic")
            }
        };
        assert_eq!(matrix_method(method).to_string(), expected.to_string());

        let mut method = *method;
        method.input = ScalarType::BF16;
        let instantiated = matrix_method(&method).to_string();
        assert_eq!(instantiated.matches("BF16").count(), 2);
        assert_eq!(instantiated.matches("f32").count(), 2);
    }
}
