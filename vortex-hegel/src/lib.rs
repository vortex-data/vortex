// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The `#[vortex_hegel::test]` attribute for Hegel property tests.
//!
//! It takes the same arguments as `#[hegel::test]` and expands to it, with one change: the number
//! of test cases is multiplied by the `VORTEX_HEGEL_SCALE` environment variable, read when the
//! test runs. Without the variable a test runs exactly the cases it asks for, so pull request CI
//! is unchanged. The nightly workflow, `.github/workflows/hegel-nightly.yml`, sets it to run every
//! property test far longer than pull requests can afford.
//!
//! hegeltest has no setting that raises a count written in the attribute, which is why this
//! wrapper exists.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::Expr;
use syn::Ident;
use syn::Token;
use syn::parse::Parse;
use syn::parse::ParseStream;
use syn::parse_macro_input;

/// The number of test cases hegeltest runs when a test does not set `test_cases`.
const HEGEL_DEFAULT_TEST_CASES: u64 = 100;

/// The `name = value` arguments of the attribute.
struct Args(Vec<(Ident, Expr)>);

impl Parse for Args {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut args = Vec::new();
        while !input.is_empty() {
            if !(input.peek(Ident) && input.peek2(Token![=])) {
                return Err(input.error(
                    "expected `name = value`; #[vortex_hegel::test] does not take a settings \
                     expression",
                ));
            }
            let name: Ident = input.parse()?;
            input.parse::<Token![=]>()?;
            args.push((name, input.parse()?));
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        Ok(Self(args))
    }
}

/// A Hegel property test whose case count scales with `VORTEX_HEGEL_SCALE`.
///
/// Use it exactly like `#[hegel::test]`:
///
/// ```ignore
/// #[vortex_hegel::test(test_cases = 50, print_blob = true)]
/// fn round_trips(tc: hegel::TestCase) { ... }
/// ```
///
/// The test runs `test_cases` (default 100) times `VORTEX_HEGEL_SCALE` (default 1) cases.
#[proc_macro_attribute]
pub fn test(attr: TokenStream, item: TokenStream) -> TokenStream {
    let Args(args) = parse_macro_input!(attr as Args);
    let item = TokenStream2::from(item);

    let mut base: Option<Expr> = None;
    let mut rest = Vec::with_capacity(args.len());
    for (name, value) in args {
        if name == "test_cases" {
            base = Some(value);
        } else {
            rest.push(quote! { #name = #value });
        }
    }
    let base = base.map_or_else(|| quote! { #HEGEL_DEFAULT_TEST_CASES }, |b| quote! { #b });

    quote! {
        #[::hegel::test(
            test_cases = {
                let base: u64 = #base;
                match ::std::env::var("VORTEX_HEGEL_SCALE") {
                    Ok(scale) => base.saturating_mul(scale.parse::<u64>().unwrap_or_else(|_| {
                        panic!("VORTEX_HEGEL_SCALE must be a positive integer, got {scale:?}")
                    })),
                    Err(_) => base,
                }
            }
            #(, #rest)*
        )]
        #item
    }
    .into()
}
