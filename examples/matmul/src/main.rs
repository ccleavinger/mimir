//! Scalar and portable tile matrix multiplication using Mimir's kernel APIs.
mod benchmark;
mod cli;
mod cpu;
mod kernels;
mod output;
mod reference;

use clap::{CommandFactory, Parser};
use std::process::ExitCode;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> ExitCode {
    let args = cli::Args::parse();
    output::configure_colors(args.color);
    let shapes = args.shapes().unwrap_or_else(|e| {
        cli::Args::command()
            .color(args.color)
            .error(clap::error::ErrorKind::ValueValidation, e.to_string())
            .exit()
    });
    match benchmark::run(
        args.precision,
        args.algorithm,
        &shapes,
        args.iterations,
        args.details,
        args.tune.map(Into::into),
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            output::error(error.as_ref());
            ExitCode::FAILURE
        }
    }
}
