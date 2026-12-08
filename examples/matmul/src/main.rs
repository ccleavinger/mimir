//! Scalar and portable tile matrix multiplication using Mimir's kernel APIs.
use clap::{CommandFactory, Parser};
use matmul::{benchmark, cli, output};
use std::process::ExitCode;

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
        args.backend,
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
