//! Example-only single-threaded scalar CPU baseline, separate from the f64 oracle.
use crate::{
    benchmark::Shape,
    output::{ExecutionPath, RunResult, Timings},
    reference::Reference,
    Result,
};
use std::{hint::black_box, time::Instant};

fn multiply(a: &[f32], b: &[f32], c: &mut [f32], shape: Shape) {
    for row in 0..shape.m as usize {
        for col in 0..shape.n as usize {
            let mut acc = 0.0f32;
            for inner in 0..shape.k as usize {
                acc = a[row * shape.k as usize + inner]
                    .mul_add(b[inner * shape.n as usize + col], acc);
            }
            c[row * shape.n as usize + col] = acc;
        }
    }
}

pub fn benchmark(
    a: &[f32],
    b: &[f32],
    shape: Shape,
    reference: &Reference,
    iterations: u32,
) -> Result<RunResult> {
    let mut output = vec![f32::NAN; shape.output_len()];
    // Inputs are quantized and decoded before timing, and output is preallocated.
    // The opaque slice boundaries prevent elision or hoisting across samples.
    multiply(
        black_box(a),
        black_box(b),
        black_box(&mut output),
        black_box(shape),
    );
    black_box(&output);
    let mut samples = Vec::with_capacity(iterations as usize);
    for _ in 0..iterations {
        let start = Instant::now();
        multiply(
            black_box(a),
            black_box(b),
            black_box(&mut output),
            black_box(shape),
        );
        samples.push(start.elapsed());
        black_box(&output);
    }
    let max_error = reference
        .verify(&output)
        .map_err(|e| format!("CPU baseline: {e}"))?;
    Ok(RunResult {
        kernel: "CPU",
        path: ExecutionPath::Cpu,
        timings: Timings::new(&samples),
        max_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rectangular_cpu_product_overwrites_output_and_matches_reference() {
        let shape = Shape::new(2, 2, 3).unwrap();
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut output = [f32::NAN; 4];
        multiply(&a, &b, &mut output, shape);
        assert_eq!(output, [58.0, 64.0, 139.0, 154.0]);
        let result = benchmark(&a, &b, shape, &Reference::new(&a, &b, shape), 3).unwrap();
        assert!(matches!(result.path, ExecutionPath::Cpu));
        assert!(result.timings.min_ms >= 0.0 && result.timings.median_ms.is_finite());
        assert!(result.timings.min_ms <= result.timings.median_ms);
        assert_eq!(result.max_error, 0.0);
    }
}
