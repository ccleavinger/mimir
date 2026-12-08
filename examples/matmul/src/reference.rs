//! Example-only f64 reference calculated from the quantized GPU inputs.
use crate::{benchmark::Shape, Result};

pub struct Reference {
    values: Vec<f64>,
    tolerances: Vec<f64>,
    columns: usize,
}

impl Reference {
    pub fn new(a: &[f32], b: &[f32], shape: Shape) -> Self {
        let Shape { m, n, k } = shape;
        let mut values = Vec::with_capacity(shape.output_len());
        let mut tolerances = Vec::with_capacity(shape.output_len());
        let keps = k as f64 * f32::EPSILON as f64;
        let gamma = keps / (1.0 - keps);
        for row in 0..m {
            for col in 0..n {
                let mut sum = 0.0f64;
                let mut scale = 0.0f64;
                for inner in 0..k {
                    let product =
                        a[(row * k + inner) as usize] as f64 * b[(inner * n + col) as usize] as f64;
                    sum += product;
                    scale += product.abs();
                }
                values.push(sum);
                // Scale by the sum of absolute products, so cancellation does
                // not turn a small relative result error into a false failure.
                tolerances.push(2.0 * gamma * scale + 1e-6);
            }
        }
        Self {
            values,
            tolerances,
            columns: n as usize,
        }
    }

    pub fn verify(&self, result: &[f32]) -> Result<f64> {
        if result.len() != self.values.len() {
            return Err("GPU readback has the wrong element count".into());
        }
        let mut max_error = 0.0f64;
        for (index, ((actual, expected), tolerance)) in result
            .iter()
            .zip(&self.values)
            .zip(&self.tolerances)
            .enumerate()
        {
            let actual = *actual as f64;
            let error = (actual - expected).abs();
            if !actual.is_finite() || error > *tolerance {
                return Err(format!(
                    "verification failed at [{},{}]: GPU={actual}, reference={expected}, tolerance={tolerance}",
                    index / self.columns, index % self.columns,
                ).into());
            }
            max_error = max_error.max(error);
        }
        Ok(max_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir::{BF16, F16};

    #[test]
    fn quantized_reference_and_error_detection() {
        fn check<T: Copy>(encode: fn(f32) -> T, decode: fn(T) -> f32) {
            let a = [1.0003f32, -2.0007, 0.3333].map(|v| decode(encode(v)));
            let b = [3.0004f32, 1.0002, -4.0009].map(|v| decode(encode(v)));
            let expected = a
                .iter()
                .zip(b)
                .map(|(a, b)| *a as f64 * b as f64)
                .sum::<f64>() as f32;
            let reference = Reference::new(&a, &b, Shape { m: 1, n: 1, k: 3 });
            reference.verify(&[expected]).unwrap();
            assert!(reference.verify(&[expected + 0.1]).is_err());
            assert!(reference.verify(&[]).is_err());
        }
        check(F16::from_f32, F16::to_f32);
        check(BF16::from_f32, BF16::to_f32);
    }

    #[test]
    fn cancellation_rectangular_indexing_and_nonfinite_outputs() {
        let reference = Reference::new(
            &[1.0, 1.0],
            &[1.0, 2.0, -1.0, 3.0],
            Shape { m: 1, n: 2, k: 2 },
        );
        reference.verify(&[0.0, 5.0]).unwrap();
        assert!(reference.verify(&[5.0, 0.0]).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(reference.verify(&[bad, 5.0]).is_err());
        }
    }
}
