#![cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]

#[path = "../src/driver.rs"]
mod driver;

#[allow(dead_code)]
mod cuda_runtime {
    include!("../src/cuda.rs");

    mod mock_driver_tests {
        include!("common/cuda_runtime.rs");
    }
}
