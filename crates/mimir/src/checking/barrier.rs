pub fn syncthreads() {
    panic!("GPU checking intrinsic cannot execute on the host")
}

pub fn __syncthreads() {
    syncthreads()
}

pub fn barrier() {
    syncthreads()
}
