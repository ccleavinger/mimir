#[mimir::mimir_global]
pub fn same_name(values: &mut [usize]) {
    values[global_id.x] = 1usize;
}
