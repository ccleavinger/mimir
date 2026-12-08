//! Runtime failures retain a machine-readable category and backend context.
use crate::KernelHash;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionErrorKind {
    InvalidRequest,
    Unsupported,
    Compiler,
    ResourceExhausted,
    Backend,
    DeviceLost,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendFailure {
    pub backend: &'static str,
    pub operation: String,
    pub code: i64,
}
#[derive(Debug, Clone)]
pub struct ExecutionError {
    message: String,
    pub kind: ExecutionErrorKind,
    pub backend: Option<BackendFailure>,
    pub kernel: Option<KernelHash>,
    source: Option<Arc<dyn std::error::Error + Send + Sync>>,
}
impl ExecutionError {
    pub fn new(message: String) -> Self {
        Self {
            message,
            kind: ExecutionErrorKind::InvalidRequest,
            backend: None,
            kernel: None,
            source: None,
        }
    }
    pub fn message(&self) -> &str {
        &self.message
    }
    pub fn with_kind(mut self, kind: ExecutionErrorKind) -> Self {
        self.kind = kind;
        self
    }
    pub fn with_backend(
        mut self,
        backend: &'static str,
        operation: impl Into<String>,
        code: i64,
    ) -> Self {
        self.kind = ExecutionErrorKind::Backend;
        self.backend = Some(BackendFailure {
            backend,
            operation: operation.into(),
            code,
        });
        self
    }
    pub fn with_kernel(mut self, kernel: KernelHash) -> Self {
        self.kernel = Some(kernel);
        self
    }
    pub fn with_source(mut self, source: impl std::error::Error + Send + Sync + 'static) -> Self {
        self.source = Some(Arc::new(source));
        self
    }
}
impl std::fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Mimir execution: {}", self.message)
    }
}
impl std::error::Error for ExecutionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source
            .as_ref()
            .map(|e| e.as_ref() as &(dyn std::error::Error + 'static))
    }
}
