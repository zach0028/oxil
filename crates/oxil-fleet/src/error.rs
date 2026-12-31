//! Error types for the fleet supervisor.

use std::fmt;

/// Errors surfaced by the fleet supervisor.
#[derive(Debug)]
pub enum FleetError {
    /// The seats config failed validation.
    Config(String),
    /// A filesystem or process operation failed, with context.
    Io {
        /// What the supervisor was attempting.
        context: String,
        /// Underlying OS error.
        source: std::io::Error,
    },
    /// The seats config could not be parsed as JSON.
    Json(serde_json::Error),
    /// A runtime supervisor failure.
    Message(String),
}

impl fmt::Display for FleetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(message) => write!(f, "config error: {message}"),
            Self::Io { context, source } => write!(f, "{context}: {source}"),
            Self::Json(source) => write!(f, "config parse error: {source}"),
            Self::Message(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for FleetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Json(source) => Some(source),
            Self::Config(_) | Self::Message(_) => None,
        }
    }
}

impl From<serde_json::Error> for FleetError {
    fn from(source: serde_json::Error) -> Self {
        Self::Json(source)
    }
}

/// Builds a config validation error.
pub(crate) fn config_error(message: impl Into<String>) -> FleetError {
    FleetError::Config(message.into())
}

/// Builds an I/O error with the operation that failed.
pub(crate) fn io_error(context: impl Into<String>, source: std::io::Error) -> FleetError {
    FleetError::Io {
        context: context.into(),
        source,
    }
}
