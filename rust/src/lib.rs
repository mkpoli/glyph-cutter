//! Cut square character crops out of scanned classical books.

pub use anyhow::{Error, Result};

#[cfg(feature = "native")]
pub mod annotate;
pub mod bounds;
pub mod classify;
#[cfg(feature = "native")]
pub mod cli;
#[cfg(feature = "native")]
pub mod codec;
pub mod crop;
pub mod cut;
pub mod cv;
pub mod detect;
#[cfg(feature = "native")]
pub mod headwords;
pub mod ink;
pub mod json;
pub mod layout;
#[cfg(feature = "native")]
pub mod models;
pub mod num;
#[cfg(feature = "native")]
pub mod onnx;
pub mod pool;
pub mod raster;
pub mod schema;
pub mod segment;
#[cfg(feature = "native")]
pub mod sources;
pub mod transcript;
pub mod typeset;
pub mod zones;
