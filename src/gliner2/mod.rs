//! Zero-shot named entity recognition with GLiNER2 on ONNX Runtime.

mod engine;
mod processor;

pub use engine::{Engine, Params};
pub use processor::Label;
