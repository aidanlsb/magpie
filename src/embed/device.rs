//! Candle device / dtype selection.

use candle_core::{DType, Device};

use super::registry::BackendKind;
use crate::config::DevicePref;

/// Pick a Candle device and dtype for the given backend preference.
///
/// EmbeddingGemma 2 fused Metal kernels require BF16. Other Candle backends use
/// F32 on Metal (e.g. mxbai LayerNorm is not f16-safe). Never F16 for Gemma 2.
pub fn select_device(pref: DevicePref, backend: &BackendKind) -> (Device, DType) {
    if pref == DevicePref::Cpu {
        return (Device::Cpu, DType::F32);
    }

    #[cfg(target_os = "macos")]
    {
        match Device::new_metal(0) {
            Ok(dev) => {
                let dtype = match backend {
                    BackendKind::EmbeddingGemma2 => DType::BF16,
                    _ => DType::F32,
                };
                return (dev, dtype);
            }
            Err(e) => {
                eprintln!("magpie: Metal init failed ({e}); falling back to CPU F32");
            }
        }
    }

    let _ = backend;
    (Device::Cpu, DType::F32)
}
