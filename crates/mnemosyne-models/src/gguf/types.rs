//! GGUF tensor types, metadata values and tensor descriptors.

/// Supported vs unsupported GGML tensor storage formats inside GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    /// 32-bit IEEE float (`id = 0`).
    F32,
    /// 16-bit IEEE float (`id = 1`).
    F16,
    /// GGML 4-bit symmetric quantization (`id = 2`, 32 elems / 18 B).
    Q4_0,
    /// GGML 4-bit asymmetric affine quantization (`id = 3`, 32 elems / 20 B).
    Q4_1,
    /// GGML 8-bit symmetric quantization (`id = 8`, 32 elems / 34 B).
    Q8_0,
    /// GGML 6-bit K-quant super-block (`id = 14`, 256 elems / 210 B).
    Q6K,
    /// Brain floating point 16-bit (`id = 30`).
    BF16,
    /// Known or unknown unsupported GGML tensor type ID (explicitly rejected on load).
    Unsupported(u32),
}

impl GgmlType {
    /// Parses numeric GGUF `ggml_type` tag.
    pub const fn from_u32(id: u32) -> Self {
        match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            8 => Self::Q8_0,
            14 => Self::Q6K,
            30 => Self::BF16,
            other => Self::Unsupported(other),
        }
    }

    /// Canonical uppercase GGUF dtype label.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q8_0 => "Q8_0",
            Self::Q6K => "Q6_K",
            Self::BF16 => "BF16",
            Self::Unsupported(id) => match id {
                6 => "Q5_0(unsupported)",
                7 => "Q5_1(unsupported)",
                10 => "Q2_K(unsupported)",
                11 => "Q3_K(unsupported)",
                12 => "Q4_K(unsupported)",
                13 => "Q5_K(unsupported)",
                _ => "UNSUPPORTED",
            },
        }
    }

    /// Block element count & byte size if supported, or `None` if unsupported.
    pub const fn block_layout(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q6K => Some((256, 210)),
            Self::Unsupported(_) => None,
        }
    }
}

/// Scalar metadata value stored in GGUF KV header.
#[derive(Debug, Clone)]
pub enum GgufMetaValue {
    /// Unsigned integer scalar (`u8`, `u16`, `u32`, `u64`).
    Uint(u64),
    /// Signed integer scalar (`i8`, `i16`, `i32`, `i64`).
    Int(i64),
    /// Floating-point scalar (`f32`, `f64`).
    Float(f64),
    /// Boolean flag.
    Bool(bool),
    /// UTF-8 string value.
    Str(String),
}

impl GgufMetaValue {
    pub(super) fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Uint(v) => usize::try_from(*v).ok(),
            Self::Int(v) if *v >= 0 => usize::try_from(*v).ok(),
            _ => None,
        }
    }

    pub(super) fn as_f32(&self) -> Option<f32> {
        match self {
            #[allow(clippy::cast_possible_truncation)]
            Self::Float(v) => Some(*v as f32),
            #[allow(clippy::cast_precision_loss)]
            Self::Uint(v) => Some(*v as f32),
            #[allow(clippy::cast_precision_loss)]
            Self::Int(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Descriptor for a single indexed GGUF tensor across shards.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    /// Shard index into the shard list of [`super::GgufArchive`].
    pub shard_idx: usize,
    /// GGML storage type.
    pub ggml_type: GgmlType,
    /// Logical row-major shape (already reversed from GGML innermost-first dims).
    pub shape: Vec<usize>,
    /// Absolute byte offset in shard file.
    pub byte_start: u64,
    /// Byte payload length in file (`checked`).
    pub nbytes: usize,
}
