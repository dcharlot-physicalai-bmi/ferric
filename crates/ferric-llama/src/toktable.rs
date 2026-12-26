//! **The token embedding's stored rows**, looked up on the host one row per token: read once into memory,
//! or, when weights stay in the model file (`qwen35::file_weights`), left in its mapping, where a prompt
//! touches a few pages of what can be hundreds of megabytes. The bytes are the same either way.
use ferric_gguf::GgufSource;

pub(crate) enum TokTable {
    Owned(Vec<u8>),
    #[cfg(not(target_arch = "wasm32"))]
    File(std::sync::Arc<ferric_tensor::filew::FileMap>, u64, usize),
}

impl TokTable {
    pub fn load(g: &impl GgufSource, name: &str) -> Result<TokTable, String> {
        #[cfg(not(target_arch = "wasm32"))]
        if crate::qwen35::file_weights()
            && let Some((path, off, len)) = g.tensor_file_range(name)
            && let Some(map) = crate::qwen35::file_map(path) { return Ok(TokTable::File(map, off, len as usize)); }
        Ok(TokTable::Owned(g.raw(name)?))
    }
}

impl std::ops::Deref for TokTable {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            TokTable::Owned(v) => v,
            #[cfg(not(target_arch = "wasm32"))]
            TokTable::File(m, off, len) => m.bytes(*off, *len),
        }
    }
}
