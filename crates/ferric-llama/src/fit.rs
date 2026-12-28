//! **What a model will hold, before it is loaded.**
//!
//! [`survey`] runs a family's own loader on a source that knows every tensor and hands out zeros in place
//! of the large ones, while `ferric_tensor::survey` keeps the loader's device weights from being made. What
//! comes back is how many bytes the loader copies into memory and how many it leaves in the model file:
//! the loader's answer, not a list kept beside it, so a family that starts (or stops) packing a tensor
//! is seen to the next time it is asked.
//!
//! What a sequence carries is each family's own to say (`state_bytes`), since it is made by the forward
//! pass and not by the loader.
use ferric_gguf::{GgufSource, Meta, TensorInfo};
use ferric_tensor::survey::Made;
use std::cell::Cell;
use std::collections::HashMap;

/// Tensors up to this many bytes are handed to the loader as they are: loaders check values in some of
/// them (scales, rotary tables), and never in a weight matrix.
const REAL: usize = 1 << 20;

/// What loading a model takes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Need {
    /// Bytes the loader copies into memory and keeps, whatever is bounded.
    pub copied: u64,
    /// Bytes of weights it leaves in the model file; of those, a mixture's experts.
    pub filed: u64,
    pub filed_experts: u64,
    /// The largest weight left in the file, and the largest tensor read into memory at once.
    pub largest_filed: u64,
    pub largest_copied: u64,
    /// What the driver takes for this way of running past [`RUNTIME`].
    pub driver: u64,
}
impl Need {
    /// Every weight the model uses, wherever it is.
    pub fn weights(&self) -> u64 { self.copied + self.filed }
}

const MB: u64 = 1 << 20;
/// What the runtime takes beside weights and sequences once it has run, whatever the model: compiled
/// kernels, small constant buffers, a request in hand, and some 300 MB in which Apple's driver keeps small
/// buffers (heaps of 16 MB, twenty or so, however little is in them). Measured on an M3 Ultra. On Vulkan it is the
/// ends of the blocks device memory is taken in, and more in the driver and in the process itself: 0.9 to 1.0 GB
/// with Qwen4 on a Radeon 8060S and on an NVIDIA Thor.
pub const RUNTIME: u64 = if cfg!(target_os = "macos") { 420 * MB } else { 1000 * MB };
/// And per word of the vocabulary: the tokenizer's tables.
pub const PER_TOKEN: u64 = 420;
/// The least working memory a forward pass is given.
pub const LEAST_WORK: u64 = 64 * MB;

/// What stays in memory once a model has run, sequences and the weights it leaves in the file aside.
pub fn stays(need: &Need, n_vocab: usize) -> u64 { need.copied + RUNTIME + need.driver + PER_TOKEN * n_vocab as u64 }
/// And while it runs, with sequences of `state` bytes.
pub fn takes(need: &Need, n_vocab: usize, state: u64) -> u64 { stays(need, n_vocab) + LEAST_WORK + state }

/// A source with a file's names, shapes and metadata and none of its weights.
pub struct Dry<'a, G> { of: &'a G, read: Cell<u64>, largest: Cell<u64>, /** The survey it was made for. */ depth: usize }

impl<'a, G: GgufSource> Dry<'a, G> {
    pub fn new(of: &'a G) -> Dry<'a, G> { Dry { of, read: Cell::new(0), largest: Cell::new(0), depth: ferric_tensor::survey::depth() + 1 } }

    /// `bytes` were asked for: are they few enough to read?
    fn real(&self, bytes: usize) -> bool {
        // A survey inside this one reads through this source too, and what it reads is not kept.
        if ferric_tensor::survey::depth() == self.depth {
            self.read.set(self.read.get() + bytes as u64);
            self.largest.set(self.largest.get().max(bytes as u64));
        }
        bytes <= REAL
    }
    fn info(&self, name: &str) -> Result<(usize, u32), String> {
        let t = self.of.tensor(name).ok_or_else(|| format!("no tensor '{name}'"))?;
        Ok((t.dims.iter().product::<u64>() as usize, t.ggml_type))
    }

    /// What the loader that was run on this source asked for and made.
    ///
    /// What is read is kept, on the host or in a device buffer of about the same size; what was widened on
    /// the way to the device is larger there. The two counts are of the same weights, so the larger one
    /// is taken and not their sum. What went past this source is beside both.
    fn need(&self, made: Made) -> Need {
        Need { copied: self.read.get().max(made.copied) + made.straight, filed: made.filed, filed_experts: made.filed_chosen,
               largest_filed: made.largest, largest_copied: self.largest.get(), driver: made.driver }
    }
}

impl<G: GgufSource> GgufSource for Dry<'_, G> {
    fn metadata(&self) -> &HashMap<String, Meta> { self.of.metadata() }
    fn tensor(&self, name: &str) -> Option<&TensorInfo> { self.of.tensor(name) }
    fn raw(&self, name: &str) -> Result<Vec<u8>, String> {
        let (n, ty) = self.info(name)?;
        let bytes = ferric_gguf::type_size(ty, n)?;
        if self.real(bytes) { self.of.raw(name) } else { Ok(vec![0; bytes]) }
    }
    fn dequant(&self, name: &str) -> Result<Vec<f32>, String> {
        let (n, _) = self.info(name)?;
        if self.real(n * 4) { self.of.dequant(name) } else { Ok(vec![0.0; n]) }
    }
    fn raw_range(&self, name: &str, off: u64, dst: &mut [u8]) -> Result<(), String> {
        if self.real(dst.len()) { return self.of.raw_range(name, off, dst); }
        dst.fill(0);
        Ok(())
    }
    fn tensor_file_range(&self, name: &str) -> Option<(std::path::PathBuf, u64, u64)> { self.of.tensor_file_range(name) }
    fn unlock_prism_hadamard(&self) -> bool { self.of.unlock_prism_hadamard() }
}

/// Run the loader `load` on `g`'s names and shapes and say what it would hold. The model it returns has
/// the real one's configuration and one row of each weight: ask it things, run nothing on it.
pub fn survey<G: GgufSource, M>(g: &G, load: impl FnOnce(&Dry<'_, G>) -> Result<M, String>) -> Result<(M, Need), String> {
    let dry = Dry::new(g);
    let (m, made) = ferric_tensor::survey::survey(|| load(&dry));
    Ok((m?, dry.need(made)))
}
