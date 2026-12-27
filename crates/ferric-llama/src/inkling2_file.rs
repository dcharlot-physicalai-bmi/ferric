//! **Inkling 2's experts read from the model file**: a child of `inkling2`, used by its device path
//! (`inkling2_dev.rs`) for the layers whose experts were left there ([`super::leave_experts_in_file`]).
//!
//! They are 13.8 of Inkling-2-Mini's 15 GB, and a token uses 8 of the 128 in each of 24 layers, three times over in
//! the twelve that loop. Each is two spans of the mapped file (`ferric_tensor::filew`), held by how often it is
//! chosen and let go when there is a bound. The router's choice comes back to the host before the spans it
//! names are bound: one round trip per layer visit, 48 a token, which is what this costs. The kernels are the slab
//! kernels with the reads of a block changed, so the results are the packed path's bit for bit
//! (`scripts/inkling2_file_check.sh`).
use super::dev::Work;
use ferric_core::Context;
use ferric_tensor::dtype::ink2::{self, BindGroup, Buffer, Kernels};
use ferric_tensor::filew::{self, QFile};
use std::sync::Arc;

/// All experts of one layer left in the model file, a span for each expert's gate|up and one for its down.
pub(super) struct FileExperts {
    spans: Vec<[QFile; 2]>,
    /// Which of [`ink2::FILE_FORMS`] they have.
    pub form: usize,
    scale: Buffer,
    /// Where a row's spans start, for [`ink2::FileKernels::row`].
    at: [Buffer; 2],
}
impl FileExperts {
    /// The two tensors: `(name, rows, columns)` of an expert.
    fn parts((_, ff, d): (usize, usize, usize)) -> [(&'static str, usize, usize); 2] { [("ffn_gate_up_exps", 2 * ff, d), ("ffn_down_exps", d, ff)] }

    /// Whether they are to stay in the file, and the file has them in a form there are kernels for.
    pub fn can_open(ctx: &Context, g: &impl super::GgufSource, il: usize, n_used: usize, shape: (usize, usize, usize)) -> bool {
        super::experts_in_file() && crate::qwen35::file_weights() && ink2::FileKernels::runs_on(ctx, n_used) && Self::form(g, il, shape).is_some()
    }
    fn form(g: &impl super::GgufSource, il: usize, shape: (usize, usize, usize)) -> Option<usize> {
        let [up, down] = Self::parts(shape).map(|(name, rows, cols)| {
            let name = format!("blk.{il}.{name}.weight");
            let t = g.tensor(&name).filter(|t| t.dims == [cols as u64, rows as u64, shape.0 as u64])?;
            // The kernels index a span from a word boundary, and an expert must be whole blocks.
            ferric_gguf::type_size(t.ggml_type, cols).ok().filter(|row| (row * rows).is_multiple_of(4))?;
            g.tensor_file_range(&name).map(|_| (t.ggml_type, cols))
        });
        let ((up, d), (down, ff)) = (up?, down?);
        ink2::FILE_FORMS.iter().position(|f| *f == (up, down)).filter(|f| { let (up, down) = [(64, 64), (256, 32), (32, 32)][*f]; d % up == 0 && ff % down == 0 })
    }

    /// After [`Self::can_open`].
    pub fn open(ctx: &Arc<Context>, g: &impl super::GgufSource, il: usize, scale: &[f32], shape: (usize, usize, usize)) -> Result<FileExperts, String> {
        let [up, down] = Self::parts(shape).map(|(name, rows, cols)| -> Result<Vec<QFile>, String> {
            let name = format!("blk.{il}.{name}.weight");
            let (path, off, _) = g.tensor_file_range(&name).ok_or_else(|| format!("{name}: not in a file"))?;
            let map = crate::qwen35::file_map(path).ok_or_else(|| format!("{name}: its file could not be mapped"))?;
            let per = rows * ferric_gguf::type_size(g.tensor(&name).ok_or("no such tensor")?.ggml_type, cols)?;
            Ok((0..shape.0).map(|e| QFile::bytes(ctx, &map, off + (e * per) as u64, per).chosen()).collect())
        });
        Ok(FileExperts { spans: up?.into_iter().zip(down?).map(|(u, d)| [u, d]).collect(), scale: ink2::weights(ctx, scale),
                         form: Self::form(g, il, shape).ok_or("experts in a form that is not read from a file")?, at: Self::places(ctx) })
    }

    fn places(ctx: &Context) -> [Buffer; 2] { [0; 2].map(|_| ink2::uniform(ctx, &[0; 12])) }

    /// The experts of `t` rows, chosen as `sel` says (`[t][w | id]`, just read back), into `w.moe`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, ctx: &Context, k: &Kernels, fk: &ink2::FileKernels, w: &Work, sum: &BindGroup, sel: &[f32], t: usize) {
        let c = &k.dims;
        let ids: Vec<u32> = sel.chunks_exact(2 * c.n_used).flat_map(|r| r[c.n_used..].iter().map(|e| *e as u32)).collect();
        let (order, tiles, experts) = ink2::group_picks(&ids);
        // Known now and needed at once: what the drive still has is read together, before anything waits for it.
        filew::bring_in(experts.iter().flat_map(|(e, _, _)| &self.spans[*e]));
        let hold = |e: usize, uses: usize| self.spans[e].each_ref().map(|s| s.bind(uses));
        // Only NVFP4 experts have a kernel that reads a weight once for several rows, as it is with the slabs.
        if t == 1 || self.form != 0 {
            for (row, ids) in ids.chunks_exact(c.n_used).enumerate() {
                let held: Vec<ink2::ExpertSpans> = ids.iter().map(|e| hold(*e as usize, 1)).collect();
                let own;
                let at = if t == 1 { &self.at } else { own = Self::places(ctx); &own };
                fk.row(ctx, c, self.form, row, &held, &w.fx, &self.scale, &w.selw, &w.act, &w.moe, at);
            }
            return;
        }
        ink2::upload_words(ctx, &w.order, &order);
        ink2::upload_words(ctx, &w.tiles, tiles.as_flattened());
        for (e, first, n) in experts {
            let uses = tiles[first..first + n].iter().map(|t| t[1] as usize).sum();
            fk.expert(ctx, c, &hold(e, uses), (first, n), &w.fx, &self.scale, &w.act, &w.each, &w.order, &w.tiles);
        }
        k.sum.go(ctx, sum, (c.d.div_ceil(64), t, 1));
    }
}
