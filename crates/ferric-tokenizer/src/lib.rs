//! A pure-Rust byte-level BPE tokenizer (the GPT-2 / RoBERTa / tiktoken family). Byte-level means
//! every input maps losslessly to tokens and back — `decode(encode(x)) == x` for arbitrary bytes.
//! Loads the standard `vocab.json` + `merges.txt` pair. No GPU, compiles clean to wasm32.
//!
//! Pre-tokenization is the full HF SmolLM/GPT-2 ByteLevel scheme — a `Digits(individual)` split
//! followed by the GPT-2 regex (contractions, leading-space attach, multi-space runs, punctuation
//! runs), hand-rolled in `pretokenize()` to match HF `tokenizers` token-for-token. Verified against a
//! reference id-set: `cargo run -p ferric-tokenizer --example verify_tok` (6/6 identical, incl. the
//! edge cases — "don't"/"it's", "3.14"→3·.·1·4, multi-space, punctuation). (Full tiktoken/cl100k —
//! `\p{N}{1,3}` number grouping, case-insensitive contractions — is a separate regex Ferric's target
//! GGUF models, GPT-2-family all, don't use.)

use std::collections::HashMap;

/// GPT-2 byte↔printable-unicode bijection, so raw bytes can live as vocab symbols.
fn byte_to_unicode() -> Vec<char> {
    let mut bs: Vec<u16> = Vec::new();
    bs.extend(b'!' as u16..=b'~' as u16);
    bs.extend(0xA1u16..=0xAC);
    bs.extend(0xAEu16..=0xFF);
    let mut map = vec!['\0'; 256];
    let mut extra = 0u32;
    for b in 0u16..256 {
        if bs.contains(&b) {
            map[b as usize] = char::from_u32(b as u32).unwrap();
        } else {
            map[b as usize] = char::from_u32(256 + extra).unwrap();
            extra += 1;
        }
    }
    map
}

/// The 256 base byte-symbols mapped to ids 0..256 — the floor of any byte-level BPE vocab.
pub fn base_byte_vocab() -> HashMap<String, u32> {
    byte_to_unicode().iter().enumerate().map(|(i, &c)| (c.to_string(), i as u32)).collect()
}

/// Which pre-tokenizer regex a checkpoint declares, from GGUF `tokenizer.ggml.pre`.
///
/// This key was read NOWHERE in the tree until 2026-08-21, so every `tokenizer.ggml.model == "gpt2"`
/// file got the GPT-2 ByteLevel scheme — including the entire Qwen family, which declares `qwen2`.
/// The two differ in one rule that matters, and it is measurable against llama.cpp:
///
/// GPT-2 lets only a SPACE lead a word (` ?\p{L}+`). Qwen2 lets **any single non-letter, non-digit,
/// non-newline** character lead it (`[^\r\n\p{L}\p{N}]?\p{L}+`). So `Halvorsen-Reyes` is
/// `Halvorsen` + `-Reyes` under Qwen2 and `Halvorsen` + `-` + `Reyes` under GPT-2 — and the merge
/// `- Re` → `-Re`, rank 67704 in Qwen3's own table, is unreachable in the second case because merges
/// only run WITHIN a chunk. Measured: llama.cpp emits token 67960, Ferric emitted 12 then 693.
///
/// Punctuation that IS preceded by a space is unaffected — the space-punctuation rule claims it
/// first in both schemes — so `the (Reyes) buffer` tokenises identically. The divergence is exactly
/// mid-word punctuation: hyphenated names, apostrophes inside words, dotted identifiers, paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pre {
    /// HF SmolLM/GPT-2 ByteLevel.
    #[default]
    Gpt2,
    /// Qwen2/Qwen3, and anything else declaring `qwen2`.
    Qwen2,
    /// Poolside Laguna (`laguna`) — **Qwen2's rule, applied inside newline segments.**
    ///
    /// ⛔ Its `regex_exprs` has TWO entries, and the second is BYTE-IDENTICAL to Qwen2's. llama.cpp
    /// applies the list SEQUENTIALLY, each pass subdividing the previous one's spans, so the first
    /// entry `[^\n]+|[\n]+` is a PRE-SPLIT into runs of U+000A and runs of everything else, and
    /// Qwen2 then runs inside each. The delta is exactly: a pre-token may never span a '\n'.
    ///
    /// ⚠ It must be a PRE-pass, not a post-pass. Laguna is not a refinement of Qwen2 — it can MERGE
    /// what Qwen2 splits: on `";\n\r \r"` Qwen2 gives `[";\n\r", " \r"]` and Laguna gives
    /// `[";", "\n", "\r \r"]`. Splitting Qwen2's output at newlines afterwards would not reproduce it.
    Laguna,
    /// Llama 3.x and the family that shares its regex — `llama-v3`, `llama-bpe`, `falcon3`,
    /// `falcon-h1`, `pixtral`, `midm-2.0`, `lfm2`, `jina-v5-nano`.
    ///
    /// Qwen2's rule with ONE difference: digits group in runs of up to three (`\p{N}{1,3}`) instead
    /// of one at a time (`\p{N}`). That is the whole delta, and it is enough — "2026" is one token
    /// boundary under Qwen2 and another under Llama3.
    Llama3,
    /// Qwen 3.5 (`qwen35`) — Qwen2's rule with COMBINING MARKS folded into the letter run:
    /// `[\p{L}\p{M}]+` rather than `\p{L}+`. llama.cpp gives it its own pre-type
    /// (`LLAMA_VOCAB_PRE_TYPE_QWEN35`); it is not an alias for qwen2, and the difference is every
    /// script that writes with marks.
    Qwen35,
    /// Qwen4 (`qwen4`): Qwen 3.5's rule, plus a pre-token that is already a vocabulary entry is
    /// emitted whole (llama.cpp gives it `LLAMA_VOCAB_PRE_TYPE_QWEN35` with `ignore_merges = true`,
    /// read from llama-vocab.cpp at snapshot 4530d1c836d8).
    Qwen4,
    /// Tencent Hy4 (`hyv4`), and the deepseek3-llm / hunyuan-dense family it shares a regex with.
    ///
    /// Structurally unlike the other two: **no digit rule and no contraction rule**. Its six
    /// alternatives, leftmost-first:
    ///
    /// ```text
    /// [ASCII punct][A-Za-z]+          <- one chunk: `.cfg` and `-Reyes` stay whole
    /// [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    ///  ?[\p{P}\p{S}]+[\r\n]*
    /// \s*[\r\n]+
    /// \s+(?!\S)
    /// \s+
    /// ```
    ///
    /// The first alternative is the distinctive one and it is why this cannot be approximated by
    /// GPT-2: leading punctuation binds to the letters after it, so `foo.bar` is `foo` + `.bar`
    /// where GPT-2 gives `foo` + `.` + `bar`, and the merges reachable inside those chunks differ.
    Hyv4,
    /// Inkling 2 (`inkling2`): llama.cpp's GPT-4o rule, with `ignore_merges`.
    ///
    /// Read from llama.cpp snapshot `4530d1c836d8` (`LLAMA_VOCAB_PRE_TYPE_GPT4O`), as that engine
    /// RUNS it, which is not quite the regex in the model's tokenizer.json: the text is first
    /// collapsed to one byte per character class and the case classes are then the ASCII ranges
    /// `[^a-z]` and `[^A-Z]`, so only ASCII letters have a case; every other letter and every mark
    /// counts as both.
    ///
    /// ```text
    /// [^\r\n\p{L}\p{N}]? U* L+ ('s|'t|'re|'ve|'m|'ll|'d)?     U = letter or mark, not a-z
    /// [^\r\n\p{L}\p{N}]? U+ L* (the same suffix)?             L = letter or mark, not A-Z
    ///  ?[^\s\p{L}\p{N}]+[\r\n/]*
    /// \s*[\r\n]+  |  \s+(?!\S)  |  \s+
    /// ```
    ///
    /// then every run of `\p{N}` left over is cut in groups of three from the left. So `HELLOworld`
    /// is one piece, `helloWorld` two, and the contraction stays ON its word (`don't` is one piece),
    /// where Llama-3's rule cuts it off.
    ///
    /// Only the name `inkling2` maps here. llama.cpp gives the same regex to `gpt-4o` and others
    /// WITHOUT `ignore_merges`; those have not been checked and still fall open.
    Inkling2,
}

/// The `tokenizer.ggml.pre` values llama.cpp resolves to `LLAMA_VOCAB_PRE_TYPE_GPT2` — i.e. GPT-2's
/// rule EXACTLY, not something near it.
///
/// ⭐ Mapping these changes NO behaviour: they already reached `Pre::Gpt2` through the fall-open.
/// What it changes is what Ferric KNOWS. A fall-open is a value nobody has checked, and it prints a
/// warning telling the operator the tokenization will differ from llama.cpp — which for these
/// fourteen is false. Turning "accidentally right" into "verified right" removes fourteen wrong
/// warnings and shrinks the set of genuinely unmapped values to the three that really are unmapped.
///
/// ⛔ Transcribed from the reference's own arms, not inferred from the names — the rule this file
/// keeps relearning. `.reference/llama.cpp/src/llama-vocab.cpp` at `0cea36222`:
/// lines 2174-2184 (gpt-2 … modern-bert), 2201 (roberta-bpe group), 2277 (exaone4). Each was
/// followed forward to its own `pre_type = LLAMA_VOCAB_PRE_TYPE_GPT2;` rather than assumed from
/// sharing an `else if` chain.
///
/// ⚠ `gpt-2` is HYPHENATED in the reference. Ferric's own `"gpt2"` spelling is a different string,
/// so a file declaring the reference's spelling was warning about a rule Ferric had all along.
pub(crate) const GPT2_ALIASES: &[&str] = &[
    "gpt-2", "phi-2", "jina-es", "jina-de", "gigachat", "jina-v2-es", "jina-v2-de",
    "a.x-4.0", "mellum", "modern-bert", "jina-v1-en", "jina-v2-code", "roberta-bpe", "exaone4",
];

impl Pre {
    /// Map a GGUF `tokenizer.ggml.pre` value. Unknown values fall back to GPT-2, which is what the
    /// tree did unconditionally before this existed.
    /// The warning for a `tokenizer.ggml.pre` value Ferric does not implement — or `None` if it does.
    ///
    /// ⛔⛔ **llama.cpp HAS NO FALL-OPEN.** An unrecognised pre value THROWS "unknown pre-tokenizer
    /// type" (llama-vocab.cpp:2376); every value it accepts has its own arm. Ferric's `_ => Pre::Gpt2`
    /// is a deliberate divergence, and it is the mechanism that kept four shipped defects silent —
    /// `qwen35` ran on GPT-2's rule at 12/20 against the reference while the registry called that
    /// architecture Verified, because nothing anywhere said a word.
    ///
    /// ⚠ Ferric still falls open rather than refusing, on purpose: a runtime that will not load a
    /// checkpoint serves nobody, and an imperfect tokenization is usually still useful. What is NOT
    /// acceptable is doing it quietly. ONE definition of the message, called from every front end,
    /// because "the same rule in two places" is the bug this whole area keeps producing.
    pub fn fall_open_warning(pre: &str) -> Option<String> {
        if Pre::is_mapped(pre) { return None; }
        Some(format!(
            "⚠ tokenizer.ggml.pre = {pre:?} has no rule in Ferric; falling back to GPT-2's \
             pre-tokenizer. Tokenization WILL differ from llama.cpp for this checkpoint and the \
             output will still look fluent. Port the rule llama.cpp names for {pre:?} and verify with \
             scripts/tokenizer_conformance.sh — do NOT adopt whichever existing rule scores highest."))
    }

    /// Does this rule emit a pre-token verbatim when the vocabulary already holds it, skipping the
    /// merge loop? llama.cpp calls this `ignore_merges` and sets it for the LLAMA3 family.
    ///
    /// ⚠ Scoped to what has been VERIFIED against the reference. llama.cpp also sets it for DEFAULT,
    /// GPT4O, JAIS, TEKKEN, DEEPSEEK3 and others; those rules are not implemented here yet, so
    /// claiming the flag for them would be asserting behaviour for a path that does not exist.
    pub fn ignores_merges(self) -> bool { matches!(self, Pre::Llama3 | Pre::Inkling2 | Pre::Qwen4) }

    /// Is this `tokenizer.ggml.pre` value one Ferric actually IMPLEMENTS, or does it fall open?
    ///
    /// ⛔ The distinction is invisible at the call site: `from_gguf` returns a perfectly good
    /// `Pre::Gpt2` either way. This is what lets a caller — or a conformance sweep — tell "we chose
    /// GPT-2" from "we defaulted to GPT-2 because nobody taught us this one".
    pub fn is_mapped(pre: &str) -> bool {
        matches!(pre, "gpt2" | "qwen2" | "qwen35" | "qwen4" | "laguna" | "hyv4" | "deepseek3-llm" | "hunyuan-dense"
                      | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "pixtral"
                      | "midm-2.0" | "lfm2" | "jina-v5-nano" | "inkling2")
            || GPT2_ALIASES.contains(&pre)
    }

    pub fn from_gguf(pre: Option<&str>) -> Pre {
        match pre {
            // Verified-equivalent aliases: llama.cpp gives each of these GPT-2's own
            // pre-type. See GPT2_ALIASES for the line numbers each was read from.
            Some(p) if GPT2_ALIASES.contains(&p) => Pre::Gpt2,
            Some("qwen2") => Pre::Qwen2,
            // ⛔ Qwen 3.5 declares `qwen35` and llama.cpp gives it its OWN pre-type
            // (LLAMA_VOCAB_PRE_TYPE_QWEN35, llama-vocab.cpp:2223) — NOT qwen2's. Its regex is qwen2's
            // with combining marks folded into the letter run: `[\p{L}\p{M}]+` instead of `\p{L}+`
            // (unicode.cpp:608-609).
            //
            // ✅ CLOSED, and the history is kept because the SHAPE of the mistake recurs. This arm
            // used to fall open to `Pre::Gpt2` while the registry called the architecture Verified.
            // Against `llama-tokenize` on apodex-1.1-mini (pre=qwen35), 20-string multi-script corpus:
            //     Gpt2 (what this did) 12/20 · Qwen2 19/20 · Hyv4 17/20 · Qwen35 (now) 20/20
            // ⚠ The tempting fix was `=> Pre::Qwen2` at 19/20 — a HIGH SCORE ON THE WRONG RULE. Its
            // one miss was Devanagari: Rust's `char::is_alphabetic()` is TRUE for Other_Alphabetic
            // marks (U+0947) and FALSE for the virama (U+094D), so a letter run broke mid-syllable.
            // `Pre::Qwen35` now folds marks in using a real \p{M} table generated from llama.cpp's
            // own unicode-data.cpp (`unicode_classes::MARK_RANGES`, 310 ranges — LETTER 660,
            // NUMBER 137). Pinned by `marks_join_the_letter_run_under_qwen35_and_not_under_qwen2`,
            // which also pins that Qwen2 must STILL split it.
            Some("qwen35") => Pre::Qwen35,
            Some("qwen4") => Pre::Qwen4,
            Some("laguna") => Pre::Laguna,
            // The eight values llama.cpp folds into LLAMA_VOCAB_PRE_TYPE_LLAMA3 — verified in
            // llama-vocab.cpp, not inferred from the names.
            Some("llama-v3") | Some("llama-bpe") | Some("falcon3") | Some("falcon-h1")
            | Some("pixtral") | Some("midm-2.0") | Some("lfm2") | Some("jina-v5-nano") => Pre::Llama3,
            // llama.cpp maps deepseek3-llm and hunyuan-dense to the identical regex string.
            Some("hyv4") | Some("deepseek3-llm") | Some("hunyuan-dense") => Pre::Hyv4,
            Some("inkling2") => Pre::Inkling2,
            // ⚠ FALL-OPEN, AND ITS SIZE IS MEASURED. An unmapped value silently becomes GPT-2,
            // "which is what the tree did unconditionally before this existed". A survey of the 32
            // GGUFs on the development machine found 16 declaring a `pre` that lands here:
            //   qwen35 (now mapped) · default · llama-bpe · lfm2 · pixtral · llama4 · laguna · deepseek-llm
            // Each needs its own check against `llama-tokenize` before being mapped — qwen35 showed
            // why guessing by family is not safe: the obvious inference (it is a Qwen, so qwen2)
            // would have been right for English and wrong for Hindi. Use
            // `examples/pretokenizer_conformance` with a reference corpus to settle one.
            _ => Pre::Gpt2,
        }
    }
}

/// Does this `tokenizer.ggml.model` name a **SentencePiece-convention** vocabulary?
///
/// ⛔ ONE DEFINITION, because two definitions is exactly how this went wrong. `ferric-web` listed
/// `llama | gemma4 | t5`; `ferric-serve` listed `llama` alone. The same Gemma-4 file therefore got
/// scored greedy merge in the browser and byte-level BPE in the server — measured on
/// `gemma-4-E2B-it-Q8_0.gguf`: 0 of 4 prompts agreed, 28 ids where the browser emits 17, and the lone
/// `Ġ` token 245237 appeared 11 times, i.e. `[The, Ġ, capital, Ġ, of, Ġ, France, Ġ, is]`. Q8_0 was

mod unicode_classes;
pub use unicode_classes::{is_letter, is_mark, is_number_cat};

/// robust enough to answer through it, which is why it survived.
pub fn is_sentencepiece_model(model: &str) -> bool {
    matches!(model, "llama" | "gemma4" | "t5")
}

/// The fraction of `tokens` carrying SentencePiece's `▁` (U+2581) word-boundary mark.
///
/// ⭐ The list above will always be incomplete — it is a list of names, and the next SentencePiece
/// checkpoint will declare a name nobody has added yet. THIS is the check that generalises, because
/// it reads the vocabulary instead of trusting its label: a byte-level BPE vocabulary marks word
/// boundaries with `Ġ` (U+0120) and essentially never with `▁`.
pub fn sentencepiece_fraction(tokens: &[String]) -> f32 {
    if tokens.is_empty() { return 0.0; }
    tokens.iter().filter(|t| t.starts_with('\u{2581}')).count() as f32 / tokens.len() as f32
}

/// Refuse a tokenizer choice the VOCABULARY contradicts.
///
/// Call this wherever byte-level BPE is selected. A `▁`-heavy vocabulary under byte-level BPE strands
/// every space as an unjoinable token: the output stays fluent-looking and is wrong, and no shape,
/// length or round-trip check can see it. Fail closed — a wrong tokenizer is a wrong prompt, and a
/// wrong prompt is a confidently wrong answer.
pub fn check_byte_level_choice(model: &str, tokens: &[String]) -> Result<(), String> {
    let f = sentencepiece_fraction(tokens);
    if f > 0.05 {
        return Err(format!(
            "tokenizer.ggml.model = {model:?} was routed to byte-level BPE, but {:.1}% of its {} \
             tokens begin with ▁ — this is a SentencePiece vocabulary. Byte-level BPE would strand \
             every space as a lone Ġ. Add {model:?} to is_sentencepiece_model.",
            100.0 * f, tokens.len()));
    }
    Ok(())
}

pub struct Bpe {
    pre: Pre,
    encoder: HashMap<String, u32>,      // token string → id
    decoder: HashMap<u32, String>,      // id → token string
    ranks: HashMap<(String, String), u32>, // merge pair → rank (lower = merged first)
    b2u: Vec<char>,                     // byte → unicode symbol
    u2b: HashMap<char, u8>,             // inverse
}

impl Bpe {
    /// Build from an in-memory vocab (token→id) and an ordered merges list ("a b" per line).
    pub fn new(vocab: HashMap<String, u32>, merges: &[(String, String)]) -> Bpe {
        Bpe::new_with_pre(vocab, merges, Pre::Gpt2)
    }

    /// Build with an explicit pre-tokenizer. See [`Pre`] for why the choice is load-bearing.
    pub fn new_with_pre(vocab: HashMap<String, u32>, merges: &[(String, String)], pre: Pre) -> Bpe {
        let b2u = byte_to_unicode();
        let u2b = b2u.iter().enumerate().map(|(i, &c)| (c, i as u8)).collect();
        let decoder = vocab.iter().map(|(k, &v)| (v, k.clone())).collect();
        let ranks = merges.iter().enumerate().map(|(i, (a, b))| ((a.clone(), b.clone()), i as u32)).collect();
        Bpe { pre, encoder: vocab, decoder, ranks, b2u, u2b }
    }

    /// Load the standard HF/GPT-2 `vocab.json` + `merges.txt`.
    pub fn from_gpt2(vocab_json: &str, merges_txt: &str) -> Result<Bpe, String> {
        let v: serde_json::Value = serde_json::from_str(vocab_json).map_err(|e| e.to_string())?;
        let vocab: HashMap<String, u32> = v.as_object().ok_or("vocab.json not an object")?
            .iter().map(|(k, val)| (k.clone(), val.as_u64().unwrap() as u32)).collect();
        let merges: Vec<(String, String)> = merges_txt.lines()
            .filter(|l| !l.is_empty() && !l.starts_with("#version"))
            .filter_map(|l| { let mut it = l.split_whitespace(); Some((it.next()?.to_string(), it.next()?.to_string())) })
            .collect();
        Ok(Bpe::new(vocab, &merges))
    }

    /// Load from an HF `tokenizer.json` (the single-file format) — reads `model.vocab` + `model.merges`.
    ///
    /// ⚠ GPT-2's pre-tokenizer. A Qwen-family file needs [`Bpe::from_tokenizer_json_with_pre`] with
    /// [`Pre::Qwen2`]: the vocabulary loads either way and the split differs silently — Qwen2 cuts
    /// numbers into single digits where GPT-2 keeps runs of them.
    pub fn from_tokenizer_json(bytes: &[u8]) -> Result<Bpe, String> {
        Self::from_tokenizer_json_with_pre(bytes, Pre::Gpt2)
    }

    /// [`Bpe::from_tokenizer_json`] with an explicit pre-tokenizer.
    pub fn from_tokenizer_json_with_pre(bytes: &[u8], pre: Pre) -> Result<Bpe, String> {
        let v: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let model = &v["model"];
        let vocab: HashMap<String, u32> = model["vocab"].as_object().ok_or("no model.vocab")?
            .iter().map(|(k, val)| (k.clone(), val.as_u64().unwrap() as u32)).collect();
        let merges: Vec<(String, String)> = model["merges"].as_array().ok_or("no model.merges")?.iter().filter_map(|m| {
            if let Some(s) = m.as_str() { let mut it = s.splitn(2, ' '); Some((it.next()?.to_string(), it.next()?.to_string())) }
            else if let Some(a) = m.as_array() { Some((a[0].as_str()?.to_string(), a[1].as_str()?.to_string())) }
            else { None }
        }).collect();
        Ok(Bpe::new_with_pre(vocab, &merges, pre))
    }

    pub fn vocab_size(&self) -> usize { self.encoder.len() }

    /// Apply BPE to one pre-token's symbols: repeatedly merge the lowest-rank adjacent pair.
    fn bpe(&self, mut symbols: Vec<String>) -> Vec<String> {
        loop {
            // find the best (lowest-rank) adjacent pair
            let mut best: Option<(usize, u32)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                    if best.is_none_or(|(_, br)| r < br) { best = Some((i, r)); }
                }
            }
            let Some((i, _)) = best else { break };
            symbols[i] = format!("{}{}", symbols[i], symbols[i + 1]);
            symbols.remove(i + 1);
        }
        symbols
    }

    /// Encode text → token ids (lossless byte-level).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let ignore_merges = self.pre.ignores_merges();
        for word in pretokenize_with(text, self.pre) {
            let symbols: Vec<String> = word.bytes().map(|b| self.b2u[b as usize].to_string()).collect();
            // ⛔ `ignore_merges` (llama-vocab.cpp:623). For the LLAMA3 family, a pre-token that is
            // ALREADY a vocabulary entry is emitted as that entry and the merge loop never runs.
            // Without it, Ferric re-derived `Tiếng` from its bytes and reached a different split:
            // llama.cpp `[46451, 27160, ...]`, Ferric something else, on a word both tokenizers hold
            // verbatim. Nothing about it looks wrong — it is a valid tokenization of the same text.
            if ignore_merges {
                let whole: String = symbols.concat();
                if let Some(&id) = self.encoder.get(&whole) { ids.push(id); continue; }
            }
            for tok in self.bpe(symbols) {
                // any merged token is in the vocab; base byte-symbols always are
                ids.push(*self.encoder.get(&tok).expect("token missing from vocab"));
            }
        }
        ids
    }

    /// Decode token ids → text.
    pub fn decode(&self, ids: &[u32]) -> String {
        let s: String = ids.iter().map(|id| self.decoder[id].clone()).collect();
        let bytes: Vec<u8> = s.chars().map(|c| self.u2b[&c]).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// A **SentencePiece** tokenizer (llama.cpp `tokenizer.ggml.model == "llama"` — SPM/BPE-with-scores).
/// This is the Llama-2 / Mistral / **Phi-3** / Gemma family: a scored vocab (no merges list), spaces
/// encoded as `▁` (U+2581), and `<0xXX>` byte-fallback tokens for anything out of vocab. Tokenization
/// is the SPM greedy merge — repeatedly fuse the adjacent pair whose combined token has the highest
/// vocab score — matching llama.cpp's `llm_tokenizer_spm`.
pub struct Spm {
    tokens: Vec<String>,
    vocab: HashMap<String, u32>,
    scores: Vec<f32>,
    byte_tok: Vec<Option<u32>>, // byte value → `<0xXX>` id
    /// USER_DEFINED entries, longest first — matched VERBATIM before the merge runs.
    ///
    /// ⛔ Without these, Gemma's whitespace-run tokens are UNREACHABLE. `encode_piece` escapes every
    /// space to `▁` before merging, and gemma2's ids 139/140/141 are literal U+0020 runs ("  ",
    /// "   ", "    ") of type USER_DEFINED — 140 such tokens in that vocabulary. Measured: llama.cpp
    /// emits `141` for four spaces where Ferric emitted `235248` three times. llama.cpp groups
    /// USER_DEFINED with CONTROL for exactly this reason (llama-vocab.cpp:2934).
    user_defined: Vec<(String, u32)>,
}

impl Spm {
    pub fn new(tokens: Vec<String>, scores: Vec<f32>) -> Spm {
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let byte_tok = (0..256u32).map(|b| vocab.get(&format!("<0x{b:02X}>")).copied()).collect();
        Spm { tokens, vocab, scores, byte_tok, user_defined: Vec::new() }
    }

    /// Build with `tokenizer.ggml.token_type`, so USER_DEFINED entries are matched verbatim.
    ///
    /// ⚠ Prefer this over [`Spm::new`] whenever the GGUF carries a type array. `new` keeps the old
    /// behaviour rather than guessing types from the strings, because "looks like whitespace" is not
    /// the same claim as "the checkpoint declared it USER_DEFINED".
    pub fn with_types(tokens: Vec<String>, scores: Vec<f32>, types: &[i32]) -> Spm {
        let mut me = Spm::new(tokens, scores);
        // llama_token_type: 4 == USER_DEFINED
        me.user_defined = me.tokens.iter().enumerate()
            .filter(|(i, t)| !t.is_empty() && types.get(*i).copied() == Some(4))
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        // longest first: leftmost-longest is the match rule, and a shorter run would otherwise win
        me.user_defined.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        me
    }

    /// How many USER_DEFINED entries this tokenizer will match verbatim.
    pub fn user_defined_count(&self) -> usize { self.user_defined.len() }
    pub fn vocab_size(&self) -> usize { self.tokens.len() }
    pub fn id_of(&self, s: &str) -> Option<u32> { self.vocab.get(s).copied() }
    fn score_of(&self, s: &str) -> Option<f32> { self.vocab.get(s).map(|&id| self.scores.get(id as usize).copied().unwrap_or(0.0)) }

    /// Encode one raw-text fragment. `prefix` requests SentencePiece's leading-space (▁) — true only for
    /// text at the very start of the sequence (text following a special token gets none).
    pub fn encode_piece(&self, text: &str, prefix: bool) -> Vec<u32> {
        if self.user_defined.is_empty() { return self.encode_merge(text, prefix); }
        // Leftmost-longest verbatim match, then merge whatever lies between.
        let (mut out, mut rest, mut at_start) = (Vec::new(), text, prefix);
        while !rest.is_empty() {
            let mut hit: Option<(usize, usize, u32)> = None; // (pos, len, id)
            for (t, id) in &self.user_defined {
                if let Some(pos) = rest.find(t.as_str()) {
                    let better = hit.is_none_or(|(hp, hl, _)| pos < hp || (pos == hp && t.len() > hl));
                    if better { hit = Some((pos, t.len(), *id)); }
                }
            }
            match hit {
                Some((pos, len, id)) => {
                    if pos > 0 { out.extend(self.encode_merge(&rest[..pos], at_start)); }
                    at_start = false;
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => { out.extend(self.encode_merge(rest, at_start)); break; }
            }
        }
        out
    }

    fn encode_merge(&self, text: &str, prefix: bool) -> Vec<u32> {
        if text.is_empty() { return Vec::new(); }
        // Escape whitespace to ▁ and optionally prepend the leading ▁.
        let mut esc = String::new();
        if prefix { esc.push('\u{2581}'); }
        for c in text.chars() { esc.push(if c == ' ' { '\u{2581}' } else { c }); }
        // Initial symbols = individual UTF-8 chars; greedily merge the highest-score adjacent pair.
        let mut syms: Vec<String> = esc.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(usize, f32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                let merged = format!("{}{}", syms[i], syms[i + 1]);
                if let Some(sc) = self.score_of(&merged) {
                    if best.is_none_or(|(_, bs)| sc > bs) { best = Some((i, sc)); }
                }
            }
            let Some((i, _)) = best else { break };
            let right = syms.remove(i + 1);
            syms[i].push_str(&right);
        }
        // Resegment to ids; anything still out-of-vocab falls back to its raw `<0xXX>` bytes.
        let mut ids = Vec::new();
        for s in &syms {
            if let Some(&id) = self.vocab.get(s) { ids.push(id); }
            else { for b in s.bytes() { if let Some(id) = self.byte_tok[b as usize] { ids.push(id); } } }
        }
        ids
    }

    /// Raw bytes a token represents: `<0xXX>` → that byte, `▁` → space, a bracketed control piece
    /// (`<s>`, `</s>`, `<|user|>`, `<unk>`, …) → None (not literal text — barred under a guided constraint).
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let t = self.tokens.get(id as usize)?;
        if t.len() == 6 && t.starts_with("<0x") && t.ends_with('>') {
            return u8::from_str_radix(&t[3..5], 16).ok().map(|b| vec![b]);
        }
        if t.starts_with('<') && t.ends_with('>') && (t.contains('|') || t.ends_with("s>") || matches!(t.as_str(), "<unk>" | "<pad>" | "<mask>")) {
            return None;
        }
        Some(t.replace('\u{2581}', " ").into_bytes())
    }

    /// Decode ids → text (drops control tokens; joins the rest's bytes).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids { if let Some(b) = self.token_bytes(id) { bytes.extend(b); } }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// The HF SmolLM/GPT-2 pre-tokenizer: a `Digits(individual)` split (each digit isolated) followed by
/// the ByteLevel GPT-2 regex `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
/// Hand-rolled to match `tokenizers` token-for-token — contractions, leading-space attach, multi-space
/// runs (last space joins the next word), punctuation runs, digits individual.
fn pretokenize(text: &str) -> Vec<String> { pretokenize_with(text, Pre::Gpt2) }

/// The `hyv4` / deepseek3-llm / hunyuan-dense splitter: six alternatives, leftmost-first.
///
/// ⚠ **`\p{P}` and `\p{S}` are approximated together** as "not whitespace, not alphabetic, not
/// numeric". The regex only ever uses them as the union `[\p{P}\p{S}]`, so merging them is exact
/// for that class; what the approximation costs is that a numeric-category character which is
/// really punctuation (or vice versa) lands on the wrong side. Rust's `char` exposes no Unicode
/// general category and this crate takes no new dependency, so the alternative is a table of
/// several thousand ranges for a distinction the regex never draws.
///
/// ⛔ **Not verified against llama.cpp's output.** Their splitter is hand-coded precisely because
/// `std::regex` mis-splits runs like `",~"`, and their fork is not built here. The tests below
/// check the properties the regex states, not agreement with a reference — a different claim, and
/// the weaker one.
/// Whether any of the six alternatives matches starting exactly at `j`. Used only to find the end
/// of an unmatched run, so it mirrors the conditions above rather than re-deriving them.
fn matched_here(cs: &[char], j: usize) -> bool {
    let n = cs.len();
    if j >= n { return true }
    let c = cs[j];
    let is_l = |c: char| c.is_alphabetic();
    let is_ps = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
    if c.is_whitespace() || is_ps(c) || is_l(c) { return true }
    // a lead char followed by a letter still matches alternative 2
    j + 1 < n && is_l(cs[j + 1]) && c != '\r' && c != '\n'
}

fn pretokenize_hyv4(text: &str) -> Vec<String> {
    const CR: char = '\r';
    const LF: char = '\n';
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let is_l = |c: char| c.is_alphabetic();
    let is_m = |c: char| c.is_alphabetic() && !c.is_uppercase() && !c.is_lowercase(); // combining-ish
    let is_ps = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
    let is_ascii_punct = |c: char| c.is_ascii_punctuation();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < n {
        let c = cs[i];
        let take = |a: usize, b: usize| -> String { cs[a..b].iter().collect() };

        // 1. [ASCII punct][A-Za-z]+
        if is_ascii_punct(c) && i + 1 < n && cs[i + 1].is_ascii_alphabetic() {
            let mut j = i + 1;
            while j < n && cs[j].is_ascii_alphabetic() { j += 1 }
            out.push(take(i, j)); i = j; continue;
        }
        // 2. An optional single lead char, then a run of letters/marks. The lead class excludes
        //    CR, LF, letters, punctuation and symbols -- so a space or a digit may lead, and
        //    punctuation may not (alternative 1 already claimed the punctuation-then-letters case).
        {
            let lead = c != CR && c != LF && !is_l(c) && !is_ps(c);
            let start = if lead { i + 1 } else { i };
            if start < n && (is_l(cs[start]) || is_m(cs[start])) {
                let mut j = start;
                while j < n && (is_l(cs[j]) || is_m(cs[j])) { j += 1 }
                out.push(take(i, j)); i = j; continue;
            }
        }
        // 3. an optional single space, then a run of punctuation/symbols, then any trailing
        //    newlines.
        {
            let start = if c == ' ' && i + 1 < n && is_ps(cs[i + 1]) { i + 1 } else { i };
            if start < n && is_ps(cs[start]) {
                let mut j = start;
                while j < n && is_ps(cs[j]) { j += 1 }
                while j < n && (cs[j] == CR || cs[j] == LF) { j += 1 }
                out.push(take(i, j)); i = j; continue;
            }
        }
        // 4. a whitespace run that reaches a newline, newlines included.
        if c.is_whitespace() {
            let mut j = i;
            while j < n && cs[j].is_whitespace() && cs[j] != CR && cs[j] != LF { j += 1 }
            if j < n && (cs[j] == CR || cs[j] == LF) {
                while j < n && (cs[j] == CR || cs[j] == LF) { j += 1 }
                out.push(take(i, j)); i = j; continue;
            }
            // 5 and 6 collapse here: a whitespace run either ends the text (5) or is followed by a
            // non-space (6). Both emit the run; the lookahead distinguishes nothing about the output.
            let mut j = i;
            while j < n && cs[j].is_whitespace() { j += 1 }
            out.push(take(i, j)); i = j; continue;
        }

        // ⛔ UNMATCHED TEXT IS ONE CHUNK, NOT ONE CHUNK PER CHARACTER.
        //
        // The six alternatives are NOT exhaustive: a bare digit run matches none of them -- digits
        // are excluded from the punctuation/symbol class, and alternative 2 requires letters after
        // its optional lead. `unicode_regex_split` emits the text between matches as a single
        // chunk, so `abc123` is `abc` + `123`. Emitting per character gave `abc` + `1` + `2` + `3`,
        // which is a different token stream: merges run only WITHIN a chunk, so splitting a number
        // makes every multi-digit merge in the vocabulary unreachable.
        //
        // Found by a test whose expectation was right for the wrong reason -- it asserted `123`
        // stays whole because there is no digit rule, and the bug was that there is no unmatched
        // rule either.
        let mut j = i;
        while j < n && !matched_here(&cs, j) { j += 1 }
        out.push(take(i, j)); i = j;
    }
    out
}

/// Test/diagnostic access to the pre-tokenizer split. The split, not the ids, is where
/// boundary rules are argued about.
pub fn pretokenize_pub(text: &str, pre: Pre) -> Vec<String> { pretokenize_with(text, pre) }

fn pretokenize_with(text: &str, pre: Pre) -> Vec<String> {
    if pre == Pre::Hyv4 { return pretokenize_hyv4(text) }
    if pre == Pre::Inkling2 { return pretokenize_gpt4o(text) }
    if pre == Pre::Laguna {
        // ⛔ ONLY U+000A counts here. '\r', U+000B, U+000C, U+0085, U+2028 and U+2029 are all
        // "not a newline" to this stage and group with the surrounding text — so a
        // `char::is_whitespace()` or any line-break predicate would be a different tokenizer.
        let cs: Vec<char> = text.chars().collect();
        let (mut out, mut i) = (Vec::new(), 0usize);
        while i < cs.len() {
            let nl = cs[i] == '\n';
            let mut j = i;
            while j < cs.len() && (cs[j] == '\n') == nl { j += 1 }
            let seg: String = cs[i..j].iter().collect();
            // the segment edge is a hard wall: the inner walk is already fragment-scoped, so a
            // lookahead cannot see across it.
            out.extend(pretokenize_with(&seg, Pre::Qwen2));
            i = j;
        }
        return out;
    }
    if matches!(pre, Pre::Qwen2 | Pre::Qwen35 | Pre::Qwen4 | Pre::Llama3) { return pretokenize_qwen_family(text, pre) }
    // Digits step: isolate each digit; group consecutive non-digits.
    let mut frags: Vec<Vec<char>> = Vec::new();
    let mut cur: Vec<char> = Vec::new();
    // ⛔ `\p{N}`, not `is_ascii_digit()`. The regexes say \p{N} = Nd+Nl+No: Arabic-Indic and
    // Devanagari digits (Nd), Roman numerals (Nl), vulgar fractions (No). Measured against
    // llama-tokenize before this changed, `½ and ⅓ and Ⅻ` was the one miss in five.
    //
    // ⚠ And HOW MANY digits form one fragment is per-rule: `\p{N}` takes them one at a time, while
    // Llama3's `\p{N}{1,3}` is GREEDY over runs of three — so "2026" splits 202|6 there and 2|0|2|6
    // here. One character of regex, a different tokenization of every number in the corpus.
    let digit_group = if pre == Pre::Llama3 { 3 } else { 1 };
    let mut run = 0usize;
    for c in text.chars() {
        if unicode_classes::is_number_cat(c) {
            if !cur.is_empty() && run == 0 { frags.push(std::mem::take(&mut cur)); }
            if run == 0 || run == digit_group { frags.push(vec![c]); run = 1; }
            else { frags.last_mut().expect("a digit fragment is open").push(c); run += 1; }
        } else {
            run = 0;
            cur.push(c);
        }
    }
    if !cur.is_empty() { frags.push(cur); }

    // ⛔ `\p{L}`, NOT `char::is_alphabetic()`. Rust's method is `\p{L}` PLUS Other_Alphabetic, so it
    // is wrong in BOTH directions here and the direction depends on the script: it swallows Thai
    // U+0E31/U+0E35 (Mn) that the reference treats as marks — which is why every qwen2 checkpoint
    // missed `สวัสดีชาวโลก` — and it rejects the Devanagari virama U+094D (Mn) while accepting the
    // vowel sign U+0947 (Mn), splitting `नमस्ते` mid-syllable. The table is generated from the
    // reference tokenizer's own data; see `unicode_classes`.
    let is_l = |c: char| {
        if matches!(pre, Pre::Qwen35 | Pre::Qwen4) { unicode_classes::is_letter(c) || unicode_classes::is_mark(c) }
        else { unicode_classes::is_letter(c) }
    };
    let is_n = |c: char| unicode_classes::is_number_cat(c);
    let is_punct = |c: char| !c.is_whitespace() && !is_l(c) && !is_n(c);
    let mut out = Vec::new();
    for f in &frags {
        let n = f.len();
        let mut i = 0;
        while i < n {
            let c = f[i];
            // contractions
            if c == '\'' && i + 1 < n {
                let two: String = f[i + 1..(i + 3).min(n)].iter().collect();
                if two.starts_with("re") || two.starts_with("ve") || two.starts_with("ll") { out.push(f[i..i + 3].iter().collect()); i += 3; continue; }
                if matches!(f[i + 1], 's' | 't' | 'm' | 'd') { out.push(f[i..i + 2].iter().collect()); i += 2; continue; }
            }
            // Qwen2 alternative 2: `[^\r\n\p{L}\p{N}]?\p{L}+` — ONE non-letter, non-digit,
            // non-newline character may lead a letter run, where GPT-2 admits only a space. Tried
            // before the punctuation-run rule because the regex lists it first, and that ordering is
            // the whole behaviour: `-Reyes` becomes one chunk here and two under GPT-2, which decides
            // whether the merge `- Re` (rank 67704 in Qwen3's table) is reachable at all.
            //
            // A space still falls through to the branch below when what follows is NOT a letter, so
            // ` (Reyes` keeps its ` (` punctuation chunk and tokenises identically under both schemes.
            if matches!(pre, Pre::Qwen2 | Pre::Qwen35 | Pre::Qwen4 | Pre::Llama3) && !is_l(c) && !is_n(c) && c != '\r' && c != '\n'
                && i + 1 < n && is_l(f[i + 1]) {
                let mut e = i + 1;
                while e < n && is_l(f[e]) { e += 1; }
                out.push(f[i..e].iter().collect());
                i = e;
                continue;
            }
            let sp = c == ' ';
            let j = i + sp as usize;
            let cls = |p: &dyn Fn(char) -> bool| j < n && p(f[j]);
            if cls(&is_l) || cls(&is_n) || cls(&is_punct) {
                let pred: &dyn Fn(char) -> bool = if is_l(f[j]) { &is_l } else if is_n(f[j]) { &is_n } else { &is_punct };
                let mut e = j; while e < n && pred(f[e]) { e += 1; }
                out.push(f[i..e].iter().collect()); i = e; continue;
            }
            // whitespace run. The ByteLevel `\s+(?!\S)|\s+` + ` ?\p{L}+` rules attach only a trailing
            // SPACE (0x20) to the following word; other whitespace (\n, \t) is its own run. A single
            // space directly before content is already handled by the `sp` branch above, so the
            // "last char joins next word" split only fires for a genuine ≥2-space run — guarding on
            // `e-1 > i` and `== ' '`. (The old unconditional `i = e-1` looped forever on a bare "\n",
            // where e-1 == i, emitting empty strings until OOM — any text with a newline crashed.)
            let mut e = i; while e < n && f[e].is_whitespace() { e += 1; }
            if e < n && f[e - 1] == ' ' && e - 1 > i {
                out.push(f[i..e - 1].iter().collect()); i = e - 1; // last space joins the next word
            } else {
                out.push(f[i..e].iter().collect()); i = e;
            }
        }
    }
    if out.is_empty() { out.push(String::new()); }
    out
}

/// The Qwen2 / Qwen3.5 / Llama-3 split regex, alternative by alternative, leftmost first — as the
/// authors' `tokenizer.json` states it:
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ' '?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
/// ```
///
/// Qwen3.5 reads `[\p{L}\p{M}]` where the others read `\p{L}` (also inside the punctuation class), and
/// Llama-3 takes numbers `\p{N}{1,3}`.
///
/// ⛔⛔ TWO ALTERNATIVES ONLY FIRE ON A NEWLINE, and a corpus read one line at a time never contains one:
/// punctuation KEEPS the newlines after it (`>\n\n` is one piece), and a whitespace run is cut after its
/// LAST newline (`"  \n\t\n  y"` -> `"  \n\t\n" " " " y"`). The previous implementation had neither,
/// and disagreed with the authors' files on 50 of 114 newline strings; a chat prompt's
/// `<think>\n\n</think>\n` came out 2 ids longer than theirs. See `tests/pretok_newlines.rs`.
/// llama.cpp's GPT-4o pre-tokenizer as it runs it. See [`Pre::Inkling2`].
fn pretokenize_gpt4o(text: &str) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let is_l = unicode_classes::is_letter;
    let is_n = unicode_classes::is_number_cat;
    let lm = |c: char| unicode_classes::is_letter(c) || unicode_classes::is_mark(c);
    let upper = |c: char| lm(c) && !c.is_ascii_lowercase();
    let lower = |c: char| lm(c) && !c.is_ascii_uppercase();
    let is_nl = |c: char| c == '\r' || c == '\n';
    let is_p = |c: char| !c.is_whitespace() && !is_l(c) && !is_n(c);
    let run = |from: usize, f: &dyn Fn(char) -> bool| { let mut e = from; while e < n && f(cs[e]) { e += 1; } e - from };
    // `U* L+` (alternative 1) or `U+ L*` (alternative 2) from `p`: the end, as a backtracking engine finds it.
    let body = |alt: u8, p: usize| -> Option<usize> {
        let u_max = run(p, &upper);
        if alt == 1 {
            // U* is greedy and gives characters back one at a time until L+ can start.
            for u in (0..=u_max).rev() {
                let l = run(p + u, &lower);
                if l >= 1 { return Some(p + u + l); }
            }
            None
        } else if u_max >= 1 { Some(p + u_max + run(p + u_max, &lower)) } else { None }
    };
    // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])? — ASCII only, no case folding.
    let contraction = |e: usize| -> usize {
        if e >= n || cs[e] != '\'' { return e; }
        let at = |k: usize, c: char| e + k < n && cs[e + k].eq_ignore_ascii_case(&c);
        if at(1, 's') || at(1, 't') { e + 2 }
        else if (at(1, 'r') || at(1, 'v')) && at(2, 'e') { e + 3 }
        else if at(1, 'm') { e + 2 }
        else if at(1, 'l') && at(2, 'l') { e + 3 }
        else if at(1, 'd') { e + 2 }
        else { e }
    };
    let piece = |a: usize, b: usize| cs[a..b].iter().collect::<String>();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    'next: while i < n {
        let c = cs[i];
        // A run of numbers matches no alternative: it is left over, then cut in threes from the left.
        if is_n(c) {
            let e = i + run(i, &is_n);
            while i < e { let k = (i + 3).min(e); out.push(piece(i, k)); i = k; }
            continue;
        }
        let lead = !is_nl(c) && !is_l(c);
        for alt in [1u8, 2] {
            // The optional lead is greedy: tried taken, then not.
            for skip in [usize::from(lead), 0] {
                if skip == 1 && i + 1 >= n { continue; }
                if let Some(e) = body(alt, i + skip) {
                    let e = contraction(e);
                    out.push(piece(i, e)); i = e; continue 'next;
                }
                if !lead { break; }
            }
        }
        //  ?[^\s\p{L}\p{N}]+[\r\n/]*
        let j = i + usize::from(c == ' ' && i + 1 < n && is_p(cs[i + 1]));
        if j < n && is_p(cs[j]) {
            let mut e = j + run(j, &is_p);
            while e < n && (is_nl(cs[e]) || cs[e] == '/') { e += 1; }
            out.push(piece(i, e)); i = e; continue;
        }
        // whitespace: the maximal run [i, e)
        let e = i + run(i, &|c: char| c.is_whitespace());
        if e == i { out.push(piece(i, i + 1)); i += 1; continue; }   // unreachable: every char is some class
        // \s*[\r\n]+ — greedy \s*, then back to the run's LAST newline
        if let Some(k) = (i..e).rev().find(|&k| is_nl(cs[k])) { out.push(piece(i, k + 1)); i = k + 1; continue; }
        // \s+(?!\S): the whole run at the end of the text; else all but its last char, if that leaves one
        if e == n { out.push(piece(i, e)); i = e; continue; }
        if e - i >= 2 { out.push(piece(i, e - 1)); i = e - 1; continue; }
        out.push(piece(i, e)); i = e;
    }
    if out.is_empty() { out.push(String::new()); }
    out
}

fn pretokenize_qwen_family(text: &str, pre: Pre) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let marks = matches!(pre, Pre::Qwen35 | Pre::Qwen4);
    let is_l = |c: char| unicode_classes::is_letter(c) || (marks && unicode_classes::is_mark(c));
    let is_n = |c: char| unicode_classes::is_number_cat(c);
    let is_nl = |c: char| c == '\r' || c == '\n';
    // `[^\s\p{L}\p{N}]` (with \p{M} excluded too for Qwen3.5)
    let is_p = |c: char| !c.is_whitespace() && !is_l(c) && !is_n(c);
    let max_digits = if pre == Pre::Llama3 { 3 } else { 1 };
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < n {
        let c = cs[i];
        let piece = |a: usize, b: usize| cs[a..b].iter().collect::<String>();
        // (?i:'s|'t|'re|'ve|'m|'ll|'d) — case-insensitive, in that order
        if c == '\'' {
            // Case-FOLDED, as Oniguruma's (?i:) is: U+017F LONG S folds to 's' but LOWERCASES to itself,
            // so `to_lowercase` alone made "'ſt" one piece where the authors' tokenizer cuts "'ſ" off.
            let fold = |c: char| if c == '\u{17F}' { 's' } else { c.to_lowercase().next().unwrap_or(c) };
            let at = |k: usize, want: char| i + k < n && fold(cs[i + k]) == want
                && cs[i + k].to_lowercase().count() == 1;
            let len = if at(1, 's') || at(1, 't') { 2 }
                else if at(1, 'r') && at(2, 'e') { 3 }
                else if at(1, 'v') && at(2, 'e') { 3 }
                else if at(1, 'm') { 2 }
                else if at(1, 'l') && at(2, 'l') { 3 }
                else if at(1, 'd') { 2 }
                else { 0 };
            if len > 0 { out.push(piece(i, i + len)); i += len; continue; }
        }
        // [^\r\n\p{L}\p{N}]?\p{L}+ — the optional lead is tried first (the `?` is greedy)
        let lead = !is_nl(c) && !unicode_classes::is_letter(c) && !is_n(c) && i + 1 < n && is_l(cs[i + 1]);
        if lead || is_l(c) {
            let mut e = i + 1;
            while e < n && is_l(cs[e]) { e += 1; }
            out.push(piece(i, e)); i = e; continue;
        }
        // \p{N} (Llama-3: \p{N}{1,3})
        if is_n(c) {
            let mut e = i + 1;
            while e < n && e - i < max_digits && is_n(cs[e]) { e += 1; }
            out.push(piece(i, e)); i = e; continue;
        }
        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        let j = i + usize::from(c == ' ' && i + 1 < n && is_p(cs[i + 1]));
        if j < n && is_p(cs[j]) {
            let mut e = j;
            while e < n && is_p(cs[e]) { e += 1; }
            while e < n && is_nl(cs[e]) { e += 1; }
            out.push(piece(i, e)); i = e; continue;
        }
        // whitespace: the maximal run [i, e)
        let mut e = i;
        while e < n && cs[e].is_whitespace() { e += 1; }
        if e == i { out.push(piece(i, i + 1)); i += 1; continue; }   // unreachable: every char is some class
        // \s*[\r\n]+ — greedy \s*, then backtrack to the run's LAST newline
        if let Some(k) = (i..e).rev().find(|&k| is_nl(cs[k])) {
            out.push(piece(i, k + 1)); i = k + 1; continue;
        }
        // \s+(?!\S): the whole run at the end of the text; else all but its last char, if that leaves one
        if e == n { out.push(piece(i, e)); i = e; continue; }
        if e - i >= 2 { out.push(piece(i, e - 1)); i = e - 1; continue; }
        // \s+
        out.push(piece(i, e)); i = e;
    }
    if out.is_empty() { out.push(String::new()); }
    out
}

#[cfg(test)]
mod pre_tests {
    use super::{pretokenize_with, Pre};

    /// The GPT-4o rule as llama.cpp runs it (Inkling 2): case splits on ASCII case only, the
    /// contraction stays on its word, numbers go in threes from the left.
    #[test]
    fn inkling2_splits_on_ascii_case_keeps_contractions_and_groups_digits() {
        let p = |t: &str| pretokenize_with(t, Pre::Inkling2);
        assert_eq!(p("HELLOworld helloWorld"), vec!["HELLOworld", " hello", "World"]);
        assert_eq!(p("HELLO WORLD"), vec!["HELLO", " WORLD"]);
        assert_eq!(p("ABcDe"), vec!["ABc", "De"]);
        assert_eq!(p("don't I'LL"), vec!["don't", " I'LL"]);
        assert_eq!(p("x=1234567."), vec!["x", "=", "123", "456", "7", "."]);
        assert_eq!(p("a/b\n\nc  d "), vec!["a", "/b", "\n\n", "c", " ", " d", " "]);
        assert_eq!(p("Halvorsen-Reyes"), vec!["Halvorsen", "-Reyes"]);
        // Non-ASCII letters have no case here: an accented capital does not start a new piece.
        assert_eq!(p("caf\u{e9}\u{c9}t\u{e9}"), vec!["caf\u{e9}\u{c9}t\u{e9}"]);
        assert_eq!(Pre::from_gguf(Some("inkling2")), Pre::Inkling2);
        assert!(Pre::Inkling2.ignores_merges() && Pre::is_mapped("inkling2"));
    }

    /// The one rule that differs, and the exact string that exposed it.
    ///
    /// Found by diffing against llama.cpp: `Halvorsen-Reyes` produced token 67960 there and 12 then
    /// 693 here, because merges only run WITHIN a pre-token chunk and GPT-2's rule puts the hyphen in
    /// its own chunk — making the merge `- Re` (rank 67704 in Qwen3's own table) unreachable.
    #[test]
    fn qwen2_attaches_one_leading_punctuation_to_a_word_and_gpt2_does_not() {
        assert_eq!(pretokenize_with("Halvorsen-Reyes", Pre::Qwen2), vec!["Halvorsen", "-Reyes"]);
        assert_eq!(pretokenize_with("Halvorsen-Reyes", Pre::Gpt2), vec!["Halvorsen", "-", "Reyes"]);
    }

    /// The control that localised the bug. Punctuation PRECEDED BY A SPACE is claimed by the
    /// space-punctuation rule first in both schemes, so these must stay identical — a "fix" that
    /// changed them would be over-applying the new rule.
    #[test]
    fn punctuation_after_a_space_is_unchanged_by_the_scheme() {
        for t in ["the (Reyes) buffer", "a - b", "end. Next"] {
            assert_eq!(pretokenize_with(t, Pre::Qwen2), pretokenize_with(t, Pre::Gpt2),
                       "space-led punctuation must tokenise identically under both schemes: {t:?}");
        }
    }

    /// Only ONE character may lead, and only when a letter follows it.
    #[test]
    fn the_lead_is_a_single_char_and_needs_a_letter_after_it() {
        // Two punctuation chars: the run rule takes them, no attach.
        assert_eq!(pretokenize_with("a--b", Pre::Qwen2), vec!["a", "--", "b"]);
        // Punctuation with no following letter stays a run.
        assert_eq!(pretokenize_with("a-1", Pre::Qwen2), vec!["a", "-", "1"]);
        // Newlines are excluded by `[^\r\n\p{L}\p{N}]`, so they never attach.
        assert_eq!(pretokenize_with("a\nb", Pre::Qwen2), vec!["a", "\n", "b"]);
    }

    #[test]
    fn the_gguf_key_maps_and_defaults_to_gpt2() {
        assert_eq!(Pre::from_gguf(Some("qwen2")), Pre::Qwen2);
        // ⚠ A FICTIONAL value, not a real-but-unmapped one. This assertion used `"llama-bpe"` and
        // broke the day llama-bpe was implemented — a correct change failing a test that was only
        // ever about the FALLBACK. "Unknown" has to be something that cannot stop being unknown.
        assert_eq!(Pre::from_gguf(Some("no-such-pretokenizer-v9")), Pre::Gpt2,
                   "an unrecognised value falls back to GPT-2");
        assert!(!Pre::is_mapped("no-such-pretokenizer-v9"), "and is reported as unmapped");
        assert_eq!(Pre::from_gguf(None), Pre::Gpt2, "a file with no key is what the tree assumed for all");
    }
    /// The distinctive rule: leading ASCII punctuation binds to the letters after it. This is what
    /// separates the family from GPT-2, and it decides which merges are reachable at all, since
    /// merges only run WITHIN a chunk.
    #[test]
    fn hyv4_binds_leading_punctuation_to_the_letters_after_it() {
        assert_eq!(pretokenize_with("foo.bar", Pre::Hyv4), vec!["foo", ".bar"]);
        assert_eq!(pretokenize_with("Halvorsen-Reyes", Pre::Hyv4), vec!["Halvorsen", "-Reyes"]);
        // GPT-2 splits the punctuation off on its own; that difference is the point.
        assert_eq!(pretokenize_with("foo.bar", Pre::Gpt2), vec!["foo", ".", "bar"]);
    }

    /// Punctuation NOT followed by letters falls to the punctuation-run rule, and adjacent runs
    /// stay together -- the case llama.cpp hand-codes because `std::regex` mis-splits it.
    #[test]
    fn hyv4_keeps_adjacent_punctuation_runs_together() {
        // `,~b` is NOT one chunk: alternative 1 needs [A-Za-z] immediately after the punctuation,
        // and `~` intervenes, so the punctuation-run rule claims `,~` and `b` starts a new chunk.
        // My first expectation here was wrong; the code was right.
        assert_eq!(pretokenize_with("a,~b", Pre::Hyv4), vec!["a", ",~", "b"]);
        assert_eq!(pretokenize_with("a ,~ b", Pre::Hyv4), vec!["a", " ,~", " b"]);
    }

    /// No digit rule and no contraction rule -- both present in GPT-2 and Qwen2, both absent here.
    /// A digit may LEAD a letter run (it is not excluded from alternative 2's lead class).
    #[test]
    fn hyv4_has_no_digit_or_contraction_rule() {
        assert_eq!(pretokenize_with("abc123", Pre::Hyv4), vec!["abc", "123"]);
        assert_ne!(pretokenize_with("123", Pre::Hyv4), vec!["1", "2", "3"]);
        // GPT-2 isolates every digit; this must not.
        assert_eq!(pretokenize_with("123", Pre::Gpt2), vec!["1", "2", "3"]);
        // `'s` is one chunk under GPT-2's contraction rule and punctuation+letters here -- same
        // string, different rule, and the distinction shows on a contraction GPT-2 does not list.
        assert_eq!(pretokenize_with("it'zz", Pre::Hyv4), vec!["it", "'zz"]);
    }

    /// Every input is reconstructible: the splitter partitions, it never drops or duplicates.
    /// Checked over a spread of shapes because a fall-through that ate a character would otherwise
    /// only show as a quietly wrong token stream.
    #[test]
    fn hyv4_partitions_its_input_exactly() {
        for t in ["", "a", " ", "\n", "\r\n\r\n", "foo.bar baz", "a,~b", "  trailing   ",
                  "mixed 123 ok!!\nnext", "\u{4f60}\u{597d}, world", "-Reyes'quote", "\t\tx"] {
            let parts = pretokenize_with(t, Pre::Hyv4);
            assert_eq!(parts.concat(), *t, "hyv4 split of {t:?} does not reconstruct: {parts:?}");
        }
    }

    #[test]
    fn hyv4_is_selected_by_its_own_name_and_its_regex_family() {
        assert_eq!(Pre::from_gguf(Some("hyv4")), Pre::Hyv4);
        assert_eq!(Pre::from_gguf(Some("deepseek3-llm")), Pre::Hyv4);
        assert_eq!(Pre::from_gguf(Some("hunyuan-dense")), Pre::Hyv4);
        assert_eq!(Pre::from_gguf(Some("something-else")), Pre::Gpt2);
    }

}

/// **WordPiece** — the BERT family's tokenizer (`tokenizer.ggml.model == "bert"`).
///
/// Needed because the small embedding and reranker checkpoints the field actually ships — bge, gte,
/// MiniLM, e5 — are BERT encoders, and none of them could be loaded without this. A 67 MB bge-small
/// replaces a 396 MB decoder-based retriever at the same job.
///
/// Three stages, in llama.cpp's order:
///   1. **clean + lowercase**, dropping control characters,
///   2. **basic split** on whitespace, with punctuation and CJK becoming their own tokens,
///   3. **greedy longest-match** per word against the vocab, continuations prefixed `##`; a word with
///      no match at some position emits `[UNK]` for the WHOLE word, not for the failing piece.
///
/// ⚠ Accent folding is NOT implemented. llama.cpp applies NFD and drops combining marks, so `café`
/// tokenises there as `cafe` and here as whatever the vocab holds for the composed form. English
/// checkpoints are unaffected; this is stated rather than hidden because a wrong tokenisation does not
/// fail, it silently embeds a different string.
pub struct WordPiece {
    vocab: HashMap<String, u32>,
    pub cls: u32,
    pub sep: u32,
    pub unk: u32,
    max_piece: usize,
}

impl WordPiece {
    pub fn new(vocab: HashMap<String, u32>, cls: u32, sep: u32, unk: u32) -> WordPiece {
        // Longest vocab entry in CHARS, less the word-start marker, so the greedy window can
        // still reach the longest real piece.
        let max_piece = vocab.keys().map(|k| k.chars().count()).max().unwrap_or(1);
        WordPiece { vocab, cls, sep, unk, max_piece }
    }

    /// Punctuation as BERT defines it: the four ASCII bands plus anything Unicode calls punctuation.
    /// Each punctuation character becomes its OWN basic token, which is why `Halvorsen-Reyes` splits
    /// at the hyphen where the byte-level BPE families keep it attached.
    fn is_punct(c: char) -> bool {
        let cp = c as u32;
        (33..=47).contains(&cp) || (58..=64).contains(&cp)
            || (91..=96).contains(&cp) || (123..=126).contains(&cp)
            || matches!(cp, 0x2000..=0x206F | 0x3000..=0x303F | 0xFF00..=0xFF65)
    }

    /// CJK gets one token per character, never merged across the boundary.
    fn is_cjk(c: char) -> bool {
        let cp = c as u32;
        matches!(cp, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF
                   | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
    }

    /// Whitespace + punctuation + CJK splitting, lowercased, controls dropped.
    fn basic_split(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            for c in ch.to_lowercase() {
                if c.is_whitespace() {
                    if !cur.is_empty() { out.push(std::mem::take(&mut cur)); }
                } else if Self::is_punct(c) || Self::is_cjk(c) {
                    if !cur.is_empty() { out.push(std::mem::take(&mut cur)); }
                    out.push(c.to_string());
                } else if c == '\u{0}' || c == '\u{fffd}' || (c.is_control() && !c.is_whitespace()) {
                    // dropped
                } else {
                    cur.push(c);
                }
            }
        }
        if !cur.is_empty() { out.push(cur); }
        out
    }

    /// Greedy longest-match-first within one word. Returns `None` when any position fails, because
    /// BERT emits `[UNK]` for the entire word rather than keeping the pieces it managed to match.
    fn piece(&self, word: &str) -> Option<Vec<u32>> {
        let ch: Vec<char> = word.chars().collect();
        if ch.len() > 200 { return None; } // BERT's max_input_chars_per_word
        let mut out = Vec::new();
        let mut start = 0;
        while start < ch.len() {
            let mut end = ch.len().min(start + self.max_piece);
            let mut hit = None;
            while end > start {
                let mut s: String = ch[start..end].iter().collect();
                // GGUF stores a WordPiece vocab in the SPM convention, NOT HuggingFace's: the
                // word-INITIAL piece carries `▁` (U+2581) and continuations are bare. HF is the
                // mirror image — bare initial, `##` continuation. Measured in bge-small-en-v1.5:
                // `▁the` is 1996 and `the` is 10760, and `##ffa` does not exist at all while `ffa`
                // does. Reading it the HF way makes almost every word [UNK], which is what the first
                // version of this did.
                if start == 0 { s.insert(0, '\u{2581}'); }
                if let Some(&id) = self.vocab.get(&s) { hit = Some((id, end)); break; }
                end -= 1;
            }
            let (id, e) = hit?;
            out.push(id);
            start = e;
        }
        Some(out)
    }

    /// Encode with the `[CLS] … [SEP]` wrapping the checkpoint was trained on. The pooling position
    /// for a CLS-pooled model is index 0, so dropping the wrapper silently pools the wrong vector.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = vec![self.cls];
        for w in Self::basic_split(text) {
            match self.piece(&w) {
                Some(p) => ids.extend(p),
                None => ids.push(self.unk),
            }
        }
        ids.push(self.sep);
        ids
    }
}

#[cfg(test)]
mod wordpiece_tests {
    use super::WordPiece;
    use std::collections::HashMap;

    fn wp(entries: &[(&str, u32)]) -> WordPiece {
        let v: HashMap<String, u32> = entries.iter().map(|(s, i)| (s.to_string(), *i)).collect();
        WordPiece::new(v, 101, 102, 100)
    }

    #[test]
    fn the_word_start_marker_is_SPM_not_huggingface() {
        // The defect this replaced: reading the vocab the HuggingFace way (bare initial, `##`
        // continuation) makes almost every word [UNK], because GGUF stores the mirror image.
        // `▁una` + `ffa` + `ble` is how bge-small-en-v1.5 actually holds "unaffable".
        let t = wp(&[("\u{2581}una", 1), ("ffa", 2), ("ble", 3)]);
        assert_eq!(t.encode("unaffable"), vec![101, 1, 2, 3, 102]);
        // The same pieces under the HF convention must NOT resolve — proof the marker is load-bearing.
        let hf = wp(&[("una", 1), ("##ffa", 2), ("##ble", 3)]);
        assert_eq!(hf.encode("unaffable"), vec![101, 100, 102], "HF-style vocab cannot match here");
    }

    #[test]
    fn punctuation_becomes_its_own_word_and_gets_the_marker() {
        // `Halvorsen-Reyes` splits at the hyphen and the hyphen is a word of its own — the opposite
        // of the byte-level BPE families, where a mid-word hyphen ATTACHES to the following word.
        let t = wp(&[("\u{2581}a", 1), ("\u{2581}-", 2), ("\u{2581}b", 3)]);
        assert_eq!(t.encode("a-b"), vec![101, 1, 2, 3, 102]);
    }

    #[test]
    fn an_unmatched_word_is_UNK_as_a_WHOLE_not_piecewise() {
        // BERT discards the pieces it did match. Emitting them would silently change the input the
        // model sees rather than marking it unknown.
        let t = wp(&[("\u{2581}ab", 1), ("\u{2581}zz", 9)]);
        assert_eq!(t.encode("abqq"), vec![101, 100, 102], "partial match must not leak pieces");
        assert_eq!(t.encode("zz"), vec![101, 9, 102]);
    }

    #[test]
    fn casing_is_folded_and_cls_sep_always_wrap() {
        let t = wp(&[("\u{2581}the", 5)]);
        assert_eq!(t.encode("THE"), vec![101, 5, 102]);
        assert_eq!(t.encode(""), vec![101, 102], "an empty string is still CLS+SEP, not empty");
    }
}

#[cfg(test)]
mod sentencepiece_routing_tests {
    use super::*;

    fn vocab(sp: usize, bl: usize, plain: usize) -> Vec<String> {
        let mut v = Vec::new();
        for i in 0..sp { v.push(format!("\u{2581}word{i}")); }
        for i in 0..bl { v.push(format!("\u{0120}word{i}")); }
        for i in 0..plain { v.push(format!("word{i}")); }
        v
    }

    #[test]
    fn the_sentencepiece_names_are_exactly_these() {
        for m in ["llama", "gemma4", "t5"] {
            assert!(is_sentencepiece_model(m), "{m} declares a ▁-convention vocabulary");
        }
        // ⛔ gpt2 is the byte-level one and MUST stay out — routing Qwen to Spm is the mirror bug.
        for m in ["gpt2", "bert", "", "GEMMA4", "llama3"] {
            assert!(!is_sentencepiece_model(m), "{m} must not route to SentencePiece");
        }
    }

    #[test]
    fn the_fraction_reads_the_vocabulary_not_the_label() {
        assert!((sentencepiece_fraction(&vocab(100, 0, 100)) - 0.5).abs() < 1e-6);
        assert_eq!(sentencepiece_fraction(&vocab(0, 200, 0)), 0.0);
        assert_eq!(sentencepiece_fraction(&[]), 0.0, "an empty vocab must not divide by zero");
        // the real file's shape: 52.5% ▁ and a single Ġ out of 262,144
        let f = sentencepiece_fraction(&vocab(137_541, 1, 262_144 - 137_542));
        assert!((f - 0.525).abs() < 0.01, "measured 52.5% on gemma-4-E2B-it-Q8_0, got {f}");
    }

    /// ⛔ The guard that does NOT depend on the name list being complete — the list is names, and the
    /// next SentencePiece checkpoint will declare one nobody has added.
    #[test]
    fn a_sentencepiece_vocabulary_under_byte_level_bpe_is_refused() {
        let e = check_byte_level_choice("gemma5", &vocab(500, 1, 499)).unwrap_err();
        assert!(e.contains("gemma5") && e.contains("SentencePiece") && e.contains("▁"),
                "the refusal must name the model and the evidence: {e}");
        assert!(e.contains("is_sentencepiece_model"), "and say how to fix it: {e}");
        // a genuinely byte-level vocabulary passes
        check_byte_level_choice("gpt2", &vocab(0, 900, 100)).expect("byte-level vocab must pass");
        // ⚠ and the threshold is not zero: a handful of ▁ tokens in a byte-level vocab is normal
        check_byte_level_choice("gpt2", &vocab(20, 900, 80)).expect("2% ▁ must not trip the guard");
    }

    /// ⚠ The bug this whole thing exists for, reproduced as arithmetic: under byte-level BPE a
    /// ▁-convention vocabulary has no token for a space except the lone Ġ, so spaces cannot merge.
    #[test]
    fn the_two_conventions_do_not_share_a_space_token() {
        let sp = vocab(10, 0, 0);
        assert!(sp.iter().all(|t| !t.starts_with('\u{0120}')),
                "a SentencePiece vocabulary carries no Ġ pieces for BPE to merge spaces into");
        assert!(sentencepiece_fraction(&sp) > 0.05, "so the guard must fire on it");
    }
}

#[cfg(test)]
mod qwen35_pretokenizer_tests {
    use super::*;

    #[test]
    fn qwen35_uses_the_qwen_rule_not_gpt2() {
        assert_eq!(Pre::from_gguf(Some("qwen35")), Pre::Qwen35,
                   "qwen35 has its OWN rule — qwen2's letter run plus combining marks. It fell open \
                    to GPT-2 (12/20 vs llama-tokenize), then briefly aliased to Qwen2 (19/20, missing \
                    every mark-bearing script); Pre::Qwen35 is 20/20.");
        // ⛔ and the neighbours must not move with it
        assert_eq!(Pre::from_gguf(Some("qwen2")), Pre::Qwen2);
        // llama-bpe is now the LLAMA3 family, verified against the reference
        assert_eq!(Pre::from_gguf(Some("llama-bpe")), Pre::Llama3);
        assert_eq!(Pre::from_gguf(Some("lfm2")), Pre::Llama3);
        assert_eq!(Pre::from_gguf(Some("pixtral")), Pre::Llama3);
    }

    /// The constructs the two rules actually differ on — ordinary prose agrees under both, which is
    /// why this went unnoticed on a checkpoint the registry lists as Verified.
    #[test]
    fn the_qwen_rule_keeps_a_lead_punctuation_char_with_its_word() {
        assert_eq!(pretokenize_with("Hello-Reyes", Pre::Qwen2), vec!["Hello", "-Reyes"]);
        assert_eq!(pretokenize_with("Hello-Reyes", Pre::Gpt2), vec!["Hello", "-", "Reyes"]);
        assert_eq!(pretokenize_with("café", Pre::Qwen2), vec!["café"]);
    }

    /// ⭐ **THE GAP THAT CLOSED, AND THE ONE THAT CORRECTLY DID NOT.** The previous version of this
    /// test asserted the WRONG behaviour on purpose, so that landing a real `\p{M}` predicate would
    /// break it and the break would be the instruction to update. That is what happened.
    ///
    /// Both halves matter. `Qwen35` folds marks into the letter run, so a Devanagari syllable stays
    /// whole. `Qwen2` must STILL split it — its regex is `\p{L}+` with no `\p{M}`, so "fixing" it
    /// too would be a new divergence, not a repair.
    ///
    /// ⛔⛔ **THIS TEST SHIPPED WITHOUT ITS `#[test]` ATTRIBUTE.** Rewriting the body to assert the
    /// NEW behaviour dropped the attribute with it, so the tripwire fired and was then disarmed in
    /// the same edit — the one assertion that proves the `\p{M}` fix changed user-visible
    /// tokenization could not fail, and `--list` showed two tests in this module, not three.
    /// `rustc` DID say so (`function ... is never used`); the workspace gate grepped only `^error`.
    /// `qwen4` is llama.cpp's QWEN35 pre-type with `ignore_merges` set (llama-vocab.cpp at snapshot
    /// 4530d1c836d8): the same splits as Qwen 3.5, and a pre-token the vocabulary already holds is
    /// emitted whole. 33 of 33 strings against `llama-tokenize` on Qwen4-35B-A3B (the corpus does
    /// not tell the two rules apart: it has no word whose merges lead away from its own entry).
    #[test]
    fn qwen4_is_the_qwen35_rule_with_whole_word_lookup() {
        assert_eq!(Pre::from_gguf(Some("qwen4")), Pre::Qwen4);
        assert!(Pre::is_mapped("qwen4"));
        assert!(Pre::Qwen4.ignores_merges() && !Pre::Qwen35.ignores_merges());
        for s in ["नमस्ते दुनिया", "Halvorsen-Reyes said: don't, 3.14!", "  two\n\nlines "] {
            assert_eq!(pretokenize_with(s, Pre::Qwen4), pretokenize_with(s, Pre::Qwen35), "{s:?}");
        }
        // "ab" is in the vocabulary but no merge builds it: only the whole-word lookup reaches it.
        let vocab: HashMap<String, u32> = [("a", 0u32), ("b", 1), ("ab", 2)].iter().map(|(k, v)| (k.to_string(), *v)).collect();
        assert_eq!(Bpe::new_with_pre(vocab.clone(), &[], Pre::Qwen4).encode("ab"), vec![2]);
        assert_eq!(Bpe::new_with_pre(vocab, &[], Pre::Qwen35).encode("ab"), vec![0, 1]);
    }

    #[test]
    fn marks_join_the_letter_run_under_qwen35_and_not_under_qwen2() {
        assert_eq!(pretokenize_with("नमस्ते", Pre::Qwen35), vec!["नमस्ते"],
                   "qwen35 folds \\p{{M}} into the letter run");
        assert!(pretokenize_with("नमस्ते", Pre::Qwen2).len() > 1,
                "qwen2's regex is \\p{{L}}+ with no \\p{{M}} — it MUST still split, or we have invented \
                 a divergence while repairing one");
        // Thai: the same root cause, a different script, and the case that was failing on every
        // qwen2 checkpoint because Rust called its marks letters.
        assert!(is_mark('\u{0E31}') && !is_letter('\u{0E31}'), "Thai MAI HAN-AKAT is \\p{{M}}");
        assert!(is_letter('\u{0E2A}') && !is_mark('\u{0E2A}'), "Thai SO SUA is \\p{{L}}");
        // ⛔ and the predicate Rust offers is neither, in both directions
        assert!('\u{0E31}'.is_alphabetic(), "is_alphabetic() wrongly accepts this mark");
        assert!(!'\u{094D}'.is_alphabetic(), "is_alphabetic() wrongly rejects the virama");
    }
}

#[cfg(test)]
mod unicode_class_tests {
    use super::*;

    /// ⛔ The three predicates Rust does not give you correctly, each pinned on the codepoint whose
    /// misclassification produced a measured, shipped divergence from the reference tokenizer.
    #[test]
    fn the_classes_are_the_references_classes_not_rusts() {
        // \p{L} — Rust's is_alphabetic() is \p{L} PLUS Other_Alphabetic, so it OVER-includes
        assert!(is_letter('\u{0E2A}'), "Thai SO SUA is Lo");
        assert!(!is_letter('\u{0E31}'), "Thai MAI HAN-AKAT is Mn, not a letter");
        assert!('\u{0E31}'.is_alphabetic(), "...but Rust says it is — the over-inclusion");

        // \p{M} — and Rust has no mark predicate at all; is_alphabetic() UNDER-includes here
        assert!(is_mark('\u{094D}'), "Devanagari virama is Mn");
        assert!(!'\u{094D}'.is_alphabetic(), "...and Rust says not alphabetic — the under-inclusion");
        assert!(is_mark('\u{0947}') && is_mark('\u{0301}'), "vowel sign and combining acute are Mn");

        // \p{N} — Nd, Nl AND No, where is_ascii_digit() is only part of Nd
        assert!(is_number_cat('5') && is_number_cat('\u{0662}'), "ASCII and Arabic-Indic are Nd");
        assert!(is_number_cat('\u{00BD}'), "½ is No");
        assert!(is_number_cat('\u{216B}'), "Ⅻ is Nl");
        assert!(!'\u{00BD}'.is_ascii_digit() && !'\u{216B}'.is_ascii_digit(),
                "...neither is an ASCII digit — measured as the one miss in five before this landed");
        assert!(!is_number_cat('\u{4E00}'), "CJK 一 is Lo, a letter, NOT a number");
    }

    /// ⚠ The classes must be disjoint where Unicode says they are — a table generated from the wrong
    /// column would still look plausible row by row.
    #[test]
    fn the_classes_do_not_overlap() {
        for c in ['a', 'Z', '\u{0E2A}', '\u{4E00}'] { assert!(is_letter(c) && !is_mark(c) && !is_number_cat(c), "{c:?}"); }
        for c in ['\u{094D}', '\u{0947}', '\u{0301}', '\u{0E31}'] { assert!(is_mark(c) && !is_letter(c) && !is_number_cat(c), "{c:?}"); }
        for c in ['7', '\u{0662}', '\u{00BD}'] { assert!(is_number_cat(c) && !is_letter(c) && !is_mark(c), "{c:?}"); }
        // and the tables are non-trivial — an empty or tiny table passes every membership test above
        assert!(unicode_classes::LETTER_RANGES.len() > 500, "letter table looks truncated");
        assert!(unicode_classes::MARK_RANGES.len() > 200, "mark table looks truncated");
        assert!(unicode_classes::NUMBER_RANGES.len() > 100, "number table looks truncated");
    }
}

#[cfg(test)]
mod laguna_tests {
    use super::*;

    #[test]
    fn laguna_is_qwen2_inside_newline_segments() {
        assert_eq!(Pre::from_gguf(Some("laguna")), Pre::Laguna);
        // identical wherever no pre-token would span a '\n' — which is MOST text, and is why a
        // single-line corpus cannot tell these two apart
        for t in ["Hello-Reyes", "the year 2026", "a b c", "café déjà-vu"] {
            assert_eq!(pretokenize_with(t, Pre::Laguna), pretokenize_with(t, Pre::Qwen2), "{t:?}");
        }
    }

    /// ⛔ The case that discriminates them, verified against `llama-tokenize` on a real laguna
    /// checkpoint: Qwen2 gives `[96, 97710, 290, 271]`, Laguna and llama.cpp give
    /// `[96, 268, 271, 290, 271]`.
    #[test]
    fn a_pre_token_may_never_span_a_newline() {
        let lag = pretokenize_with(";\n\r \r", Pre::Laguna);
        let qw = pretokenize_with(";\n\r \r", Pre::Qwen2);
        assert_ne!(lag, qw, "these must differ or the rule is not implemented");
        assert!(lag.iter().all(|p| !(p.contains('\n') && p.chars().any(|c| c != '\n'))),
                "no Laguna pre-token may mix '\\n' with anything else: {lag:?}");
        assert!(qw.iter().any(|p| p.contains('\n') && p.chars().any(|c| c != '\n')),
                "Qwen2 MUST produce such a token here, or this case does not discriminate: {qw:?}");
    }

    /// ⛔⛔ It is a PRE-pass, not a post-pass — Laguna can MERGE what a post-cut would split, so
    /// "run Qwen2 then cut the output at newlines" does NOT reproduce it.
    ///
    /// ⚠ The witness matters and it has changed twice. The porting spec offered `";\n\r \r"`, where
    /// llama.cpp's qwen2 gives `[";\n\r", " \r"]` — but Ferric's Qwen2 then gave `[";", "\n\r \r"]`,
    /// and that disagreement with llama.cpp was taken for a witness problem when it was a Ferric
    /// DEFECT: the pre-tokenizer lacked the regex's two newline alternatives (fixed 2026-09-26 against
    /// the authors' tokenizer files, `tests/pretok_newlines.rs`). The interim witness `"\n\ta "` stopped
    /// discriminating with the fix. With Qwen2 now right, the original one works: Laguna keeps the
    /// segment `"\r \r"` whole (one run ending in a newline), a post-cut of Qwen2's `" \r"` leaves
    /// `"\r"` and `" \r"` apart.
    #[test]
    fn laguna_can_merge_what_a_post_cut_would_split() {
        assert_eq!(pretokenize_with(";\n\r \r", Pre::Qwen2), vec![";\n\r", " \r"], "llama.cpp's qwen2 split");
        assert_eq!(pretokenize_with(";\n\r \r", Pre::Laguna), vec![";", "\n", "\r \r"]);
        let post: Vec<String> = pretokenize_with(";\n\r \r", Pre::Qwen2).iter().flat_map(|p| {
            let (mut v, mut cur, mut prev) = (Vec::new(), String::new(), None::<bool>);
            for c in p.chars() {
                let nl = c == '\n';
                if prev.is_some_and(|q| q != nl) { v.push(std::mem::take(&mut cur)); }
                cur.push(c); prev = Some(nl);
            }
            if !cur.is_empty() { v.push(cur) }
            v
        }).collect();
        assert_ne!(post, pretokenize_with(";\n\r \r", Pre::Laguna),
                   "a post-cut reproduced Laguna on the one witness this test has — find another \
                    (examples/prepass_search) or the pre-pass distinction is undefended");
    }

    /// ⚠ Only U+000A segments. '\r' and the other line breaks group with surrounding text; using a
    /// whitespace or line-break predicate here would be a different tokenizer.
    #[test]
    fn only_line_feed_segments_the_text() {
        assert_eq!(pretokenize_with("a\rb", Pre::Laguna), pretokenize_with("a\rb", Pre::Qwen2),
                   "a carriage return is NOT a segment boundary");
        assert_eq!(pretokenize_with("a\u{2028}b", Pre::Laguna), pretokenize_with("a\u{2028}b", Pre::Qwen2),
                   "U+2028 LINE SEPARATOR is NOT a segment boundary");
    }
}

#[cfg(test)]
mod fall_open_tests {
    use super::*;

    /// ⛔ The silence was the bug. llama.cpp THROWS on an unknown pre value; Ferric falls back to
    /// GPT-2, which is a defensible choice (a runtime that will not load serves nobody) and an
    /// indefensible one to make quietly.
    #[test]
    fn an_unimplemented_pre_tokenizer_says_so() {
        let w = Pre::fall_open_warning("deepseek-llm").expect("this one is genuinely unimplemented");
        assert!(w.contains("deepseek-llm"), "name the value: {w}");
        assert!(w.contains("GPT-2"), "name what it fell back to: {w}");
        assert!(w.contains("tokenizer_conformance"), "name how to check the fix: {w}");
        // ⚠ and it must warn about the FAILURE MODE, not just the fact — fluent wrong output is the
        // thing a reader has to be told, because nothing else will tell them.
        assert!(w.contains("fluent"), "name the failure mode: {w}");
    }

    #[test]
    fn an_implemented_pre_tokenizer_is_silent() {
        for p in ["gpt2", "qwen2", "qwen35", "laguna", "lfm2", "pixtral", "llama-bpe", "hyv4"] {
            assert!(Pre::fall_open_warning(p).is_none(), "{p} is implemented — it must not warn");
        }
    }

    /// ⚠ The warning list and the routing MUST be the same list. They were separate once for
    /// `is_spm` and the two front ends drifted, which is how Gemma-4 came to be tokenized two
    /// different ways by one project.
    #[test]
    fn warning_and_routing_agree() {
        for p in ["qwen2", "qwen35", "laguna", "lfm2", "gpt2", "deepseek-llm", "default", "llama4",
                  "no-such-pretokenizer-v9"] {
            assert_eq!(Pre::fall_open_warning(p).is_none(), Pre::is_mapped(p),
                       "{p}: warning and is_mapped disagree");
            // and anything that warns must actually be the fallback
            if !Pre::is_mapped(p) { assert_eq!(Pre::from_gguf(Some(p)), Pre::Gpt2, "{p}"); }
        }
    }
}

#[cfg(test)]
mod spm_user_defined_tests {
    use super::*;

    /// A vocabulary shaped like Gemma's: `▁`-convention pieces PLUS literal-space runs declared
    /// USER_DEFINED. Ids: 0 `▁`, 1 `a`, 2 `b`, 3 `▁a`, 4 "  " (2 spaces), 5 "   " (3 spaces).
    fn vocab() -> (Vec<String>, Vec<f32>, Vec<i32>) {
        let toks: Vec<String> = ["\u{2581}", "a", "b", "\u{2581}a", "  ", "   "]
            .iter().map(|s| s.to_string()).collect();
        let scores = vec![-1.0, -1.0, -1.0, -0.5, 0.0, 0.0];
        //                NORMAL x4                    USER_DEFINED x2
        let types = vec![1, 1, 1, 1, 4, 4];
        (toks, scores, types)
    }

    #[test]
    fn user_defined_entries_are_matched_verbatim_not_escaped() {
        let (t, s, ty) = vocab();
        let spm = Spm::with_types(t, s, &ty);
        assert_eq!(spm.user_defined_count(), 2);
        // "a  b": the two literal spaces must come back as id 4, NOT as `▁` twice
        let ids = spm.encode_piece("a  b", false);
        assert!(ids.contains(&4), "the USER_DEFINED run token must be used: {ids:?}");
        assert!(!ids.iter().any(|&i| i == 0), "no bare `▁` should survive: {ids:?}");
    }

    /// ⛔ Leftmost-LONGEST. A three-space run must take id 5, not id 4 followed by a stray space —
    /// the shorter entry matches too, and sorting the table the other way would silently prefer it.
    #[test]
    fn the_longest_match_wins() {
        let (t, s, ty) = vocab();
        let spm = Spm::with_types(t, s, &ty);
        let ids = spm.encode_piece("a   b", false);
        assert!(ids.contains(&5), "three spaces must be the 3-space token: {ids:?}");
        assert!(!ids.contains(&4), "not the 2-space token plus a remainder: {ids:?}");
    }

    /// ⚠ `Spm::new` keeps the OLD behaviour rather than inferring types from the strings. "Looks like
    /// whitespace" is a different claim from "the checkpoint declared it USER_DEFINED", and a
    /// tokenizer that guesses is the thing this whole area keeps getting wrong.
    #[test]
    fn without_types_nothing_is_matched_verbatim() {
        let (t, s, _) = vocab();
        let spm = Spm::new(t, s);
        assert_eq!(spm.user_defined_count(), 0);
        assert!(!spm.encode_piece("a  b", false).contains(&4),
                "new() must not start matching USER_DEFINED by itself");
    }

    /// ⛔ An unexpected entry shape must default to NORMAL. Defaulting to 4 would make EVERY token
    /// match verbatim and defeat the merge entirely — fluent output, completely wrong ids.
    #[test]
    fn an_unreadable_type_entry_is_normal_not_user_defined() {
        let got = ferric_gguf_token_types_like(&[Meta1::Str, Meta1::I(4), Meta1::Bool]);
        assert_eq!(got, vec![1, 4, 1], "only a real integer 4 may mean USER_DEFINED");
    }
    // a tiny stand-in so this crate need not depend on ferric-gguf just to assert the rule
    enum Meta1 { Str, Bool, I(i32) }
    fn ferric_gguf_token_types_like(v: &[Meta1]) -> Vec<i32> {
        v.iter().map(|m| match m { Meta1::I(n) => *n, _ => 1 }).collect()
    }
}

#[cfg(test)]
mod gpt2_alias_tests {
    use super::*;

    /// ⭐ THE CHANGE IS PROVABLY INERT. Every alias already reached `Pre::Gpt2` through the
    /// fall-open, so mapping it must not move a single token — only the warning and the
    /// "is this verified?" answer change.
    #[test]
    fn every_alias_resolves_to_gpt2_and_tokenizes_identically_to_it() {
        let corpus = ["Hello-Reyes", "2026 was a year", "  leading space", "naïve café",
                      "print(\"x\");\n\treturn 0", "не знаю", "日本語テキスト"];
        for alias in GPT2_ALIASES {
            assert_eq!(Pre::from_gguf(Some(alias)), Pre::Gpt2, "{alias} must resolve to GPT-2");
            assert!(Pre::is_mapped(alias), "{alias} must no longer count as a fall-open");
            assert!(Pre::fall_open_warning(alias).is_none(),
                    "{alias} must not warn — the warning claims tokenization WILL differ from \
                     llama.cpp, which for a verified GPT-2 alias is false");
            for text in corpus {
                assert_eq!(pretokenize_with(text, Pre::from_gguf(Some(alias))),
                           pretokenize_with(text, Pre::Gpt2),
                           "{alias} changed the tokenization of {text:?} — it must not");
            }
        }
    }

    /// ⛔ THE NEGATIVE CONTROL, and the reason this list is a list rather than a wildcard. Values
    /// llama.cpp does NOT give GPT-2's pre-type must still fall open AND still warn. If this ever
    /// passes for one of them, someone widened the table without reading the reference.
    #[test]
    fn genuinely_unmapped_values_still_fall_open_and_still_warn() {
        for unmapped in ["deepseek-llm", "default", "llama4"] {
            assert!(!Pre::is_mapped(unmapped),
                    "{unmapped} has its OWN pre-type in llama.cpp — it is not a GPT-2 alias, and \
                     silencing its warning would hide a real divergence");
            assert!(Pre::fall_open_warning(unmapped).is_some(), "{unmapped} must still warn");
        }
        // And a value nobody has ever seen must still warn — the fall-open itself is intact.
        assert!(Pre::fall_open_warning("not-a-real-pretokenizer-zzz").is_some());
    }

    /// ⚠ `gpt-2` (the reference's spelling) and `gpt2` (Ferric's) are DIFFERENT STRINGS. A file
    /// using the reference's spelling used to warn about a rule Ferric already had.
    #[test]
    fn the_hyphenated_reference_spelling_is_covered_too() {
        assert!(GPT2_ALIASES.contains(&"gpt-2"), "the reference writes it hyphenated");
        assert!(Pre::is_mapped("gpt-2") && Pre::is_mapped("gpt2"));
        assert_eq!(Pre::from_gguf(Some("gpt-2")), Pre::from_gguf(Some("gpt2")));
    }

    /// The table must not silently gain duplicates or lose entries.
    #[test]
    fn the_alias_table_is_the_size_the_reference_arms_hold() {
        let mut v: Vec<&str> = GPT2_ALIASES.to_vec();
        v.sort_unstable(); v.dedup();
        assert_eq!(v.len(), GPT2_ALIASES.len(), "duplicate entry in GPT2_ALIASES");
        assert_eq!(GPT2_ALIASES.len(), 14,
                   "llama-vocab.cpp @0cea36222 lists 14 values resolving to PRE_TYPE_GPT2 \
                    (10 at 2174-2184, 3 at 2201, 1 at 2277). Changing this count means re-reading \
                    the reference, not adjusting the number.");
    }
}
