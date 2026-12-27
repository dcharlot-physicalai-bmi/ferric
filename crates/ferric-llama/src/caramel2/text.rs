//! From a sentence to the ids Caramel 2 reads: byte pairs merged by rank over whole pieces of text, spaces included,
//! with a mark in place of every space and one in front.

use serde_json::Value;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const BOS: u32 = 1;
const SPEAK: u32 = 101;
/// Marks for a pause in the text, by their milliseconds.
pub const PAUSES: [(&str, u32); 3] = [("<p:200>", 73442), ("<p:500>", 73443), ("<p:900>", 73444)];

pub struct Words {
    ids: HashMap<String, u32>,
    /// The ids of two neighbours to the rank of their merge and what they become.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Ids for bytes, for a letter the vocabulary does not have.
    bytes: [u32; 256],
    /// Marks matched in the text as it was given, before anything is put in place of the spaces.
    added: Vec<(String, u32)>,
}

impl Words {
    /// `tokenizer.json`. What it asks for beyond the one form this reads is refused.
    pub fn read(t: &Value, vocab: usize) -> Result<Words, String> {
        let m = &t["model"];
        let no = |what: String| Err(format!("tokenizer.json: {what}, which is not implemented"));
        if m["type"] != "BPE" { return no(format!("a model of type {}", m["type"])); }
        if !t["pre_tokenizer"].is_null() { return no("a pre-tokenizer".into()); }
        for k in ["continuing_subword_prefix", "end_of_word_suffix"] { if m[k].as_str().is_some_and(|s| !s.is_empty()) { return no(k.into()); } }
        if m["byte_fallback"] != true { return no("no fallback to bytes".into()); }
        let steps: Vec<_> = t["normalizer"]["normalizers"].as_array().into_iter().flatten().collect();
        let known = steps.len() == 2 && steps[0]["type"] == "Prepend" && steps[0]["prepend"] == "▁" && steps[1]["type"] == "Replace" && steps[1]["pattern"]["String"] == " " && steps[1]["content"] == "▁";
        if !known { return no(format!("the normaliser {}", t["normalizer"])); }

        let id = |v: &Value| v.as_u64().filter(|i| (*i as usize) < vocab).map(|i| i as u32);
        let mut ids = HashMap::new();
        for (s, v) in m["vocab"].as_object().ok_or("tokenizer.json has no vocabulary")? { ids.insert(s.clone(), id(v).ok_or_else(|| format!("tokenizer.json: {s:?} is not below {vocab}"))?); }
        let mut merges = HashMap::new();
        for (rank, pair) in m["merges"].as_array().ok_or("tokenizer.json has no merges")?.iter().enumerate() {
            let (a, b) = match pair {
                Value::String(s) => s.split_once(' '),
                _ => pair[0].as_str().zip(pair[1].as_str()),
            }.ok_or_else(|| format!("tokenizer.json: merge {rank} is no pair"))?;
            let of = |s: &str| ids.get(s).copied().ok_or_else(|| format!("tokenizer.json: merge {rank} needs {s:?}, which has no id"));
            // Of two merges of the same pair the later one counts.
            merges.insert((of(a)?, of(b)?), (rank as u32, of(&format!("{a}{b}"))?));
        }
        let mut bytes = [0; 256];
        for (b, at) in bytes.iter_mut().enumerate() { *at = *ids.get(&format!("<0x{b:02X}>")).ok_or_else(|| format!("tokenizer.json has no id for byte {b}"))?; }
        let mut added = Vec::new();
        for a in t["added_tokens"].as_array().into_iter().flatten() {
            if ["normalized", "single_word", "lstrip", "rstrip"].iter().any(|k| a[k] == true) { return no(format!("an added token that is more than its letters, {a}")); }
            added.push((a["content"].as_str().unwrap_or_default().to_string(), id(&a["id"]).ok_or("tokenizer.json: an added token without an id")?));
        }
        // At the same place the longest is meant.
        added.sort_by_key(|(s, _)| Reverse(s.len()));
        added.retain(|(s, _)| !s.is_empty());
        Ok(Words { ids, merges, bytes, added })
    }

    /// The ids of a whole text to be spoken: every pause mark an id of its own, what stands between them each by itself.
    pub fn spoken(&self, text: &str) -> Result<Vec<u32>, String> {
        let text = text.split(blank).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
        if text.is_empty() { return Err("there is no text to speak".into()); }
        let mut out = vec![BOS];
        let mut rest = &text[..];
        while !rest.is_empty() {
            let next = PAUSES.iter().filter_map(|(m, id)| rest.find(m).map(|at| (at, m.len(), *id))).min();
            let (piece, id, after) = next.map_or((rest, None, ""), |(at, n, id)| (&rest[..at], Some(id), &rest[at + n..]));
            if !piece.trim_matches(blank).is_empty() { self.encode(piece.trim_matches(blank), &mut out); }
            out.extend(id);
            rest = after;
        }
        out.push(SPEAK);
        Ok(out)
    }

    fn encode(&self, text: &str, out: &mut Vec<u32>) {
        let mut rest = text;
        while !rest.is_empty() {
            let next = self.added.iter().enumerate().filter_map(|(i, (s, _))| rest.find(s).map(|at| (at, i))).min();
            let (piece, after) = match next { Some((at, i)) => (&rest[..at], Some(i)), None => (rest, None) };
            if !piece.is_empty() { self.merge(&format!("▁{}", piece.replace(' ', "▁")), out); }
            let Some(i) = after else { return };
            out.push(self.added[i].1);
            rest = &rest[piece.len() + self.added[i].0.len()..];
        }
    }

    /// Neighbours are joined as long as any may be, the pair of the lowest rank first and of equal ones the leftmost.
    fn merge(&self, piece: &str, out: &mut Vec<u32>) {
        let mut ids: Vec<Option<u32>> = Vec::new();
        for c in piece.chars() {
            let mut b = [0; 4];
            let s = c.encode_utf8(&mut b);
            match self.ids.get(s) { Some(i) => ids.push(Some(*i)), None => ids.extend(s.bytes().map(|b| Some(self.bytes[b as usize]))) }
        }
        let n = ids.len();
        let (mut before, mut after): (Vec<usize>, Vec<usize>) = ((0..n).map(|i| i.wrapping_sub(1)).collect(), (1..=n).collect());
        let mut open = BinaryHeap::new();
        let offer = |open: &mut BinaryHeap<Reverse<(u32, usize, u32)>>, ids: &[Option<u32>], a: usize, b: usize| {
            if let (Some(Some(x)), Some(Some(y))) = (ids.get(a), ids.get(b)) && let Some((rank, to)) = self.merges.get(&(*x, *y)) { open.push(Reverse((*rank, a, *to))); }
        };
        for i in 1..n { offer(&mut open, &ids, i - 1, i); }
        while let Some(Reverse((rank, a, to))) = open.pop() {
            let b = after[a];
            // One of the two may have been joined to something else since this was offered.
            let (Some(Some(x)), Some(Some(y))) = (ids.get(a), ids.get(b)) else { continue };
            if self.merges.get(&(*x, *y)) != Some(&(rank, to)) { continue; }
            ids[a] = Some(to);
            ids[b] = None;
            after[a] = after[b];
            if after[a] < n { before[after[a]] = a; offer(&mut open, &ids, a, after[a]); }
            if before[a] < n { offer(&mut open, &ids, before[a], a); }
        }
        out.extend(ids.into_iter().flatten());
    }
}

/// What Python calls white space.
fn blank(c: char) -> bool { c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c) }

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use serde_json::json;

    /// A small vocabulary of the published form.
    pub fn small() -> Value {
        let mut vocab = serde_json::Map::new();
        let mut put = |s: &str| { let n = vocab.len(); vocab.entry(s).or_insert(json!(n)); };
        for s in ["<unk>", "<s>", "</s>"] { put(s); }
        for b in 0..256 { put(&format!("<0x{b:02X}>")); }
        for s in ["▁", "a", "b", "c", "ab", "bc", "abc", "▁a", "▁ab", "aa", "aaaa"] { put(s); }
        json!({"model": {"type": "BPE", "byte_fallback": true, "vocab": vocab, "merges": [["a", "a"], ["b", "c"], "a b", ["▁", "a"], ["▁a", "b"], ["a", "bc"], ["aa", "aa"]]},
               "normalizer": {"type": "Sequence", "normalizers": [{"type": "Prepend", "prepend": "▁"}, {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]},
               "added_tokens": [{"id": 2, "content": "</s>", "normalized": false}]})
    }

    #[test]
    fn neighbours_join_by_rank_and_then_from_the_left() {
        let w = Words::read(&small(), 80000).unwrap();
        let said = |t: &str| {
            let ids = w.spoken(t).unwrap();
            assert!(ids[0] == BOS && ids[ids.len() - 1] == SPEAK);
            ids[1..ids.len() - 1].iter().map(|i| w.ids.iter().find(|(_, v)| *v == i).map_or(format!("#{i}"), |(k, _)| k.clone())).collect::<Vec<_>>().join(" ")
        };
        // `b c` has a lower rank than `a b`, so it goes first; then `▁ a` before `a bc`.
        assert_eq!(said("abc"), "▁a bc");
        assert_eq!(said("ab"), "▁ ab");
        // Five of them: two pairs from the left, then the pairs.
        assert_eq!(said("aaaaa"), "▁ aaaa a");
        assert_eq!(said("  a \n\t b "), "▁a ▁ b");
        // Not in the vocabulary: its bytes. A pause and a mark stand by themselves, and what follows starts anew.
        assert_eq!(said("é"), "▁ <0xC3> <0xA9>");
        assert_eq!(said("a <p:500> b<p:900><p:200>"), "▁a #73443 ▁ b #73444 #73442");
        assert_eq!(said("a</s>a"), "▁a </s> ▁a");
        assert!(w.spoken(" \n ").is_err());
    }

    #[test]
    fn another_form_of_tokenizer_is_refused() {
        for (at, v) in [("/model/type", json!("Unigram")), ("/model/byte_fallback", json!(false)), ("/normalizer", json!({"type": "NFC"}))] {
            let mut t = small();
            *t.pointer_mut(at).unwrap() = v;
            assert!(Words::read(&t, 80000).is_err_and(|e| e.contains("not implemented")), "{at}");
        }
        assert!(Words::read(&small(), 100).is_err());
    }
}
