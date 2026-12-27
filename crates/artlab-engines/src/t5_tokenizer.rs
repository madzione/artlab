//! flan-t5's tokenizer (UniMate's text encoder, docs/rig-and-moves.md#any-shape) in Rust, read from the model's `tokenizer.json`: the
//! pipeline HF's fast T5 tokenizer runs, which is what upstream's `transformers` call uses:
//!
//! 1. **Precompiled** normaliser: SentencePiece's `nmt_nfkc` table (`precompiled_charsmap`, a darts double-array
//!    trie over UTF-8 bytes plus a blob of replacement strings), applied per character as HF's `spm_precompiled`
//!    does (longest table entry for the character, else the character unchanged). HF first tries whole grapheme
//!    clusters of < 6 bytes; artlab goes per character, which differs only for combining sequences;
//! 2. **Replace** runs of two or more spaces with one;
//! 3. **Metaspace**: `▁` in front, every space becomes `▁`;
//! 4. **Unigram**: the most probable split into vocabulary pieces (Viterbi; an unknown character scores the
//!    lowest piece score − 10, consecutive unknowns fuse into one `<unk>`), then `</s>`.
//!
//! The ids go to the unimate engine in its condition file, so the C++ side needs no tokenizer.
use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};

pub const PAD: u32 = 0;
pub const EOS: u32 = 1;
const UNK_PENALTY: f64 = 10.0;

pub struct T5Tokenizer {
    pieces: HashMap<String, (u32, f64)>,
    /// The longest piece, in bytes (bounds the Viterbi's look-ahead).
    max_len: usize,
    unk_id: u32,
    unk_score: f64,
    charsmap: Option<Charsmap>,
    vocab: Vec<String>,
}

/// SentencePiece's precompiled normalisation table.
struct Charsmap {
    trie: Vec<u32>,
    normalized: Vec<u8>,
}

impl Charsmap {
    fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() >= 4, "precompiled_charsmap too short");
        let n = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        ensure!(n.is_multiple_of(4) && bytes.len() >= 4 + n, "precompiled_charsmap: bad trie size {n}");
        let trie = bytes[4..4 + n].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(Self { trie, normalized: bytes[4 + n..].to_vec() })
    }

    /// First value in Darts' `commonPrefixSearch` (the shortest matching prefix).
    fn first_prefix(&self, key: &[u8]) -> Option<usize> {
        let unit = |i: usize| self.trie.get(i).copied().unwrap_or(0);
        let offset = |u: u32| ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize;
        let has_leaf = |u: u32| (u >> 8) & 1 == 1;
        let value = |u: u32| (u & ((1u32 << 31) - 1)) as usize;
        let label = |u: u32| u & ((1u32 << 31) | 0xFF);
        let mut pos = offset(unit(0));
        for &c in key {
            pos ^= c as usize;
            let u = unit(pos);
            if label(u) != c as u32 {
                break;
            }
            pos ^= offset(u);
            if has_leaf(u) {
                return Some(value(unit(pos)));
            }
        }
        None
    }

    /// The replacement for `chunk` (HF takes the first match), or `None` to keep it.
    fn transform(&self, chunk: &str) -> Option<&str> {
        let at = self.first_prefix(chunk.as_bytes())?;
        let end = self.normalized[at..].iter().position(|&b| b == 0).map_or(self.normalized.len(), |e| at + e);
        std::str::from_utf8(&self.normalized[at..end]).ok()
    }
}

fn base64(s: &str) -> Result<Vec<u8>> {
    use base64::Engine;
    let clean: String = s.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    base64::engine::general_purpose::STANDARD.decode(&clean).context("decoding base64")
}

impl T5Tokenizer {
    pub fn open(tokenizer_json: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(tokenizer_json).with_context(|| format!("reading {}", tokenizer_json.display()))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let j: serde_json::Value = serde_json::from_str(text).context("tokenizer.json")?;
        let model = &j["model"];
        ensure!(model["type"] == "Unigram", "not a Unigram tokenizer");
        let unk_id = model["unk_id"].as_u64().context("unk_id")? as u32;
        let vocab_json = model["vocab"].as_array().context("vocab")?;
        let mut pieces = HashMap::with_capacity(vocab_json.len());
        let mut vocab = Vec::with_capacity(vocab_json.len());
        let mut min_score = f64::INFINITY;
        let mut max_len = 1;
        for (id, item) in vocab_json.iter().enumerate() {
            let piece = item[0].as_str().context("vocab piece")?.to_string();
            let score = item[1].as_f64().context("vocab score")?;
            min_score = min_score.min(score);
            max_len = max_len.max(piece.len());
            pieces.entry(piece.clone()).or_insert((id as u32, score));
            vocab.push(piece);
        }
        let charsmap = j["normalizer"]["normalizers"]
            .as_array()
            .into_iter()
            .flatten()
            .chain(std::iter::once(&j["normalizer"]))
            .find_map(|n| n["precompiled_charsmap"].as_str())
            .map(|s| base64(s).and_then(|b| Charsmap::parse(&b)))
            .transpose()?;
        Ok(Self { pieces, max_len, unk_id, unk_score: min_score - UNK_PENALTY, charsmap, vocab })
    }

    /// Steps 1–3 of the pipeline: the string the Viterbi splits.
    pub fn normalize(&self, text: &str) -> String {
        let mut s = String::with_capacity(text.len());
        for c in text.chars() {
            let mut buf = [0u8; 4];
            let ch: &str = c.encode_utf8(&mut buf);
            match self.charsmap.as_ref().and_then(|m| m.transform(ch)) {
                Some(r) => s.push_str(r),
                None => s.push(c),
            }
        }
        // Runs of spaces → one; then Metaspace.
        let mut collapsed = String::with_capacity(s.len());
        let mut prev_space = false;
        for c in s.chars() {
            if c == ' ' && prev_space {
                continue;
            }
            prev_space = c == ' ';
            collapsed.push(c);
        }
        format!("▁{}", collapsed.replace(' ', "▁"))
    }

    /// The pieces of `text` (no `</s>`).
    pub fn pieces(&self, text: &str) -> Vec<(String, u32)> {
        let s = self.normalize(text);
        let b = s.as_bytes();
        let n = b.len();
        // best[i] = (score, start, id) of the best path ending at byte i.
        let mut best: Vec<Option<(f64, usize, u32)>> = vec![None; n + 1];
        best[0] = Some((0.0, 0, 0));
        let mut i = 0;
        while i < n {
            let Some((here, _, _)) = best[i] else {
                i += 1;
                continue;
            };
            let ch = s[i..].chars().next().map_or(1, char::len_utf8);
            let mut single = false;
            let mut end = i + 1;
            while end <= n && end - i <= self.max_len {
                if s.is_char_boundary(end)
                    && let Some(&(id, score)) = self.pieces.get(&s[i..end])
                {
                    let cand = here + score;
                    if best[end].is_none_or(|(b, _, _)| cand > b) {
                        best[end] = Some((cand, i, id));
                    }
                    single |= end - i == ch;
                }
                end += 1;
            }
            if !single {
                let cand = here + self.unk_score;
                if best[i + ch].is_none_or(|(b, _, _)| cand > b) {
                    best[i + ch] = Some((cand, i, self.unk_id));
                }
            }
            i += ch;
        }
        let mut out = vec![];
        let mut at = n;
        while at > 0 {
            let (_, start, id) = best[at].expect("every character boundary is reached");
            out.push((s[start..at].to_string(), id));
            at = start;
        }
        out.reverse();
        // Consecutive unknowns fuse into one (HF's `fuse_unk`).
        let mut fused: Vec<(String, u32)> = vec![];
        for (p, id) in out {
            match fused.last_mut() {
                Some((lp, lid)) if *lid == self.unk_id && id == self.unk_id => lp.push_str(&p),
                _ => fused.push((p, id)),
            }
        }
        fused
    }

    /// The ids upstream's encoder sees: the pieces, then `</s>`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = self.pieces(text).into_iter().map(|(_, id)| id).collect();
        ids.push(EOS);
        ids
    }

    pub fn piece(&self, id: u32) -> Option<&str> {
        self.vocab.get(id as usize).map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> T5Tokenizer {
        let j = serde_json::json!({
            "normalizer": {"type": "Sequence", "normalizers": []},
            "model": {"type": "Unigram", "unk_id": 2, "vocab": [
                ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0],
                ["▁", -2.0], ["▁a", -1.0], ["b", -3.0], ["▁ab", -2.5], ["c", -4.0], ["▁ob", -5.0], ["j", -5.0],
                ["ect", -5.0], ["▁object", -3.0]
            ]}
        });
        T5Tokenizer::from_json(&j.to_string()).unwrap()
    }

    #[test]
    fn viterbi_picks_the_best_split() {
        let t = toy();
        // "▁ab" (−2.5) beats "▁a" + "b" (−4).
        assert_eq!(t.pieces("ab"), [("▁ab".to_string(), 6)]);
        assert_eq!(t.pieces("abc").iter().map(|p| p.0.as_str()).collect::<Vec<_>>(), ["▁ab", "c"]);
        assert_eq!(t.encode("object"), [11, EOS]);
        // Unknown characters fuse, spaces collapse.
        let p = t.pieces("a  zzb");
        assert_eq!(p.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(), ["▁a", "▁", "zz", "b"]);
        assert_eq!(p[2].1, 2);
    }

    #[test]
    fn base64_round() {
        assert_eq!(base64("TWFu").unwrap(), b"Man");
        assert_eq!(base64("TWE=").unwrap(), b"Ma");
    }
}
