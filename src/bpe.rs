use crate::gguf::GgufFile;
use anyhow::Result;
use std::collections::HashMap;

pub struct BpeTokenizer {
    vocab: HashMap<String, i32>,
    merges: HashMap<String, i32>,
    byte2str: [String; 256],
    id_to_str: Vec<String>,
    pub eos_id: i32,
    pub n_vocab: usize,
    specials: Vec<(String, i32)>,
}

fn build_byte_encoder() -> [String; 256] {
    let mut bs = Vec::with_capacity(256);
    let mut cs = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
        cs.push(b as u32);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
        cs.push(b as u32);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
        cs.push(b as u32);
    }
    let mut used = [false; 256];
    for &b in &bs {
        used[b as usize] = true;
    }
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !used[b as usize] {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table: [String; 256] = std::array::from_fn(|_| String::new());
    for (b, cp) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(cp).expect("valid GPT-2 byte encoder codepoint");
        table[b as usize] = ch.to_string();
    }
    table
}

fn utf8_codepoint(s: &[u8]) -> (u32, usize) {
    let c = s[0];
    if c < 0x80 {
        return (c as u32, 1);
    }
    if (c & 0xE0) == 0xC0 && s.len() >= 2 {
        return ((((c & 0x1F) as u32) << 6) | ((s[1] & 0x3F) as u32), 2);
    }
    if (c & 0xF0) == 0xE0 && s.len() >= 3 {
        return (
            (((c & 0x0F) as u32) << 12) | (((s[1] & 0x3F) as u32) << 6) | ((s[2] & 0x3F) as u32),
            3,
        );
    }
    if (c & 0xF8) == 0xF0 && s.len() >= 4 {
        return (
            (((c & 0x07) as u32) << 18)
                | (((s[1] & 0x3F) as u32) << 12)
                | (((s[2] & 0x3F) as u32) << 6)
                | ((s[3] & 0x3F) as u32),
            4,
        );
    }
    (c as u32, 1)
}

fn is_letter(cp: u32) -> bool {
    if (cp >= b'A' as u32 && cp <= b'Z' as u32) || (cp >= b'a' as u32 && cp <= b'z' as u32) {
        return true;
    }
    if cp < 0x80 {
        return false;
    }
    if (0xC0..=0x024F).contains(&cp) && cp != 0xD7 && cp != 0xF7 {
        return true;
    }
    if (0x0370..=0x1FFF).contains(&cp) {
        return true;
    }
    if (0x2C00..=0x2DFF).contains(&cp) {
        return true;
    }
    if (0x3040..=0x9FFF).contains(&cp) {
        return true;
    }
    if (0xAC00..=0xD7AF).contains(&cp) {
        return true;
    }
    if (0xF900..=0xFAFF).contains(&cp) {
        return true;
    }
    if cp >= 0x10000 {
        return true;
    }
    false
}

fn is_digit(cp: u32) -> bool {
    cp >= b'0' as u32 && cp <= b'9' as u32
}

fn is_whitespace(cp: u32) -> bool {
    matches!(
        cp,
        0x20 | 0x09 | 0x0A | 0x0D | 0x0B | 0x0C | 0xA0 | 0x2000 | 0x2001 | 0x2002 | 0x200B
    )
}

fn is_newline(cp: u32) -> bool {
    cp == b'\n' as u32 || cp == b'\r' as u32
}

/// Exact port of qwentts.cpp/src/bpe.h gpt2_pre_tokenize.
fn gpt2_pre_tokenize(text: &str) -> Vec<&str> {
    let s = text.as_bytes();
    let len = s.len();
    let mut chunks = Vec::new();
    let mut i = 0usize;

    while i < len {
        let (cp, adv) = utf8_codepoint(&s[i..]);

        // Rule 1: Contractions 's 't 're 've 'm 'll 'd
        if (cp == b'\'' as u32 || cp == 0x2019) && i + adv < len {
            let rest = &s[i + adv..];
            let try_match = |suffix: &[u8]| -> bool {
                if rest.len() < suffix.len() {
                    return false;
                }
                for (k, &sc) in suffix.iter().enumerate() {
                    let mut c1 = rest[k];
                    if c1.is_ascii_uppercase() {
                        c1 += 32;
                    }
                    if c1 != sc {
                        return false;
                    }
                }
                if rest.len() > suffix.len() {
                    let (cp2, _) = utf8_codepoint(&rest[suffix.len()..]);
                    if is_letter(cp2) {
                        return false;
                    }
                }
                true
            };
            let matched = if try_match(b"ll") {
                Some(2)
            } else if try_match(b"re") {
                Some(2)
            } else if try_match(b"ve") {
                Some(2)
            } else if try_match(b"s") {
                Some(1)
            } else if try_match(b"t") {
                Some(1)
            } else if try_match(b"m") {
                Some(1)
            } else if try_match(b"d") {
                Some(1)
            } else {
                None
            };
            if let Some(slen) = matched {
                chunks.push(&text[i..i + adv + slen]);
                i += adv + slen;
                continue;
            }
        }

        // Rule 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(cp) {
            let start = i;
            i += adv;
            while i < len {
                let (cp2, a2) = utf8_codepoint(&s[i..]);
                if !is_letter(cp2) {
                    break;
                }
                i += a2;
            }
            chunks.push(&text[start..i]);
            continue;
        }
        if !is_newline(cp) && !is_letter(cp) && !is_digit(cp) && !is_whitespace(cp) {
            let start = i;
            let after = i + adv;
            if after < len {
                let (cp2, a2) = utf8_codepoint(&s[after..]);
                if is_letter(cp2) {
                    i = after + a2;
                    while i < len {
                        let (cp3, a3) = utf8_codepoint(&s[i..]);
                        if !is_letter(cp3) {
                            break;
                        }
                        i += a3;
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
            }
        }

        // Rule 3: \p{N} (single digit per chunk)
        if is_digit(cp) {
            let start = i;
            while i < len && is_digit(s[i] as u32) {
                i += 1;
            }
            for j in start..i {
                chunks.push(&text[j..j + 1]);
            }
            continue;
        }

        // Rule 5: [\r\n]+
        if is_newline(cp) {
            let start = i;
            while i < len && is_newline(s[i] as u32) {
                i += 1;
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Rule 6: whitespace handling
        if is_whitespace(cp) {
            let start = i;
            let mut ws_end = i + adv;
            while ws_end < len && is_whitespace(s[ws_end] as u32) && !is_newline(s[ws_end] as u32) {
                ws_end += 1;
            }
            let followed_by_non_ws = ws_end < len
                && !is_whitespace(s[ws_end] as u32)
                && !is_newline(s[ws_end] as u32);
            if followed_by_non_ws && ws_end - start > 1 {
                let trailing = ws_end - 1;
                chunks.push(&text[start..trailing]);
                i = trailing;
                continue;
            }
            i = start + adv;
            if i < len {
                let (cp2, a2) = utf8_codepoint(&s[i..]);
                if is_letter(cp2) {
                    i += a2;
                    while i < len {
                        let (cp3, a3) = utf8_codepoint(&s[i..]);
                        if !is_letter(cp3) {
                            break;
                        }
                        i += a3;
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
                if is_digit(cp2) {
                    chunks.push(&text[start..i]);
                    continue;
                }
                if !is_whitespace(cp2) && !is_newline(cp2) {
                    while i < len {
                        let (cp3, a3) = utf8_codepoint(&s[i..]);
                        if is_whitespace(cp3) || is_letter(cp3) || is_digit(cp3) {
                            break;
                        }
                        i += a3;
                    }
                    while i < len && is_newline(s[i] as u32) {
                        i += 1;
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
            }
            i = ws_end;
            while i < len {
                let (cp2, a2) = utf8_codepoint(&s[i..]);
                if !is_whitespace(cp2) {
                    break;
                }
                i += a2;
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Rule 4: [^\s\p{L}\p{N}]+[\r\n]*
        let start = i;
        i += adv;
        while i < len {
            let (cp2, a2) = utf8_codepoint(&s[i..]);
            if is_whitespace(cp2) || is_letter(cp2) || is_digit(cp2) || is_newline(cp2) {
                break;
            }
            i += a2;
        }
        while i < len && is_newline(s[i] as u32) {
            i += 1;
        }
        chunks.push(&text[start..i]);
    }

    chunks
}

impl BpeTokenizer {
    pub fn from_gguf(gf: &GgufFile) -> Result<Self> {
        let tokens = gf.get_str_array("tokenizer.ggml.tokens")?;
        let merges_arr = gf.get_str_array("tokenizer.ggml.merges")?;

        let mut vocab = HashMap::with_capacity(tokens.len());
        let mut id_to_str = Vec::with_capacity(tokens.len());
        for (i, s) in tokens.iter().enumerate() {
            vocab.insert(s.clone(), i as i32);
            id_to_str.push(s.clone());
        }

        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (i, s) in merges_arr.iter().enumerate() {
            merges.insert(s.clone(), i as i32);
        }

        let n_vocab = vocab.len();
        let eos_id = vocab.get("<|endoftext|>").copied().unwrap_or(-1);

        let mut tok = Self {
            vocab,
            merges,
            byte2str: build_byte_encoder(),
            id_to_str,
            eos_id,
            n_vocab,
            specials: Vec::new(),
        };

        if eos_id >= 0 {
            tok.add_special("<|endoftext|>", eos_id);
        }

        // Register Qwen3-TTS arch special tokens
        for key in [
            "qwen3-tts.text.im_start_id",
            "qwen3-tts.text.im_end_id",
            "qwen3-tts.text.tts_pad_id",
            "qwen3-tts.text.tts_bos_id",
            "qwen3-tts.text.tts_eos_id",
        ] {
            if let Ok(id) = gf.get_u32(key) {
                let idx = id as usize;
                if idx < tok.id_to_str.len() && !tok.id_to_str[idx].is_empty() {
                    let s = tok.id_to_str[idx].clone();
                    tok.add_special(&s, id as i32);
                }
            }
        }

        Ok(tok)
    }

    pub fn add_special(&mut self, s: &str, id: i32) {
        if self.specials.iter().any(|(sp, _)| sp == s) {
            return;
        }
        self.specials.push((s.to_string(), id));
    }

    fn bpe_merge(&self, mut work: Vec<String>) -> Vec<String> {
        if work.len() <= 1 {
            return work;
        }
        let mut key_buf = String::with_capacity(64);
        while work.len() > 1 {
            let mut best_rank = i32::MAX;
            let mut best_pos: Option<usize> = None;
            for i in 0..work.len() - 1 {
                key_buf.clear();
                key_buf.push_str(&work[i]);
                key_buf.push(' ');
                key_buf.push_str(&work[i + 1]);
                if let Some(&rank) = self.merges.get(&key_buf) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = Some(i);
                    }
                }
            }
            let Some(pos) = best_pos else {
                break;
            };
            let right = work.remove(pos + 1);
            work[pos].push_str(&right);
        }
        work
    }

    fn encode_chunk(&self, chunk: &str, ids: &mut Vec<i32>) {
        let mut symbols = Vec::with_capacity(chunk.len());
        for &b in chunk.as_bytes() {
            symbols.push(self.byte2str[b as usize].clone());
        }
        let merged = self.bpe_merge(symbols);
        for piece in merged {
            if let Some(&id) = self.vocab.get(&piece) {
                ids.push(id);
            } else {
                eprintln!("[BPE] WARNING: unknown token '{piece}'");
                for &b in piece.as_bytes() {
                    let s = (b as char).to_string();
                    if let Some(&id) = self.vocab.get(&s) {
                        ids.push(id);
                    }
                }
            }
        }
    }

    fn encode_segment(&self, seg: &str, ids: &mut Vec<i32>) {
        if seg.is_empty() {
            return;
        }
        for chunk in gpt2_pre_tokenize(seg) {
            self.encode_chunk(chunk, ids);
        }
    }

    pub fn encode(&self, text: &str, add_eos: bool) -> Vec<i32> {
        let mut ids = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            let mut best_pos = usize::MAX;
            let mut best_idx: Option<usize> = None;
            for (i, (sp, _)) in self.specials.iter().enumerate() {
                if let Some(rel) = text[pos..].find(sp.as_str()) {
                    let abs = pos + rel;
                    if abs < best_pos {
                        best_pos = abs;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                self.encode_segment(&text[pos..], &mut ids);
                break;
            };
            if best_pos > pos {
                self.encode_segment(&text[pos..best_pos], &mut ids);
            }
            let (ref sp_str, sp_id) = self.specials[idx];
            ids.push(sp_id);
            pos = best_pos + sp_str.len();
        }
        if add_eos && self.eos_id >= 0 {
            ids.push(self.eos_id);
        }
        ids
    }
}
