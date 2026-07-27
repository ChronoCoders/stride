//! Llama 3 byte-level BPE tokenizer, loaded entirely from GGUF metadata.
//!
//! Byte-exact with the reference Llama 3 tokenizer by construction: the
//! pre-tokenizer is ported from llama.cpp, the merges and vocabulary come from
//! the GGUF, and the gate test checks real reference pairs. See SPEC-TOKENIZER.md.

use std::collections::HashMap;
use std::fmt;

use stride_gguf::{Gguf, GgufError};

mod pretok;
mod unicode;
mod unicode_tables;

pub use unicode_tables::UNICODE_VERSION;

const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_USER_DEFINED: i32 = 4;

/// Why the tokenizer could not load or could not encode/decode.
#[derive(Debug)]
pub enum TokenizerError {
    Gguf(GgufError),
    WrongModel { found: String },
    WrongPre { found: String },
    LengthMismatch { tokens: usize, types: usize },
    MissingTokenType { id: usize },
    MalformedMerge { rank: usize },
    UnknownMergeSymbol { rank: usize, symbol: String },
    MissingByteToken { ch: char },
    IdOutOfRange { id: u32 },
    UndecodableToken { id: u32, ch: char },
    NotUtf8,
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(e) => write!(f, "{e}"),
            Self::WrongModel { found } => write!(f, "tokenizer model {found:?} is not gpt2"),
            Self::WrongPre { found } => write!(f, "pre-tokenizer {found:?} is not llama-bpe"),
            Self::LengthMismatch { tokens, types } => {
                write!(f, "tokens ({tokens}) and token_type ({types}) lengths differ")
            }
            Self::MissingTokenType { id } => write!(f, "token {id} has no token_type entry"),
            Self::MalformedMerge { rank } => write!(f, "merge rule {rank} is not two symbols"),
            Self::UnknownMergeSymbol { rank, symbol } => {
                write!(f, "merge rule {rank} names symbol {symbol:?} absent from the vocab")
            }
            Self::MissingByteToken { ch } => {
                write!(f, "byte-level char {ch:?} is not a vocabulary token")
            }
            Self::IdOutOfRange { id } => write!(f, "token id {id} is out of range"),
            Self::UndecodableToken { id, ch } => {
                write!(f, "token {id} contains char {ch:?} outside the byte alphabet")
            }
            Self::NotUtf8 => write!(f, "decoded bytes are not valid UTF-8"),
        }
    }
}

impl From<GgufError> for TokenizerError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}

/// A loaded Llama 3 tokenizer.
pub struct Tokenizer {
    token_to_id: HashMap<String, u32>,
    id_to_token: Vec<String>,
    /// `(left id, right id) -> (rank, merged id)`.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special-token surfaces and ids, longest surface first for greedy match.
    specials: Vec<(String, u32)>,
    bos_id: u32,
    eos_id: u32,
}

impl Tokenizer {
    /// Loads the tokenizer from a parsed GGUF.
    pub fn load(gguf: &Gguf) -> Result<Self, TokenizerError> {
        let model = gguf.meta_str("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(TokenizerError::WrongModel { found: model.to_owned() });
        }
        let pre = gguf.meta_str("tokenizer.ggml.pre")?;
        if pre != "llama-bpe" {
            return Err(TokenizerError::WrongPre { found: pre.to_owned() });
        }

        let tokens = gguf.str_array("tokenizer.ggml.tokens")?;
        let types = gguf.i32_array("tokenizer.ggml.token_type")?;
        if tokens.len() != types.len() {
            return Err(TokenizerError::LengthMismatch {
                tokens: tokens.len(),
                types: types.len(),
            });
        }

        let mut id_to_token = Vec::with_capacity(tokens.len());
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut specials = Vec::new();
        for (i, tok) in tokens.iter().enumerate() {
            let tok = tok?.to_owned();
            let ty = types.get(i).ok_or(TokenizerError::MissingTokenType { id: i })?;
            if ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED {
                specials.push((tok.clone(), i as u32));
            }
            token_to_id.insert(tok.clone(), i as u32);
            id_to_token.push(tok);
        }
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));

        let merge_list = gguf.str_array("tokenizer.ggml.merges")?;
        let mut merges = HashMap::with_capacity(merge_list.len());
        for (rank, rule) in merge_list.iter().enumerate() {
            let rule = rule?;
            let (a, b) = rule
                .split_once(' ')
                .ok_or(TokenizerError::MalformedMerge { rank })?;
            let left = token_to_id
                .get(a)
                .ok_or_else(|| TokenizerError::UnknownMergeSymbol { rank, symbol: a.to_owned() })?;
            let right = token_to_id
                .get(b)
                .ok_or_else(|| TokenizerError::UnknownMergeSymbol { rank, symbol: b.to_owned() })?;
            let merged_str = [a, b].concat();
            let merged = token_to_id.get(merged_str.as_str()).ok_or_else(|| {
                TokenizerError::UnknownMergeSymbol { rank, symbol: merged_str.clone() }
            })?;
            merges.insert((*left, *right), (rank as u32, *merged));
        }

        let bos_id = gguf
            .meta_u32("tokenizer.ggml.bos_token_id")
            .ok_or(GgufError::MissingKey { key: "tokenizer.ggml.bos_token_id" })?;
        let eos_id = gguf
            .meta_u32("tokenizer.ggml.eos_token_id")
            .ok_or(GgufError::MissingKey { key: "tokenizer.ggml.eos_token_id" })?;

        Ok(Tokenizer {
            token_to_id,
            id_to_token,
            merges,
            specials,
            bos_id,
            eos_id,
        })
    }

    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }

    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    /// Encodes text to token ids, prepending BOS when asked. Special-token
    /// surfaces in the text are emitted atomically.
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>, TokenizerError> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.bos_id);
        }
        let mut rest = text;
        while !rest.is_empty() {
            match self.next_special(rest) {
                Some((at, surface_len, id)) => {
                    self.encode_ordinary(&rest[..at], &mut ids)?;
                    ids.push(id);
                    rest = &rest[at + surface_len..];
                }
                None => {
                    self.encode_ordinary(rest, &mut ids)?;
                    break;
                }
            }
        }
        Ok(ids)
    }

    /// The earliest special-token occurrence in `text`, as `(byte offset,
    /// surface length, id)`, preferring the longest surface at a tie.
    fn next_special(&self, text: &str) -> Option<(usize, usize, u32)> {
        let mut best: Option<(usize, usize, u32)> = None;
        for (surface, id) in &self.specials {
            if let Some(at) = text.find(surface.as_str()) {
                let better = match best {
                    None => true,
                    Some((bat, blen, _)) => at < bat || (at == bat && surface.len() > blen),
                };
                if better {
                    best = Some((at, surface.len(), *id));
                }
            }
        }
        best
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) -> Result<(), TokenizerError> {
        for piece in pretok::split(text) {
            let mapped: String = piece.bytes().map(|b| unicode::BYTE_TO_CHAR[b as usize]).collect();
            if let Some(&id) = self.token_to_id.get(&mapped) {
                out.push(id);
            } else {
                self.bpe(&mapped, out)?;
            }
        }
        Ok(())
    }

    /// Rank-ordered BPE in id space. Each mapped char starts as its byte-token
    /// id; the lowest-rank adjacent pair is merged until none remain.
    fn bpe(&self, word: &str, out: &mut Vec<u32>) -> Result<(), TokenizerError> {
        let mut syms: Vec<u32> = Vec::with_capacity(word.len());
        for c in word.chars() {
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf);
            let id = *self
                .token_to_id
                .get(s)
                .ok_or(TokenizerError::MissingByteToken { ch: c })?;
            syms.push(id);
        }

        loop {
            let mut best: Option<(usize, u32, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(syms[i], syms[i + 1]))
                    && best.is_none_or(|(_, best_rank, _)| rank < best_rank)
                {
                    best = Some((i, rank, merged));
                }
            }
            match best {
                Some((i, _, merged)) => {
                    syms[i] = merged;
                    syms.remove(i + 1);
                }
                None => break,
            }
        }

        out.extend_from_slice(&syms);
        Ok(())
    }

    /// Appends one token's raw bytes to `out`.
    ///
    /// Deliberately not UTF-8 validated: a single token can hold a partial
    /// multi-byte character, and incremental detokenisation has to see the
    /// bytes to know when a character is complete. `decode` is this plus the
    /// validation, so the two cannot disagree about what a token's bytes are.
    pub fn token_bytes_into(&self, id: u32, out: &mut Vec<u8>) -> Result<(), TokenizerError> {
        let tok = self
            .id_to_token
            .get(id as usize)
            .ok_or(TokenizerError::IdOutOfRange { id })?;
        for c in tok.chars() {
            match unicode::byte_of(c) {
                Some(b) => out.push(b),
                None => return Err(TokenizerError::UndecodableToken { id, ch: c }),
            }
        }
        Ok(())
    }

    /// Decodes token ids to text. Lossless: `decode(encode(t, false)) == t`.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut bytes = Vec::new();
        for &id in ids {
            self.token_bytes_into(id, &mut bytes)?;
        }
        String::from_utf8(bytes).map_err(|_| TokenizerError::NotUtf8)
    }
}
