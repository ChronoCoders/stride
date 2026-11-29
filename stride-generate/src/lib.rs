//! Prompt in, text out: prefill, decode, and incremental detokenisation.
//!
//! See SPEC-GENERATE.md. This composes stages that each already have their own
//! oracle gate and adds no arithmetic of its own. What it does add is
//! bookkeeping, and bookkeeping is what fails silently here: a position taken
//! as the count of generated tokens rather than the absolute index restarts the
//! rotary angles at zero and produces fluent, wrong text.

use std::fmt;
use std::time::Instant;

use stride_forward::rmsnorm::EPS_KEY;
use stride_forward::rope::{DIM_COUNT_KEY, FREQ_BASE_KEY};
use stride_forward::{
    Attention, Decoder, Embedding, FeedForward, ForwardError, Layer, Model, ModelWeights, Q6KTensor,
    Rope, SampleConfig, SampleError, Sampler, Unembedding,
};
pub mod latency;

pub use latency::{Latency, LatencyError, Summary};

use stride_gguf::Gguf;
use stride_tokenizer::{Tokenizer, TokenizerError};

/// Why generation was rejected.
#[derive(Debug)]
pub enum GenerateError {
    Forward(ForwardError),
    Sample(SampleError),
    Tokenizer(TokenizerError),
    Gguf(stride_gguf::GgufError),
    /// A required metadata key was absent.
    MissingKey { key: &'static str },
    /// The prompt plus the requested output exceeds the reserved capacity.
    TooLong { needed: usize, capacity: usize },
    /// The prompt plus the requested output cannot fit in the model's context
    /// window, or the sum does not fit in `usize`.
    ExceedsContext {
        prompt: usize,
        max_tokens: usize,
        context_length: usize,
    },
    /// Prefill was given nothing to run.
    EmptyPrompt,
    /// A method was called before prefill.
    NotPrefilled,
    /// Generation stopped part way through a multi-byte character.
    TrailingBytes { pending: usize },
    /// The pending bytes cannot begin a valid character however they continue.
    InvalidUtf8 { at: usize },
    /// Latency recording was rejected.
    Latency(LatencyError),
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forward(e) => write!(f, "{e}"),
            Self::Sample(e) => write!(f, "{e}"),
            Self::Tokenizer(e) => write!(f, "{e}"),
            Self::Gguf(e) => write!(f, "{e}"),
            Self::MissingKey { key } => write!(f, "required metadata key {key} is absent"),
            Self::TooLong { needed, capacity } => write!(
                f,
                "the sequence needs {needed} positions but only {capacity} were reserved"
            ),
            Self::ExceedsContext {
                prompt,
                max_tokens,
                context_length,
            } => write!(
                f,
                "a prompt of {prompt} tokens plus max_tokens {max_tokens} exceeds the model context length {context_length}"
            ),
            Self::EmptyPrompt => write!(f, "the prompt encoded to no tokens"),
            Self::NotPrefilled => write!(f, "prefill has not run, so there are no logits"),
            Self::TrailingBytes { pending } => write!(
                f,
                "generation stopped with {pending} bytes of an incomplete character"
            ),
            Self::InvalidUtf8 { at } => {
                write!(f, "token bytes are not valid UTF-8 at offset {at}")
            }
            Self::Latency(e) => write!(f, "{e}"),
        }
    }
}

/// The positions a generation may take. Only `capacity_for` builds one and
/// `Generator::new` requires one, so no caller can change the capacity after
/// the check.
#[derive(Debug)]
pub struct Capacity(usize);

/// The positions a generation needs: one per prompt token, which prefill
/// writes, and one per generated token, which each step writes. Rejects a
/// total over `context_length`, and a sum that overflows. This is the only
/// place the rule lives, so a caller checks it before it allocates or writes a
/// response head.
pub fn capacity_for(
    prompt_len: usize,
    max_tokens: usize,
    context_length: usize,
) -> Result<Capacity, GenerateError> {
    match prompt_len.checked_add(max_tokens) {
        Some(total) if total <= context_length => Ok(Capacity(total)),
        _ => Err(GenerateError::ExceedsContext {
            prompt: prompt_len,
            max_tokens,
            context_length,
        }),
    }
}

impl From<ForwardError> for GenerateError {
    fn from(e: ForwardError) -> Self {
        GenerateError::Forward(e)
    }
}

impl From<SampleError> for GenerateError {
    fn from(e: SampleError) -> Self {
        GenerateError::Sample(e)
    }
}

impl From<TokenizerError> for GenerateError {
    fn from(e: TokenizerError) -> Self {
        GenerateError::Tokenizer(e)
    }
}

impl From<LatencyError> for GenerateError {
    fn from(e: LatencyError) -> Self {
        GenerateError::Latency(e)
    }
}

impl From<stride_gguf::GgufError> for GenerateError {
    fn from(e: stride_gguf::GgufError) -> Self {
        GenerateError::Gguf(e)
    }
}

/// Turns a stream of token ids into text without ever emitting a partial
/// character.
///
/// Llama 3's vocabulary is byte-level BPE, so one multi-byte character can span
/// two tokens. Decoding each token on its own would emit broken bytes; decoding
/// the whole sequence again each step would be quadratic and would re-emit text
/// already printed.
pub struct Detokenizer {
    /// At most three bytes: four are always either complete or invalid.
    pending: Vec<u8>,
}

impl Default for Detokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Detokenizer {
    pub fn new() -> Self {
        Detokenizer {
            pending: Vec::with_capacity(8),
        }
    }

    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Appends one token and writes whatever text is now complete to `out`.
    ///
    /// `out` is cleared first, so it holds only this call's contribution. It is
    /// the caller's buffer and keeps its capacity between calls, which is what
    /// keeps the decode loop free of allocation.
    pub fn push(
        &mut self,
        tokenizer: &Tokenizer,
        id: u32,
        out: &mut String,
    ) -> Result<(), GenerateError> {
        out.clear();
        tokenizer.token_bytes_into(id, &mut self.pending)?;

        // `valid_up_to` is the emittable prefix. What follows is either an
        // incomplete character, which waits for more bytes, or an invalid one,
        // which no continuation can rescue and which is an error rather than
        // something to carry forward silently.
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(s) => s.len(),
            Err(e) => {
                if let Some(_len) = e.error_len() {
                    return Err(GenerateError::InvalidUtf8 { at: e.valid_up_to() });
                }
                e.valid_up_to()
            }
        };
        if valid > 0 {
            // SAFETY-free: `valid` came from `from_utf8`, so this range is
            // known-good UTF-8 and the conversion cannot fail.
            match std::str::from_utf8(&self.pending[..valid]) {
                Ok(s) => out.push_str(s),
                Err(e) => return Err(GenerateError::InvalidUtf8 { at: e.valid_up_to() }),
            }
            self.pending.drain(..valid);
        }
        Ok(())
    }

    /// Fails if the stream ended part way through a character, rather than
    /// dropping the bytes.
    pub fn finish(&self) -> Result<(), GenerateError> {
        if self.pending.is_empty() {
            Ok(())
        } else {
            Err(GenerateError::TrailingBytes {
                pending: self.pending.len(),
            })
        }
    }
}

/// One sequence being generated.
pub struct Generator<'a> {
    model: Model,
    weights: ModelWeights<'a>,
    embedding: Embedding<'a>,
    unembed: Unembedding<'a>,
    decoder: Decoder,
    sampler: Sampler,
    logits: Vec<f32>,
    embd_row: Vec<f32>,
    /// The next absolute position to write, which is also the number of
    /// positions already committed to the cache.
    position: usize,
    capacity: usize,
    /// Prompt tokens, so callers can distinguish prompt from continuation.
    prompt_len: usize,
    /// Timings, recorded around model work only. Owned here rather than left
    /// to the caller so the boundary cannot drift: detokenisation and any
    /// transport sit outside every timed region by construction.
    latency: Latency,
    eos: u32,
    prefilled: bool,
}

impl<'a> Generator<'a> {
    /// Reserves everything for a sequence of at most `capacity` positions,
    /// prompt included. Nothing after this allocates.
    pub fn new(
        gguf: &'a Gguf,
        tokenizer: &Tokenizer,
        capacity: Capacity,
        seed: u64,
    ) -> Result<Self, GenerateError> {
        let capacity = capacity.0;
        let hidden = gguf.dims.embedding_length as usize;
        let n_head = gguf.dims.head_count as usize;
        let head_dim = hidden / n_head;
        let eps = gguf
            .meta_f32(EPS_KEY)
            .ok_or(GenerateError::MissingKey { key: EPS_KEY })?;
        let freq_base = gguf
            .meta_f32(FREQ_BASE_KEY)
            .ok_or(GenerateError::MissingKey { key: FREQ_BASE_KEY })?;
        let rope_dims = gguf
            .meta_u32(DIM_COUNT_KEY)
            .ok_or(GenerateError::MissingKey { key: DIM_COUNT_KEY })? as usize;
        let vocab = gguf
            .meta_u32("llama.vocab_size")
            .ok_or(GenerateError::MissingKey { key: "llama.vocab_size" })?
            as usize;

        let layer = Layer::new(
            hidden,
            eps,
            Attention::new(n_head, gguf.dims.head_count_kv as usize, head_dim)?,
            Rope::new(freq_base, rope_dims)?,
            FeedForward::new(hidden, gguf.dims.feed_forward_length as usize)?,
        );
        let model = Model::new(layer, hidden, eps, vocab);
        let weights = ModelWeights::load(gguf)?;
        let decoder = Decoder::new(&model, &weights, capacity)?;

        let tensor = gguf.q4_0("token_embd.weight")?;
        let embedding = Embedding::new(&tensor)?;
        let out = weights
            .output
            .as_ref()
            .ok_or(ForwardError::UnsupportedWeight {
                name: "output.weight",
                ggml_type: weights.output_type,
            })?;
        let unembed = Unembedding::new(Q6KTensor {
            dims: out.dims.clone(),
            blocks: out.blocks,
        })?;

        Ok(Generator {
            sampler: Sampler::new(vocab, seed)?,
            logits: vec![0.0f32; vocab],
            embd_row: vec![0.0f32; hidden],
            model,
            weights,
            embedding,
            unembed,
            decoder,
            position: 0,
            capacity,
            prompt_len: 0,
            latency: Latency::with_capacity(capacity),
            eos: tokenizer.eos_id(),
            prefilled: false,
        })
    }

    /// The EOS id, from metadata. Never a literal.
    pub fn eos(&self) -> u32 {
        self.eos
    }

    /// The next absolute position, which equals the committed cache length.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Prompt tokens consumed by prefill.
    pub fn prompt_len(&self) -> usize {
        self.prompt_len
    }

    /// Recorded timings. Prefill and decode are kept apart.
    pub fn latency(&self) -> &Latency {
        &self.latency
    }

    pub fn latency_mut(&mut self) -> &mut Latency {
        &mut self.latency
    }

    /// Logits for the most recent position.
    pub fn logits(&self) -> Result<&[f32], GenerateError> {
        if self.prefilled {
            Ok(&self.logits)
        } else {
            Err(GenerateError::NotPrefilled)
        }
    }

    /// Keys the next token will attend over, which after prefill is the whole
    /// prompt.
    pub fn cached_positions(&self) -> usize {
        self.decoder.cache().len()
    }

    /// Runs every prompt token through the cached path in position order and
    /// leaves the logits for the last one.
    ///
    /// Token by token rather than batched: the cached single-token path is
    /// already proven bit-identical to the uncached whole-prompt pass, so this
    /// reuses a proof instead of needing a new one.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<(), GenerateError> {
        if ids.is_empty() {
            return Err(GenerateError::EmptyPrompt);
        }
        if ids.len() > self.capacity {
            return Err(GenerateError::TooLong {
                needed: ids.len(),
                capacity: self.capacity,
            });
        }
        let started = Instant::now();
        for &id in ids {
            self.feed(id)?;
        }
        self.latency
            .set_prefill_ns(started.elapsed().as_nanos() as u64);
        self.prompt_len = ids.len();
        self.prefilled = true;
        Ok(())
    }

    /// Samples the next token from the current logits.
    ///
    /// Returns the id. When it is EOS the caller stops and the token is not
    /// fed back and not emitted; otherwise it is fed back at the next absolute
    /// position and the logits advance with it.
    pub fn step(&mut self, cfg: &SampleConfig) -> Result<u32, GenerateError> {
        if !self.prefilled {
            return Err(GenerateError::NotPrefilled);
        }
        // The timed region is exactly the model work: sampling, the forward
        // pass, and the logit projection. Nothing the caller does with the
        // token afterwards is inside it.
        let started = Instant::now();
        let id = self.sampler.sample(&self.logits, cfg)?;
        if id == self.eos {
            // EOS produces no token, so it is not a decode sample. Recording
            // it would mix a sample-only step into a distribution of full
            // forward passes.
            return Ok(id);
        }
        self.feed(id)?;
        self.latency
            .push_decode_ns(started.elapsed().as_nanos() as u64)?;
        Ok(id)
    }

    /// Writes one token into the cache at the current absolute position and
    /// refreshes the logits.
    fn feed(&mut self, id: u32) -> Result<(), GenerateError> {
        if self.position >= self.capacity {
            return Err(GenerateError::TooLong {
                needed: self.position + 1,
                capacity: self.capacity,
            });
        }
        // The invariant the whole unit rests on: the position handed to the
        // cache is the absolute index in the sequence, and it is exactly how
        // many positions the cache already holds.
        debug_assert_eq!(self.position, self.decoder.cache().len());

        self.embedding.lookup(id, &mut self.embd_row)?;
        self.decoder
            .step(&self.model, &self.weights, &self.embd_row, self.position)?;
        self.decoder.logits_into(&self.unembed, &mut self.logits)?;
        self.position += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_returned_capacity_is_the_prompt_plus_max_tokens() {
        assert_eq!(capacity_for(7, 5, 1000).expect("fits").0, 12);
    }
}
