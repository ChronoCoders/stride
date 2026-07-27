//! Logits to a token id: greedy, and temperature with top-k and top-p.
//!
//! See SPEC-SAMPLING.md for the normative order of operations, the tie rule,
//! the top-p boundary rule and the determinism guarantees.
//!
//! Almost every way to get this wrong yields a valid probability distribution
//! over a plausible set of tokens, so the output is fluent and nothing
//! downstream reports it. Temperature applied after the softmax renormalises
//! away and silently does nothing at all. Each step is written as a separately
//! callable piece so it can be checked, and mutated, on its own.

use crate::ForwardError;

/// Why a sample was rejected.
#[derive(Debug, PartialEq)]
pub enum SampleError {
    /// A logit was NaN or infinite. Left alone it would win the argmax or
    /// poison the softmax, and a token would still be returned.
    NonFiniteLogit { index: usize },
    /// The logit vector is not the sampler's vocabulary width.
    Width { expected: usize, actual: usize },
    /// Temperature is negative or not finite.
    Temperature { temperature: f32 },
    /// `top_p` is not finite.
    TopP { top_p: f32 },
    /// The vocabulary is empty, so there is nothing to return.
    EmptyVocabulary,
}

impl core::fmt::Display for SampleError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonFiniteLogit { index } => {
                write!(f, "logit {index} is NaN or infinite")
            }
            Self::Width { expected, actual } => {
                write!(f, "logits must hold {expected} values, got {actual}")
            }
            Self::Temperature { temperature } => {
                write!(f, "temperature {temperature} must be finite and not negative")
            }
            Self::TopP { top_p } => write!(f, "top_p {top_p} must be finite"),
            Self::EmptyVocabulary => write!(f, "cannot sample from an empty vocabulary"),
        }
    }
}

impl From<SampleError> for ForwardError {
    fn from(e: SampleError) -> Self {
        ForwardError::Sample(e)
    }
}

/// SplitMix64, used only to expand a seed into xoshiro's state.
///
/// Seeding xoshiro directly from a small integer leaves the state nearly all
/// zeros and the first few thousand outputs visibly poor. Seed 0 is the seed a
/// caller is most likely to pick, so this is not a corner case.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// xoshiro256++: 256-bit state, period `2^256 - 1`.
///
/// Integer arithmetic throughout, so the sequence is identical on every
/// platform. See SPEC-SAMPLING.md for why this rather than an LCG.
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut sm = SplitMix64(seed);
        Rng {
            s: [sm.next(), sm.next(), sm.next(), sm.next()],
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform in `[0, 1)`.
    ///
    /// The top 24 bits over `2^24`. 24 bits is the f32 significand, so every
    /// value is exactly representable and the division by a power of two
    /// carries no rounding.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

/// What to do with the logits.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Zero takes the argmax path and never divides.
    pub temperature: f32,
    /// Keep the `k` highest. Zero or `>= vocab` means no filtering.
    pub top_k: usize,
    /// Keep the shortest descending prefix reaching `p`, including the token
    /// that crosses it. `>= 1.0` means no filtering.
    pub top_p: f32,
}

impl Config {
    /// Temperature 0: deterministic argmax, no randomness consumed.
    pub fn greedy() -> Self {
        Config {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
        }
    }
}

/// The index of the largest logit, ties resolved by the **lowest token id**.
///
/// The scan is ascending with a strict `>`, so the first occurrence of the
/// maximum wins. Ties are reachable: a 128256-wide vector out of a Q6_K
/// unembedding routinely repeats exact f32 values, and without a stated rule
/// the greedy path would not be reproducible in exactly the case the caller
/// was promised determinism.
pub fn argmax(logits: &[f32]) -> Option<u32> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in logits.iter().enumerate() {
        // Strict, so the first occurrence of a repeated maximum is kept. A NaN
        // never satisfies this and so can never win, though `sample` rejects
        // one before reaching here.
        let better = match best {
            None => true,
            Some((_, b)) => v > b,
        };
        if better {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i as u32)
}

/// Sampling state, sized once and reused.
pub struct Sampler {
    vocab: usize,
    probs: Vec<f32>,
    /// Token ids, reordered in place by descending probability.
    order: Vec<u32>,
    rng: Rng,
}

impl Sampler {
    pub fn new(vocab: usize, seed: u64) -> Result<Self, SampleError> {
        if vocab == 0 {
            return Err(SampleError::EmptyVocabulary);
        }
        Ok(Sampler {
            vocab,
            probs: vec![0.0f32; vocab],
            order: (0..vocab as u32).collect(),
            rng: Rng::new(seed),
        })
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// The probabilities from the most recent call, in token-id order.
    ///
    /// Filtered and renormalised, so a discarded token reads as exactly zero.
    pub fn probabilities(&self) -> &[f32] {
        &self.probs
    }

    /// The token ids from the most recent call, in descending probability
    /// order with ties broken by ascending id.
    pub fn order(&self) -> &[u32] {
        &self.order
    }

    /// Chooses a token id.
    ///
    /// The steps are SPEC-SAMPLING.md's, in its order: reject non-finite,
    /// argmax at temperature 0, scale the logits, softmax, top-k, top-p,
    /// renormalise, draw.
    pub fn sample(&mut self, logits: &[f32], cfg: &Config) -> Result<u32, SampleError> {
        if logits.len() != self.vocab {
            return Err(SampleError::Width {
                expected: self.vocab,
                actual: logits.len(),
            });
        }
        for (i, v) in logits.iter().enumerate() {
            if !v.is_finite() {
                return Err(SampleError::NonFiniteLogit { index: i });
            }
        }
        if !cfg.temperature.is_finite() || cfg.temperature < 0.0 {
            return Err(SampleError::Temperature {
                temperature: cfg.temperature,
            });
        }
        if !cfg.top_p.is_finite() {
            return Err(SampleError::TopP { top_p: cfg.top_p });
        }

        // Temperature 0 is the argmax path. It never reaches the division and
        // never draws, so the generator does not advance and a run mixing
        // greedy and sampled steps stays reproducible.
        if cfg.temperature == 0.0 {
            return argmax(logits).ok_or(SampleError::EmptyVocabulary);
        }

        // Temperature divides the logits, before the softmax. Applying it
        // afterwards rescales every exponential by a constant that
        // renormalisation then cancels, leaving the distribution unchanged.
        let inv = 1.0 / cfg.temperature;
        let mut max = f32::NEG_INFINITY;
        for (p, &l) in self.probs.iter_mut().zip(logits) {
            *p = l * inv;
            if *p > max {
                max = *p;
            }
        }
        let mut sum = 0.0f32;
        for p in self.probs.iter_mut() {
            *p = (*p - max).exp();
            sum += *p;
        }
        let norm = 1.0 / sum;
        for p in self.probs.iter_mut() {
            *p *= norm;
        }

        // Descending by probability, ties by ascending id. A total order, so
        // two runs cannot order equal probabilities differently and hand top-k
        // a different set.
        let probs = &self.probs;
        self.order.sort_unstable_by(|a, b| {
            probs[*b as usize]
                .total_cmp(&probs[*a as usize])
                .then(a.cmp(b))
        });

        // top-k first: top-p's cumulative mass must be taken over the
        // distribution top-k leaves behind, not the one it is about to trim.
        let mut kept = self.vocab;
        if cfg.top_k > 0 && cfg.top_k < kept {
            kept = cfg.top_k;
        }

        // top-p: the shortest prefix reaching p, including the token that
        // crosses it. At least one token always survives.
        if cfg.top_p < 1.0 {
            let mut acc = 0.0f32;
            let mut take = kept;
            for (n, id) in self.order[..kept].iter().enumerate() {
                acc += self.probs[*id as usize];
                if acc >= cfg.top_p {
                    take = n + 1;
                    break;
                }
            }
            kept = take.max(1);
        }

        // Discarded tokens read as exactly zero, so `probabilities()` cannot
        // be mistaken for the unfiltered distribution.
        for id in &self.order[kept..] {
            self.probs[*id as usize] = 0.0;
        }

        // Renormalise over the survivors, after filtering. Skipping this leaves
        // a total below 1 and biases the walk toward the tail.
        let mut kept_sum = 0.0f32;
        for id in &self.order[..kept] {
            kept_sum += self.probs[*id as usize];
        }
        if kept_sum > 0.0 {
            let renorm = 1.0 / kept_sum;
            for id in &self.order[..kept] {
                self.probs[*id as usize] *= renorm;
            }
        }

        // Walk in descending order. Strictly greater, so a token of
        // probability exactly zero can never be returned.
        let u = self.rng.next_f32();
        let mut acc = 0.0f32;
        for id in &self.order[..kept] {
            acc += self.probs[*id as usize];
            if acc > u {
                return Ok(*id);
            }
        }
        // Reached only when rounding leaves the total a hair below `u`.
        Ok(self.order[kept - 1])
    }
}
