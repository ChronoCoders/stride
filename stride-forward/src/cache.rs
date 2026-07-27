//! A paged K and V cache, one page table per layer.
//!
//! See SPEC-CACHE.md for the page size derivation and the layout. What matters
//! here is that every failure this structure admits produces a full tensor of
//! plausible numbers: a page index off by one reads a real page from the wrong
//! part of the sequence, a wrong layer stride reads a real page from another
//! layer, and a wrong head stride reads real values from the wrong head. None
//! of them changes a shape, and none of them produces a NaN.
//!
//! The one defence that does leave a trace is poison. A page is filled with a
//! quiet NaN when it is freed and when the cache is created, so a slot that is
//! read before it is written propagates NaN into the score and out through the
//! softmax, where a finiteness check sees it. Zero would have been
//! indistinguishable from a real activation.

use crate::ForwardError;

/// Tokens per page.
///
/// One token's K for one layer is `n_kv_heads * head_dim * 4` bytes, which for
/// this model is exactly 4 KiB, so a page is `PAGE_LEN * 4 KiB` per layer per
/// tensor. At 16 that is 64 KiB, which bounds worst-case internal
/// fragmentation at 3.75 MiB across 32 layers and both tensors while keeping
/// the contiguous run between page-table lookups long enough that the gather
/// is dominated by streaming. SPEC-CACHE.md carries the full derivation.
pub const PAGE_LEN: usize = 16;

/// Written into every page at construction and again whenever a page is freed.
///
/// A quiet NaN with an identifiable payload rather than zero, because zero is a
/// legitimate activation value and would let a stale read pass unnoticed.
pub const POISON: f32 = f32::from_bits(0x7FC0_1DEA);

/// K and V for one sequence, paged, with all storage reserved up front.
pub struct KvCache {
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_tokens: usize,
    pages_per_layer: usize,
    /// `n_kv_heads * head_dim`, one token's worth for one layer.
    token_values: usize,
    /// `PAGE_LEN * token_values`.
    page_values: usize,
    k_pool: Vec<f32>,
    v_pool: Vec<f32>,
    /// `layer * pages_per_layer + logical_page` to a physical page, or `None`
    /// when that logical page has not been mapped yet.
    k_table: Vec<Option<usize>>,
    v_table: Vec<Option<usize>>,
    free_k: Vec<usize>,
    free_v: Vec<usize>,
    /// Positions published by `commit`, and the only span `gather_into` reads.
    len: usize,
}

impl KvCache {
    /// Reserves every page, page table and free-list entry the sequence can
    /// need. Nothing after this allocates.
    pub fn new(
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_tokens: usize,
    ) -> Result<Self, ForwardError> {
        if n_layers == 0 || n_kv_heads == 0 || head_dim == 0 || max_tokens == 0 {
            return Err(ForwardError::CacheShape {
                n_layers,
                n_kv_heads,
                head_dim,
                max_tokens,
            });
        }
        let token_values = n_kv_heads * head_dim;
        let page_values = PAGE_LEN * token_values;
        let pages_per_layer = max_tokens.div_ceil(PAGE_LEN);
        let total_pages = n_layers * pages_per_layer;

        // Physical pages are handed out from a free list rather than being
        // fixed to a logical index, so reuse is a real operation and can be
        // tested rather than assumed impossible.
        let mut free_k = Vec::with_capacity(total_pages);
        let mut free_v = Vec::with_capacity(total_pages);
        for p in (0..total_pages).rev() {
            free_k.push(p);
            free_v.push(p);
        }

        Ok(KvCache {
            n_layers,
            n_kv_heads,
            head_dim,
            max_tokens,
            pages_per_layer,
            token_values,
            page_values,
            k_pool: vec![POISON; total_pages * page_values],
            v_pool: vec![POISON; total_pages * page_values],
            k_table: vec![None; total_pages],
            v_table: vec![None; total_pages],
            free_k,
            free_v,
            len: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// `n_kv_heads * head_dim`. Named against the key/value head count and
    /// never the query head count, which is four times larger for this model.
    pub fn token_values(&self) -> usize {
        self.token_values
    }

    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Mapped pages, for tests that check reuse actually happens.
    pub fn mapped_pages(&self) -> usize {
        self.k_table.iter().filter(|p| p.is_some()).count()
            + self.v_table.iter().filter(|p| p.is_some()).count()
    }

    fn entry(&self, layer: usize, position: usize) -> Result<usize, ForwardError> {
        if layer >= self.n_layers {
            return Err(ForwardError::CacheLayer {
                layer,
                n_layers: self.n_layers,
            });
        }
        if position >= self.max_tokens {
            return Err(ForwardError::CacheFull {
                position,
                max_tokens: self.max_tokens,
            });
        }
        Ok(layer * self.pages_per_layer + position / PAGE_LEN)
    }

    /// Maps the page holding `position` in every layer, if it is not mapped.
    ///
    /// A freshly mapped page still holds poison in every slot, including the
    /// slots for positions after this one. That is deliberate: it is what makes
    /// a read past the sequence length visible instead of merely wrong.
    pub fn reserve(&mut self, position: usize) -> Result<(), ForwardError> {
        for layer in 0..self.n_layers {
            let idx = self.entry(layer, position)?;
            if self.k_table[idx].is_none() {
                let p = self.free_k.pop().ok_or(ForwardError::CacheExhausted)?;
                self.k_table[idx] = Some(p);
            }
            if self.v_table[idx].is_none() {
                let p = self.free_v.pop().ok_or(ForwardError::CacheExhausted)?;
                self.v_table[idx] = Some(p);
            }
        }
        Ok(())
    }

    /// Writes one layer's K and V for one position.
    ///
    /// `k_row` must already be rotated. The cache stores post-RoPE K, because
    /// what a later position reads has to be what the uncached path would have
    /// computed for this position, and that is the rotated value.
    pub fn write(
        &mut self,
        layer: usize,
        position: usize,
        k_row: &[f32],
        v_row: &[f32],
    ) -> Result<(), ForwardError> {
        let idx = self.entry(layer, position)?;
        for (what, actual) in [("cache k row", k_row.len()), ("cache v row", v_row.len())] {
            if actual != self.token_values {
                return Err(ForwardError::AttentionLen {
                    what,
                    expected: self.token_values,
                    actual,
                });
            }
        }
        let slot = position % PAGE_LEN;
        let kp = self.k_table[idx].ok_or(ForwardError::CacheUnmapped { layer, position })?;
        let vp = self.v_table[idx].ok_or(ForwardError::CacheUnmapped { layer, position })?;
        let ko = kp * self.page_values + slot * self.token_values;
        let vo = vp * self.page_values + slot * self.token_values;
        self.k_pool[ko..ko + self.token_values].copy_from_slice(k_row);
        self.v_pool[vo..vo + self.token_values].copy_from_slice(v_row);
        Ok(())
    }

    /// Publishes `position`, making it visible to `gather_into`.
    ///
    /// Positions must be committed in order and without gaps. A cache that
    /// accepted an out-of-order commit would silently hold a sequence whose
    /// positions do not mean what the rotary angles say they mean.
    pub fn commit(&mut self, position: usize) -> Result<(), ForwardError> {
        if position != self.len {
            return Err(ForwardError::CachePosition {
                expected: self.len,
                actual: position,
            });
        }
        if position >= self.max_tokens {
            return Err(ForwardError::CacheFull {
                position,
                max_tokens: self.max_tokens,
            });
        }
        self.len = position + 1;
        Ok(())
    }

    /// Copies one layer's committed K and V into contiguous buffers, in the
    /// `[token][kv_head][element]` order attention already expects.
    ///
    /// The span is `0..len`, never the page's capacity, so slots after the end
    /// of the sequence are not visited even though the page holds them.
    pub fn gather_into(
        &self,
        layer: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<usize, ForwardError> {
        let need = self.len * self.token_values;
        for (what, actual) in [("cache k view", k_out.len()), ("cache v view", v_out.len())] {
            if actual < need {
                return Err(ForwardError::AttentionLen {
                    what,
                    expected: need,
                    actual,
                });
            }
        }
        for position in 0..self.len {
            let idx = self.entry(layer, position)?;
            let slot = position % PAGE_LEN;
            let kp = self.k_table[idx].ok_or(ForwardError::CacheUnmapped { layer, position })?;
            let vp = self.v_table[idx].ok_or(ForwardError::CacheUnmapped { layer, position })?;
            let ko = kp * self.page_values + slot * self.token_values;
            let vo = vp * self.page_values + slot * self.token_values;
            let d = position * self.token_values;
            k_out[d..d + self.token_values]
                .copy_from_slice(&self.k_pool[ko..ko + self.token_values]);
            v_out[d..d + self.token_values]
                .copy_from_slice(&self.v_pool[vo..vo + self.token_values]);
        }
        Ok(self.len)
    }

    /// Frees every mapped page, poisoning it on the way out, and resets the
    /// sequence to empty. Allocates nothing: the free lists were sized for
    /// every page at construction.
    pub fn clear(&mut self) {
        for idx in 0..self.k_table.len() {
            if let Some(p) = self.k_table[idx].take() {
                let o = p * self.page_values;
                self.k_pool[o..o + self.page_values].fill(POISON);
                self.free_k.push(p);
            }
            if let Some(p) = self.v_table[idx].take() {
                let o = p * self.page_values;
                self.v_pool[o..o + self.page_values].fill(POISON);
                self.free_v.push(p);
            }
        }
        self.len = 0;
    }
}
