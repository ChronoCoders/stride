//! The whole forward pass: every layer, the final norm, and the logits.
//!
//! This is the first place where error propagates. Every earlier unit was fed
//! the oracle's own input, so a stage's error was measured in isolation. Here
//! layer `N` consumes layer `N-1`'s output, so whatever a layer gets wrong is
//! carried forward and compounded. That is why the drift trend matters more
//! than any single layer's agreement.

use stride_gguf::{Gguf, GgufError, Q6KTensor};

use crate::{ForwardError, Layer, LayerWeights, Unembedding, rms_norm_rows};

/// The tensors outside the layer stack.
pub struct ModelWeights<'a> {
    pub layers: Vec<LayerWeights<'a>>,
    pub output_norm: Vec<f32>,
    /// The unembedding, when a reader here can decode it.
    ///
    /// In this file `output.weight` is Q6_K, the only tensor that is neither
    /// q4_0 nor f32. It is still carried as an option rather than a bare
    /// tensor: a file quantised some other way would land here, and an absence
    /// with the reason recorded cannot be mistaken for a projection that ran.
    pub output: Option<Q6KTensor<'a>>,
    /// The ggml type of `output.weight`, recorded whether or not it loaded.
    pub output_type: u32,
}

impl<'a> ModelWeights<'a> {
    /// Loads every block from 0 to `block_count - 1`, in order, plus the final
    /// norm and the unembedding.
    pub fn load(gguf: &'a Gguf) -> Result<Self, GgufError> {
        let blocks = gguf.dims.block_count as usize;
        let mut layers = Vec::with_capacity(blocks);
        for index in 0..blocks {
            layers.push(LayerWeights::load(gguf, index)?);
        }
        let (output, output_type) = match gguf.q6_k("output.weight") {
            Ok(t) => (Some(t), stride_gguf::GGML_TYPE_Q6_K),
            Err(GgufError::TensorType { ggml_type, .. }) => (None, ggml_type),
            Err(e) => return Err(e),
        };
        Ok(ModelWeights {
            layers,
            output_norm: gguf.f32_tensor("output_norm.weight")?.1,
            output,
            output_type,
        })
    }
}

/// What a full pass produces, kept per layer so drift can be measured rather
/// than only the final answer checked.
pub struct ModelTrace {
    /// One entry per layer, in order: that layer's output.
    pub layer_outputs: Vec<Vec<f32>>,
    pub result_norm: Vec<f32>,
}

/// The stacked model.
pub struct Model {
    layer: Layer,
    hidden: usize,
    eps: f32,
    vocab: usize,
}

impl Model {
    pub fn new(layer: Layer, hidden: usize, eps: f32, vocab: usize) -> Self {
        Model {
            layer,
            hidden,
            eps,
            vocab,
        }
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// The layer the stack runs, so a caller can drive one layer at a time
    /// against known input rather than rebuilding an equivalent one.
    pub fn layer(&self) -> &Layer {
        &self.layer
    }

    /// Runs the embedding rows through every layer, then the final norm and the
    /// unembedding.
    ///
    /// Each layer's weights come from its own index and each layer consumes the
    /// previous layer's output, so the chain is what carries the hidden state
    /// forward.
    pub fn forward(
        &self,
        embd: &[f32],
        w: &ModelWeights,
        positions: &[u32],
    ) -> Result<ModelTrace, ForwardError> {
        let n_tokens = positions.len();
        if embd.len() != n_tokens * self.hidden {
            return Err(ForwardError::OutputLen {
                expected: n_tokens * self.hidden,
                actual: embd.len(),
            });
        }

        let mut layer_outputs = Vec::with_capacity(w.layers.len());
        let mut x = embd.to_vec();
        for weights in &w.layers {
            let trace = self.layer.forward(&x, weights, positions)?;
            x = trace.l_out;
            layer_outputs.push(x.clone());
        }

        let mut result_norm = vec![0.0f32; x.len()];
        rms_norm_rows(&x, &w.output_norm, self.eps, self.hidden, &mut result_norm)?;

        Ok(ModelTrace {
            layer_outputs,
            result_norm,
        })
    }

    /// Projects the final norm to vocabulary-width logits.
    ///
    /// Separate from `forward` because the unembedding is the one weight that
    /// does not go through the q4_0 kernel: it is Q6_K, and it has its own
    /// path. Both widths come from the tensor's dims, and the vocabulary width
    /// is then checked against the metadata rather than either being trusted
    /// alone, because a transposed read agrees with neither.
    pub fn logits(&self, result_norm: &[f32], w: &ModelWeights) -> Result<Vec<f32>, ForwardError> {
        let tensor = w.output.as_ref().ok_or(ForwardError::UnsupportedWeight {
            name: "output.weight",
            ggml_type: w.output_type,
        })?;
        let unembed = Unembedding::new(Q6KTensor {
            dims: tensor.dims.clone(),
            blocks: tensor.blocks,
        })?;
        if unembed.hidden() != self.hidden {
            return Err(ForwardError::UnembeddingWidth {
                hidden: unembed.hidden(),
            });
        }
        if unembed.vocab() != self.vocab {
            return Err(ForwardError::OutputLen {
                expected: self.vocab,
                actual: unembed.vocab(),
            });
        }
        let mut logits = vec![0.0f32; (result_norm.len() / self.hidden) * self.vocab];
        unembed.project_rows(result_norm, &mut logits)?;
        Ok(logits)
    }
}
