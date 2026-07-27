# stride GGUF reader

Reads a GGUF file and exposes its q4_0 weight tensors in the exact block layout
the kernels already consume, so the reader and the kernel agree by construction
rather than by a conversion step that could reorder nibbles.

This expands the original scope. `SPEC.md` scoped model loading and GGUF parsing
*out* of the bandwidth probe deliberately; the probe is done. This is the first
unit of the personal-use engine that grows from it, specified on its own.

## Target file

bartowski's `Meta-Llama-3-8B-Instruct-GGUF`, the **Q4_0** variant only:
`Meta-Llama-3-8B-Instruct-Q4_0.gguf`, roughly 4.3 GB. Not Q4_K_M, not any
K-quant file. A K-quant file is a rejected input, not something to convert.

**The unembedding in this file is Q6_K, not q4_0.** Measured across the file:
225 tensors are q4_0, 65 are f32, and exactly one, `output.weight`, is ggml
type 14. llama.cpp keeps the unembedding at higher precision even in a Q4_0
build, so "a Q4_0 file" never meant every tensor is q4_0, and the original
claim that the kernels read q4_0 "and only that" was wrong about this file
rather than a constraint the file violated.

Q6_K therefore has its own reader and its own expansion, `stride::q6_k`,
covered under "Q6_K on-disk layout" below. It is a second supported layout, not
a widening of the q4_0 kernel: `simd.rs` and the q4_0 block reader are
unchanged, and the two tensor types are distinct at the Rust type level so
neither can be handed to the other's decoder. Nothing else about the
K-quant rejection changes; a file whose *projection* tensors are K-quantised is
still refused.

The file is located at runtime from the `STRIDE_GGUF` environment variable. The
reader never hardcodes a path and never searches for the file.

**The real-file test is mandatory, and an unset `STRIDE_GGUF` is a failure, not
a skip.** The test reads the same variable and fails with a message naming
`STRIDE_GGUF` as the missing requirement.

This differs deliberately from the AVX2 cross-check, which does skip when the
feature is absent, and the difference is not an inconsistency. A CPU without
AVX2 cannot run that kernel at all, so the skip records a fact about the
hardware. A missing environment variable records nothing except that someone
forgot to set it. Skipping there would mean anyone who forgets sees a green run
and never learns the real-file gate did not execute, which is the failure mode
this project exists to avoid: a run that omits its only real check looks
identical to one that passed it.

## Crate

New crate `stride-gguf`, library namespace `stride_gguf`. It depends on
`stride-kernels` for the q4_0 layout constants (`q4_0::BLOCK_BYTES`, `q4_0::QK`)
so the on-disk block size the reader validates is literally the constant the
kernel dequantizes, not a second copy that could drift.

## Dependencies

Zero third-party dependencies. The one thing std does not provide is `mmap`;
this is done through a direct `extern "C"` binding to the system C library's
`mmap`/`munmap` (always linked), not the `libc` crate and not `memmap2`. That is
the only reason `unsafe` appears in this crate.

If a genuine GGUF parse need turns out to require a crate, work stops and the
case is made before adding one. None is expected: GGUF is a flat
length-prefixed binary format.

## GGUF format consumed

GGUF **version 3**, little-endian (the byte order bartowski's file is written
in). Version 2 differs only in that counts were `u32`; this reader accepts
version 3 and rejects others by name rather than guessing.

Header, in order:

| field | type | meaning |
|---|---|---|
| magic | `u32` | must be `0x46554747`, the ASCII "GGUF" little-endian |
| version | `u32` | must be 3 |
| tensor_count | `u64` | number of tensor-info records |
| metadata_kv_count | `u64` | number of metadata key/value pairs |

Then `metadata_kv_count` key/value pairs, then `tensor_count` tensor-info
records, then padding to `general.alignment` (default 32), then the tensor data
blob. Tensor-info `offset` fields are relative to the start of that blob.

### Metadata value encoding

A key is a GGUF string: `u64` byte length then that many UTF-8 bytes. A value is
a `u32` type tag then the payload:

| tag | type | payload |
|---|---|---|
| 0/1 | u8/i8 | 1 byte |
| 2/3 | u16/i16 | 2 bytes |
| 4/5 | u32/i32 | 4 bytes |
| 6 | f32 | 4 bytes |
| 7 | bool | 1 byte, 0 or 1 |
| 8 | string | `u64` len + bytes |
| 9 | array | `u32` element type + `u64` count + elements |
| 10/11 | u64/i64 | 8 bytes |
| 12 | f64 | 8 bytes |

Arrays do not nest an array element type of 9 in this file; a nested array tag is
a rejected input rather than a recursion the reader must handle.

### Metadata keys consumed

Only these are read; every other key is skipped by consuming its typed value and
moving on, never by assuming a fixed record size.

| key | type | expected | use |
|---|---|---|---|
| `general.architecture` | string | `llama` | reject anything else |
| `general.file_type` | u32 | a q4_0 file type | reject non-q4_0 |
| `llama.block_count` | u32 | 32 | transformer layers |
| `llama.embedding_length` | u32 | 4096 | hidden size |
| `llama.feed_forward_length` | u32 | 14336 | intermediate size |
| `llama.attention.head_count` | u32 | 32 | attention heads |
| `llama.attention.head_count_kv` | u32 | 8 | KV heads, GQA ratio 4 |
| `llama.context_length` | u32 | 8192 | context window |

These are the Llama 3 8B dimensions already fixed in `SPEC.md`. The reader
checks the architecture and file type and surfaces the dimensions; it does not
require every dimension to equal the expected value (a differently-sized llama is
not malformed), but a non-llama architecture or a non-q4_0 file type is rejected.
Tokenizer metadata is not consumed by this unit.

## Tensors

### Naming

ggml names, per transformer block `i` in `0..block_count` and at the top level:

| ggml name | shape | type |
|---|---|---|
| `token_embd.weight` | [4096, 128256] | q4_0 |
| `blk.{i}.attn_q.weight` | [4096, 4096] | q4_0 |
| `blk.{i}.attn_k.weight` | [4096, 1024] | q4_0 |
| `blk.{i}.attn_v.weight` | [4096, 1024] | q4_0 |
| `blk.{i}.attn_output.weight` | [4096, 4096] | q4_0 |
| `blk.{i}.ffn_gate.weight` | [4096, 14336] | q4_0 |
| `blk.{i}.ffn_up.weight` | [4096, 14336] | q4_0 |
| `blk.{i}.ffn_down.weight` | [14336, 4096] | q4_0 |
| `blk.{i}.attn_norm.weight` | [4096] | f32 |
| `blk.{i}.ffn_norm.weight` | [4096] | f32 |
| `output_norm.weight` | [4096] | f32 |
| `output.weight` | [4096, 128256] | q4_0 |

The dims above are the ggml order (fastest-varying first): a `[K, M]` tensor is
`M` rows of `K` weights, matching the kernel's `y[M] = W[M,K] * x[K]`.

### Subset this unit exposes

The q4_0 projection tensors, which is what the GEMV kernel consumes:
`token_embd` and per block `attn_q/k/v/output` and `ffn_gate/up/down`. The f32
norm tensors are located and their bytes are reachable, but dequantizing them is
not this unit's job. This unit does not build a forward pass; it maps names to
bytes and decodes q4_0.

`output` is **not** in that list. It is Q6_K and is reached through `q6_k()`,
which returns a `Q6KTensor` rather than a `QTensor`. Asking for it as q4_0 is a
`TensorType` error, and asking for a q4_0 tensor as Q6_K is the same error the
other way round.

### q4_0 on-disk layout

A q4_0 tensor is a contiguous array of 18-byte blocks, 32 weights per block,
**exactly** `stride::q4_0`:

- bytes 0..2: f16 scale, little-endian
- bytes 2..18: 32 packed 4-bit quants, ggml order, byte `2 + j` holds weight `j`
  in its low nibble and weight `j + 16` in its high nibble, for `j` in `0..16`

A tensor of `M` rows and `K` columns is `M * ceil(K / 32)` blocks, row-major,
rows contiguous, each row starting on a fresh block. This is the layout unit 1
locked and the kernel dequantizes; the reader hands back the tensor's bytes
unchanged and asserts the byte count equals `blocks * 18`. There is no nibble
reordering, no repacking, no endianness swap of the packed bytes. The f16 scale
is decoded by the same hand-written `stride::q4_0::f16_to_f32`.

The tensor's total data length must be a whole number of blocks. A q4_0 tensor
whose byte length is not a multiple of 18, or does not equal
`blocks * 18` for its declared dims, is malformed.

### Q6_K on-disk layout

A Q6_K tensor is a contiguous array of **210-byte super-blocks, 256 weights
each**, exactly `stride::q6_k`:

- bytes `0..128`: `ql`, the low 4 bits of each weight
- bytes `128..192`: `qh`, four 2-bit fields per byte holding the high bits
- bytes `192..208`: 16 `int8` sub-block scales, one per 16 weights
- bytes `208..210`: f16 super-block scale, little-endian, decoded by the same
  `stride::q4_0::f16_to_f32`

Each weight is six bits split across `ql` and `qh`, stored biased, so the value
is `(low | high << 4) - 32` in the range `-32..31`, and the result is
`d * scale[i / 16] * q`. The multiply order is the reference's and is kept:
`(d * scale) * q`.

This layout is where a reader goes wrong quietly. The six bits are recombined
from two arrays, and every wrong recombination, a swapped nibble, a bit pair
read at the wrong shift, a sub-block scale off by one, still produces values of
an entirely plausible magnitude. Nothing about the output looks wrong.

**So the expansion is verified against llama.cpp's own gguf-py implementation**,
on real blocks sampled across the whole `output.weight` tensor rather than
taken from the front, compared as **bit equality**. A slow Rust expansion
written alongside the fast one would only establish that two transcriptions of
the same reading of the layout agree, and that reading is the thing in doubt.
The generator is `tools/gen_q6k_reference.py`.

The dims are read in ggml order, `dims[0]` the width each row reduces over and
`dims[1]` the number of rows. Reversing them leaves the element count
unchanged, so no length check can catch a transposed read; the recorded dims
are compared directly instead.

## Rejected or malformed input

Each is a named error, never a guessed fallback, never a silent truncation:

- file cannot be opened, `stat`-ed, or `mmap`-ed
- file shorter than the fixed header
- magic is not `GGUF`
- version is not 3
- a declared count (metadata, tensors, a string length, an array length, a
  dimension) runs past the end of the mapping
- a metadata value type tag is not one of the encodings above, or an array
  element type is itself an array
- `general.architecture` is not `llama`
- `general.file_type` is not a q4_0 type
- a tensor's ggml type is one the reader does not expose and is asked for as
  q4_0, or a q4_0 tensor's byte length is not `blocks * 18`
- a tensor `offset` plus its byte length runs past the end of the tensor-data
  blob
- a requested tensor name is absent

Bounds are checked against the actual mapping length before every read. The
reader never trusts a length field to be in range.

## Unsafe

Confined to the mmap module of `stride-gguf`: the `mmap`/`munmap` FFI calls and
the construction of a `&[u8]` over the mapped region. Every block carries a
`// SAFETY:` comment. For the purpose of the existing unsafe-count test, this
module counts the same as the kernel modules: its blocks are added to the
printed workspace total and the test's confinement list is widened to include
it. No `unsafe` appears anywhere else in the crate.

## Tests

The defining test, and the reason the unit exists: take one real q4_0 tensor
from the actual file (for example `blk.0.attn_q.weight`), read a known slice of
its blocks, dequantize them through the reader, and compare against an
independent slow expansion written in the test, bit for bit with `to_bits()`,
the way unit 1 verified dequant. A synthetic-weights pass does not close this
unit; the point is that real file bytes decode correctly. This test reads
`STRIDE_GGUF` and fails, naming the variable, if it is unset.

Parser and mapping tests run against crafted in-memory GGUF byte streams built
by the test, covering the malformed cases above and a well-formed small file
with a couple of tiny q4_0 tensors, so parsing logic is verified without the
4.3 GB file. These are necessary but not sufficient.

Mutation testing covers the header parse, the metadata value walk (length
handling and type dispatch), the tensor-info parse, and the name-to-bytes
mapping including the offset-plus-length bounds check. The mutation harness is
sanity-checked against known outcomes first, as established. Caught and
survivors are reported; survivors are justified structurally.

## Pass / fail

Pass requires: the real-file dequant test passes against the actual file, with
an unset `STRIDE_GGUF` counting as a failure rather than an absence; every
malformed case is rejected with its named error; parser and mapping
tests pass; `cargo build`, `cargo test`, and `clippy --all-targets` are clean
under `-D warnings`; `unsafe` appears only in the mmap module with a `// SAFETY:`
on every block; the printed unsafe count matches the sources; no `unwrap` or
`expect` outside tests; no `println!` in library code.
