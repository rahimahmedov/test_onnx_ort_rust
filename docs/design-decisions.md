# Design decisions

Each decision below gives the choice, the alternatives considered, and the reasons. They are
numbered so the other pages can link to them.

| # | Decision |
|---|---|
| [D1](#d1) | Implement GLiNER2 inference in this crate instead of depending on an existing GLiNER Rust crate |
| [D2](#d2) | Use the multilingual `gliner2-multi-v1` checkpoint |
| [D3](#d3) | Use the fragmented ONNX export |
| [D4](#d4) | Use fp32 weights |
| [D5](#d5) | Read only count slot 0, and skip `count_pred` and `classifier` |
| [D6](#d6) | Reproduce the Python preprocessing exactly |
| [D7](#d7) | Copy tensors between sessions instead of using IoBinding |
| [D8](#d8) | Use overlapping word windows for long text |
| [D9](#d9) | Pin `ort` exactly, to `2.0.0-rc.14` |
| [D10](#d10) | Use one engine behind a mutex, with `spawn_blocking` |
| [D11](#d11) | Default to flat output |
| [D12](#d12) | Ship one binary with an embedded UI and no front-end build |
| [D13](#d13) | Return both byte and code-point offsets |
| [D14](#d14) | Read model dimensions from the graph |

---

<a id="d1"></a>
## D1: Implement GLiNER2 inference here

**Choice.** The prompt builder, the fragment chain and the decoder are written in this crate,
directly on `ort` and `tokenizers`.

**Alternatives.**

- `gline-rs` implements the **original GLiNER** (v1) architecture, not GLiNER2. Its prompt
  format and heads are different, so it can't run GLiNER2 checkpoints.
- `gliner2-rs` (Jugaad) is a full GLiNER2 engine on `ort`. It is a good reference, and this
  project checked its prompt layout against it. But it adds a whole stack (hub client, PII
  and guardrail vocabularies, IoBinding transport, relation and classification paths), and
  for entities it **does** consult `count_pred`, which the Python reference does not
  ([D5](#d5)).
- The `gliner2` crate (Candle) is a different runtime, not `ort`.
- Python behind an HTTP call goes against the point of the project.

**Why.** The goal is to *showcase an ort implementation of GLiNER2*. Writing the chain out
makes every step visible and readable in about 700 lines, with nothing hidden behind a
dependency. It also gives full control over decoding fidelity, multilingual offsets and
windowing.

<a id="d2"></a>
## D2: The multilingual checkpoint

**Choice.** `fastino/gliner2-multi-v1` (mDeBERTa-v3-base, about 205 M parameters).

**Alternatives.** `gliner2-base-v1` and `gliner2-large-v1` use English DeBERTa-v3, whose
vocabulary handles Cyrillic and Azerbaijani or Turkish letters badly. The newer
`gliner2.5-multi-v1` uses a different "boundary" architecture (half-open spans, other heads),
which would need a different engine. Its ONNX exports are also less established.

**Why.** The requirement is English, Russian, Azerbaijani and Turkish. mDeBERTa-v3 was
pre-trained on CC100 across about 100 languages, including all four, and the GLiNER2
fine-tune keeps that. Testing confirmed high-confidence results in all four, with native and
with English labels.

<a id="d3"></a>
## D3: The fragmented ONNX export

**Choice.** `jugaadsrl/gliner2-multi-v1-onnx`, folder `fp32_v2/`: six small graphs chained by
the host.

**Alternatives.** Exporting the whole model as one graph. GLiNER2's forward pass loops over
tasks in Python, gathers positions that change per input, and runs a recurrent layer whose
step count depends on data. Tracing that into a single graph either fails or freezes the
shapes. Exporting it ourselves would need PyTorch and a custom export script.

**Why.** The fragments have dynamic axes wherever it matters (`S`, `W`, `M`), so one set of
files serves any text and any number of labels. The `v2` variants are the cleaner ones. Per
the export's model card, `count_lstm_fixed` uses a native `nn.GRU` in place of the
training-time `CompileSafeGRU`, which it says fixes out-of-bounds `Gather` errors on
variable-length input, and `scorer` replaces `Einsum` with `Reshape`/`MatMul`/`Transpose`.
The gathers are also separate fragments, so the host passes plain index lists instead of
building gathered tensors itself.

<a id="d4"></a>
## D4: fp32 weights

**Choice.** The `*_fp32.onnx` files (encoder 1.1 GB).

**Alternatives.** `fp16` (half the size) and `fp16_iobinding`.

**Why.** The app runs on the CPU by default. Most ONNX Runtime CPU kernels compute in fp32,
so an fp16-weight graph mostly adds cast nodes and gives no speed-up, while fp16 rounding can
nudge scores that sit near the threshold. fp16 pays off on GPUs and NPUs. Switching later is
a file-name change in `Engine::load`, plus `half` tensors for the fp16 input/output variant.

<a id="d5"></a>
## D5: Only count slot 0; skip `count_pred` and `classifier`

**Choice.** For NER the engine reads `entity_scores[0]`, and it never loads `count_pred` or
`classifier`.

**Why.** This is what GLiNER2 itself does. In the Python runtime
(`inference/runtime.py`, `_compute_direct_span_logits_batched`):

```python
if batch.task_types[sample_idx][task_idx] == "entities":
    pred_count = 1
```

and `_extract_entities` reads `span_scores[0, :, -text_len:]`. `count_pred` predicts how many
instances a *structure* (a JSON-like record) has. `classifier` scores classification labels.
Neither is part of entity extraction. Using `count_pred` for entities, as some ports do, could
drop all entities whenever it predicts 0, and could add duplicates from slots ≥ 1. Skipping
the two fragments also saves loading time and memory.

<a id="d6"></a>
## D6: Reproduce the Python preprocessing exactly

**Choice.** The same word-splitting regex, lower-casing of text words but not labels, no
`[CLS]`/`[SEP]`, each piece tokenized separately, and markers (not label words) as label
embeddings.

**Why.** A transformer is only accurate on inputs that look like its training data. None of
these details makes the model fail loudly; each one just quietly costs accuracy. For example,
leaving the text in its original case would feed the model case patterns it never saw in
fine-tuning. Each rule was checked against the Python source (`processor.py`,
`processing/word_splitter.py`) and against the `gliner2-rs` ground-truth positions test
(`[[1, 6, 8, 10], …]`). The worked token example in
[architecture.md](architecture.md#worked-example-with-real-token-ids) shows the result.

The one intended difference: lower-casing is per word, after splitting on the original text,
never on the whole text first. Python does the same for the same reason: Unicode lower-casing
can change length (`İ` becomes `i̇`, two characters), which would corrupt offsets. That matters
for Turkish and Azerbaijani, where `İ` is common.

<a id="d7"></a>
## D7: Copy tensors between sessions

**Choice.** Each fragment's output is copied to a `Vec<f32>`, then wrapped in a new
`Tensor` for the next fragment.

**Alternatives.**

- `IoBinding`, which keeps outputs in ONNX Runtime memory and binds them directly as the next
  session's inputs.
- Merging the fragments into one graph offline (with ONNX's `compose` tooling).

**Why.** On the CPU, "device memory" *is* host memory, so binding saves only a `memcpy` of
1–5 MB per step. That takes microseconds next to an encoder pass of hundreds of milliseconds.
In return, the code stays simple and safe under `ort` 2.0's borrow rules (outputs borrow
their `&mut Session`). On a discrete GPU the trade-off flips, because each copy crosses PCIe.
[development.md](development.md#gpu-execution) describes the change.

<a id="d8"></a>
## D8: Overlapping word windows for long text

**Choice.** Pack whole words into windows that fit `512 − prompt` tokens, overlap them by 24
words, and merge with de-duplication plus the same greedy suppression.

**Alternatives.**

- Truncation: silently ignores everything after about 450 tokens.
- Sentence-based chunks: they depend on language-specific sentence splitting, which differs
  across the four languages, and one sentence can still be longer than the budget.
- Feeding more than 512 positions: mDeBERTa's relative positions degrade beyond its training
  length, giving quietly worse results.

**Why.** Word-based packing can't split a word, works the same in every language, and fills
each window to the budget. An overlap of 3 × the maximum span width (8) guarantees every
possible span is fully inside some window, with context on both sides. Merging in one global
pass means the final result doesn't depend on where the windows fell.

<a id="d9"></a>
## D9: Pin `ort = "=2.0.0-rc.14"`

**Why.** `ort` 2.0 has been in release-candidate status for a long time, and its API changes
between candidates. rc.14 alone made sessions need an explicit `Environment`
(`Session::builder(&env)`), and earlier candidates changed `run` to `&mut self` and changed
what `try_extract_tensor` returns. A caret requirement (`^2.0.0-rc.14`) would let
`cargo update` pull in a later rc and break the build. This is an application, not a library,
so an exact pin costs nothing and makes builds reproducible.

<a id="d10"></a>
## D10: One engine behind a mutex, with `spawn_blocking`

**Choice.** `Arc<Mutex<Engine>>`, locked inside `tokio::task::spawn_blocking`.

**Alternatives.**

- A pool of N engines: N × 1.2 GB of RAM.
- One engine per request: loading takes 6–9 s.
- An actor task with a channel: same behaviour, more code.

**Why.** Each extraction already uses every core through ONNX Runtime's intra-op thread pool,
so a second extraction running at the same time on the same CPU would mostly fight it for
cores. Serializing costs almost no throughput on one machine. `spawn_blocking` keeps the async
workers free, so the UI and `/api/info` stay responsive while inference runs. A
`std::sync::Mutex` is right because no `.await` happens while it is locked.

<a id="d11"></a>
## D11: Default to flat output

**Choice.** `flat_ner = true` unless `--nested` or `"flat_ner": false` is given.

**Why.** GLiNER2's own default suppresses overlaps only *within* a label, so the same span can
come back as both `person` and `first name`, or `organization` and `airline`. That is right
for pipelines that want every interpretation, but in a showcase it makes the highlighting
ambiguous. Flat output gives one answer per stretch of text, and nested mode is a toggle away
for anyone who wants the reference behaviour.

<a id="d12"></a>
## D12: One binary, embedded UI, no front-end build

**Choice.** `index.html` is plain HTML, CSS and JavaScript, compiled in with `include_str!`.

**Why.** For a showcase, `cargo run --release` should be the entire setup: no Node, no
bundler, and no static directory to ship next to the binary. The UI is small enough
(about 330 lines) that a framework would add more than it saves. The trade-off is that
changing the UI needs a recompile, which is quick because only the app crate rebuilds.

<a id="d13"></a>
## D13: Return both byte and code-point offsets

**Why.** The engine works in UTF-8 byte offsets, which are exact and free in Rust. But
Python and JavaScript clients index strings differently, and in Russian, Azerbaijani and
Turkish text almost every entity has a byte offset that differs from its character offset
(`Bakı` in `Şəhər Bakı`: byte 10, character 6). Returning both means every client takes the
field that matches its string model, with no conversion of its own and no off-by-N bugs.

<a id="d14"></a>
## D14: Read model dimensions from the graph

**Choice.** `H`, `MW` and `MAX_COUNT` come from the static shapes of `count_lstm_fixed` and
`scorer` at load time.

**Why.** Hard-coding `768 / 8 / 20` would work for this checkpoint, but it would turn a
mismatched export, such as a large model with `H = 1024`, into wrong indexing at run time
(garbage scores, or a panic deep in slicing). Reading them makes a compatible export work
with no code change, and makes an incompatible one fail at start-up with a message that names
the dimension.

---

## Known limitations

- **One task type.** Only the GLiNER2 `entities` task is implemented. Relations,
  classification and structured extraction need the other heads; see
  [development.md](development.md#adding-classification-or-relations).
- **Span length.** Entities longer than 8 words (`MW`) can't be found as one span. This is a
  property of the checkpoint.
- **Labels can't contain commas** in the CLI and UI, where a comma separates labels. The JSON
  API takes an array, so it has no such limit.
- **Throughput.** Requests are serialized on one engine ([D10](#d10)).
- **The CPU is the only tested provider.** CoreML is opt-in and untested.
