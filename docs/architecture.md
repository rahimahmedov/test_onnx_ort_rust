# Architecture and implementation logic

This page explains how the app turns a text and a list of entity types into entities, step by
step. It covers what each step does, the tensor shapes involved, and why the step is there.
[code-walkthrough.md](code-walkthrough.md) then maps each step to the Rust code, and
[design-decisions.md](design-decisions.md) collects the reasoning behind the larger choices.

1. [What GLiNER2 is](#1-what-gliner2-is)
2. [The system at a glance](#2-the-system-at-a-glance)
3. [Step 1: splitting the text into words](#3-step-1-splitting-the-text-into-words)
4. [Step 2: building the prompt](#4-step-2-building-the-prompt)
5. [Step 3: the ONNX fragment chain](#5-step-3-the-onnx-fragment-chain)
6. [Step 4: turning scores into entities](#6-step-4-turning-scores-into-entities)
7. [Long texts and the 512-token window](#long-texts-and-the-512-token-window)
8. [Offsets: bytes, characters and UTF-16](#8-offsets-bytes-characters-and-utf-16)
9. [Concurrency](#concurrency)
10. [Performance](#10-performance)

---

## 1. What GLiNER2 is

Classic NER models such as spaCy's or a BERT token classifier learn a **fixed** set of types
(`PER`, `ORG`, `LOC`…) as output classes. Adding a type means collecting data and retraining.

**GLiNER** (Generalist and Lightweight model for Named Entity Recognition) works differently.
Entity types are given as **text, in the input**, next to the sentence. The model encodes
both together and scores every candidate span against every type. Because a type is just a
string, it can be anything: `aircraft model`, `şəxs`, `денежная сумма`. This is called
*zero-shot* NER.

**GLiNER2** (Fastino, 2025) generalises this into a schema-driven extractor. One prompt can
ask for entities, relations, classifications and structured records. This app uses only the
**entities** task, which is what NER needs.

The checkpoint used here is `fastino/gliner2-multi-v1`:

| Property | Value |
|---|---|
| Encoder | mDeBERTa-v3-base (multilingual DeBERTa, about 100 languages) |
| Parameters | about 205 M |
| Hidden size `H` | 768 |
| Maximum span width `MW` | 8 words |
| Maximum count `MAX_COUNT` | 20 occurrence slots (relations and structures use them; entities use slot 0) |
| Context | 512 sub-word tokens, prompt and text combined |

The multilingual encoder is what makes Russian, Azerbaijani and Turkish work. Their words and
the label words land in one shared embedding space, which is also why English labels work on
Russian text.

## 2. The system at a glance

```text
                ┌───────────────────────── src/gliner2/processor.rs ─────────────────────────┐
 text ─────────►│ WordSplitter: regex → words with byte offsets                               │
 labels ───────►│ Label::parse: "name: description"                                           │
                │ Processor::encode: prompt + words → input_ids, marker positions, word starts│
                └──────────────────────────────────────────┬──────────────────────────────────┘
                                                           │ (once per 512-token window)
                ┌───────────────────────── src/gliner2/engine.rs ────────────────────────────┐
                │ plan_windows: split long texts into overlapping windows                     │
                │ run_window: six ort::Session runs (encoder → … → scorer)                    │
                │ collect: threshold the [W, MW, M] score cube → candidate spans              │
                │ dedupe → suppress_overlaps (greedy NMS) → sort → add_char_offsets           │
                └──────────────────────────────────────────┬──────────────────────────────────┘
                                                           │ Vec<Entity>, Timings
                ┌──────────────── src/main.rs (CLI) / src/web/mod.rs (HTTP) ──────────────────┐
                │ extract → table or JSON              /api/extract → JSON → index.html UI    │
                └─────────────────────────────────────────────────────────────────────────────┘
```

Notation used below:

| Symbol | Meaning |
|---|---|
| `S` | Sequence length in sub-word tokens (prompt + text), at most 512 |
| `W` | Number of text words in the current window |
| `M` | Number of entity types (labels) |
| `H` | Hidden size, 768 |
| `MW` | Maximum span width, 8 |
| `MAX_COUNT` | Occurrence slots, 20 |

## 3. Step 1: splitting the text into words

GLiNER2 scores **spans of words**, not sub-word tokens, so the first step splits the text into
words. It must split exactly the way the model saw text in training, so `WordSplitter`
reproduces GLiNER2's Python `WhitespaceTokenSplitter`. The regex tries these alternatives in
order:

| Order | Pattern | Matches | Why |
|---|---|---|---|
| 1 | `https?://\S+` or `www\.\S+` | URLs | A URL is one entity, not 15 punctuation-separated pieces |
| 2 | `[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}` | E-mail addresses | Same reason |
| 3 | `@[a-z0-9_]+` | @handles | Same reason |
| 4 | `\w+(?:[-_]\w+)*` | Words, including hyphenated and underscored ones | `Касым-Жомарт`, `BMT-nin` and `SOCAR-ın` stay one word |
| 5 | `\S` | Any other single non-space character | Punctuation becomes its own word: `,` `.` `«` `$` |

It runs case-insensitively (`(?i)`). Rust's `\w` is Unicode-aware by default and already
includes combining marks and the zero-width joiners, which the Python version adds explicitly.
So letters like `ə ı ş ğ ç ö ü İ` and Cyrillic all count as word characters.

Each word is stored only as a **byte range** (`Word { start, end }`) into the original
string. Nothing is copied, and every later step can map back to the exact source text.

Example:

```text
"İlham Əliyev Bakıda, e-mail: a.b@mail.az!"
 → İlham | Əliyev | Bakıda | , | e-mail | : | a.b@mail.az | !
```

This exact case is a unit test (`splitter_keeps_offsets_into_original_text`).

## 4. Step 2: building the prompt

### Layout

GLiNER2 reads one sequence that holds the **schema** (what to look for) followed by the
**text**:

```text
( [P] entities ( [E] person [E] city ) ) [SEP_TEXT] rahim lives in bakı
```

| Piece | Role |
|---|---|
| `(` … `)` | Structural brackets the model was trained with |
| `[P]` | Prompt marker. Its contextual embedding summarises the whole task. |
| `entities` | The task name. For NER it is always the literal word `entities`. |
| `[E]` | Entity marker, one before each label. **Its** embedding becomes that label's query vector. |
| `person`, `city` | The label text the user typed, unchanged |
| `[SEP_TEXT]` | Separates the schema from the text |
| `rahim lives in bakı` | The text words, **lower-cased** |

`[P]`, `[E]` and `[SEP_TEXT]` are special tokens the GLiNER2 tokenizer adds to mDeBERTa's
vocabulary (IDs 250104, 250106 and 250103).

### Worked example with real token IDs

This is the actual output of the bundled `tokenizer.json`. Each piece is tokenized
separately, without special tokens:

| Position | Piece | Sub-tokens | IDs | Recorded as |
|---|---|---|---|---|
| 0 | `(` | `▁(` | 275 | |
| **1** | `[P]` | `[P]` | 250104 | **schema position 0** |
| 2–4 | `entities` | `▁` `e` `ntities` | 260 266 188457 | |
| 5 | `(` | `▁(` | 275 | |
| **6** | `[E]` | `[E]` | 250106 | **schema position 1 (person)** |
| 7 | `person` | `▁person` | 2986 | |
| **8** | `[E]` | `[E]` | 250106 | **schema position 2 (city)** |
| 9 | `city` | `▁city` | 9417 | |
| 10–11 | `)` | `▁` `)` | 260 272 | |
| 12–13 | `)` | `▁` `)` | 260 272 | |
| 14 | `[SEP_TEXT]` | `[SEP_TEXT]` | 250103 | |
| **15**–16 | `rahim` | `▁` `rahim` | 260 113267 | **word 0 starts at 15** |
| **17** | `lives` | `▁lives` | 36364 | **word 1 starts at 17** |
| **18** | `in` | `▁in` | 282 | **word 2 starts at 18** |
| **19** | `bakı` | `▁bakı` | 62273 | **word 3 starts at 19** |

`Processor::encode` returns three things:

```text
input_ids        = [275, 250104, 260, 266, 188457, 275, 250106, 2986, 250106, 9417, 260, 272, 260, 272, 250103, 260, 113267, 36364, 282, 62273]
schema_positions = [1, 6, 8]          // [P], then one [E] per label
word_positions   = [15, 17, 18, 19]   // first sub-token of each word
```

### Rules that must match training

Each of these was checked against the Python reference. Getting any of them wrong doesn't
crash anything; it just quietly lowers accuracy.

1. **No `[CLS]` / `[SEP]`.** The sequence starts at `(`, not at `[CLS]`, and every piece is
   encoded with `add_special_tokens = false`. Wrapping it would shift every position and feed
   the model a format it never saw in training.
2. **Each piece is tokenized on its own.** Tokenizing the joined string would let
   SentencePiece merge across piece boundaries, so the marker and word positions could no
   longer be tracked exactly.
3. **Markers, not label words, are the label representations.** The schema positions point at
   `[P]` and `[E]`. Self-attention puts each label's meaning into the `[E]` token just before
   it.
4. **Text words are lower-cased, labels are not.** Python's processor calls
   `word_splitter(text, lower=True)` on the text only. Lower-casing happens per word, *after*
   splitting, so the byte offsets still point into the original-case text. That matters: for
   example, `"İ".to_lowercase()` is two characters (`i` + U+0307), so lower-casing the whole
   text first would shift every offset after it. Entities come back in their original
   casing.
5. **A word with no sub-tokens still gets one.** If the tokenizer returns nothing for a word,
   which is rare but possible for odd Unicode, `[UNK]` is inserted. That way word `i` always
   has exactly one embedding row `i`.

### Descriptions

A label written as `drug: name of a medication` splits into a name (`drug`) and a description.
Descriptions go into the task-name slot, the same way GLiNER2's `_transform_schema` does it:

```text
( [P] entities [DESCRIPTION] drug: name of a medication ( [E] drug [E] dosage ) ) [SEP_TEXT] …
```

The `[E] drug` marker still carries the short name, and the description is extra context the
encoder can attend to.

## 5. Step 3: the ONNX fragment chain

### Why the model is in fragments

A GLiNER2 forward pass is not one fixed graph. It loops over schema tasks, gathers positions
that change per input, and uses a recurrent layer whose length depends on the number of
labels. The original PyTorch code doesn't export to a single ONNX graph cleanly, so the
community export splits the model into **fragments**, each a small graph with dynamic axes,
and leaves the control flow to the host program. This app is that host program: it runs the
fragments in order and passes tensors between them.

### The chain

```text
input_ids [1,S], attention_mask [1,S]
        │
   ①  encoder ─────────────────────────────► last_hidden_state [1,S,H]
        │                                              │
        │                                              ├──────────────────────────────┐
   ②  token_gather(last_hidden_state, word_positions [W])                             │
        │  → text_embs [1,W,H]                                                        │
   ③  span_rep(text_embs, span_idx [1,W·MW,2])                                        │
        │  → span_embeddings [1,W,MW,H]                                               │
        │                                     ④  schema_gather(last_hidden_state, schema_positions [M+1])
        │                                              │  → pc_emb [1,H] (unused), field_embs [M,H]
        │                                     ⑤  count_lstm_fixed(field_embs)
        │                                              │  → struct_proj [MAX_COUNT,M,H]
   ⑥  scorer(span_embeddings, struct_proj) ◄───────────┘
        │  → entity_scores [MAX_COUNT,W,MW,M]   (already sigmoid-ed)
        ▼
   keep slot 0 → scores [W,MW,M]
```

Real signatures, as printed by `test_ner inspect` (`?` marks a dynamic axis):

| # | Fragment | Inputs | Outputs |
|---|---|---|---|
| ① | `encoder` | `input_ids: i64[?,?]`, `attention_mask: i64[?,?]` | `last_hidden_state: f32[?,?,768]` |
| ② | `token_gather` | `last_hidden_state: f32[?,?,768]`, `word_indices: i64[?]` | `text_embs: f32[?,?,768]` |
| ③ | `span_rep` | `hidden_states: f32[?,?,768]`, `span_idx: i64[?,?,2]` | `span_embeddings: f32[?,?,8,768]` |
| ④ | `schema_gather` | `last_hidden_state: f32[?,?,768]`, `schema_indices: i64[?]` | `pc_emb: f32[?,768]`, `field_embs: f32[?,768]` |
| ⑤ | `count_lstm_fixed` | `field_embs: f32[?,768]` | `struct_proj: f32[20,?,768]` |
| ⑥ | `scorer` | `span_embeddings: f32[?,?,8,768]`, `struct_proj: f32[20,?,768]` | `entity_scores: f32[20,?,8,?]` |

### What each fragment does

**① encoder (mDeBERTa-v3-base, 1.1 GB).** This is a 12-layer transformer. Every token
attends to every other token, so the text's embeddings are conditioned on the labels and the
labels' embeddings are conditioned on the text. That two-way conditioning is the core of the
GLiNER idea. The attention mask is all ones, because there is a single unpadded sequence.

**② token_gather.** This picks rows `word_positions` out of `last_hidden_state`, using each
word's first sub-token as its embedding (GLiNER's `token_pooling = "first"`). `[1,S,H]`
becomes `[1,W,H]`. The fragment is tiny (one `Gather`), but keeping it in ONNX means the
standard export runs unchanged.

**③ span_rep (66 MB).** This builds an embedding for every candidate span. Spans are listed
as `(start_word, end_word)` pairs, inclusive, for each start word `w` and width offset
`k ∈ 0..MW`:

```text
span_idx[w·MW + k] = (w, w+k)   if w+k < W
                   = (0, 0)     otherwise   (padding, ignored later)
```

For `W = 3` and `MW = 2` that gives `(0,0) (0,1) (1,1) (1,2) (2,2) (0,0)`, which is unit test
`span_index_layout`. Internally this is GLiNER2's `SpanMarkerV0` layer (`gliner2/layers.py`):

```python
start_rep = project_start(h)            # MLP on every word
end_rep   = project_end(h)              # a second MLP on every word
cat = concat(start_rep[span.start], end_rep[span.end]).relu()
span_embeddings = out_project(cat).view(B, W, MW, H)
```

So a span is represented by **its boundary words only**, each seen through its own learned
projection. That is cheap, and it works because the encoder has already mixed each word's
context into its embedding. Spans that run off the end of
the text are padded with `(0,0)` instead of being left out, so the tensor keeps a fixed
`W × MW` grid that the scorer can broadcast over.

**④ schema_gather.** This picks the `[P]` and `[E]` rows:
`schema_positions = [p, e₁, …, e_M]` gives `pc_emb = row p` and `field_embs = rows e₁…e_M`.
`pc_emb` is the whole-prompt vector that GLiNER2 feeds into `count_pred` to predict how many
instances a *structure* has. For plain entities GLiNER2 always uses a count of 1 (see the
next section), so the app ignores `pc_emb` and never loads `count_pred`.

**⑤ count_lstm_fixed (43 MB).** This turns the `M` label embeddings into **count-aware query
vectors**: one set of `M` queries for each occurrence slot `0..MAX_COUNT`. In GLiNER2's full
schema language, slot `c` means "the c-th instance of this structure". This is how it pulls
out several records from one text. It is GLiNER2's `CountLSTM` (`gliner2/layers.py`):

1. A learned positional embedding gives one vector per slot, `pos_embedding[0..20]`.
2. A GRU steps through the slots, with the label embeddings `field_embs [M,H]` as its
   initial hidden state, so each label's hidden state evolves slot by slot.
3. An MLP projector (`2H → 4H → H`, ReLU) combines each step's GRU output with the original
   label embedding.

The export unrolls the GRU to a fixed 20 steps ("fixed" in the file name) and replaces the
training-time `CompileSafeGRU` with a plain `nn.GRU`, so the output is always `[20, M, H]`.
Even for entities, where only slot 0 is read, the label queries go through this layer.
Skipping it would compare spans against raw `[E]` embeddings the scorer never saw in
training.

**⑥ scorer.** This computes a dot product between every span embedding and every label
query, followed by a sigmoid. In PyTorch it is
`torch.einsum('lkd,bpd->bplk', span_rep, struct_proj)`. The ONNX export swaps the `Einsum`
for `Reshape` + `MatMul` + `Transpose`, which more execution providers support:

```text
entity_scores[c, w, k, m] = σ( span_embeddings[0, w, k, :] · struct_proj[c, m, :] )
```

The result is `[20, W, MW, M]`, a probability for every slot, span start, span width and
label.

### Why only slot 0 is read

In GLiNER2's Python runtime (`_compute_direct_span_logits_batched`), the count for a schema
task is:

```python
if batch.task_types[sample_idx][task_idx] == "entities":
    pred_count = 1
else:
    pred_count = int(next(counts))   # from count_pred
```

and `_extract_entities` reads `span_scores[0, ...]`. So for NER, slot 0 is the whole answer,
and `count_pred` is never consulted. Because the scorer's output is laid out with the slot as
its outermost dimension, slot 0 is simply the first `W·MW·M` floats, and the engine slices
exactly that: `scores[..w * mw * m]`.

### Passing tensors between sessions

`ort` 2.0's `Session::run` takes `&mut self`, and its outputs **borrow** the session. An
output of one session therefore can't be fed straight into another while the first is still
borrowed. The engine copies each output into a `Vec<f32>` inside a block scope, which ends
the borrow, and builds a new `Tensor` from it for the next fragment. The copies are small
next to the encoder's compute: `last_hidden_state` for a full 512-token window is
512 × 768 × 4 B = 1.5 MB, and the largest, `span_embeddings`, is about
`W × 8 × 768 × 4 B`, or 4.9 MB for 200 words. The alternative, ORT's `IoBinding`, mostly pays
off on GPUs, where it avoids PCIe copies. See [design-decisions.md](design-decisions.md#d7).

## 6. Step 4: turning scores into entities

### 6.1 Thresholding (`Engine::collect`)

For each window, the engine walks the `[W, MW, M]` cube:

```text
for start in 0..W:
  for k in 0..min(MW, W - start):        // only real spans, so the (0,0) padding is skipped
    for label m:
      score = scores[(start·MW + k)·M + m]
      if score ≥ threshold:
        byte range = words[start].start .. words[start+k].end
        text       = original_text[range].trim()
        → candidate Entity
```

The span's byte range runs from the first byte of its first word to the last byte of its last
word, so it covers everything between them, including spaces and punctuation, exactly as it
appears in the source. Empty spans after trimming are dropped.

### 6.2 De-duplication across windows (`dedupe`)

When windows overlap, the same span can be found twice with slightly different scores,
because its context differs. Candidates are keyed by `(byte start, byte end, label)`, and only
the highest score is kept.

### 6.3 Overlap suppression (`suppress_overlaps`)

This is greedy non-maximum suppression, the same as GLiNER2's `finalize_spans` default:

1. Sort candidates by score, descending. Ties are broken by start, end, then label, so the
   output is deterministic.
2. Walk the list. Keep a candidate unless it **overlaps** a span already kept, where two
   half-open ranges `[a,b)` and `[c,d)` overlap when `a < d && c < b`.
3. Which kept spans count depends on the mode:
   - **flat** (`flat_ner = true`): any kept span, so one label per stretch of text;
   - **nested** (`flat_ner = false`): only kept spans with the **same label**, which is
     GLiNER2's default. `Rahim` can then be both `person` and `first name`.

Why greedy NMS is needed: the model scores every sub-span. In
`Ursula von der Leyen` with label `person`, the spans `Ursula`, `Ursula von der` and
`von der Leyen` can all clear the threshold. The full name has the highest score, so it is
kept first and the fragments, which overlap it, are dropped.

### 6.4 Final ordering and offsets

The survivors are sorted by `(start, end)`, which is reading order, and `add_char_offsets`
fills in `char_start` and `char_end`. See [section 8](#8-offsets-bytes-characters-and-utf-16).

## Long texts and the 512-token window

mDeBERTa was trained with 512 positions, and the prompt shares that budget with the text.
`plan_windows` handles texts of any length:

1. **Measure the schema.** `schema_len(labels)` encodes the prompt with no words and counts
   its tokens. If `schema + 16 > 512`, the request fails with a clear error. That only
   happens with dozens of labels or very long descriptions.
2. **Budget the rest.** `budget = 512 − schema` tokens are left for text.
3. **Measure the words.** Each word's lower-cased sub-token count is computed once, with a
   minimum of 1 to match the `[UNK]` rule.
4. **Pack greedily.** A window grows from word `lo` until adding the next word would go over
   the budget. A single word longer than the whole budget still forms a window of its own, so
   the loop always makes progress.
5. **Overlap.** The next window starts 24 words before the end of the previous one
   (`WINDOW_OVERLAP_WORDS`). An entity cut in half at the end of one window is therefore seen
   whole near the start of the next. 24 words is three times the maximum span width of 8, so
   any entity that fits the model's span limit is fully inside at least one window, with
   context on both sides.
6. **Merge.** All windows' candidates are mapped back to global byte offsets (they already
   are, because words keep their offsets into the full text), then de-duplicated and
   suppressed together as described above.

Example from testing: a 992-word text with 3 labels gave **3 windows**, and every entity was
found, including entities in the first and last sentences.

Label count trade-off. Every label adds about 2–4 tokens to the prompt (`[E]` plus the label's
sub-tokens) and one column to the score cube. 10 labels take about 40 tokens, which leaves
about 470 for text. The app's limit of 40 labels per request stays well inside the budget for
normal-length labels.

## 8. Offsets: bytes, characters and UTF-16

Every entity carries two kinds of offset:

| Field | Unit | For |
|---|---|---|
| `start`, `end` | UTF-8 **bytes** | Rust (`&text[start..end]`), Go, byte buffers |
| `char_start`, `char_end` | Unicode **code points** | Python `str`, JavaScript `Array.from(text)` |

Byte offsets are what the regex and Rust slicing work in, so they are exact with no
conversion. They are awkward for other languages, though: in `"Şəhər Bakı"`, the word `Bakı`
starts at byte 10 but at character 6.

`add_char_offsets` builds a table that maps each byte index to its code-point index, in one
pass over `text.char_indices()`, and looks up both ends of each entity. Unit test
`char_offsets_for_multibyte_text` checks the `Şəhər Bakı` case.

JavaScript strings are UTF-16, where a character outside the Basic Multilingual Plane (an
emoji, for example) takes two units. The UI therefore never uses `text.slice()`. It converts
the text with `Array.from(text)`, which iterates by code point, and slices that array.

## Concurrency

- An `Engine` owns six `ort::Session`s. In `ort` 2.0, `Session::run` needs `&mut self`, so
  one engine runs one extraction at a time.
- The web server wraps the engine in `Arc<Mutex<Engine>>`. Each request locks it inside
  `tokio::task::spawn_blocking`, so the CPU-heavy inference runs on Tokio's blocking pool and
  never stalls the async worker threads that accept connections and serve the UI.
- Requests are therefore **serialized**. That is fine for a showcase, and each run already
  uses every core through ONNX Runtime's intra-op thread pool (`--threads`, all logical CPUs
  by default). Running two requests in parallel on the same cores would mostly fight over
  them. If you need throughput, see the scaling options in
  [development.md](development.md#scaling-out).
- If an extraction panics while holding the lock, the mutex becomes "poisoned". The server
  recovers the guard (`unwrap_or_else(|p| p.into_inner())`) instead of failing every later
  request, because the engine keeps no state between calls that a panic could leave half
  updated.

## 10. Performance

Measured on an Apple M1 Max (10 cores, 32 GB), CPU execution provider, fp32, release build:

| Workload | Time |
|---|---|
| Model load (six sessions + tokenizer) | 6–9 s |
| About 30–40 words, 6–8 labels, 1 window | 370–500 ms |
| 992 words, 3 labels, 3 windows | about 2.4 s |
| Tokenization and window planning | under 1 ms for short texts |

Almost all of the time goes to the encoder. Cost grows with sequence length (attention is
quadratic in `S`, though at `S ≤ 512` the linear layers still dominate) and with the number of
windows. The number of labels barely matters beyond the tokens it adds to the prompt.
