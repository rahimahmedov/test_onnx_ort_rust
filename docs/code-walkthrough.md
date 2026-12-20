# Code walkthrough

This page goes through every Rust module, type and function: what it does, how it does it,
and why it is written that way. Read [architecture.md](architecture.md) first for the
concepts; this page assumes them.

```text
src/
├── main.rs               CLI entry point: argument parsing, subcommand dispatch     (104 lines)
├── gliner2/
│   ├── mod.rs            public surface of the inference library                    (7 lines)
│   ├── processor.rs      text → words → prompt → token IDs                          (201 lines)
│   └── engine.rs         ONNX Runtime sessions, fragment chain, decoding            (532 lines)
└── web/
    ├── mod.rs            axum HTTP server and JSON API                              (91 lines)
    └── index.html        single-page UI, compiled into the binary                   (328 lines)
```

The dependency direction only goes one way: `main` → `web` → `gliner2`, and `main` →
`gliner2`. `gliner2` knows nothing about HTTP or the CLI, so it could become its own crate
unchanged.

---

## `Cargo.toml`

| Dependency | Why it's here |
|---|---|
| `ort = "=2.0.0-rc.14"` | Rust bindings to ONNX Runtime, the engine that runs the model. It is pinned **exactly**, because `ort` 2.0 release candidates break the API between versions (rc.14 alone changed how sessions are created, see [D9](design-decisions.md#d9)). Default features download a prebuilt ONNX Runtime at build time. |
| `tokenizers = { default-features = false, features = ["fancy-regex"] }` | Hugging Face's own Rust tokenizer library, the same code the Python `transformers` stack uses, so the token IDs match exactly. `fancy-regex` replaces the default `onig` backend, which is a C library compiled from source. That makes builds simpler and more portable. |
| `regex` | The word splitter. Linear-time matching and Unicode-aware `\w`. |
| `anyhow` | Error handling with context chains (`.context("loading …")`). This is an application, so callers never need to match on error types. |
| `serde`, `serde_json` | JSON for the API and for `--json` / `inspect` output. |
| `clap` (derive, env) | The CLI. `env` lets `--model` fall back to `GLINER2_MODEL_DIR`. |
| `axum`, `tokio` | The HTTP server and its async runtime. |

`[features] coreml = ["ort/coreml"]` is an opt-in switch for Apple's CoreML execution
provider.

`[profile.dev.package."*"] opt-level = 3` compiles **dependencies** with optimisations even in
debug builds. Tokenization and tensor handling are many times slower unoptimised, which would
make `cargo run` without `--release` painful. The app's own code stays fast to compile.

---

## `src/main.rs`: the entry point

### `struct Cli`

The top-level `clap` parser.

- `model: PathBuf` is global (`global = true`), so it can come before or after the
  subcommand. It falls back to the `GLINER2_MODEL_DIR` environment variable, then to
  `models/gliner2-multi-v1-onnx`.
- `threads: usize` sets ONNX Runtime's intra-op threads. It defaults to
  `default_threads()`, which is `std::thread::available_parallelism()` (all logical CPUs) with
  a fallback of 4.
- `command: Option<Command>` is optional, so running the binary with no arguments starts the
  server. That is what people expect from a showcase.

### `enum Command`

| Variant | Fields | Behaviour |
|---|---|---|
| `Serve` | `addr` (default `127.0.0.1:3000`) | Load the engine and hand it to `web::serve`. The default binds to localhost only, which is safe. |
| `Extract` | `labels` (comma-split by `value_delimiter = ','`), `threshold`, `nested`, `json`, `text` | Run one extraction and print it. |
| `Inspect` | none | Print `Engine::info()` as JSON. |

### `fn main()`

It parses the arguments and dispatches. In `Extract`:

1. The text comes from the argument, or from all of stdin (`std::io::read_to_string`) when
   the argument is missing, so `extract … < file.txt` works.
2. The label strings go through `Label::parse`. `filter_map` drops blank ones, so a stray
   trailing comma is harmless.
3. `Params { threshold, flat_ner: !nested }` maps the CLI's `--nested` flag onto the
   engine's `flat_ner`. The flag is phrased as opt-in nesting because flat output is easier to
   read.
4. Output: either pretty JSON of `{entities, timings}`, or a fixed-width table on **stdout**
   with the summary line on **stderr**. That split lets `| cut`, `| sort` and similar tools see
   only data.

### `fn load()`

A wrapper around `Engine::load` that logs to stderr how long loading took. Every subcommand
shares it, so loading is reported the same way everywhere.

---

## `src/gliner2/mod.rs`: the library surface

```rust
mod engine;
mod processor;
pub use engine::{Engine, Params};
pub use processor::Label;
```

The submodules are private, and only the three types callers need are re-exported.
`Entity`, `Timings` and `ModelInfo` are still public types (they appear in `Engine`'s public
signatures), but callers never have to name them, so they aren't re-exported. That keeps the
surface small: load an `Engine`, build `Label`s, set `Params`, call `extract`.

---

## `src/gliner2/processor.rs`: text to model input

This module only knows about the tokenizer and the prompt format. It has no ONNX code.

### Constants

```rust
const P_TOKEN: &str = "[P]";            // prompt marker
const E_TOKEN: &str = "[E]";            // entity-label marker
const SEP_TEXT: &str = "[SEP_TEXT]";    // schema / text separator
const DESC_TOKEN: &str = "[DESCRIPTION]";
```

These must be spelled exactly as in the tokenizer's added-tokens list, so that each encodes
to a single ID (250104, 250106, 250103…).

### `struct Label` and `Label::parse`

```rust
pub struct Label { pub name: String, pub description: Option<String> }
```

`parse("drug : a medication name")` splits on the **first** `:` with `split_once`, so a
description may itself contain colons. Both halves are trimmed. An empty name returns `None`,
and an empty description becomes `None`. Because the label's syntax is a plain string, the
CLI, the API and the UI all share one simple text format and need no nested JSON. Unit test:
`label_parsing`.

### `struct Word`

```rust
pub struct Word { pub start: usize, pub end: usize }   // byte range, half-open
```

A word is just a byte range into the caller's string: it is `Copy`, has no lifetime, and
allocates nothing. The text is borrowed again wherever the word is needed
(`&text[w.start..w.end]`).

### `struct WordSplitter`

`WordSplitter::new()` compiles the regex once. The engine owns one splitter for its whole
life, so the regex is never recompiled per request. The pattern uses `(?x)` (verbose mode) so
it can be laid out one alternative per line, and `(?i)` so the ASCII classes in the URL and
e-mail rules also match upper case. The alternatives and their order are explained in
[architecture §3](architecture.md#3-step-1-splitting-the-text-into-words).

`split(&self, text) -> Vec<Word>` is a `find_iter` mapped to byte ranges. The text is matched
**as given**, not lower-cased, so the offsets are always valid for the original text.

### `struct Encoded`

The model-ready result for one window:

| Field | Shape | Used by |
|---|---|---|
| `input_ids: Vec<i64>` | `[S]` | `encoder` input (with an all-ones mask) |
| `schema_positions: Vec<i64>` | `[M+1]` | `schema_gather`: index 0 is `[P]`, then one `[E]` per label |
| `word_positions: Vec<i64>` | `[W]` | `token_gather`: first sub-token of each word |

They are `i64` because that is the ONNX index type the fragments declare, so no conversion is
needed when the tensors are built.

### `struct Processor`

It holds the `tokenizers::Tokenizer` and the `WordSplitter` (the latter is `pub` so the
engine can split the text once and reuse the words).

- **`from_file(path)`** loads `tokenizer.json`. The tokenizer's error type isn't
  `std::error::Error + Send + Sync`, so it is converted into `anyhow` with the path in the
  message.
- **`ids(piece)`** (private) encodes one piece with `add_special_tokens = false` and widens
  the IDs from `u32` to `i64`. Every token in the prompt goes through this single function,
  which is how rule 1 (no `[CLS]`/`[SEP]`) is guaranteed.
- **`encode(text, words, labels)`** builds the prompt piece by piece, recording positions as
  it goes:
  1. It builds the task string: `"entities"` plus ` [DESCRIPTION] name: desc` for each label
     with a description.
  2. It appends `(`, records `ids.len()` as schema position 0, then appends `[P]`, the task
     string, and `(`.
  3. For each label, it records the position, then appends `[E]` and the label name.
  4. It appends `)`, `)` and `[SEP_TEXT]`.
  5. For each word, it records `ids.len()` as the word's position, then appends the
     sub-tokens of `text[w].to_lowercase()`, or `[UNK]` if there are none.

  Recording a position as `ids.len()` *before* pushing is what makes it point at the first
  sub-token of that piece, so no second pass or offset arithmetic is needed.
- **`schema_len(labels)`** is `encode("", &[], labels).input_ids.len()`: the prompt alone.
  Reusing `encode` means the budget calculation can never drift from the real prompt.
- **`word_len(text, w)`** gives the sub-token count of one lower-cased word, with a minimum
  of 1 (matching the `[UNK]` rule). The window planner uses it.
- **`unk_id()`** looks up `[UNK]`, falling back to 3, mDeBERTa's standard unknown ID.

### Tests

- `splitter_keeps_offsets_into_original_text`: Azerbaijani and Turkish letters (`İ`, `Ə`,
  `ı`), a hyphenated word, an e-mail address, and punctuation.
- `label_parsing`: trimming, descriptions, and blank input.

---

## `src/gliner2/engine.rs`: inference

### Constants

| Constant | Value | Meaning |
|---|---|---|
| `MAX_SEQ_LEN` | 512 | mDeBERTa's position limit, which bounds the prompt and window size |
| `WINDOW_OVERLAP_WORDS` | 24 | Words repeated between windows (3 × the maximum span width of 8) |

### Public data types

All of them derive `Serialize`, so the CLI and the web server can output them as JSON
directly.

- **`Entity`**: `text`, `label`, `score`, byte `start`/`end`, code-point
  `char_start`/`char_end`. Both kinds of offset are included so every client language gets
  the unit it needs (see [architecture §8](architecture.md#8-offsets-bytes-characters-and-utf-16)).
- **`Params`**: `threshold` and `flat_ner`. `Default` is `0.5` and flat.
- **`Timings`**: per-phase milliseconds and size counters, returned with every result so the
  UI can show what the work cost.
- **`ModelInfo`** and **`FragmentInfo`**: what `inspect` and `/api/info` show. The fragment
  signatures are read from the loaded sessions, so they describe the files actually loaded.

### `struct Engine`

```rust
pub struct Engine {
    encoder, token_gather, span_rep, schema_gather, count_lstm, scorer: Session,
    processor: Processor,
    info: ModelInfo,
    _env: Environment,     // declared last on purpose
}
```

**Why `_env` is stored, and why it is last.** In `ort` rc.14, sessions are built from an
explicit `Environment`, and each session keeps only a weak reference to it. If the
environment were dropped at the end of `load`, the sessions would be left pointing at a
destroyed ONNX Runtime environment. Storing it in the struct ties their lifetimes together.
Rust drops struct fields **in declaration order**, so putting `_env` last makes the sessions
drop first and the environment after them. The leading underscore tells readers (and the
linter) that it is only held, never read.

`count_pred` and `classifier` are deliberately left out: entity extraction never uses them
(see [architecture §5](architecture.md#why-only-slot-0-is-read)), and not loading them saves
about 10 MB and two session start-ups.

### `Engine::load(dir, threads)`

1. **`locate_variant_dir(dir)`** finds the directory that actually holds
   `encoder_fp32.onnx`: either `dir` itself (flat layout) or `dir/fp32_v2` (the Hub repo
   layout). Users can then point `--model` at either one. If neither has it, the error
   message includes the exact `hf download` command.
2. **The environment.** `ort::init().with_name("gliner2")`. With the `coreml` feature,
   `with_execution_providers([CoreML])` is added. That code is behind `#[cfg(feature =
   "coreml")]`, which is why the builder is `let mut` with `#[allow(unused_mut)]`: without the
   feature it is never reassigned. The provider label for the UI comes from
   `cfg!(feature = "coreml")`, so it is a constant, never a guess. Then `.build()`.
3. **The `load` closure** builds one session per fragment:
   - it checks that the file exists first, to give a clear "missing fragment X" message
     instead of an ONNX Runtime error code;
   - `GraphOptimizationLevel::All` turns on every ONNX Runtime graph rewrite (constant
     folding, operator fusion, layout changes), which is safe for inference;
   - `with_intra_threads(threads)` sets the per-operator parallelism;
   - `.map_err(ort::Error::<()>::from)`: each builder step returns
     `Error<SessionBuilder>`, which carries the builder back so it can be recovered and is not
     `Send + Sync`. `anyhow` needs `Send + Sync`, so it is converted to the plain
     `Error<()>`;
   - `commit_from_file` loads and initialises the graph, with the file path added as
     `anyhow` context.
4. **The tokenizer** is looked for next to the fragments first, then in `dir`.
5. **Static dimensions** are read from the graphs, never hard-coded:
   - `count_lstm_fixed` output 0, `struct_proj: [20, ?, 768]`, gives `MAX_COUNT = 20` and
     `H = 768`;
   - `scorer` input 0, `span_embeddings: [?, ?, 8, 768]`, gives `MW = 8`.

   `static_dim` fails with a clear message if the axis is dynamic (negative). A different
   export (say, a large model with `H = 1024`, or a different maximum width) then either just
   works or fails at load time, never with corrupt indexing at run time.
6. **The fragment signatures** are captured with `describe()` for `info()`.

### `Engine::extract(text, labels, params)`

This is the public entry point. Its steps:

```text
t0 ─ validate labels non-empty
   ─ words   = splitter.split(text)                  (once, for the whole text)
   ─ windows = plan_windows(text, words, labels)     → tokenize_ms
t1 ─ for each window [lo, hi):
       enc    = processor.encode(text, words[lo..hi], labels)
       scores = run_window(enc…)                      [W, MW, M]
       collect(scores, window, …) → candidates        (thresholded)
                                                     → inference_ms
   ─ entities = suppress_overlaps(dedupe(candidates), flat_ner)
   ─ sort by (start, end); add_char_offsets          → total_ms
```

Notes:

- Words are split **once** and windows are slices of that one list (`&words[lo..hi]`), so
  every window's byte offsets are already global. There's no offset shifting when merging,
  which removes a whole class of off-by-N bugs.
- Text with no words (empty or all whitespace) gives zero windows, so the result is empty with
  no model call.
- Candidates from all windows are collected before any suppression, so an entity found in two
  windows competes fairly against itself (`dedupe`) and against its neighbours.

### `Engine::plan_windows`

This is the window algorithm from
[architecture: long texts](architecture.md#long-texts-and-the-512-token-window). Some
implementation details:

- `budget = MAX_SEQ_LEN − schema`. It rejects requests whose prompt leaves fewer than 16
  tokens for text, because such a request couldn't produce meaningful results and the error
  should be explicit.
- `lens` computes each word's token count once, up front (`collect::<Result<_>>` stops at the
  first tokenizer error).
- The inner `while` packs words while `used + lens[hi] <= budget`.
- `hi = hi.max(lo + 1)` guarantees progress when a single word exceeds the budget. That word
  is still processed. In theory it then exceeds 512 tokens, but that needs one "word" of
  hundreds of sub-tokens, such as a giant URL.
- The next window starts at `hi − 24`, but always at least `lo + 1`, which guarantees the loop
  ends even when windows are tiny.

### `Engine::run_window`

This runs the six fragments for one window. Every step has the same shape:

```rust
let next = {
    let out = self.fragment.run(ort::inputs![
        Tensor::from_array(([dims…], vec_data))?,
        …
    ])?;
    out[0].try_extract_tensor::<f32>()?.1.to_vec()
};
```

- `ort::inputs![…]` with positional values matches the graph's declared input order. That
  order was checked with `inspect` (see the signature table in
  [architecture §5](architecture.md#the-chain)).
- `Tensor::from_array((shape, Vec<T>))` takes ownership of the `Vec`, with no copy into ONNX
  Runtime's own memory. The shape is given as a fixed-size array of `i64`.
- `try_extract_tensor::<f32>()` returns `(&Shape, &[f32])`, a view into ONNX Runtime-owned
  output memory. `.to_vec()` copies it out, and closing the block **ends the borrow** of the
  session that `run(&mut self)` produced. That's what allows the next `run` on another
  session. See [D7](design-decisions.md#d7) for why copying is acceptable.
- `hidden` is used twice (`token_gather` and `schema_gather`), so it is `.clone()`d for the
  first use and moved into the second.
- `schema_gather` has two outputs, and only `out[1]` (`field_embs`) is read.
- The last step slices `scores[..w * mw * m]`: slot 0 of the `[20, W, MW, M]` output, because
  the slot is the outermost dimension. The other 19 slots are never copied.

### `Engine::collect`

This thresholds the score cube into candidates (see
[architecture §6.1](architecture.md#61-thresholding-enginecollect)). The flat index
`(start * mw + k) * m + li` is the row-major address of `[start, k, li]` in `[W, MW, M]`. The
loop bound `mw.min(w - start)` skips the padded spans at the end of the text, so the
`(0,0)` dummies built by `span_index` are never read back.

### Free functions

| Function | What it does | Why |
|---|---|---|
| `span_index(words, max_width)` | Builds the flat `span_idx` `[W·MW·2]` list of `(start, end)` pairs, using `(0,0)` past the end of the text | A fixed `W × MW` grid keeps every tensor rectangular. Test: `span_index_layout`. |
| `dedupe(candidates)` | Keeps the best score per `(start, end, label)` in a `HashMap` | Removes duplicates from overlapping windows |
| `suppress_overlaps(candidates, flat_ner)` | Greedy NMS: sort by score descending (`total_cmp`, so NaN can't panic) with deterministic tie-breaks, then keep spans that don't overlap a kept span of the same label (nested) or of any label (flat) | Same as GLiNER2's `finalize_spans`. Test: `suppression_modes`. |
| `add_char_offsets(text, entities)` | Builds a byte-to-code-point table once, `O(len)`, then does two lookups per entity | Correct for any nesting order, and linear rather than `O(entities × len)`. Test: `char_offsets_for_multibyte_text`. |
| `locate_variant_dir(dir)` | Accepts the flat or the `fp32_v2/` layout | Works with what `hf download` produces, or with a hand-copied folder |
| `dims`, `input_dims`, `output_dims`, `static_dim` | Read and validate shapes from `ValueType::Tensor` | Dimensions come from the model, not from assumptions |
| `describe(name, vt)` | Formats `name: Float32[?, ?, 768]` | Readable signatures for `inspect` and the UI |
| `ms(t)` | Elapsed time as `f64` milliseconds | Precision below a millisecond for the timings |

### Tests

- `span_index_layout`: padding and pair ordering for `W = 3`, `MW = 2`.
- `suppression_modes`: flat keeps 1 of 3 overlapping spans. Nested keeps `person` and the
  nested `first_name`, but drops the second, overlapping `person`.
- `char_offsets_for_multibyte_text`: `Şəhər Bakı`, where byte 10 is character 6.

---

## `src/web/mod.rs`: the HTTP server

### Constants

`MAX_TEXT_BYTES = 64 KiB` and `MAX_LABELS = 40`. These limits stop one request from holding
the single engine for a minute, and they keep the prompt well under the 512-token budget.

### `type Shared = Arc<Mutex<Engine>>`

`Arc` so every request handler can hold the engine; `Mutex` because `extract` needs
`&mut Engine`. It is a `std::sync::Mutex`, not `tokio::sync::Mutex`, because the lock is only
ever taken inside `spawn_blocking` (a plain OS thread) or for a few microseconds in `info`.
No `.await` ever happens while it is held, which is the case where a std mutex is the right
choice.

### `struct ExtractRequest`

This deserialises the JSON body. `threshold` and `flat_ner` are `Option`s, so clients can
leave them out.

### `fn serve(engine, addr)`

1. It builds the router: `GET /` serves `include_str!("index.html")`, which is embedded at
   compile time. `GET /api/info` and `POST /api/extract` are the API, and `.with_state`
   injects the shared engine.
2. It creates a multi-threaded Tokio runtime **here**, not with `#[tokio::main]` on `main`.
   The CLI's `extract` and `inspect` commands therefore never start an async runtime they
   don't need, and `main` stays a plain synchronous function.
3. It binds, logs the real address (which helps if port `0` is used), and serves with graceful
   shutdown on Ctrl-C, so in-flight requests finish.

### `async fn info`

This locks the engine briefly and returns a clone of `ModelInfo` as JSON. A poisoned lock is
recovered (see [architecture: concurrency](architecture.md#concurrency)).

### `async fn extract`

1. **Validate first, before any locking or model work:** a text over 64 KiB gives `413`,
   labels are parsed and blanks dropped, none left gives `400`, and more than 40 gives `400`.
2. `threshold` defaults to 0.5 and is **clamped** to `[0.01, 0.99]`. A threshold of 0 would
   return every one of the `W × 8 × M` spans, and a threshold of 1 would return nothing.
   `flat_ner` defaults to `true`.
3. **`spawn_blocking`** moves the lock and inference onto Tokio's blocking pool. Inference is
   hundreds of milliseconds of CPU work, and running it on an async worker would stall every
   other connection, including serving the UI itself.
4. It maps the result: `Ok(Ok(..))` gives `200` with `{entities, timings}`, `Ok(Err(e))` gives
   `422` with the full context chain (`{e:#}`), and `Err(join error)` gives `500`.

### `fn error(status, message)`

This gives every error the same shape, `{"error": "…"}`, so the UI has one code path for
errors.

---

## `src/web/index.html`: the UI

This is a single file with no build step and no framework. It is embedded in the binary.

### Structure

- **CSS**: custom properties for colours, with a `prefers-color-scheme: dark` override, so it
  follows the operating system's theme. A two-column grid falls back to one column under
  960 px.
- **`SAMPLES`**: one entry per language, with `name`, `text`, `native` labels (in that
  language), and `en` labels (English equivalents, for the cross-lingual toggle).
- **`PALETTE`**: 10 colour pairs (solid border, translucent fill) that stay readable on light
  and dark backgrounds. A label's colour comes from its **position in the chip list**, so the
  colours in the text, the chips and the table always agree.

### Functions

| Function | Role |
|---|---|
| `renderLabels()` | Rebuilds the chips. Label text goes in through `textContent`, never `innerHTML`, so user input can't inject markup. |
| `selectLang(code)` / `loadLabels()` | Load a sample's text and its label set (native or English). |
| `segmented(id, onPick)` | Generic toggle-button group behaviour. |
| `layout(entities)` | Picks the **non-overlapping** subset to highlight inline (highest score wins). An HTML `<mark>` can't partly overlap another, so nested results show in the table, while the text shows the best label per stretch. |
| `renderResult(text, data)` | Slices `Array.from(text)` by `char_start`/`char_end` (code points, so emoji-safe), builds `<mark>` elements with label tags, fills the table, the stats line and the raw JSON. |
| `extract()` | Adds any half-typed label, POSTs to `/api/extract`, shows errors from `{error}` inline, and disables the button while running. |

### Safety

All server- and user-supplied strings reach the page through `textContent`. The only
`innerHTML` uses are fixed templates and numbers the client formats itself (scores, offsets,
timings), so entity text such as `<script>` displays literally.
