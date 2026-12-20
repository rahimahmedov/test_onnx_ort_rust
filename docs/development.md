# Development guide

This page covers building, testing and extending the project.

## Build and test

```sh
cargo build --release          # optimised binary in target/release/test_ner
cargo test --release           # 5 unit tests; they don't need the model files
cargo clippy --all-targets     # lints
cargo doc --open               # API docs generated from the /// comments
```

The unit tests cover the parts with tricky logic that don't need the 1.2 GB model:

| Test | Module | Checks |
|---|---|---|
| `splitter_keeps_offsets_into_original_text` | processor | Azerbaijani and Turkish letters, hyphens, e-mails, punctuation, byte offsets |
| `label_parsing` | processor | The `name: description` syntax, trimming, blanks |
| `span_index_layout` | engine | Span pair ordering and `(0,0)` padding |
| `suppression_modes` | engine | Flat vs nested greedy NMS |
| `char_offsets_for_multibyte_text` | engine | Byte to code-point conversion |

### End-to-end checks with the model

These need the model files. They are the runs behind the results in
[multilingual.md](multilingual.md):

```sh
B=./target/release/test_ner
$B inspect                                                    # fragment signatures load and match
$B extract -l person,city "Tim Cook visited Brussels."        # basic
$B extract -l "человек,город" "Путин прилетел в Москву."       # Cyrillic
$B extract -l "şəxs,şəhər" "İlham Əliyev Bakıda çıxış etdi."  # İ / ə / ı
$B extract --nested -l "person,first name" "Rahim was born in Baku"   # nested mode
python3 -c "print('Elon Musk visited Berlin. ' + 'Filler sentence here. '*300 + 'Macron is in Paris.')" \
  | $B extract -l person,city                                 # several windows; first and last found
```

If you change the processor or the engine, compare the output before and after on these
inputs. Scores should match to about 3 decimal places.

## Code conventions

- **Errors**: `anyhow::Result` everywhere, with `.context()` or `.with_context()` on anything
  touching files or ONNX Runtime, so a failure says *which* fragment or file was involved.
- **No `unwrap` on input-dependent paths.** The only `expect` is on the static regex. Mutex
  poisoning is recovered, not unwrapped.
- **Comments explain why.** `///` docs on public items. Inline comments only where the code
  alone would mislead, such as field drop order or the slot-0 slice.

## Extending the project

### Swapping in another GLiNER2 span checkpoint

Any span-architecture GLiNER2 export with the same fragment names works with no code change,
because `H`, `MW` and `MAX_COUNT` are read from the graphs ([D14](design-decisions.md#d14)).
Examples are a fine-tuned multilingual model or the English `gliner2-large-v1`, if exported
the same way. Point `--model` at the directory and run `inspect` to confirm the signatures.

GLiNER2.5 "boundary" checkpoints are a different architecture and are **not** compatible.

### Using fp16 weights

1. Download `fp16_v2/` instead of `fp32_v2/`.
2. In `Engine::load`, make the file suffix configurable (`_fp16` instead of `_fp32`) and teach
   `locate_variant_dir` the `fp16_v2` folder.
3. The plain `_fp16` files keep **fp32 inputs and outputs**, so nothing else changes. The
   `_fp16_iobinding` files take and return fp16. For those, enable `ort`'s `half` feature,
   build input tensors from `half::f16`, and extract outputs with
   `try_extract_tensor::<half::f16>()`.

### GPU execution

1. Enable the provider feature, for example `ort = { …, features = ["cuda"] }`.
2. Register it on the environment in `Engine::load`, the same way CoreML is registered:
   `.with_execution_providers([ort::ep::CUDA::default().build()])`.
3. To keep tensors on the GPU between fragments, replace the copy-out and copy-in steps in
   `run_window` with `IoBinding` (`session.create_binding()`, bind each output to device
   memory, then bind that value as the next session's input). See
   [D7](design-decisions.md#d7) for why this only pays off on a GPU.

### Adding classification or relations

GLiNER2 can do more than NER. The building blocks are already in place:

- **Classification** (for example sentiment):
  1. In the processor, add a task group `( [P] sentiment ( [L] positive [L] negative ) )`,
     separated from other groups by `[SEP_STRUCT]`. Record the `[L]` positions.
  2. Load `classifier_fp32.onnx`. Check its input rank with `inspect`: newer exports take
     `[M, H]` and return `[M]`, while older ones take a padded `[1, M, MW, H]`.
  3. Feed it the `[L]` marker embeddings from `schema_gather`. Apply softmax over the logits
     for single-label tasks, or sigmoid per label for multi-label tasks.
- **Relations** (for example `works_for(head, tail)`):
  1. Add a group `( [P] works_for ( [R] head [R] tail ) )`.
  2. Load `count_pred_argmax_fp32.onnx` and feed it `pc_emb` to get the number of relation
     instances `C`.
  3. Read slots `0..C` of the scorer output, one relation instance per slot, and pair the
     best `head` span with the best `tail` span in each slot.

The Python reference for each is `gliner2/inference/runtime.py` (`_extract_relations`,
`_extract_classification_result`).

### Scaling out

For more throughput than one serialized engine ([D10](design-decisions.md#d10)):

- **Batching.** The encoder has dynamic batch and sequence axes. Padding several windows to
  the same length and running them as one `[B, S]` batch makes better use of the CPU's SIMD
  units. The gather and span fragments would then need per-item index offsets.
- **Several engines.** Hold N engines in a pool, each with `--threads` set to cores ÷ N. This
  helps when requests are small and many. It costs about 1.2 GB of RAM per engine with fp32.
- **Several processes.** Run several servers behind a load balancer, one per NUMA node or
  machine.

### Changing the UI

Edit `src/web/index.html` and rebuild. It is embedded with `include_str!`, so the binary
always serves the version it was built with. To add a sample language, add an entry to
`SAMPLES` with `name`, `text`, `native` labels and optional `en` labels.
