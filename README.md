# GLiNER2 on ort: zero-shot multilingual NER in Rust

A Rust implementation of [GLiNER2](https://github.com/fastino-ai/GLiNER2) entity extraction
on ONNX Runtime through [`ort`](https://ort.pyke.io), with a web UI and a CLI.

You type the entity types you want, such as `person`, `aircraft model`, `денежная сумма`,
`vəzifə` or `uçak modeli`, and the model finds them in the text. Nothing is trained per type,
and the multilingual checkpoint handles **English, Russian, Azerbaijani and Turkish**
(and about 100 other languages). No Python is needed at run time.

```text
$ test_ner extract -l "şəxs,təşkilat,şəhər,vəzifə" "Azərbaycan Prezidenti İlham Əliyev Bakıda çıxış etdi. SOCAR-ın prezidenti Rövşən Nəcəf də iştirak edirdi."
təşkilat                 Azərbaycan                               0.522
vəzifə                   Prezidenti                               0.982
şəxs                     İlham Əliyev                             0.995
şəhər                    Bakıda                                   0.620
təşkilat                 SOCAR-ın                                 0.971
vəzifə                   prezidenti                               0.961
şəxs                     Rövşən Nəcəf                             1.000
7 entities, 16 words, 1 window(s), 351 ms
```

That is real output, including one mistake: there is no "country" type in the list, so
`Azərbaycan` was squeezed into `təşkilat` (organization) with a low 0.52 score. Adding an
`ölkə` (country) type fixes it: `Azərbaycan` then comes back as `ölkə` with 0.996. Raising
the threshold to 0.6 would also drop it. See
[multilingual.md](docs/multilingual.md) for more tested results.

## Quick start

```sh
# 1. Model: fastino/gliner2-multi-v1 as ONNX fragments, about 1.2 GB
hf download jugaadsrl/gliner2-multi-v1-onnx --include "fp32_v2/*" --local-dir models/gliner2-multi-v1-onnx

# 2. Web showcase at http://127.0.0.1:3000
cargo run --release

# 3. Or the CLI
cargo run --release -- extract -l "kişi,kuruluş,şehir,tarih" "Ahmet Bolat 15 Ocak 2025'te İstanbul'da THY adına konuştu."
cargo run --release -- extract -l "drug: name of a medication,dosage" --json "Назначен лизиноприл 10 мг."
cargo run --release -- inspect
```

## How it works, in one paragraph

The text is split into words exactly the way GLiNER2's Python package splits it. The words
and the entity types are packed into one prompt,
`( [P] entities ( [E] person [E] city ) ) [SEP_TEXT] words…`. Six ONNX fragments then run
in sequence through `ort`: the mDeBERTa encoder, the word and marker gathers, the span
representation layer, the label-query projection and the scorer. Together they give a
probability for every span of up to 8 words against every type. Spans above the threshold go
through greedy overlap suppression. Texts longer than the 512-token window are processed in
overlapping windows, and the results are merged.

## Documentation

Full documentation is in [`docs/`](docs/README.md):

- [Getting started](docs/getting-started.md): setup, configuration, troubleshooting
- [Usage](docs/usage.md): web UI, CLI reference, HTTP API reference
- [Architecture](docs/architecture.md): the full inference pipeline, with tensor shapes and
  a token-level worked example
- [Code walkthrough](docs/code-walkthrough.md): every module and function explained
- [Design decisions](docs/design-decisions.md): why each choice was made, alternatives, and
  limitations
- [Multilingual notes](docs/multilingual.md): tested results and per-language behaviour
- [Development](docs/development.md): tests, and extending to fp16, GPU, relations and
  classification

## Project layout

```text
src/main.rs               CLI: serve | extract | inspect
src/gliner2/processor.rs  word splitting, prompt building, tokenization
src/gliner2/engine.rs     ort sessions, fragment chain, decoding, windowing
src/web/mod.rs            axum server: GET / · GET /api/info · POST /api/extract
src/web/index.html        single-page UI (embedded in the binary)
docs/                     documentation
```

## Credits

- Model: [`fastino/gliner2-multi-v1`](https://huggingface.co/fastino/gliner2-multi-v1) by
  Fastino.
- ONNX export: [`jugaadsrl/gliner2-multi-v1-onnx`](https://huggingface.co/jugaadsrl/gliner2-multi-v1-onnx).
- The prompt layout was checked against the `gliner2` Python package and
  [`gliner2-rs`](https://github.com/dariofinardi/gliner2-rs).
