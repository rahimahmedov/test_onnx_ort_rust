# Getting started

This page covers installing the prerequisites, downloading the model, and running the app
for the first time.

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Rust toolchain | 1.85 or later (edition 2024) | Developed with rustc 1.95 |
| Disk space | about 1.3 GB | The fp32 model, plus the build directory |
| Memory | about 2 GB free | The encoder alone is 1.1 GB in fp32 |
| `hf` CLI | any recent | Only needed to download the model (`pip install -U huggingface_hub`) |
| Network at build time | yes | `ort` downloads a prebuilt ONNX Runtime library the first time it builds |

No Python is needed at run time. You don't need to install ONNX Runtime yourself either: the
`ort` crate's default `download-binaries` feature fetches it during `cargo build` and links it in.

## 1. Download the model

The app uses `fastino/gliner2-multi-v1`, the multilingual GLiNER2 checkpoint built on
mDeBERTa-v3-base. It runs a community ONNX export of that checkpoint, which splits the
model into separate fragments. Only the fp32 variant is needed:

```sh
hf download jugaadsrl/gliner2-multi-v1-onnx \
  --include "fp32_v2/*" \
  --local-dir models/gliner2-multi-v1-onnx
```

You should end up with this layout:

```text
models/gliner2-multi-v1-onnx/
└── fp32_v2/
    ├── encoder_fp32.onnx            1.1 GB   mDeBERTa-v3-base encoder
    ├── span_rep_fp32.onnx            66 MB   span representation layer
    ├── count_lstm_fixed_fp32.onnx    43 MB   label query projection
    ├── scorer_fp32.onnx               4 KB   span × label scoring
    ├── token_gather_fp32.onnx       <1 KB   word embedding gather
    ├── schema_gather_fp32.onnx       1 KB   marker embedding gather
    ├── count_pred_argmax_fp32.onnx    5 MB   (not used for entity extraction)
    ├── classifier_fp32.onnx           5 MB   (not used for entity extraction)
    └── tokenizer.json                16 MB   SentencePiece tokenizer + GLiNER2 special tokens
```

`models/` is in `.gitignore`, so the weights never end up in git.

The engine also accepts a flat layout, with the `*_fp32.onnx` files and `tokenizer.json`
directly in the directory you point it at.

## 2. Build

```sh
cargo build --release
```

Always use `--release` to run the app. A debug build of the tokenizer and the tensor copies
is many times slower. `Cargo.toml` already compiles dependencies with `opt-level = 3` in dev
builds, but the app's own code is still unoptimised there.

## 3. Run

### Web showcase

```sh
cargo run --release            # same as: cargo run --release -- serve
```

Then open http://127.0.0.1:3000. Loading the model takes about 6–9 s, and the server prints
`GLiNER2 showcase on http://…` when it is ready.

To use a different address:

```sh
cargo run --release -- serve --addr 0.0.0.0:8080
```

> The server has no authentication. Bind it to a public interface only on a network you
> trust.

### Command line

```sh
cargo run --release -- extract -l "person,organization,city" \
  "Tim Cook met Ursula von der Leyen in Brussels."
```

See [usage.md](usage.md#command-line) for every option.

## Configuration

| Setting | Flag | Environment variable | Default |
|---|---|---|---|
| Model directory | `--model <dir>` | `GLINER2_MODEL_DIR` | `models/gliner2-multi-v1-onnx` |
| ONNX Runtime intra-op threads | `--threads <n>` | none | number of logical CPUs |
| Server address | `serve --addr <host:port>` | none | `127.0.0.1:3000` |

`--model` and `--threads` are global, so they work with every subcommand.

### CoreML (Apple Silicon)

```sh
cargo run --release --features coreml
```

This registers Apple's CoreML execution provider. ONNX Runtime falls back to the CPU for any
operator CoreML cannot run. The model info line in the UI then shows `CoreML + CPU`. Whether
it is faster depends on the machine, so measure it with the timings the UI shows.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `no GLiNER2 fp32 ONNX export in …` | The model is not at the expected path. Run the download command, or pass `--model` to point at the right directory. |
| `missing fragment …/scorer_fp32.onnx` | The download was partial. Run `hf download` again; it resumes. |
| Build fails while downloading ONNX Runtime | The build machine has no network access. Build once with network access, or see the `ort` docs for linking a local ONNX Runtime. |
| `the label set takes N tokens; at most ~512 fit` | Too many entity types, or descriptions that are too long. See [the label budget](architecture.md#long-texts-and-the-512-token-window). |
| `Address already in use` | Another process is using the port. Pick another one with `serve --addr`. |
| Each request is slow (more than 2 s for a short text) | Check that you built with `--release`. |
