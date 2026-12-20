# Documentation

| Page | Read it to… |
|---|---|
| [getting-started.md](getting-started.md) | install, download the model, run it for the first time, configure it, and troubleshoot |
| [usage.md](usage.md) | use the web UI, the CLI (`extract`, `inspect`, `serve`) and the HTTP API, and understand threshold and flat vs nested |
| [architecture.md](architecture.md) | understand how it works: GLiNER2, the prompt format with real token IDs, the six-fragment ONNX chain with tensor shapes, decoding, windowing, offsets, concurrency and performance |
| [code-walkthrough.md](code-walkthrough.md) | go through every Rust module, type and function, and see what each does and why |
| [design-decisions.md](design-decisions.md) | see why each technical choice was made, what the alternatives were, and the known limitations |
| [multilingual.md](multilingual.md) | see tested results in English, Russian, Azerbaijani and Turkish, language-specific behaviour, and how to write good labels |
| [development.md](development.md) | test it, and extend it with fp16, a GPU, classification or relations, or more throughput |

Suggested reading order: newcomers should start with **getting-started**, then **usage**.
To understand the implementation, read **architecture**, then **code-walkthrough**, then
**design-decisions**.
