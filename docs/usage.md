# Usage

You can use the app in three ways: the web UI, the command line, and the HTTP API that the
UI calls.

- [Web UI](#web-ui)
- [Command line](#command-line)
- [HTTP API](#http-api)
- [Parameters explained](#parameters-explained)

## Web UI

Start it with `cargo run --release` and open http://127.0.0.1:3000.

### Input panel

| Control | What it does |
|---|---|
| Language buttons (English, Русский, Azərbaycanca, Türkçe) | Load a sample text in that language, along with matching entity types. You can then edit both. |
| Text box | The text to analyse. Paste anything up to 64 KB. |
| **Labels in text language / Labels in English** | Swap the sample's entity types between the text's own language and English. This shows that the model matches labels across languages: English labels work on Russian text, and the reverse. |
| Entity type field | Type a type and press **Enter** or **,** to add it as a chip. **Backspace** in an empty field removes the last chip, and **×** removes any chip. |
| **Threshold** slider | The minimum confidence a span needs to be reported (0.05–0.95, default 0.50). |
| **One label per span / Allow overlapping labels** | Choose between flat and nested output. See [flat vs nested](#flat-vs-nested). |
| **Extract** (or ⌘/Ctrl + Enter) | Run the model. Text left in the type field is added as a chip first. |

### Output panel

- **Highlighted text.** Each entity is tinted with its type's colour and tagged with the type
  name. Hover over it to see the score. If entities overlap, only the highest-scoring one in
  each stretch of text is highlighted; the table lists all of them.
- **Stats line.** Total and inference time, word count, encoder tokens, and the number of
  windows the text was split into.
- **Table.** Every entity with its type, text, score and character offsets.
- **Raw JSON response.** Exactly what `/api/extract` returned.
- **ONNX fragment chain.** The input and output signature of every ONNX fragment the engine
  loaded.

### Writing entity types

Entity types are free text. Some tips:

- Use short, ordinary noun phrases: `person`, `city`, `job title`, `aircraft model`,
  `денежная сумма`, `vəzifə`, `uçak modeli`.
- Add a description when a name alone is ambiguous: `drug: name of a medication`. The
  description is passed to the model as a hint.
- Types can't contain commas, because a comma adds the chip. This applies to descriptions
  too.
- More types cost more tokens and more compute. See
  [the label budget](architecture.md#long-texts-and-the-512-token-window).

More advice on languages is in [multilingual.md](multilingual.md).

## Command line

```text
test_ner [--model <DIR>] [--threads <N>] [COMMAND]

Commands:
  serve    Start the web showcase (default)
  extract  Extract entities from a text on the command line
  inspect  Print the input and output signature of every ONNX fragment
```

### `extract`

```text
test_ner extract -l <LABELS> [-t <THRESHOLD>] [--nested] [--json] [TEXT]
```

| Option | Default | Meaning |
|---|---|---|
| `-l, --labels` | required | Comma-separated entity types. Each can be `name` or `name: description`. |
| `-t, --threshold` | `0.5` | Minimum score to report. |
| `--nested` | off | Allow overlapping spans with different types. |
| `--json` | off | Print JSON (`{entities, timings}`) instead of a table. |
| `TEXT` | stdin | The text to analyse. If you leave it out, the text is read from stdin. |

The table goes to stdout and the summary line goes to stderr, so the output pipes cleanly.

Examples:

```sh
# Turkish text, Turkish types
test_ner extract -l "kişi,kuruluş,şehir,tarih" \
  "Ahmet Bolat 15 Ocak 2025'te İstanbul'da THY adına konuştu."

# Russian text, a type with a description
test_ner extract -l "drug: name of a medication,dosage,disease" \
  "Пациенту с гипертонией назначили лизиноприл 10 мг."

# A long file from stdin, as JSON, with a lower threshold
test_ner extract -l person,organization,city --json -t 0.4 < article.txt

# Nested: the same span can come back under several types
test_ner extract --nested -l "person,first name,city" "Rahim was born in Baku"
```

Example table output:

```text
şəxs                     İlham Əliyev                             0.964
şəhər                    Bakıda                                   0.997
təşkilat                 SOCAR-ın                                 0.989
11 entities, 29 words, 1 window(s), 394 ms
```

### `inspect`

`inspect` loads the model and prints its metadata as JSON: the resolved model directory, the
hidden size (768), the maximum span width (8 words), the maximum count (20), the execution
provider, and the signature of every fragment. Use it to check a different export before you
point the app at it.

## HTTP API

All bodies are JSON. The server runs one extraction at a time (see
[concurrency](architecture.md#concurrency)).

### `POST /api/extract`

Request:

```json
{
  "text": "Türk Hava Yolları İstanbul merkezlidir.",
  "labels": ["kuruluş", "şehir", "drug: name of a medication"],
  "threshold": 0.5,
  "flat_ner": true
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `text` | string | yes | Up to 65,536 bytes of UTF-8. |
| `labels` | string[] | yes | 1–40 entity types, each `name` or `name: description`. Blank entries are ignored. |
| `threshold` | number | no | Default `0.5`, clamped to `0.01`–`0.99`. |
| `flat_ner` | boolean | no | Default `true`. Set it to `false` for nested output. |

Response `200`:

```json
{
  "entities": [
    {
      "text": "Türk Hava Yolları",
      "label": "kuruluş",
      "score": 0.9615,
      "start": 0, "end": 19,
      "char_start": 0, "char_end": 17
    },
    {
      "text": "İstanbul",
      "label": "şehir",
      "score": 0.8705,
      "start": 20, "end": 29,
      "char_start": 18, "char_end": 26
    }
  ],
  "timings": {
    "tokenize_ms": 0.64,
    "inference_ms": 362.87,
    "total_ms": 363.51,
    "windows": 1,
    "words": 6,
    "tokens": 30
  }
}
```

Entities are sorted by position. Each one has two kinds of offset:

- `start` / `end`: **byte** offsets into the UTF-8 text, half-open. Use them in Rust, Go or
  Python `bytes`.
- `char_start` / `char_end`: offsets in **Unicode code points**, half-open. Use them with
  Python `str` slicing, or in JavaScript with `Array.from(text).slice(char_start, char_end)`.
  Don't use plain `text.slice()` in JavaScript: it counts UTF-16 units, and the two differ for
  emoji and other characters outside the Basic Multilingual Plane.

`text` is the matched source text, with its original casing and surrounding whitespace
trimmed.

Timings:

| Field | Meaning |
|---|---|
| `tokenize_ms` | Word splitting and window planning |
| `inference_ms` | Prompt encoding plus every ONNX run, summed over all windows |
| `total_ms` | The whole call, including decoding |
| `windows` | How many 512-token windows the text needed |
| `words` | Words the text was split into |
| `tokens` | Encoder tokens summed over all windows, prompt included |

Errors return `{"error": "<message>"}` with one of these statuses:

| Status | When |
|---|---|
| `400` | No usable labels, or more than 40 |
| `413` | `text` is larger than 64 KB |
| `422` | The engine refused the input, for example a label set too large for the 512-token window |
| `500` | The inference task panicked (this shouldn't happen) |

`curl` example:

```sh
curl -s localhost:3000/api/extract \
  -H 'content-type: application/json' \
  -d '{"text":"Tokayev met Putin in Moscow.","labels":["person","city"]}'
```

### `GET /api/info`

Returns the same JSON as `test_ner inspect`.

### `GET /`

Returns the single-page UI. It is compiled into the binary from `src/web/index.html` with
`include_str!`, so the binary has no files to deploy alongside it.

## Parameters explained

### Threshold

Each candidate span gets an independent sigmoid score per entity type. Scores near 1.0 are
confident. Spans below the threshold are dropped before overlaps are resolved.

| Threshold | Typical effect |
|---|---|
| 0.3–0.4 | Higher recall. Partial spans and loosely matching types start to appear. |
| 0.5 | GLiNER2's default. A good balance. |
| 0.7–0.9 | Only confident matches. Useful for vague types or noisy text. |

### Flat vs nested

Both modes keep the highest-scoring candidate first and drop overlapping lower-scoring ones.
They differ in which overlaps count:

| Mode | Overlaps suppressed | Example: `Rahim was born in Baku` with `person, first name, city` |
|---|---|---|
| Flat (`flat_ner: true`, the default) | Any two spans that overlap, whatever their types | `Rahim → person`, `Baku → city` |
| Nested (`flat_ner: false`, CLI `--nested`) | Only spans of the **same** type | `Rahim → person`, `Rahim → first name`, `Baku → city` |

Nested is the Python GLiNER2 package's own default. The app defaults to flat because each
stretch of text gets one clear highlight.
