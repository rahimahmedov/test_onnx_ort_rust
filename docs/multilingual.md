# Working with English, Russian, Azerbaijani and Turkish

The model is multilingual, and entity types are plain text, so types can be written in the
text's own language or in another one. This page collects what was tested and some practical
advice.

## Tested results

Each run used the CLI with default settings (threshold 0.5, flat output) and labels in the
text's own language.

### English

Labels: `person, organization, city, date, law, money, job title, stock exchange`

| Entity | Type | Score |
|---|---|---|
| Apple | organization | 0.999 |
| CEO | job title | 0.995 |
| Tim Cook | person | 1.000 |
| European Commission | organization | 0.998 |
| Ursula von der Leyen | person | 1.000 |
| Brussels | city | 1.000 |
| March 3, 2025 | date | 1.000 |
| Digital Markets Act | law | 1.000 |
| $187 | money | 0.998 |
| NASDAQ | stock exchange | 1.000 |

### Russian (Русский)

Labels: `человек, организация, город, дата, денежная сумма, должность`

| Entity | Type | Score |
|---|---|---|
| Президент Казахстана | должность | 0.952 |
| Касым-Жомарт Токаев | человек | 0.999 |
| Владимиром Путиным | человек | 0.999 |
| Москве | город | 1.000 |
| 9 мая 2025 года | дата | 0.999 |
| Росатом | организация | 0.972 |
| 12 миллиардов долларов | денежная сумма | 0.998 |

### Azerbaijani (Azərbaycanca)

Labels: `şəxs, təşkilat, şəhər, tarix, tədbir, vəzifə`

| Entity | Type | Score |
|---|---|---|
| Prezidenti | vəzifə | 0.975 |
| İlham Əliyev | şəxs | 0.964 |
| 2024-cü ilin noyabrında | tarix | 0.956 |
| Bakıda | şəhər | 0.997 |
| COP29 konfransının | tədbir | 0.770 |
| BMT-nin | təşkilat | 0.974 |
| Baş katibi | vəzifə | 0.966 |
| António Guterres | şəxs | 0.999 |
| SOCAR-ın | təşkilat | 0.989 |
| Rövşən Nəcəf | şəxs | 1.000 |

### Turkish (Türkçe)

Labels: `kişi, kuruluş, yer, tarih, uçak modeli, unvan`

| Entity | Type | Score |
|---|---|---|
| Türk Hava Yolları | kuruluş | 0.994 |
| 15 Ocak 2025 | tarih | 0.998 |
| İstanbul Havalimanı | yer | 0.973 |
| Airbus A350 | uçak modeli | 0.989 |
| Ulaştırma ve Altyapı Bakanı | unvan | 0.992 |
| Abdulkadir Uraloğlu | kişi | 0.999 |
| THY Yönetim Kurulu Başkanı | unvan | 0.926 |
| Ahmet Bolat | kişi | 1.000 |

### A description, in a mixed-language request

`drug: name of a medication, dosage, disease` on
`Пациенту с гипертонией назначили лизиноприл 10 мг один раз в день.`

| Entity | Type | Score |
|---|---|---|
| гипертонией | disease | 1.000 |
| лизиноприл | drug | 1.000 |
| 10 мг | dosage | 0.999 |

## Things to know about each language

### Inflected words are returned as they appear

Russian, Azerbaijani and Turkish attach case endings and suffixes to names. The model returns
the **surface form in the text**, not the dictionary form:

| Language | In the text | Dictionary form |
|---|---|---|
| Russian | Владимиром Путиным, Москве | Владимир Путин, Москва |
| Azerbaijani | Bakıda, SOCAR-ın, BMT-nin | Bakı, SOCAR, BMT |
| Turkish | İstanbul'da, THY'nin | İstanbul, THY |

That is correct for NER: the offsets point at exactly what is written. If you need the
dictionary form, put a lemmatizer after the extraction.

Suffixes attached with a hyphen or apostrophe are handled differently:

- **A hyphen joins.** `SOCAR-ın` and `BMT-nin` are one word to the splitter, because the
  pattern `\w+(?:[-_]\w+)*` keeps hyphenated words together. So the suffix comes back with the
  entity.
- **An apostrophe separates.** In `İstanbul'da` the apostrophe is a separate punctuation
  word, so the span can be `İstanbul` alone. In testing, the model returned the bare name:
  `İstanbul'daki` gave `İstanbul`, and `THY'nin` gave `THY`.

### A known model error: adjacent names merge

When a person's name is directly followed by an organization abbreviation, with no
punctuation between them, the model can merge the two into one span:

| Input | Result |
|---|---|
| `Ahmet Bolat THY'nin İstanbul'daki genel merkezinde konuştu.` | `Ahmet Bolat THY` as **kişi** (0.993). Wrong, and `THY` is lost. |
| `Ahmet Bolat, THY'nin İstanbul'daki genel merkezinde konuştu.` | `Ahmet Bolat` as person (1.000), `THY` as organization (0.994). Correct. |

This comes from the model's span scores, not from the decoding: nested mode with a 0.3
threshold returns the same merged span. GLiNER-family models can blur boundaries between
adjacent entities with no punctuation between them. If your texts often do this, check the
results, or add a separate type that targets the run-on case.

### Turkish and Azerbaijani dotted and dotless I

`İ/i` and `I/ı` are different letters in Turkish and Azerbaijani. The engine lower-cases each
word with Rust's Unicode `to_lowercase` before tokenizing, the same as the Python reference,
and keeps the offsets on the original text. So `İlham` is found correctly and returned with
its capital `İ`. (Rust's lower-casing isn't locale-aware: `I` becomes `i`, not `ı`. That
matches what the model saw in training, because Python's `.lower()` behaves the same way.)

### Cyrillic

mDeBERTa's vocabulary covers Cyrillic well. Names, dates written in words (`9 мая 2025
года`) and amounts (`12 миллиардов долларов`) come out as whole spans.

## Choosing label language

| Approach | When to use it |
|---|---|
| **Labels in the text's language** | The natural choice for single-language use. |
| **English labels on non-English text** | When one fixed label set should serve every language, for example a multilingual pipeline. Use the **Labels in English** toggle in the UI to compare. |
| **A mix** | It works. Each label is embedded independently, as in the `drug`/`dosage` example on Russian text above. |

In testing, both approaches found **the same entities** in the Russian and Azerbaijani
samples, with scores within a few hundredths. For example, on the Russian text `организация`
scored `Росатом` at 0.972 and `organization` at 0.990, while `должность` scored
`Президент Казахстана` at 0.952 and `job title` at 0.876. Neither language is consistently
better, so pick whichever suits your pipeline.

## Writing good labels

- **Be specific but natural.** `aircraft model` / `uçak modeli` beats `model`, and
  `job title` / `должность` / `vəzifə` beats `title`.
- **Use descriptions for niche types.** For example `ticker: stock ticker symbol like AAPL`,
  or `ИНН: идентификационный номер налогоплательщика`.
- **Split broad types when they compete.** `city` and `country` work better than one
  `location` if you need to tell them apart. Use flat mode to force one label per span, or
  nested mode to see every type that matches.
- **Tune the threshold per use case.** Vaguer types such as `event` or `tədbir` score lower
  (0.77 for `COP29 konfransının`) than concrete ones such as `person` (about 1.0). Drop the
  threshold to about 0.4 if such entities are missing, or raise it to about 0.7 if you see
  noise.
