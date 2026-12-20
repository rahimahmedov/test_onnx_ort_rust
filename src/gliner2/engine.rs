//! GLiNER2 span-architecture inference on ONNX Runtime.
//!
//! The model is exported as separate ONNX fragments and chained here:
//!
//! ```text
//! encoder(input_ids, attention_mask)           -> hidden        [1, S, H]
//! token_gather(hidden, word_positions)         -> text_embs     [1, W, H]
//! span_rep(text_embs, span_idx)                -> span_embs     [1, W, MW, H]
//! schema_gather(hidden, schema_positions)      -> pc_emb [1, H], field_embs [M, H]
//! count_lstm_fixed(field_embs)                 -> struct_proj   [MAX_COUNT, M, H]
//! scorer(span_embs, struct_proj)               -> scores        [MAX_COUNT, W, MW, M]
//! ```
//!
//! Span `(w, k)` covers words `w..=w+k`. The scorer already applies the
//! sigmoid. For plain entity extraction GLiNER2 always uses a count of 1, so
//! only slot 0 of the scores is read and `count_pred` is not needed.
//!
//! mDeBERTa attends to 512 positions, so long texts are split into
//! overlapping word windows that each fit next to the schema prompt.

use anyhow::{Context, Result, anyhow, bail};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, ValueType};
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::processor::{Label, Processor, Word};

/// mDeBERTa-v3 position budget.
const MAX_SEQ_LEN: usize = 512;
/// Words repeated at the start of the next window, so entities that straddle a
/// window boundary are seen whole at least once.
const WINDOW_OVERLAP_WORDS: usize = 24;

#[derive(Debug, Clone, Serialize)]
pub struct Entity {
    pub text: String,
    pub label: String,
    pub score: f32,
    /// Byte range `[start, end)` in the input text.
    pub start: usize,
    pub end: usize,
    /// The same range in Unicode scalar values, which is easier to use from UIs.
    pub char_start: usize,
    pub char_end: usize,
}

#[derive(Debug, Clone)]
pub struct Params {
    pub threshold: f32,
    /// When true, overlapping spans are suppressed across labels too, leaving
    /// one label per stretch of text. GLiNER2's default (false) only
    /// suppresses overlaps within the same label.
    pub flat_ner: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self { threshold: 0.5, flat_ner: true }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Timings {
    pub tokenize_ms: f64,
    pub inference_ms: f64,
    pub total_ms: f64,
    pub windows: usize,
    pub words: usize,
    pub tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub model_dir: PathBuf,
    pub hidden_size: usize,
    pub max_width: usize,
    pub max_count: usize,
    pub execution_provider: String,
    pub fragments: Vec<FragmentInfo>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FragmentInfo {
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

pub struct Engine {
    encoder: Session,
    token_gather: Session,
    span_rep: Session,
    schema_gather: Session,
    count_lstm: Session,
    scorer: Session,
    processor: Processor,
    info: ModelInfo,
    // Sessions hold only a weak reference to the environment, so it is kept
    // alive here. Declared last so it drops after them.
    _env: Environment,
}

impl Engine {
    /// Loads the fragments from `dir`. Both a flat layout (`dir/encoder_fp32.onnx`)
    /// and the Hub repo layout (`dir/fp32_v2/encoder_fp32.onnx`) are accepted.
    pub fn load(dir: &Path, threads: usize) -> Result<Self> {
        let root = locate_variant_dir(dir)?;

        #[allow(unused_mut)]
        let mut env_builder = ort::init().with_name("gliner2");
        let provider = if cfg!(feature = "coreml") { "CoreML + CPU" } else { "CPU" };
        #[cfg(feature = "coreml")]
        {
            env_builder =
                env_builder.with_execution_providers([ort::ep::CoreML::default().build()]);
        }
        let env = env_builder.build().context("initialising ONNX Runtime")?;

        let load = |stem: &str| -> Result<Session> {
            let path = root.join(format!("{stem}_fp32.onnx"));
            if !path.exists() {
                bail!("missing fragment {}", path.display());
            }
            Session::builder(&env)?
                .with_optimization_level(GraphOptimizationLevel::All)
                .map_err(ort::Error::<()>::from)?
                .with_intra_threads(threads)
                .map_err(ort::Error::<()>::from)?
                .commit_from_file(&path)
                .with_context(|| format!("loading {}", path.display()))
        };

        let encoder = load("encoder")?;
        let token_gather = load("token_gather")?;
        let span_rep = load("span_rep")?;
        let schema_gather = load("schema_gather")?;
        let count_lstm = load("count_lstm_fixed")?;
        let scorer = load("scorer")?;

        let tokenizer = [root.join("tokenizer.json"), dir.join("tokenizer.json")]
            .into_iter()
            .find(|p| p.exists())
            .ok_or_else(|| anyhow!("tokenizer.json not found in {}", root.display()))?;
        let processor = Processor::from_file(&tokenizer)?;

        // Static dimensions baked into the export.
        let struct_proj = output_dims(&count_lstm, 0)?;
        let max_count = static_dim(&struct_proj, 0, "struct_proj MAX_COUNT")?;
        let hidden_size = static_dim(&struct_proj, 2, "struct_proj hidden size")?;
        let span_in = input_dims(&scorer, 0)?;
        let max_width = static_dim(&span_in, 2, "span_embeddings max_width")?;

        let fragments = [
            ("encoder", &encoder),
            ("token_gather", &token_gather),
            ("span_rep", &span_rep),
            ("schema_gather", &schema_gather),
            ("count_lstm_fixed", &count_lstm),
            ("scorer", &scorer),
        ]
        .into_iter()
        .map(|(name, s)| FragmentInfo {
            name: name.to_string(),
            inputs: s.inputs().iter().map(|o| describe(o.name(), o.dtype())).collect(),
            outputs: s.outputs().iter().map(|o| describe(o.name(), o.dtype())).collect(),
        })
        .collect();

        Ok(Self {
            encoder,
            token_gather,
            span_rep,
            schema_gather,
            count_lstm,
            scorer,
            processor,
            info: ModelInfo {
                model_dir: root,
                hidden_size,
                max_width,
                max_count,
                execution_provider: provider.to_string(),
                fragments,
            },
            _env: env,
        })
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    /// Extracts entities of the given types from `text`.
    pub fn extract(
        &mut self,
        text: &str,
        labels: &[Label],
        params: &Params,
    ) -> Result<(Vec<Entity>, Timings)> {
        let t0 = Instant::now();
        if labels.is_empty() {
            bail!("at least one entity label is required");
        }
        let words = self.processor.splitter.split(text);
        let windows = self.plan_windows(text, &words, labels)?;
        let tokenize_ms = ms(t0);

        let mut candidates = Vec::new();
        let mut tokens = 0;
        let t1 = Instant::now();
        for (lo, hi) in &windows {
            let window = &words[*lo..*hi];
            let enc = self.processor.encode(text, window, labels)?;
            tokens += enc.input_ids.len();
            let scores = self.run_window(&enc.input_ids, &enc.word_positions, &enc.schema_positions)?;
            self.collect(&scores, window, text, labels, params.threshold, &mut candidates);
        }
        let inference_ms = ms(t1);

        let mut entities = suppress_overlaps(dedupe(candidates), params.flat_ner);
        entities.sort_by_key(|e| (e.start, e.end));
        add_char_offsets(text, &mut entities);

        Ok((
            entities,
            Timings {
                tokenize_ms,
                inference_ms,
                total_ms: ms(t0),
                windows: windows.len(),
                words: words.len(),
                tokens,
            },
        ))
    }

    /// Splits the words into `[lo, hi)` windows that fit the encoder together
    /// with the schema prompt.
    fn plan_windows(&self, text: &str, words: &[Word], labels: &[Label]) -> Result<Vec<(usize, usize)>> {
        if words.is_empty() {
            return Ok(Vec::new());
        }
        let schema = self.processor.schema_len(labels)?;
        if schema + 16 > MAX_SEQ_LEN {
            bail!("the label set takes {schema} tokens; at most ~{MAX_SEQ_LEN} fit, use fewer or shorter labels");
        }
        let budget = MAX_SEQ_LEN - schema;
        let lens: Vec<usize> = words
            .iter()
            .map(|w| self.processor.word_len(text, *w))
            .collect::<Result<_>>()?;

        let mut windows = Vec::new();
        let mut lo = 0;
        loop {
            let mut hi = lo;
            let mut used = 0;
            while hi < words.len() && used + lens[hi] <= budget {
                used += lens[hi];
                hi += 1;
            }
            hi = hi.max(lo + 1); // a single over-long word still makes progress
            windows.push((lo, hi));
            if hi >= words.len() {
                break;
            }
            lo = hi.saturating_sub(WINDOW_OVERLAP_WORDS).max(lo + 1);
        }
        Ok(windows)
    }

    /// Runs the fragment chain on one window. Returns slot-0 scores laid out
    /// `[W, MW, M]`.
    fn run_window(&mut self, ids: &[i64], word_pos: &[i64], schema_pos: &[i64]) -> Result<Vec<f32>> {
        let s = ids.len() as i64;
        let w = word_pos.len();
        let m = schema_pos.len() - 1;
        let (h, mw) = (self.info.hidden_size, self.info.max_width);

        // 1. contextual encoding of prompt + text
        let hidden = {
            let out = self.encoder.run(ort::inputs![
                Tensor::from_array(([1, s], ids.to_vec()))?,
                Tensor::from_array(([1, s], vec![1i64; ids.len()]))?,
            ])?;
            out[0].try_extract_tensor::<f32>()?.1.to_vec()
        };

        // 2. first sub-token embedding of every word
        let text_embs = {
            let out = self.token_gather.run(ort::inputs![
                Tensor::from_array(([1, s, h as i64], hidden.clone()))?,
                Tensor::from_array(([w as i64], word_pos.to_vec()))?,
            ])?;
            out[0].try_extract_tensor::<f32>()?.1.to_vec()
        };

        // 3. representation of every span of up to `mw` words
        let span_embs = {
            let out = self.span_rep.run(ort::inputs![
                Tensor::from_array(([1, w as i64, h as i64], text_embs))?,
                Tensor::from_array(([1, (w * mw) as i64, 2], span_index(w, mw)))?,
            ])?;
            out[0].try_extract_tensor::<f32>()?.1.to_vec()
        };

        // 4. [P] and [E] marker embeddings
        let field_embs = {
            let out = self.schema_gather.run(ort::inputs![
                Tensor::from_array(([1, s, h as i64], hidden))?,
                Tensor::from_array(([schema_pos.len() as i64], schema_pos.to_vec()))?,
            ])?;
            out[1].try_extract_tensor::<f32>()?.1.to_vec()
        };

        // 5. label queries conditioned on the occurrence slot
        let struct_proj = {
            let out = self
                .count_lstm
                .run(ort::inputs![Tensor::from_array(([m as i64, h as i64], field_embs))?])?;
            out[0].try_extract_tensor::<f32>()?.1.to_vec()
        };

        // 6. span x label scores (sigmoid applied in-graph)
        let out = self.scorer.run(ort::inputs![
            Tensor::from_array(([1, w as i64, mw as i64, h as i64], span_embs))?,
            Tensor::from_array(([self.info.max_count as i64, m as i64, h as i64], struct_proj))?,
        ])?;
        let (_, scores) = out[0].try_extract_tensor::<f32>()?;
        Ok(scores[..w * mw * m].to_vec())
    }

    fn collect(
        &self,
        scores: &[f32],
        window: &[Word],
        text: &str,
        labels: &[Label],
        threshold: f32,
        out: &mut Vec<Entity>,
    ) {
        let (w, mw, m) = (window.len(), self.info.max_width, labels.len());
        for start in 0..w {
            for k in 0..mw.min(w - start) {
                for (li, label) in labels.iter().enumerate() {
                    let score = scores[(start * mw + k) * m + li];
                    if score < threshold {
                        continue;
                    }
                    let (bs, be) = (window[start].start, window[start + k].end);
                    let span = text[bs..be].trim();
                    if span.is_empty() {
                        continue;
                    }
                    out.push(Entity {
                        text: span.to_string(),
                        label: label.name.clone(),
                        score,
                        start: bs,
                        end: be,
                        char_start: 0,
                        char_end: 0,
                    });
                }
            }
        }
    }
}

/// `[w * mw + k] = (w, w + k)`, or `(0, 0)` where the span runs past the text.
fn span_index(words: usize, max_width: usize) -> Vec<i64> {
    let mut v = Vec::with_capacity(words * max_width * 2);
    for w in 0..words {
        for k in 0..max_width {
            if w + k < words {
                v.extend([w as i64, (w + k) as i64]);
            } else {
                v.extend([0, 0]);
            }
        }
    }
    v
}

/// Overlapping windows can find the same span twice; keep the best score.
fn dedupe(candidates: Vec<Entity>) -> Vec<Entity> {
    let mut best: HashMap<(usize, usize, String), Entity> = HashMap::new();
    for e in candidates {
        let key = (e.start, e.end, e.label.clone());
        match best.get(&key) {
            Some(old) if old.score >= e.score => {}
            _ => {
                best.insert(key, e);
            }
        }
    }
    best.into_values().collect()
}

/// Greedy suppression by descending score, as in GLiNER2's `finalize_spans`.
fn suppress_overlaps(mut candidates: Vec<Entity>, flat_ner: bool) -> Vec<Entity> {
    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.start.cmp(&b.start))
            .then(a.end.cmp(&b.end))
            .then(a.label.cmp(&b.label))
    });
    let mut kept: Vec<Entity> = Vec::new();
    for c in candidates {
        let clash = kept.iter().any(|k| {
            (flat_ner || k.label == c.label) && c.start < k.end && k.start < c.end
        });
        if !clash {
            kept.push(c);
        }
    }
    kept
}

fn add_char_offsets(text: &str, entities: &mut [Entity]) {
    // Entities are sorted by start, but may nest, so compute each independently
    // from a byte -> char table built once.
    let mut table = vec![0usize; text.len() + 1];
    let mut chars = 0;
    for (i, ch) in text.char_indices() {
        table[i..i + ch.len_utf8()].fill(chars);
        chars += 1;
    }
    table[text.len()] = chars;
    for e in entities {
        e.char_start = table[e.start];
        e.char_end = table[e.end];
    }
}

/// Finds the directory holding `encoder_fp32.onnx`.
fn locate_variant_dir(dir: &Path) -> Result<PathBuf> {
    for candidate in [dir.to_path_buf(), dir.join("fp32_v2")] {
        if candidate.join("encoder_fp32.onnx").exists() {
            return Ok(candidate);
        }
    }
    bail!(
        "no GLiNER2 fp32 ONNX export in {} (expected encoder_fp32.onnx there or in fp32_v2/). \
         Download it with: hf download jugaadsrl/gliner2-multi-v1-onnx --include \"fp32_v2/*\" --local-dir models/gliner2-multi-v1-onnx",
        dir.display()
    )
}

fn dims(vt: &ValueType) -> Result<Vec<i64>> {
    match vt {
        ValueType::Tensor { shape, .. } => Ok(shape.iter().copied().collect()),
        other => bail!("expected a tensor, got {other:?}"),
    }
}

fn input_dims(s: &Session, i: usize) -> Result<Vec<i64>> {
    dims(s.inputs().get(i).ok_or_else(|| anyhow!("missing input {i}"))?.dtype())
}

fn output_dims(s: &Session, i: usize) -> Result<Vec<i64>> {
    dims(s.outputs().get(i).ok_or_else(|| anyhow!("missing output {i}"))?.dtype())
}

fn static_dim(d: &[i64], i: usize, what: &str) -> Result<usize> {
    match d.get(i) {
        Some(&v) if v > 0 => Ok(v as usize),
        _ => bail!("{what} is not a static dimension in the export ({d:?})"),
    }
}

fn describe(name: &str, vt: &ValueType) -> String {
    match vt {
        ValueType::Tensor { ty, shape, .. } => {
            let dims: Vec<String> = shape
                .iter()
                .map(|d| if *d < 0 { "?".into() } else { d.to_string() })
                .collect();
            format!("{name}: {ty:?}[{}]", dims.join(", "))
        }
        other => format!("{name}: {other:?}"),
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ent(start: usize, end: usize, label: &str, score: f32) -> Entity {
        Entity {
            text: String::new(),
            label: label.into(),
            score,
            start,
            end,
            char_start: 0,
            char_end: 0,
        }
    }

    #[test]
    fn span_index_layout() {
        assert_eq!(span_index(3, 2), vec![0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 0, 0]);
    }

    #[test]
    fn suppression_modes() {
        let c = || vec![ent(0, 10, "person", 0.9), ent(0, 5, "first_name", 0.8), ent(5, 12, "person", 0.7)];
        assert_eq!(suppress_overlaps(c(), true).len(), 1);
        let nested = suppress_overlaps(c(), false);
        assert_eq!(nested.len(), 2);
        assert!(nested.iter().any(|e| e.label == "first_name"));
    }

    #[test]
    fn char_offsets_for_multibyte_text() {
        let text = "Şəhər Bakı";
        let mut e = vec![ent(text.find("Bakı").unwrap(), text.len(), "city", 0.9)];
        add_char_offsets(text, &mut e);
        assert_eq!((e[0].char_start, e[0].char_end), (6, 10));
    }
}
