//! Prompt construction and tokenization for GLiNER2 entity extraction.
//!
//! Mirrors `gliner2.processor.SchemaTransformer` for a single `entities` schema.
//! The sequence fed to the encoder is:
//!
//! ```text
//! ( [P] entities ( [E] label_1 [E] label_2 ... ) ) [SEP_TEXT] word_1 word_2 ...
//! ```
//!
//! * No `[CLS]`/`[SEP]` wrapping. Each piece is tokenized on its own with
//!   `add_special_tokens = false`, then concatenated.
//! * The positions the model reads are the `[P]` marker (whole-prompt
//!   embedding) and each `[E]` marker (one embedding per label). They are the
//!   markers themselves, not the label words after them.
//! * Text words are lower-cased, the same as `word_splitter(text, lower=True)`.
//!   Offsets still index the original text, so results keep their casing.
//! * Labels can have descriptions. They are appended to the prompt string as
//!   `entities [DESCRIPTION] label: description`.

use anyhow::{Result, anyhow};
use regex::Regex;
use std::path::Path;
use tokenizers::Tokenizer;

const P_TOKEN: &str = "[P]";
const E_TOKEN: &str = "[E]";
const SEP_TEXT: &str = "[SEP_TEXT]";
const DESC_TOKEN: &str = "[DESCRIPTION]";

/// One entity type the user asked for.
#[derive(Debug, Clone)]
pub struct Label {
    pub name: String,
    pub description: Option<String>,
}

impl Label {
    /// Parses `name` or `name: description`.
    pub fn parse(raw: &str) -> Option<Self> {
        let (name, desc) = match raw.split_once(':') {
            Some((n, d)) => (n.trim(), Some(d.trim())),
            None => (raw.trim(), None),
        };
        if name.is_empty() {
            return None;
        }
        Some(Self {
            name: name.to_string(),
            description: desc.filter(|d| !d.is_empty()).map(str::to_string),
        })
    }
}

/// A word of the input text: byte offsets into the original string.
#[derive(Debug, Clone, Copy)]
pub struct Word {
    pub start: usize,
    pub end: usize,
}

/// Splits text into words the way GLiNER2's `WhitespaceTokenSplitter` does.
/// URLs, e-mails, @handles, and hyphenated or underscored words stay whole;
/// any other non-space character is a word of its own.
pub struct WordSplitter {
    re: Regex,
}

impl WordSplitter {
    pub fn new() -> Self {
        // Rust's `\w` is Unicode-aware and already covers combining marks and
        // ZWJ/ZWNJ, which Python adds to its character class explicitly.
        let re = Regex::new(
            r"(?xi)
              (?:https?://\S+|www\.\S+)
            | [a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}
            | @[a-z0-9_]+
            | \w+(?:[-_]\w+)*
            | \S",
        )
        .expect("static regex");
        Self { re }
    }

    pub fn split(&self, text: &str) -> Vec<Word> {
        self.re
            .find_iter(text)
            .map(|m| Word { start: m.start(), end: m.end() })
            .collect()
    }
}

/// Encoder input plus everything needed to map model output back to text.
#[derive(Debug)]
pub struct Encoded {
    pub input_ids: Vec<i64>,
    /// `[P]` position followed by one `[E]` position per label.
    pub schema_positions: Vec<i64>,
    /// First sub-token of every text word.
    pub word_positions: Vec<i64>,
}

pub struct Processor {
    tokenizer: Tokenizer,
    pub splitter: WordSplitter,
}

impl Processor {
    pub fn from_file(path: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(path)
            .map_err(|e| anyhow!("cannot load tokenizer {}: {e}", path.display()))?;
        Ok(Self { tokenizer, splitter: WordSplitter::new() })
    }

    fn ids(&self, piece: &str) -> Result<Vec<i64>> {
        let enc = self
            .tokenizer
            .encode(piece, false)
            .map_err(|e| anyhow!("tokenization failed for {piece:?}: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i64).collect())
    }

    /// Number of sub-tokens the schema prefix takes, so callers can budget the
    /// remaining encoder context for text.
    pub fn schema_len(&self, labels: &[Label]) -> Result<usize> {
        Ok(self.encode("", &[], labels)?.input_ids.len())
    }

    /// Sub-token count of one word, as it would be encoded.
    pub fn word_len(&self, text: &str, w: Word) -> Result<usize> {
        Ok(self.ids(&text[w.start..w.end].to_lowercase())?.len().max(1))
    }

    /// Builds the encoder input for `words` (slices of `text`) and `labels`.
    pub fn encode(&self, text: &str, words: &[Word], labels: &[Label]) -> Result<Encoded> {
        let mut ids: Vec<i64> = Vec::new();
        let mut schema_positions = Vec::with_capacity(labels.len() + 1);

        let mut prompt = String::from("entities");
        for l in labels {
            if let Some(d) = &l.description {
                prompt.push_str(&format!(" {DESC_TOKEN} {}: {d}", l.name));
            }
        }

        ids.extend(self.ids("(")?);
        schema_positions.push(ids.len() as i64);
        ids.extend(self.ids(P_TOKEN)?);
        ids.extend(self.ids(&prompt)?);
        ids.extend(self.ids("(")?);
        for l in labels {
            schema_positions.push(ids.len() as i64);
            ids.extend(self.ids(E_TOKEN)?);
            ids.extend(self.ids(&l.name)?);
        }
        ids.extend(self.ids(")")?);
        ids.extend(self.ids(")")?);
        ids.extend(self.ids(SEP_TEXT)?);

        let mut word_positions = Vec::with_capacity(words.len());
        for w in words {
            let start = ids.len();
            let piece = text[w.start..w.end].to_lowercase();
            let sub = self.ids(&piece)?;
            if sub.is_empty() {
                // Keep words and embeddings aligned one to one.
                ids.push(self.unk_id());
            } else {
                ids.extend(sub);
            }
            word_positions.push(start as i64);
        }

        Ok(Encoded { input_ids: ids, schema_positions, word_positions })
    }

    fn unk_id(&self) -> i64 {
        self.tokenizer.token_to_id("[UNK]").unwrap_or(3) as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitter_keeps_offsets_into_original_text() {
        let s = WordSplitter::new();
        let text = "İlham Əliyev Bakıda, e-mail: a.b@mail.az!";
        let words: Vec<&str> = s.split(text).iter().map(|w| &text[w.start..w.end]).collect();
        assert_eq!(words, ["İlham", "Əliyev", "Bakıda", ",", "e-mail", ":", "a.b@mail.az", "!"]);
    }

    #[test]
    fn label_parsing() {
        let l = Label::parse(" drug : a medication name ").unwrap();
        assert_eq!(l.name, "drug");
        assert_eq!(l.description.as_deref(), Some("a medication name"));
        assert!(Label::parse("  ").is_none());
        assert!(Label::parse("city").unwrap().description.is_none());
    }
}
