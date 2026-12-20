mod gliner2;
mod web;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

use gliner2::{Engine, Label, Params};

/// Zero-shot multilingual NER with GLiNER2 on ONNX Runtime.
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Directory holding the GLiNER2 ONNX export.
    #[arg(long, env = "GLINER2_MODEL_DIR", default_value = "models/gliner2-multi-v1-onnx", global = true)]
    model: PathBuf,

    /// ONNX Runtime intra-op threads.
    #[arg(long, default_value_t = default_threads(), global = true)]
    threads: usize,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Start the web showcase (default).
    Serve {
        #[arg(long, default_value = "127.0.0.1:3000")]
        addr: String,
    },
    /// Extract entities from a text on the command line.
    Extract {
        /// Comma-separated entity types, each optionally `name: description`.
        #[arg(short, long, value_delimiter = ',', required = true)]
        labels: Vec<String>,
        #[arg(short, long, default_value_t = 0.5)]
        threshold: f32,
        /// Keep overlapping spans with different labels.
        #[arg(long)]
        nested: bool,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
        /// The text to analyse. Reads stdin when omitted.
        text: Option<String>,
    },
    /// Print the input and output signature of every ONNX fragment.
    Inspect,
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command.unwrap_or(Command::Serve { addr: "127.0.0.1:3000".into() }) {
        Command::Serve { addr } => {
            let engine = load(&cli.model, cli.threads)?;
            web::serve(engine, &addr)
        }
        Command::Extract { labels, threshold, nested, json, text } => {
            let text = match text {
                Some(t) => t,
                None => std::io::read_to_string(std::io::stdin())?,
            };
            let labels: Vec<Label> = labels.iter().filter_map(|l| Label::parse(l)).collect();
            let mut engine = load(&cli.model, cli.threads)?;
            let params = Params { threshold, flat_ner: !nested };
            let (entities, timings) = engine.extract(&text, &labels, &params)?;
            if json {
                let out = serde_json::json!({ "entities": entities, "timings": timings });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                for e in &entities {
                    println!("{:<24} {:<40} {:.3}", e.label, e.text, e.score);
                }
                eprintln!(
                    "{} entities, {} words, {} window(s), {:.0} ms",
                    entities.len(),
                    timings.words,
                    timings.windows,
                    timings.total_ms
                );
            }
            Ok(())
        }
        Command::Inspect => {
            let engine = load(&cli.model, cli.threads)?;
            println!("{}", serde_json::to_string_pretty(engine.info())?);
            Ok(())
        }
    }
}

fn load(dir: &std::path::Path, threads: usize) -> Result<Engine> {
    let t = std::time::Instant::now();
    eprintln!("loading GLiNER2 from {} ...", dir.display());
    let engine = Engine::load(dir, threads)?;
    eprintln!("model ready in {:.1}s", t.elapsed().as_secs_f32());
    Ok(engine)
}
