//! Minimal HTTP front end for the showcase.
//!
//! * `GET  /`            the single-page UI
//! * `GET  /api/info`    model metadata and fragment signatures
//! * `POST /api/extract` `{ text, labels, threshold?, flat_ner? }` -> `{ entities, timings }`

use anyhow::Result;
use axum::extract::{Json, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde::Deserialize;
use std::sync::{Arc, Mutex};

use crate::gliner2::{Engine, Label, Params};

/// Upper bound on input size, to keep one request from monopolising the model.
const MAX_TEXT_BYTES: usize = 64 * 1024;
const MAX_LABELS: usize = 40;

type Shared = Arc<Mutex<Engine>>;

#[derive(Deserialize)]
struct ExtractRequest {
    text: String,
    labels: Vec<String>,
    threshold: Option<f32>,
    flat_ner: Option<bool>,
}

pub fn serve(engine: Engine, addr: &str) -> Result<()> {
    let state: Shared = Arc::new(Mutex::new(engine));
    let app = Router::new()
        .route("/", get(|| async { Html(include_str!("index.html")) }))
        .route("/api/info", get(info))
        .route("/api/extract", post(extract))
        .with_state(state);

    tokio::runtime::Runtime::new()?.block_on(async {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        eprintln!("GLiNER2 showcase on http://{}", listener.local_addr()?);
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok(())
    })
}

async fn info(State(engine): State<Shared>) -> Response {
    let engine = engine.lock().unwrap_or_else(|p| p.into_inner());
    Json(engine.info().clone()).into_response()
}

async fn extract(State(engine): State<Shared>, Json(req): Json<ExtractRequest>) -> Response {
    if req.text.len() > MAX_TEXT_BYTES {
        return error(StatusCode::PAYLOAD_TOO_LARGE, format!("text is limited to {MAX_TEXT_BYTES} bytes"));
    }
    let labels: Vec<Label> = req.labels.iter().filter_map(|l| Label::parse(l)).collect();
    if labels.is_empty() {
        return error(StatusCode::BAD_REQUEST, "add at least one entity type".into());
    }
    if labels.len() > MAX_LABELS {
        return error(StatusCode::BAD_REQUEST, format!("at most {MAX_LABELS} entity types"));
    }
    let params = Params {
        threshold: req.threshold.unwrap_or(0.5).clamp(0.01, 0.99),
        flat_ner: req.flat_ner.unwrap_or(true),
    };

    // Inference is CPU-bound and synchronous: keep it off the async workers.
    let result = tokio::task::spawn_blocking(move || {
        let mut engine = engine.lock().unwrap_or_else(|p| p.into_inner());
        engine.extract(&req.text, &labels, &params)
    })
    .await;

    match result {
        Ok(Ok((entities, timings))) => {
            Json(serde_json::json!({ "entities": entities, "timings": timings })).into_response()
        }
        Ok(Err(e)) => error(StatusCode::UNPROCESSABLE_ENTITY, format!("{e:#}")),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

fn error(status: StatusCode, message: String) -> Response {
    (status, Json(serde_json::json!({ "error": message }))).into_response()
}
