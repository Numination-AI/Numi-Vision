use std::sync::Arc;

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};

use crate::{
    model::inference::VisionBackend,
    vision::image::{ImageStatistics, inspect_image},
};

const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;
const MAX_LABELS: usize = 32;

#[derive(Clone)]
struct AppState {
    backend: Option<Arc<dyn VisionBackend>>,
}

#[derive(Deserialize)]
struct ImageRequest {
    image_base64: String,
}

#[derive(Deserialize)]
struct ClassifyRequest {
    image_base64: String,
    labels: Vec<String>,
}

#[derive(Serialize)]
struct HealthResponse {
    ok: bool,
    model_loaded: bool,
}

#[derive(Serialize)]
struct ModelResponse {
    id: String,
    loaded: bool,
    task: &'static str,
}

#[derive(Serialize)]
struct ClassifyResponse {
    model: String,
    results: Vec<crate::model::inference::LabelScore>,
}

#[derive(Serialize)]
struct ApiError {
    error: String,
    code: &'static str,
}

pub fn router(backend: Option<Arc<dyn VisionBackend>>) -> Router {
    let state = AppState { backend };
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/vision/inspect", post(inspect))
        .route("/v1/vision/classify", post(classify))
        .layer(DefaultBodyLimit::max(12 * 1024 * 1024))
        .with_state(state)
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        ok: true,
        model_loaded: state.backend.is_some(),
    })
}

async fn models(State(state): State<AppState>) -> Json<Vec<ModelResponse>> {
    let (id, loaded) = match state.backend.as_ref() {
        Some(backend) => (backend.model_id().to_owned(), true),
        None => ("numi-vision".to_owned(), false),
    };
    Json(vec![ModelResponse {
        id,
        loaded,
        task: "image_text_similarity",
    }])
}

async fn inspect(
    Json(request): Json<ImageRequest>,
) -> Result<Json<ImageStatistics>, (StatusCode, Json<ApiError>)> {
    let bytes = decode_image(&request.image_base64)?;
    let stats = tokio::task::spawn_blocking(move || inspect_image(&bytes))
        .await
        .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "image inspection worker failed", "worker_failed"))?
        .map_err(|error| api_error(StatusCode::BAD_REQUEST, &error, "invalid_image"))?;
    Ok(Json(stats))
}

async fn classify(
    State(state): State<AppState>,
    Json(request): Json<ClassifyRequest>,
) -> Result<Json<ClassifyResponse>, (StatusCode, Json<ApiError>)> {
    let Some(backend) = state.backend else {
        return Err(api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "No local vision checkpoint is loaded. Set NUMI_VISION_MODEL_DIR and enable candle-engine.",
            "model_not_loaded",
        ));
    };
    if request.labels.is_empty() || request.labels.len() > MAX_LABELS {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "Provide between 1 and 32 candidate labels.",
            "invalid_labels",
        ));
    }
    if request.labels.iter().any(|label| label.trim().is_empty() || label.len() > 256) {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "Each label must contain between 1 and 256 characters.",
            "invalid_labels",
        ));
    }

    let bytes = decode_image(&request.image_base64)?;
    let model_id = backend.model_id().to_owned();
    let results = tokio::task::spawn_blocking(move || backend.classify(&bytes, &request.labels))
        .await
        .map_err(|_| api_error(StatusCode::INTERNAL_SERVER_ERROR, "vision inference worker failed", "worker_failed"))?
        .map_err(|error| api_error(StatusCode::UNPROCESSABLE_ENTITY, &error, "inference_failed"))?;

    Ok(Json(ClassifyResponse { model: model_id, results }))
}

fn decode_image(encoded: &str) -> Result<Vec<u8>, (StatusCode, Json<ApiError>)> {
    let encoded = encoded
        .split_once("base64,")
        .map(|(_, data)| data)
        .unwrap_or(encoded);
    let bytes = STANDARD
        .decode(encoded)
        .map_err(|_| api_error(StatusCode::BAD_REQUEST, "image_base64 is not valid Base64", "invalid_base64"))?;
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Image payload must be between 1 byte and 8 MiB.",
            "image_too_large",
        ));
    }
    Ok(bytes)
}

fn api_error(
    status: StatusCode,
    message: &str,
    code: &'static str,
) -> (StatusCode, Json<ApiError>) {
    (
        status,
        Json(ApiError {
            error: message.to_owned(),
            code,
        }),
    )
}
