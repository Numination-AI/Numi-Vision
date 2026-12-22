use std::{error::Error, net::SocketAddr, sync::Arc};

use numi_vision::{
    api,
    model::inference::VisionBackend,
};

#[cfg(feature = "candle-engine")]
use numi_vision::model::candle_siglip::CandleSiglipEngine;

fn load_backend() -> Result<Option<Arc<dyn VisionBackend>>, Box<dyn Error + Send + Sync>> {
    let Some(directory) = std::env::var_os("NUMI_VISION_MODEL_DIR") else {
        return Ok(None);
    };

    #[cfg(feature = "candle-engine")]
    {
        let engine = CandleSiglipEngine::from_local_dir(directory)?;
        tracing::info!(model = engine.model_id(), "loaded local Numi-Vision checkpoint");
        return Ok(Some(Arc::new(engine)));
    }

    #[cfg(not(feature = "candle-engine"))]
    {
        let _ = directory;
        Err("NUMI_VISION_MODEL_DIR is set but the candle-engine feature is disabled; rebuild with --features candle-engine".into())
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let host = std::env::var("NUMI_VISION_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let port = std::env::var("NUMI_VISION_PORT")
        .ok()
        .map(|value| value.parse::<u16>())
        .transpose()?
        .unwrap_or(9767);
    let address: SocketAddr = format!("{host}:{port}").parse()?;
    let backend = load_backend()?;

    if backend.is_none() {
        tracing::warn!("no local vision checkpoint loaded; only health and pixel inspection are available");
    }

    let listener = tokio::net::TcpListener::bind(address).await?;
    tracing::info!(address = %listener.local_addr()?, "Numi-Vision API listening");
    axum::serve(listener, api::router(backend)).await?;
    Ok(())
}
