#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct LabelScore {
    pub label: String,
    /// Independent sigmoid similarity score. This is not a calibrated probability.
    pub score: f32,
}

/// A local image model. Implementations must not forward inputs to remote services.
pub trait VisionBackend: Send + Sync {
    fn model_id(&self) -> &str;

    fn classify(&self, image_bytes: &[u8], labels: &[String]) -> Result<Vec<LabelScore>, String>;
}
