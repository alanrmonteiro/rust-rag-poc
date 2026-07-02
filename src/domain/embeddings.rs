use rig_core::{embeddings::EmbeddingModel, OneOrMany};

use crate::domain::llm::LLMContext;

pub async fn get_embeddings_chunks(
    docs: Vec<String>,
    context: &LLMContext,
) -> Result<Vec<(String, OneOrMany<rig_core::embeddings::Embedding>)>, Box<dyn std::error::Error>> {
    let embeddings: Vec<rig_core::embeddings::Embedding> =
        context.embedding_model.embed_texts(docs.clone()).await?;

    let chunks = docs
        .into_iter()
        .zip(embeddings.into_iter())
        .map(|(doc, embedding)| (doc, OneOrMany::one(embedding)))
        .collect::<Vec<_>>();

    Ok(chunks)
}
