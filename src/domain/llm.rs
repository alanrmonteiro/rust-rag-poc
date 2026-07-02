use rig_core::client::{EmbeddingsClient, ProviderClient};
use rig_core::providers::{
    azure::TEXT_EMBEDDING_3_SMALL,
    openai::{self},
};
use rig_core::vector_store::in_memory_store::InMemoryVectorStore;

pub struct LLMContext {
    pub embedding_model: openai::EmbeddingModel,
    pub openai_client: openai::Client,
    pub vector_store: Option<InMemoryVectorStore<String>>,
}

pub async fn get_llm_context(_model_name: &str) -> Result<LLMContext, Box<dyn std::error::Error>> {
    let openai_client: rig_core::client::Client<openai::OpenAIResponsesExt> =
        openai::Client::from_env()?;

    // 2. Define the embedding model
    let embedding_model: openai::EmbeddingModel =
        openai_client.embedding_model(TEXT_EMBEDDING_3_SMALL);

    let context = LLMContext {
        embedding_model: embedding_model.clone(),
        openai_client,
        vector_store: Some(InMemoryVectorStore::default()),
    };

    Ok(context)
}
