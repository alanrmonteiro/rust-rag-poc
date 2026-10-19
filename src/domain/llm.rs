use async_trait::async_trait;

use rig_core::client::{CompletionClient, EmbeddingsClient, ProviderClient};

use rig_core::completion::{Prompt, PromptError};

use rig_core::embeddings::EmbeddingModel;
use rig_core::embeddings::{Embedding, EmbeddingError};

use rig_core::providers::gemini;
use rig_core::providers::gemini::client::GeminiExt;
use rig_core::providers::gemini::EMBEDDING_004;

use rig_core::providers::openai::OpenAIResponsesExt;
use rig_core::providers::openai::{self, embedding::TEXT_EMBEDDING_3_SMALL};

use rig_core::vector_store::in_memory_store::{InMemoryVectorIndex, InMemoryVectorStore};

// ... mantém o LLMEmbeddingModel ...

#[derive(Clone)]
pub enum LLMEmbeddingModel {
    OpenAI(openai::embedding::EmbeddingModel),
    Gemini(gemini::embedding::EmbeddingModel),
}

// Em vez de impl LLMEmbeddingModel, implemente direto a trait:
#[async_trait]
impl EmbeddingModel for LLMEmbeddingModel {
    const MAX_DOCUMENTS: usize = 100;
    type Client = openai::Client;

    fn make(client: &Self::Client, model: impl Into<String>, ndims: Option<usize>) -> Self {
        LLMEmbeddingModel::OpenAI(openai::embedding::EmbeddingModel::make(
            client, model, ndims,
        ))
    }

    fn embed_texts(
        &self,
        texts: impl IntoIterator<Item = String> + Send,
    ) -> impl std::future::Future<Output = Result<Vec<Embedding>, EmbeddingError>> + Send {
        let docs: Vec<String> = texts.into_iter().collect();
        let this = self.clone();
        async move {
            match this {
                LLMEmbeddingModel::OpenAI(m) => m.embed_texts(docs).await,
                LLMEmbeddingModel::Gemini(m) => m.embed_texts(docs).await,
            }
        }
    }

    fn ndims(&self) -> usize {
        match self {
            LLMEmbeddingModel::OpenAI(m) => m.ndims(),
            LLMEmbeddingModel::Gemini(m) => m.ndims(),
        }
    }
}

pub enum LLMClient {
    OpenAI(rig_core::client::Client<OpenAIResponsesExt>),
    Gemini(rig_core::client::Client<GeminiExt>),
}

impl LLMClient {
    // A função encapsula a execução do agente sem precisar vazar os tipos genéricos das structs internas para o enum
    pub async fn prompt_rag(
        &self,
        preamble: &str,
        query: &str,
        index: InMemoryVectorIndex<LLMEmbeddingModel, String>,
    ) -> Result<String, PromptError> {
        match self {
            LLMClient::OpenAI(client) => {
                let agent = client
                    .agent(openai::GPT_4O)
                    .preamble(preamble)
                    .dynamic_context(2, index)
                    .build();
                agent.prompt(query).await
            }
            LLMClient::Gemini(client) => {
                let agent = client
                    .agent("gemini-1.5-pro")
                    .preamble(preamble)
                    .dynamic_context(2, index)
                    .build();
                agent.prompt(query).await
            }
        }
    }
}

pub struct LLMContext {
    pub embedding_model: LLMEmbeddingModel,
    pub llm_client: LLMClient,
    pub vector_store: InMemoryVectorStore<String>,
}

pub async fn get_llm_context(model_name: &str) -> Result<LLMContext, Box<dyn std::error::Error>> {
    // 2. Define the embedding model
    let (embedding_model, client) = match model_name {
        "openai" => {
            let openai_client: rig_core::client::Client<openai::OpenAIResponsesExt> =
                openai::Client::from_env()?;
            let embedding_openai = openai_client.embedding_model(TEXT_EMBEDDING_3_SMALL);
            (
                LLMEmbeddingModel::OpenAI(embedding_openai),
                LLMClient::OpenAI(openai_client),
            )
        }
        "gemini" => {
            let gemini_client = gemini::Client::from_env()?;
            let embedding_gemini = gemini_client.embedding_model(EMBEDDING_004);
            (
                LLMEmbeddingModel::Gemini(embedding_gemini),
                LLMClient::Gemini(gemini_client),
            )
        }
        _ => return Err("Invalid model name".into()),
    };

    let context = LLMContext {
        embedding_model: embedding_model,
        llm_client: client,
        vector_store: InMemoryVectorStore::default(),
    };

    Ok(context)
}
