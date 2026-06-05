use dotenvy::dotenv;
use rig_core::{
    client::{CompletionClient, EmbeddingsClient, ProviderClient},
    completion::Prompt,
    embeddings::EmbeddingModel,
    providers::openai::{self, embedding::TEXT_EMBEDDING_3_SMALL, GPT_4O},
    vector_store::in_memory_store::InMemoryVectorStore,
    OneOrMany,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenv().ok();
    // 1. Initialize OpenAI Client (using environment variables for configuration)
    let openai_client = openai::Client::from_env()?;

    // 2. Define the embedding model
    let embedding_model = openai_client.embedding_model(TEXT_EMBEDDING_3_SMALL);

    // 3. Create the in-memory Vector Store
    let mut vector_store = InMemoryVectorStore::default();

    // 4. Data Ingestion (Indexing)
    println!("Generating embeddings and indexing the knowledge base...");
    let docs_raw = vec![
        "O microsserviço de pagamentos da nossa empresa utiliza a arquitetura Saga Orquestrada.",
        "Para falhas na cobrança, a transação de compensação estorna o saldo em até 2 minutos.",
        "O ID do projeto interno de IA é 'Projeto-Eclisse-2026'.",
    ];

    let docs: Vec<String> = docs_raw.into_iter().map(String::from).collect();

    let embeddings: Vec<rig_core::embeddings::Embedding> =
        embedding_model.embed_texts(docs.clone()).await?;

    let chunks = docs
        .into_iter()
        .zip(embeddings.into_iter())
        .map(|(doc, embedding)| (doc, OneOrMany::one(embedding)))
        .collect::<Vec<_>>();

    // Sychronously add documents to the vector store (embedding generation is done asynchronously above)
    vector_store.add_documents(chunks);

    // We create the index associated with the model to enable vector searches
    let index = vector_store.index(embedding_model);

    // 5. Configuration of the RAG Agent
    println!("Configurando o agente de IA...");
    let rag_agent = openai_client
        .agent(GPT_4O)
        .preamble("Você é um assistente técnico interno corporativo. Use apenas o contexto fornecido para responder.")
        .dynamic_context(2, index)
        .build();

    // 6. Execution of Queries (Retrieval + Generation)
    let query = "Como nosso microsserviço lida com falhas em pagamentos?";
    println!("\nUser: {}", query);

    let response = rag_agent.prompt(query).await?;
    println!("AI: {}", response);

    Ok(())
}
