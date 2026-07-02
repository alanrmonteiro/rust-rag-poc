mod domain;
mod infra;
mod services;

use dotenvy::dotenv;
use rig_core::{
    client::CompletionClient, completion::Prompt, providers::openai::GPT_4O,
    vector_store::in_memory_store::InMemoryVectorStore,
};

use crate::{
    domain::{embeddings::get_embeddings_chunks, llm::get_llm_context},
    infra::pdf,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenv().ok();

    let docs =
        pdf::extract_paragraph_text_from_pdf("doctos/DISSERTAÇÃO Nayse da Silva Fagundes.pdf")?;

    let llm_context = get_llm_context("model_name").await?;
    let chunks = get_embeddings_chunks(docs, &llm_context).await?;

    let mut vector_store = llm_context.vector_store.unwrap();

    vector_store.add_documents(chunks);

    // We create the index associated with the model to enable vector searches
    let index = vector_store.index(llm_context.embedding_model);

    // 5. Configuration of the RAG Agent
    println!("Configurando o agente de IA...");
    let rag_agent = llm_context.openai_client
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

pub async fn load() -> Result<InMemoryVectorStore<String>, Box<dyn std::error::Error>> {
    let docs =
        pdf::extract_paragraph_text_from_pdf("doctos/DISSERTAÇÃO Nayse da Silva Fagundes.pdf")?;

    let llm_context = get_llm_context("model_name").await?;
    let chunks = get_embeddings_chunks(docs, &llm_context).await?;

    // 3. Create the in-memory Vector Store
    let mut vector_store = InMemoryVectorStore::default();
    // Sychronously add documents to the vector store (embedding generation is done asynchronously above)
    vector_store.add_documents(chunks);
    Ok(vector_store)
}
