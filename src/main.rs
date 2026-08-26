mod domain;
mod infra;
mod services;
use dotenvy::dotenv;
use rig_core::{client::CompletionClient, completion::Prompt, providers::openai::GPT_4O};

use crate::{domain::llm::get_llm_context, services::extraction::load};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenv().ok();

    let mut llm_context = get_llm_context("model_name").await?;

    load(&mut llm_context).await?;
    // We create the index associated with the model to enable vector searches
    let index = llm_context
        .vector_store
        .index(llm_context.embedding_model.clone());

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
