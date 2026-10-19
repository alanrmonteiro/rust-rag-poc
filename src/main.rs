mod domain;
mod infra;
mod services;

use crate::{domain::llm::get_llm_context, services::extraction::load};
use dotenvy::dotenv;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenv().ok();

    //1. Initialize the LLM context with the desired model
    let model_name = "openai"; // ou "gemini"
    let mut llm_context = get_llm_context(model_name).await?;

    // 2. Load the vector store with documents
    load(&mut llm_context).await?;

    // 3. Cria o índice de busca vetorial
    let index = llm_context
        .vector_store
        .index(llm_context.embedding_model.clone());

    // 4. Configuração e execução da consulta RAG
    println!("Configurando o agente de IA e executando a consulta...");
    let preamble = "Você é um assistente técnico interno corporativo. Use apenas o contexto fornecido para responder.";
    let query = "Como nosso microsserviço lida com falhas em pagamentos?";

    println!("\nUser: {}", query);

    // Chama o método unificado do enum `llm_client`
    let response = llm_context
        .llm_client
        .prompt_rag(preamble, query, index)
        .await?;

    println!("AI: {}", response);

    Ok(())
}
