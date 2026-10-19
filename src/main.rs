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

    // 3. Create an index from the vector store
    let index = llm_context
        .vector_store
        .index(llm_context.embedding_model.clone());

    // 4. Configure the RAG query with a preamble and a user query
    println!("Configuring RAG query...");
    let preamble = "You are an internal corporate technical assistant. Use only the provided context to respond..";
    let query = "How does our microservice handle failures in payments?";

    println!("\nUser: {}", query);

    // call the prompt_rag method to get the response
    let response = llm_context
        .llm_client
        .prompt_rag(preamble, query, index)
        .await?;

    println!("AI: {}", response);

    Ok(())
}
