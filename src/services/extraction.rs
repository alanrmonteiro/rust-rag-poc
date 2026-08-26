use crate::domain::embeddings::get_embeddings_chunks;
use crate::domain::llm::LLMContext;
use crate::infra::pdf;

pub async fn load(llm_context: &mut LLMContext) -> Result<(), Box<dyn std::error::Error>> {
    let result = pdf::extract_paragraph_text_from_pdf(
        "/home/alanr/dev/projects/rust-rag-poc/doctos/DISSERTAÇÃO Nayse da Silva Fagundes.pdf",
    );

    let docs = match result {
        Ok(docs) => docs,
        Err(e) => {
            eprintln!("Erro ao extrair texto do PDF: {}", e.to_string());
            return Err(e);
        }
    };

    //let llm_context = get_llm_context("model_name").await?;
    let chunks = get_embeddings_chunks(docs, &llm_context).await?;

    llm_context.vector_store.add_documents(chunks);

    Ok(())
}
