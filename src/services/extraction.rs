use crate::domain::embeddings::get_embeddings_chunks;
use crate::domain::llm::{get_llm_context, LLMContext};
use crate::infra::pdf;

pub async fn load(llm_context: &mut LLMContext) -> Result<(), Box<dyn std::error::Error>> {
    let docs =
        pdf::extract_paragraph_text_from_pdf("doctos/DISSERTAÇÃO Nayse da Silva Fagundes.pdf")?;

    //let llm_context = get_llm_context("model_name").await?;
    let chunks = get_embeddings_chunks(docs, &llm_context).await?;

    if let Some(ref mut vector_store) = llm_context.vector_store {
        vector_store.add_documents(chunks);
    } else {
        return Err("Vector store não foi inicializado no contexto".into());
    }
    Ok(())
}
