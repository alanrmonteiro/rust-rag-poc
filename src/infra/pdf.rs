use pdf_extract::extract_text;

pub fn extract_paragraph_text_from_pdf(
    pdf_path: &str,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    Ok(extract_text(pdf_path)?
        .split("\n\n") // Divide o texto a cada parágrafo vazio
        .map(|paragraph| paragraph.trim().to_string())
        .filter(|paragraph| !paragraph.is_empty())
        .collect())
}
