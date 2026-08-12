"""
Context Builder — Assembles retrieved chunks into a structured prompt context.

Formats chunk text with source citation markers so the LLM can reference
specific sources in its answer.
"""

from .retriever import RetrievedChunk


def build_context(
    retrieved_chunks: list[RetrievedChunk],
    max_context_tokens: int = 3000,
) -> tuple[str, list[dict]]:
    """
    Format retrieved chunks into a structured context block for the LLM.

    Args:
        retrieved_chunks: Ordered list of RetrievedChunk objects.
        max_context_tokens: Approximate token budget for the context.

    Returns:
        Tuple of (context_string, source_references).

        context_string: The formatted text block to inject into the prompt.
        source_references: List of source dicts for the API response.
    """
    if not retrieved_chunks:
        return "", []

    context_parts = []
    sources = []
    running_tokens = 0

    for i, chunk in enumerate(retrieved_chunks, start=1):
        # Approximate token budget check
        if running_tokens + chunk.token_count > max_context_tokens:
            # Include partial if we have room for at least 50 tokens
            remaining = max_context_tokens - running_tokens
            if remaining < 50:
                break

        # Format source label
        source_label = f"[Source {i}]"

        # Build source header
        header_parts = [f"Document: {chunk.document_title}"]
        if chunk.start_page:
            page_str = f"Page {chunk.start_page}"
            if chunk.end_page and chunk.end_page != chunk.start_page:
                page_str += f"–{chunk.end_page}"
            header_parts.append(page_str)
        if chunk.section_heading:
            header_parts.append(f"Section: {chunk.section_heading}")

        header = " | ".join(header_parts)

        context_parts.append(
            f"{source_label}\n"
            f"{header}\n"
            f"{chunk.content}\n"
        )

        sources.append({
            "source_index": i,
            "label": source_label,
            "document_title": chunk.document_title,
            "document_id": chunk.document_id,
            "chunk_id": chunk.chunk_id,
            "chunk_index": chunk.chunk_index,
            "start_page": chunk.start_page,
            "end_page": chunk.end_page,
            "section_heading": chunk.section_heading,
            "similarity_score": chunk.similarity_score,
        })

        running_tokens += chunk.token_count

    context_string = "\n---\n".join(context_parts)
    return context_string, sources
