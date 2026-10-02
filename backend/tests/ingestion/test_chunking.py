from app.ingestion.chunking import ChunkingService


def test_large_unicode_block_chunks_remain_exact_source_substrings() -> None:
    service = ChunkingService()
    text = "Updates 🇬🇧 🤖 🌷 — agent tools and evaluations. " * 300

    chunks = service.chunk_text(text, max_tokens=80, overlap_tokens=12)

    assert len(chunks) > 1
    assert all(chunk.content in text for chunk in chunks)
    assert all("�" not in chunk.content for chunk in chunks)
    assert all(chunk.token_count <= 80 for chunk in chunks)


def test_text_without_breaks_is_split_at_spaces_within_one_token_of_the_limit() -> None:
    text = "agent orchestration and evaluation " * 200

    chunks = ChunkingService().chunk_text(text, max_tokens=20, overlap_tokens=5)

    assert len(chunks) > 1
    assert all(chunk.content in text for chunk in chunks)
    # The splitter counts each word with its leading space, then trims the chunk. A first
    # word can tokenize longer without that space ("orchestration": 3 tokens, " orchestration": 2).
    assert all(chunk.token_count <= 20 + 1 for chunk in chunks)


def test_chunks_break_at_paragraphs_and_never_exceed_the_limit() -> None:
    paragraphs = [f"Paragraph {n} explains one agent engineering idea in a few words." for n in range(40)]

    chunks = ChunkingService().chunk_text("\n\n".join(paragraphs), max_tokens=60, overlap_tokens=0)

    assert len(chunks) > 1
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.token_count <= 60 for chunk in chunks)
    # every chunk is whole paragraphs: it starts and ends on a paragraph boundary
    assert all(chunk.content.startswith("Paragraph") and chunk.content.endswith("words.") for chunk in chunks)
