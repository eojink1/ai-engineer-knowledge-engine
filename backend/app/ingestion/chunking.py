from dataclasses import dataclass

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

ENCODING_NAME = "cl100k_base"


@dataclass(frozen=True)
class TextChunk:
    index: int
    content: str
    token_count: int


class ChunkingService:
    def __init__(self) -> None:
        self.encoding = tiktoken.get_encoding(ENCODING_NAME)

    def chunk_text(self, text: str, max_tokens: int = 650, overlap_tokens: int = 80) -> list[TextChunk]:
        """Split at paragraphs, then lines, then words, so no chunk exceeds max_tokens."""
        splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=ENCODING_NAME, chunk_size=max_tokens, chunk_overlap=overlap_tokens
        )
        return [
            TextChunk(index=index, content=content, token_count=len(self.encoding.encode(content)))
            for index, content in enumerate(splitter.split_text(text))
        ]
