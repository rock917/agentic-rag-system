"""
chunker.py
Splits long documents into smaller chunks for embedding.
Uses RecursiveCharacterTextSplitter which respects natural boundaries
(paragraphs > sentences > words) so chunks stay semantically meaningful.
"""

from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter


class TextChunker:
    """Splits documents into overlapping chunks while preserving metadata."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            # Order matters: try paragraph breaks first, then sentences, then words
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """
        Take loaded documents and split into chunks.
        Each chunk keeps its source + metadata for citations.
        """
        all_chunks = []

        for doc in documents:
            text_chunks = self.splitter.split_text(doc["content"])

            for chunk_idx, chunk_text in enumerate(text_chunks):
                all_chunks.append({
                    "content": chunk_text,
                    "source": doc["source"],
                    "metadata": {
                        **doc["metadata"],          # Preserve original metadata
                        "chunk_id": chunk_idx,      # Position within document
                    }
                })

        print(f"✂️  Created {len(all_chunks)} chunks from {len(documents)} documents\n")
        return all_chunks


# Quick test
if __name__ == "__main__":
    sample_docs = [{
        "content": "This is a test document. " * 100,
        "source": "test.txt",
        "metadata": {"file_type": "txt"}
    }]
    chunker = TextChunker(chunk_size=200, chunk_overlap=50)
    chunks = chunker.chunk_documents(sample_docs)
    print(f"First chunk preview: {chunks[0]['content'][:100]}...")
