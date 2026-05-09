"""
document_loader.py
Loads documents from multiple formats: PDF, TXT, CSV.
Returns a list of dicts: [{"content": str, "source": str, "metadata": dict}, ...]
"""

from pathlib import Path
from typing import List, Dict
import pandas as pd
from pypdf import PdfReader


class DocumentLoader:
    """Loads documents from a directory and extracts their text content."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv"}

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)

    def load_all(self) -> List[Dict]:
        """Load every supported document in the data directory."""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        documents = []
        files = [f for f in self.data_dir.iterdir()
                 if f.is_file() and f.suffix.lower() in self.SUPPORTED_EXTENSIONS]

        if not files:
            print(f"⚠️  No supported documents found in {self.data_dir}")
            return documents

        print(f"📂 Found {len(files)} document(s) to load...")

        for file_path in files:
            try:
                ext = file_path.suffix.lower()
                if ext == ".pdf":
                    docs = self._load_pdf(file_path)
                elif ext == ".txt":
                    docs = self._load_txt(file_path)
                elif ext == ".csv":
                    docs = self._load_csv(file_path)
                else:
                    continue

                documents.extend(docs)
                print(f"  ✅ Loaded: {file_path.name} ({len(docs)} sections)")
            except Exception as e:
                print(f"  ❌ Failed to load {file_path.name}: {e}")

        print(f"📚 Total sections loaded: {len(documents)}\n")
        return documents

    def _load_pdf(self, path: Path) -> List[Dict]:
        """Extract text from PDF, one entry per page (preserves page numbers for citations)."""
        reader = PdfReader(str(path))
        docs = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()
            if text:  # Skip blank pages
                docs.append({
                    "content": text,
                    "source": path.name,
                    "metadata": {"file_type": "pdf", "page": page_num}
                })
        return docs

    def _load_txt(self, path: Path) -> List[Dict]:
        """Load entire TXT file as one document."""
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()
        if not text:
            return []
        return [{
            "content": text,
            "source": path.name,
            "metadata": {"file_type": "txt"}
        }]

    def _load_csv(self, path: Path) -> List[Dict]:
        """Convert each CSV row into a readable text document."""
        df = pd.read_csv(path)
        docs = []
        for idx, row in df.iterrows():
            # Convert row to "Column1: value1 | Column2: value2" format
            text = " | ".join([f"{col}: {val}" for col, val in row.items()
                               if pd.notna(val)])
            if text:
                docs.append({
                    "content": text,
                    "source": path.name,
                    "metadata": {"file_type": "csv", "row": int(idx)}
                })
        return docs


# Quick test when run directly
if __name__ == "__main__":
    from config import DATA_DIR
    loader = DocumentLoader(DATA_DIR)
    docs = loader.load_all()
    if docs:
        print("Sample document:")
        print(f"  Source: {docs[0]['source']}")
        print(f"  Preview: {docs[0]['content'][:200]}...")
