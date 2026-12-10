from dataclasses import dataclass
import os

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .settings import MODEL_ROOT, RagSettings, load_settings


@dataclass(frozen=True)
class Evidence:
    id: str
    text: str
    start: int
    score: float

    def context(self):
        return f"[{self.id}] {self.text}"


def split_documents(text, settings):
    if not text.strip():
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    paragraphs = []
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.strip():
            paragraphs.append(Document(page_content=line, metadata={"source_start": offset}))
        offset += len(line)
    return splitter.split_documents(paragraphs)


class Search:
    def __init__(self, settings: RagSettings | None = None):
        self.settings = settings or load_settings()[1]
        self.encoder = None
        self.documents = None

    def encode(self, values):
        import torch

        with torch.inference_mode():
            tokens = self.tokenizer(values, padding=True, truncation=True,
                                    max_length=self.settings.encoder_max_tokens, return_tensors="pt")
            hidden = self.encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return torch.nn.functional.normalize(pooled, dim=1)

    def search(self, documents, query):
        if not documents.strip():
            return []
        if self.encoder is None:
            os.environ.setdefault("USE_TF", "0")
            from transformers import AutoModel, AutoTokenizer

            path = MODEL_ROOT / "e5"
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.encoder = AutoModel.from_pretrained(path, local_files_only=True).eval()
        if documents != self.documents:
            import torch

            self.passages = split_documents(documents, self.settings)[:40]
            inputs = ["passage: " + chunk.page_content for chunk in self.passages]
            self.vectors = torch.cat([self.encode(inputs[i:i+8]) for i in range(0, len(inputs), 8)])
            self.documents = documents
        scores = self.vectors @ self.encode(["query: " + query])[0]
        results = []
        for index in scores.argsort(descending=True)[:self.settings.top_k].tolist():
            score = float(scores[index])
            if self.settings.min_score is None or score >= self.settings.min_score:
                chunk = self.passages[index]
                start = chunk.metadata["source_start"] + chunk.metadata["start_index"]
                results.append(Evidence(f"D{index + 1:03d}", chunk.page_content, start, score))
        return results

    def retrieve(self, documents, query):
        return [item.context() for item in self.search(documents, query)]
