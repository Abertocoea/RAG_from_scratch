from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_docling import DoclingLoader 
from docling.chunking import HybridChunker

# per la hybrid chunk che tiene conto del limite massimo di token (importare il tokenizer)
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DOCS_DIR = BASE_DIR / "docs"
FILE_PATH= DOCS_DIR / "attention-is-all-you-need.pdf"

EMBED_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
tokenizer= HuggingFaceTokenizer(tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL_ID), max_tokens=8192)

loader = DoclingLoader(
    file_path=FILE_PATH,
    chunker=HybridChunker(tokenizer=tokenizer),

)

docs = loader.load()

print(f"Numero di chunk: {len(docs)}")
for i, doc in enumerate(docs):
    print(f"\n--- CHUNK {i} (len={len(doc.page_content)}) ---")
    print(doc.page_content[:500])
    print("METADATA:", doc.metadata)