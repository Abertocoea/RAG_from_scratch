from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_docling import DoclingLoader 
from langchain_docling.loader import BaseMetaExtractor, MetaExtractor
from docling.chunking import HybridChunker , BaseChunk

# per la hybrid chunk che tiene conto del limite massimo di token (importare il tokenizer)
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, PictureDescriptionApiOptions

from docling_core.types.doc import ImageRefMode 

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DOCS_DIR = BASE_DIR / "docs"
MD_PATH = BASE_DIR / "out_md"

artifact_dir = MD_PATH / "doc_arti"

output_path = MD_PATH / "doc.md"

output_path.parent.mkdir(parents=True, exist_ok=True)

source_path = DOCS_DIR / "attention-is-all-you-need.pdf"  # file path or URL


#opzioni della pipeline per i pdf
pipeline_options=PdfPipelineOptions(
    # artifacts_path=artifacts_path cartella locale per i modelli ml

    do_ocr=False,
    do_table_structure=True,

    do_formula_enrichment= True,

    generate_picture_images=True,
    images_scale=2.0,

    do_picture_description= True,
    enable_remote_services= True,
    allow_external_plugins=True,
    )

pipeline_options.picture_description_options=PictureDescriptionApiOptions(
    url="http://localhost:8080/v1/chat/completions",
    params={"model": "qwen3-vl-4b"} ,
    prompt = "Describe only the visual content of this image. CONTENT: ",
    timeout=180.0 ,
)

#classe peer rendere compatti i metadata, per utilizzare tutti i VectorStore
#da revisionare

class CustomMetaExtractor(MetaExtractor):
    def extract_chunk_meta(self, file_path: str, chunk: BaseChunk) :
        meta = chunk.meta.export_json_dict()
        origin = meta.get("origin") or {}

        pages: set[int] = set()
        for item in meta.get("doc_items") or []:
            for prov in item.get("prov") or []:
                page_no = prov.get("page_no")
                if page_no is not None:
                    pages.add(page_no)

        headings = [str(h) for h in (meta.get("headings") or []) if h is not None]
        sorted_pages = sorted(pages)
        filename = origin.get("filename")
        binary_hash = origin.get("binary_hash")

        return {
            "source": str(file_path),
            "filename": str(filename) if filename is not None else "",
            "headings": " > ".join(headings),
            "pages": ", ".join(str(p) for p in sorted_pages),
            "binary_hash": str(binary_hash) if binary_hash is not None else "",
        }


#instanziamo il converter e creiamo le varie oopzioni per i formati
converter = DocumentConverter(
    allowed_formats=[InputFormat.PDF],
    format_options={
        InputFormat.PDF : PdfFormatOption(pipeline_options=pipeline_options)
        })


EMBED_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
tokenizer= HuggingFaceTokenizer(tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL_ID), max_tokens=8192)

loader = DoclingLoader(
    file_path=source_path,
    converter=converter,
    chunker=HybridChunker(tokenizer=tokenizer),
    meta_extractor=CustomMetaExtractor()
    
)

docs = loader.load()

#ispezione contenuti dei chunk
print(f"Numero di chunk: {len(docs)}")
for i, doc in enumerate(docs):
    print(f"\n--- CHUNK {i} (len={len(doc.page_content)}) ---")
    print(doc.page_content[:500])
    print("METADATA:", doc.metadata)