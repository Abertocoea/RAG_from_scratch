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
    enable_remote_services= True
    )

pipeline_options.picture_description_options=PictureDescriptionApiOptions(
    url="http://localhost:8080/v1/chat/completions",
    params={"model": "qwen3-vl-4b"} ,
    prompt = "Describe only the visual content of this image. CONTENT: "
)

#instanziamo il converter e creiamo le varie oopzioni per i formati
converter = DocumentConverter(
    allowed_formats=[InputFormat.PDF],
    format_options={
        InputFormat.PDF : PdfFormatOption(pipeline_options=pipeline_options)
        })
doc=converter.convert(source_path).document

#salva il file convertito docling in markdown su disco (export_to_markdown per averlo in memoria)
#salviamo le immagini e mettiamo le reference in markdown
doc.save_as_markdown(
    output_path, 
    artifacts_dir=artifact_dir, 
    image_mode=ImageRefMode.REFERENCED 
    )
#output_path.write_text(doc.export_to_markdown(),encoding="utf-8")





