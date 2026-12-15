from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document


from pathlib import Path

def load_documents(docs_path):
    """caricamento dei documenti"""

    documents=[]
    # Cerchiamo tutti i file .txt nella cartella (usa .rglob("*.txt") (recursive) per includere anche sottocartelle)
    for file_path in docs_path.glob("*.txt") :
        #creiamo i documenti uno per uno
        # il doocumentoo e' una classe di langchain
        # si instanzia coon i due attributi foondamentali
        doc = Document( page_content=file_path.read_text(encoding="utf-8") , #testo principale
                        metadata={"source": str(file_path)} #dizionario in cui salviamo uqalsiasi metadato ( oottimo per fare ricerche testuali)
                       )
        #NOTA che langchain non integra la lettura della cartella e del testo, lo lascia fare a noi utilizzando librerie native python
        documents.append(doc) 


    #leggiamo i primi due documenti per vedere se carica correttameente
    for i, doc in enumerate(documents[:2]):  # Show first 2 documents
        print(f"\nDocument {i+1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")

    return documents

def split_documents (documents, chunk_size=800, chunk_overlap=0):
    """splitta i documenti in chunk piu piccoli coon sovrapposizioone"""

    print("abbi pazienza, splitto i documenti...")

    #instanziamo il piu semplice splitter
    text_splitters= CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    #costruiamo i pezzetti
    #utilizzando il metodo che esegue lo split di tutti i doocumenti (conserva i metadati)
    chunks= text_splitters.split_documents(documents)

    if chunks:
    
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(chunk.page_content)
            print("-" * 50)
        
        if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks")

    #i chunks sono salvati in una lista piatta
    return chunks

def create_vector_store(chunks, persist_directory):
    """Creiamo il veector store con l'embedding e lo salviamo su disco"""
    print("abbi pazienza, carico l'embedding models e creoo il vector database")

    embedding_model=OpenAIEmbeddings(
        base_url="http://localhost:8080/v1",
        model="embedding-gemma",
        api_key="not-needed"
        )


    #crea il db occhio, perche' se non specificato l'id ogni volta che questa funzione vienee richiamata duplica i chunk gia' eesistenti
    vector_store=Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        #hnsw e' la coofnigurazione del motore di ricerca va impostato sui metadati della collection
        collection_metadata={"hnsw:space": "cosine"} 
        )
    print(f"Vector store created and saved to {persist_directory}")

    return vector_store


def main ():
    BASE_DIR = Path(__file__).resolve().parent
    DOCS_DIR = BASE_DIR / "docs"
    PERSIST_DIR = BASE_DIR / "db/chroma_db"

    #1:load the files
    documents = load_documents(DOCS_DIR)

    #2 chunking the files
    chunks = split_documents(documents)

    #3: Create vector store

    vectore_store = create_vector_store(
        chunks=chunks,
        persist_directory=PERSIST_DIR
        )
    
    return vectore_store
if __name__=="__main__":
    main()