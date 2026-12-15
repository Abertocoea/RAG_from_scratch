from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
PERSIST_DIR = BASE_DIR / "db/chroma_db"

embedding_model=OpenAIEmbeddings(
        base_url="http://localhost:8080/v1",
        model="qwen-embedding-0.6-Q8",
        api_key="not-needed",
        check_embedding_ctx_length=False # parametro per far fittare embedding non proprietari di openai
        )

#carichiamo il db (embedding_function e non eembedding)

vector_store=Chroma(
        embedding_function=embedding_model,
        persist_directory=PERSIST_DIR
        )


# Search for relevant documents
query = "In what year did Tesla begin production of the Roadster?"

#trasformiamo il db in un oggetto runnable di langchain il retriever
#permette di integrare meglio il retriever con altri agenti

retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k" : 5 ,  #toornano al massimo  i top 5 documenti con cosine similarity piu alta,
        "score_threshold": 0.3 
        }
    #si possono inserire filtri o usare altre metriche per la ricerca come quello mmr
)

relevant_quote=retriever.invoke(query)

print(f"query from user: {query}")
print("relevant documents: \n")

for doc in relevant_quote:

    print(f"{doc.page_content}\n")