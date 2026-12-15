from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PERSIST_DIR = BASE_DIR / "db/chroma_db"

embedding_model=OpenAIEmbeddings(
        base_url="http://localhost:8080/v1",
        model="qwen-embedding-0.6-Q8",
        api_key="not-needed",
        check_embedding_ctx_length=False # parametro per far fittare embedding non proprietari di openai
        )

chat_model=ChatOpenAI(
        base_url="http://localhost:8080/v1",
        model="LFM3-1.7B-Q8_0",
        api_key="not-needed",
)


vector_store=Chroma(
        embedding_function=embedding_model,
        persist_directory=PERSIST_DIR
        )

retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k" : 5 , 
        "score_threshold": 0.3 
        }
)

#funzione helper per formattare i chunk in moodo che legga meglio llm
# anche perche' il retrival restituisce una lista di documenti

def format_docs(docs):
    return "\n\n---\n\n".join(doc.page_content for doc in docs)



system = "You are a helpful assistant."

human = """Based on the following documents, please answer this question: {query}

Documents:
{docs}

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
"""

#rendiamo anche il prompt runnable
prompt = ChatPromptTemplate.from_messages(
    [("system", system), ("human", human)])

#prima di tutto bisonga passaree la query sia al retrival che al llm
"""chain= (
    {"docs": retriever | format_docs,  # Ramo 1: passa la query al retriever, poi formatta i doc in stringa
     "query": RunnablePassthrough()    # Ramo 2: lascia passare la query originale invariata
        }
     | prompt
     | chat_model   
)"""

query = "In what year did Tesla begin production of the Roadster?"

relevant_docs=retriever.invoke(query)
formatted_docs=format_docs(relevant_docs)

chain= prompt|chat_model

answers = chain.invoke({"query": query,
                        "docs": formatted_docs}).content

print(f"query from user: {query}")
print(f"answer:\n {answers}")

