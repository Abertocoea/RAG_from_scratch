from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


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
        "k" : 3 , 
        "score_threshold": 0.3 
        }
)

system = "You are a helpful assistant."
system_rewriter = (
    "You are an expert rewriter assistant. Given the chat history and the latest user question, "
    "reformulate the question so it can be understood without the chat history. "
    "Do NOT answer the question, just rewrite it if needed or return it as is."
)

human = """Based on the following documents, please answer this question: {query}

Documents:
{docs}

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
"""

human_rewriter = "Rewrite this question to be standalone for search: {query}"

prompt = ChatPromptTemplate.from_messages([
    ("system", system),
    MessagesPlaceholder("chat_history"),
    ("human", human)
])

prompt_re = ChatPromptTemplate.from_messages([
    ("system", system_rewriter),
    MessagesPlaceholder("chat_history"),
    ("human", human_rewriter)  
])

chat_history = []

#funzione helper per formattare i chunk in moodo che legga meglio llm
# anche perche' il retrival restituisce una lista di documenti

def format_docs(docs):
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def ask(query):

    #riscrive la query solo se esiste gia' lo storico
    if chat_history:
        chain_re = prompt_re | chat_model
        query_re = chain_re.invoke({
                                    "query": query,
                                    "chat_history": chat_history
                                    })
        search_query = query_re.content

    else :

        search_query = query

    #test
    print(f"query riscritta:{search_query}")
    
    #retrieve
    relevant_docs = retriever.invoke(search_query)
    formatted_docs = format_docs(relevant_docs)

    #answer 
    chain = prompt | chat_model
    answer = chain.invoke({
        "query": search_query,
        "chat_history": chat_history,
        "docs": formatted_docs
        })

    #fill the history
    #nota che nono stiamoo passando anche i doocs, sareebbe uno spreco di memooria
    #d'altronde la risposta alla domanda contiene gia' in parte il contenuto dei documenti

    chat_history.append(HumanMessage(content=query))
    chat_history.append(answer)  # 'answer' è già un AIMessage

    return answer.content




        



def start_chat():
    print("start your chat. Type 'quit' or 'exit' to exit \n")
    while True:
        user=input("Your question: ")

        if user.lower() in ("quit","exit") :

            break
        
        asked = ask(user)
        print(asked)
if __name__ == "__main__" :

    start_chat()