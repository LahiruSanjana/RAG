import os
from dotenv import load_dotenv

try:
    from src.data_loder import load_all_documents
    from src.vectorstore import FaissVectorStore
except ModuleNotFoundError:
    from data_loder import load_all_documents
    from vectorstore import FaissVectorStore
from langchain_groq import ChatGroq

load_dotenv()

class RAGSearch:
    def __init__(self,persist_dir:str="faiss_store",embedding_model:str="all-MiniLM-L6-v2",llm_model:str="llama-3.1-8b-instant"):
        self.vectorstore=FaissVectorStore(persist_dir,embedding_model)
        faiss_path=os.path.join(persist_dir,"faiss.index")
        meta_path=os.path.join(persist_dir,"metadata.pkl")
        if not(os.path.exists(faiss_path) and os.path.exists(meta_path)):
            print(f"Vector store not found in {persist_dir}. Building new vector store.")
            docs =load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()
        groq_api_key=os.getenv("GROQ_API_KEY")
        self.llm=ChatGroq(model=llm_model,api_key=groq_api_key)
        print(f"Initialized RAGSearch with embedding model: {embedding_model} and LLM model: {llm_model}")

    def search_and_summarize(self,query:str,top_k:int=5)->str:
        results=self.vectorstore.query(query,top_k=top_k)
        texts=[r["metadata"].get("text","") for r in results if r["metadata"]]
        context = "\n\n".join(texts)
        if not context:
            return "No relevant information found in the documents."
        prompt = f"""Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"""
        response=self.llm.invoke(prompt)
        return response.content
    

if __name__ == "__main__":
    rag_search=RAGSearch()
    query="What is the software?"
    summary=rag_search.search_and_summarize(query,top_k=3)
    print(f"Query: {query}\nSummary: {summary}")