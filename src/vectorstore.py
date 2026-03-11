import os
import faiss
import numpy as np
import pickle
from typing import List,Any
from sentence_transformers import SentenceTransformer

try:
    from src.embedding import EmbeddingPipline
except ModuleNotFoundError:
    from embedding import EmbeddingPipline

class FaissVectorStore:
    def __init__(self,persist_dir:str="faiss_store",embedding_model:str="all-MiniLM-L6-v2",chunk_size:int=500,chunk_overlap:int=200):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir,exist_ok=True)
        self.index=None
        self.metadata=[]
        self.embedding_model=embedding_model
        self.model=SentenceTransformer(embedding_model)
        self.chunk_size=chunk_size
        self.chunk_overlap=chunk_overlap
        print(f"Initialized FaissVectorStore with embedding model: {embedding_model}, chunk size: {chunk_size}, chunk overlap: {chunk_overlap}")

    def build_from_documents(self,documents:List[Any]):
        print(f"[INFO] Building vector store from {len(documents)} documents")
        emb_pip=EmbeddingPipline(model_name=self.embedding_model,chunk_size=self.chunk_size,chunk_overlap=self.chunk_overlap)
        chunks=emb_pip.chunk_documents(documents)
        embeddings=emb_pip.embed_chunks(chunks)
        metadata=[{"text":chunk.page_content}for chunk in chunks]
        self.add_embeddings(np.array(embeddings).astype('float32'),metadata)
        self.save()
        print(f"[INFO] Vector store built and saved to {self.persist_dir}")

    def add_embeddings(self,embeddings:np.ndarray,metadata:List[Any]=None):
        dim=embeddings.shape[1]
        if self.index is None:
            self.index=faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        if metadata:
            self.metadata.extend(metadata)
        print(f"Added {embeddings.shape[0]} embeddings to the index. Total embeddings: {self.index.ntotal}")

    def save(self):
        faiss_path=os.path.join(self.persist_dir,"faiss.index")
        meta_path=os.path.join(self.persist_dir,"metadata.pkl")
        faiss.write_index(self.index,faiss_path)
        with open(meta_path,"wb") as f:
            pickle.dump(self.metadata,f)
        print(f"Saved Faiss index to {faiss_path} and metadata to {meta_path}")
    
    def load(self):
        faiss_path=os.path.join(self.persist_dir,"faiss.index")
        meta_path=os.path.join(self.persist_dir,"metadata.pkl")
        self.index=faiss.read_index(faiss_path)
        with open(meta_path,"rb") as f:
            self.metadata=pickle.load(f)
        print(f"Loaded Faiss index from {faiss_path} and metadata from {meta_path}")

    def search(self,query_embedding:np.ndarray,top_k:int=5):
        D,I = self.index.search(query_embedding,top_k)
        results=[]
        for idx, dist in zip(I[0],D[0]):
            meta =self.metadata[idx] if idx < len(self.metadata) else {"text": "Unknown"}
            results.append({"metadata":meta,"distance":dist})
        return results
    
    def query(self,query:str,top_k:int=5):
        query_embedding=self.model.encode([query],show_progress_bar=False).astype('float32')
        return self.search(query_embedding,top_k)
    

if __name__ == "__main__":
        try:
            from src.data_loder import load_all_documents
        except ModuleNotFoundError:
            from data_loder import load_all_documents

        docs =load_all_documents("data")
        store = FaissVectorStore("faiss_store")
        store.build_from_documents(docs)
        store.load()
        print(store.query("What is the type of the machine learning?",top_k=3))
 

