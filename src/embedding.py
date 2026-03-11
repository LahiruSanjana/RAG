from typing import List,Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np

try:
    from src.data_loder import load_all_documents
except ModuleNotFoundError:
    from data_loder import load_all_documents

class EmbeddingPipline:
    def __init__(self,model_name:str="all-MiniLM-L6-v2",chunk_size:int=500,chunk_overlap:int=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(model_name)
        print(f"Initialized embedding model: {model_name}")

    def chunk_documents(self,documents:List[Any])-> List[str]:
        """
        Split documents into smaller chunks using RecursiveCharacterTextSplitter.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks=splitter.split_documents(documents)
        print(f"Split documents into {len(chunks)} chunks with chunk size {self.chunk_size} and overlap {self.chunk_overlap}")
        return chunks
    
    def embed_chunks(self,chunks:List[Any])->np.ndarray:
        """
        Generate embeddings for the given chunks using the SentenceTransformer model.
        """
        texts= [chunk.page_content for chunk in chunks]
        print(f"Generating embeddings for {len(texts)} chunks")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"Generated embeddings with shape: {embeddings.shape}")
        return embeddings
    
# Example usage
if __name__ == "__main__":
    docs = load_all_documents("data")
    embedding_pipeline = EmbeddingPipline()
    chunks = embedding_pipeline.chunk_documents(docs)
    embeddings = embedding_pipeline.embed_chunks(chunks)
    print(f"Final embeddings shape: {embeddings.shape}")
    print(f"Sample embedding vector (first 5 values): {embeddings[0][:5]}")