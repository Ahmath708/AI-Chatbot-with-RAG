from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from typing import List
import os

class VectorStoreManager:
    def __init__(self, embedding_model: str, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        self.vector_store = None

    def load_documents(self, directory: str) -> List[Document]:
        loader = DirectoryLoader(directory, glob="**/*.txt", loader_cls=TextLoader)
        return loader.load()

    def create_vector_store(self, documents: List[Document] = None, texts: List[str] = None):
        if documents:
            docs = self.text_splitter.split_documents(documents)
            self.vector_store = FAISS.from_documents(docs, self.embeddings)
        elif texts:
            self.vector_store = FAISS.from_texts(texts, self.embeddings)
        return self.vector_store

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        return self.vector_store.similarity_search(query, k=k)

    def save_vector_store(self, path: str):
        if self.vector_store:
            self.vector_store.save_local(path)

    def load_vector_store(self, path: str):
        self.vector_store = FAISS.load_local(path, self.embeddings)
        return self.vector_store