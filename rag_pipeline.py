from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain.schema import BaseRetriever
from typing import List, Dict, Any
from config import Config

class RAGPipeline:
    def __init__(self, retriever: BaseRetriever, model: str = None, temperature: float = None):
        self.llm = ChatOpenAI(
            model=model or Config.LLM_MODEL,
            temperature=temperature or Config.TEMPERATURE,
            max_tokens=Config.MAX_TOKENS
        )
        self.retriever = retriever

    def create_prompt_template(self) -> PromptTemplate:
        template = """You are a helpful AI assistant. Use the following context to answer the user's question.
If you don't know the answer based on the context, say so clearly.

Context:
{context}

Question: {question}

Answer: """
        return PromptTemplate(template=template, input_variables=["context", "question"])

    def create_qa_chain(self) -> RetrievalQA:
        prompt = self.create_prompt_template()
        return RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            prompt=prompt,
            return_source_documents=True
        )

    def answer(self, query: str) -> Dict[str, Any]:
        qa_chain = self.create_qa_chain()
        result = qa_chain.invoke({"query": query})
        return {
            "answer": result["result"],
            "sources": [doc.page_content for doc in result.get("source_documents", [])]
        }

    def get_retrieved_docs(self, query: str, k: int = 4) -> List[str]:
        docs = self.retriever.get_relevant_documents(query)
        return [doc.page_content for doc in docs[:k]]