from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from rag_pipeline import RAGPipeline
from vector_store import VectorStoreManager
from tool_orchestration import ToolOrchestrator
from evaluation import EvaluationFramework
from config import Config
from langchain.schema import Document

app = FastAPI(title="AI Chatbot with RAG", version="1.0.0")

vector_store_manager = None
rag_pipeline = None
tool_orchestrator = None
evaluator = None

class QueryRequest(BaseModel):
    query: str
    use_tools: bool = False
    evaluate: bool = False

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    metrics: Optional[Dict[str, Any]] = None

class InitializeRequest(BaseModel):
    documents: Optional[List[str]] = None
    document_directory: Optional[str] = None

@app.on_event("startup")
async def startup_event():
    global vector_store_manager, rag_pipeline, tool_orchestrator, evaluator
    
    vector_store_manager = VectorStoreManager(
        embedding_model=Config.EMBEDDING_MODEL,
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP
    )
    
    sample_texts = [
        "Python is a high-level programming language known for its simplicity and readability.",
        "LangChain is a framework for building applications with large language models.",
        "RAG (Retrieval-Augmented Generation) combines retrieval and generation for better answers.",
        "FastAPI is a modern Python web framework for building APIs.",
        "Vector stores enable semantic search using embeddings."
    ]
    vector_store_manager.create_vector_store(texts=sample_texts)
    
    rag_pipeline = RAGPipeline(
        retriever=vector_store_manager.vector_store.as_retriever(
            search_kwargs={"k": Config.TOP_K}
        )
    )
    
    tool_orchestrator = ToolOrchestrator()
    tool_orchestrator.add_tool(
        name="search_knowledge",
        func=lambda q: "\n".join([d.page_content for d in vector_store_manager.similarity_search(q)]),
        description="Search the knowledge base for relevant information"
    )
    
    evaluator = EvaluationFramework()

@app.post("/chat", response_model=QueryResponse)
async def chat(request: QueryRequest):
    try:
        if request.use_tools:
            result = tool_orchestrator.execute(request.query)
            answer = result["output"]
            sources = []
        else:
            result = rag_pipeline.answer(request.query)
            answer = result["answer"]
            sources = result["sources"]
        
        metrics = None
        if request.evaluate:
            retrieved_docs = rag_pipeline.get_retrieved_docs(request.query, k=Config.TOP_K)
            metrics = evaluator.evaluate_response(request.query, answer, retrieved_docs)
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            metrics=metrics
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/initialize")
async def initialize(request: InitializeRequest):
    global vector_store_manager, rag_pipeline
    
    try:
        if request.documents:
            vector_store_manager.create_vector_store(texts=request.documents)
        elif request.document_directory:
            docs = vector_store_manager.load_documents(request.document_directory)
            vector_store_manager.create_vector_store(documents=docs)
        
        rag_pipeline = RAGPipeline(
            retriever=vector_store_manager.vector_store.as_retriever(
                search_kwargs={"k": Config.TOP_K}
            )
        )
        
        return {"status": "success", "message": "Vector store initialized"}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/evaluate/summary")
async def get_evaluation_summary():
    if not evaluator:
        raise HTTPException(status_code=400, detail="Evaluator not initialized")
    return evaluator.get_evaluation_summary()

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)