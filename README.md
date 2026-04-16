# AI Chatbot with RAG

An intelligent chatbot built using Retrieval-Augmented Generation (RAG) with LangChain and FastAPI.

## Project Structure

```
.
├── config.py              # Configuration settings
├── main.py                # FastAPI application
├── rag_pipeline.py        # RAG pipeline implementation
├── vector_store.py        # Vector store management
├── tool_orchestration.py # Tool orchestration for agents
├── evaluation.py          # Evaluation framework
├── requirements.txt       # Dependencies
├── data/
│   └── knowledge_base.txt # Sample knowledge base
└── README.md
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create `.env` file:
```
OPENAI_API_KEY=your-api-key-here
```

3. Run the server:
```bash
python main.py
```

## API Endpoints

- `POST /chat` - Chat with the bot
- `POST /initialize` - Initialize with custom documents
- `GET /evaluate/summary` - Get evaluation metrics
- `GET /health` - Health check

## Example Usage

```python
import requests

response = requests.post("http://localhost:8000/chat", json={
    "query": "What is RAG?",
    "use_tools": False,
    "evaluate": True
})
print(response.json())
```