# File: api/server.py

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Literal
import uvicorn

from langgraphagenticai.graph.graph import ASSISTANT_GRAPH
from langgraphagenticai.state.agent_state import AgentState

app = FastAPI(
    title="Logistics Assistant API",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS configuration for local dev / frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Schema for one chat message (OpenAI-compatible)
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str

# Input schema for /query endpoint
class QueryInput(BaseModel):
    user_query: str
    history: List[ChatMessage] = []

@app.post("/query")
async def query_endpoint(payload: QueryInput):
    """
    Executes the LangGraph workflow using the user query and history.
    Returns the final answer, SQL details, vector results, and chat history.
    """
    # Convert input into the expected agent state
    state: AgentState = {
        "user_query": payload.user_query,
        "history": [msg.model_dump() for msg in payload.history],
        "intent": None,
        "sql": None,
        "sql_result": None,
        "vector_result": None,
        "answer": None
    }

    # Run the graph
    result = ASSISTANT_GRAPH.invoke(state)

    return {
        "answer": result.get("answer") or result.get("final_answer") or "No answer generated.",
        "intent": result.get("intent"),
        "sql": result.get("sql"),
        "sql_result": result.get("sql_result"),
        "vector_result": result.get("vector_result"),
        "history": result.get("history")
    }

# Optional: Run locally
if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
    