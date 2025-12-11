"""
Nodes:
- intent_node: classify query into sql/vector/hybrid/chat
- sql_node: generate SQL + execute DB query
- vector_node: run semantic search via LangChain FAISS
- hybrid_node: run both SQL + vector search
- chat_node: general conversational fallback
- answer_node: synthesize final human-readable answer and update memory
"""

from langgraphagenticai.LLMS.hf_llm import llm_chat, trim_history
from langgraphagenticai.tools.tool import run_sql, vector_search


def intent_node(state):
    """
    Classifies the user's intent into one of:
    - "sql"
    - "vector"
    - "hybrid"
    - "chat"

    This node does NOT execute tools; it only decides which path to take.
    """
    state["history"] = trim_history(state["history"])
    query = state["user_query"]

    prompt = f"""
You are an intent classifier for a logistics assistant.

Classify the user's query into exactly ONE of these intents:
- sql      : if the user wants raw shipment data, counts, filters, etc.
- vector   : if the user asks about policies, SOPs, documentation, or FAQs.
- hybrid   : if the user asks "why" or needs both data + policy context.
- chat     : if it is greeting,small talk or general conversation.

check if the user query is specific enough to identify the intent


NOTE: If it's vague , ask more details .

Conversation history:
{state['history']}

User query:
{query}

Return ONLY one word: sql, vector, hybrid, or chat.
"""

    intent = llm_chat(state["history"], prompt).strip().lower()
    # Normalize intent just in case
    if intent not in {"sql", "vector", "hybrid", "chat"}:
        intent = "chat"

    state["intent"] = intent
    return state



def sql_node(state):
    """
    Generates a SQL SELECT query from the user question,
    and executes it against shipments.db.
    """
    state["history"] = trim_history(state["history"])
    question = state["user_query"]

    prompt = f"""
You are a SQL query generator for a SQLite database of shipments.

The ONLY table is: shipments

Columns:
- id (INTEGER)
- tracking_number (TEXT)
- origin (TEXT)
- destination (TEXT)
- customer_name (TEXT)
- status (TEXT)
- shipped_at (TEXT, ISO date string)
- delivered_at (TEXT, ISO date string or NULL)

Write a single SQL SELECT statement that answers the user's question.
Do NOT use JOINs. Do NOT modify data (no INSERT/UPDATE/DELETE).
Return ONLY the SQL query, nothing else.

User question:
{question}
"""

    sql = llm_chat(state["history"], prompt).strip()
    state["sql"] = sql
    state["sql_result"] = run_sql(sql)
    return state


def vector_node(state):
    """
    Performs semantic search over documentation (policies, SOPs, FAQs)
    using LangChain FAISS retriever.

    Stores a list of top-k strings in state["vector_result"].
    """
    state["history"] = trim_history(state["history"])
    query = state["user_query"]

    docs = vector_search(query)
    state["vector_result"] = docs
    return state



def hybrid_node(state):
    """
    Runs BOTH SQL + vector search.

    Use this when the question likely needs:
    - shipment data (SQL)
    - plus explanation from documentation (vector)
    """
    # First do SQL
    state = sql_node(state)

    # Then vector search
    docs = vector_search(state["user_query"])
    state["vector_result"] = docs

    return state


def chat_node(state):
    """
    Handles generic conversational queries that are not about
    shipments data or policies directly (e.g., "hi", "how are you").
    """
    state["history"] = trim_history(state["history"])

    answer = llm_chat(state["history"], state["user_query"])
    state["answer"] = answer

    # Update memory for this turn
    state["history"].append({"role": "user", "content": state["user_query"]})
    state["history"].append({"role": "assistant", "content": answer})
    state["history"] = trim_history(state["history"])

    return state




def answer_node(state):
    """
    Final node in the graph.

    Takes whatever results are available (SQL + vector),
    and asks the LLM to write a clear, concise, truthful answer.
    Updates the conversation history as well.
    """
    state["history"] = trim_history(state["history"])

    prompt = f"""
You are a logistics assistant.

Conversation history:
{state['history']}

User query:
{state['user_query']}

SQL result (if any):
{state.get('sql_result')}

Vector result (if any - list of documents):
{state.get('vector_result')}

Task:
- Answer the user's question using ONLY the information above.
- If SQL results exist, prioritize them for factual shipment details.
- If vector docs exist, use them to explain policies or reasons.
- If nothing is available, say you don't have data instead of guessing.
- Be concise and professional.

Write the final answer for the user now.
"""

    answer = llm_chat(state["history"], prompt)

    # Update memory with this exchange
    state["history"].append({"role": "user", "content": state["user_query"]})
    state["history"].append({"role": "assistant", "content": answer})
    state["history"] = trim_history(state["history"])

    state["answer"] = answer
    return state
