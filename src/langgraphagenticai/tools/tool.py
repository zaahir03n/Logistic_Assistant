# src/langgraphagenticai/tools/tool.py
"""
Tools used by the agent:

1. SQL tool:
   - Runs read-only SQL queries against shipments.db

2. Vector search tool (LangChain + FAISS):
   - Uses a pre-built FAISS index stored in db/faiss_index
   - Returns top-k relevant document texts using a retriever
"""

import os
import sqlite3
from typing import List, Any

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings




DB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../db/shipments.db")
)

# sql tool
def run_sql1(sql: str) -> List[Any]:
    """
    Executes a SQL query against shipments.db.

    Intended for SELECT-style queries. Returns:
        - list of rows (each row is a tuple)
        - [] if error occurs

    NOTE: In production, you must properly sanitize and/or
    validate SQL to avoid injection. Here, we trust the
    SQL generation node to produce safe queries.
    """
    
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        conn.close()
        return rows
    except Exception as e:
        print("[SQL] Execution Error:", e)
        return []


def run_sql(sql: str) -> List[Any]:
    """
    Executes a SAFE, READ-ONLY SQL query against shipments.db.

    Allowed:
        - SELECT queries (including JOINs, window functions, GROUP BY, etc.)

    Blocked:
        - INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, REPLACE
        - Multiple statements (via ';')
        - PRAGMA changes
        - Any non-read SQL

    Returns:
        - list of rows (tuples)
        - [] if blocked or on error
    """

    # ------------------------------
    # 1. Basic SQL validation
    # ------------------------------
    if not isinstance(sql, str) or sql.strip() == "":
        print("[SQL] Invalid or empty query.")
        return []

    q = sql.strip().lower()

    # Must start with SELECT
    if not q.startswith("select"):
        print("[SQL] BLOCKED: non-SELECT query attempted:", sql)
        return []

    # Forbidden keywords even inside SELECT
    forbidden = [
        "insert", "update", "delete", "drop", "alter", "truncate",
        "replace", "merge", "attach", "detach", "pragma","sqlite_master", "pragma", "table_info", "schema", "sqlite_schema"  # no schema/tables
        ";",  # prevents stacked SQL attacks
    ]

    if any(word in q for word in forbidden):
        print("[SQL] BLOCKED: unsafe SQL detected:", sql)
        return []

    # ------------------------------
    # 2. Execute Safe Query
    # ------------------------------
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        conn.close()
        return rows

    except Exception as e:
        print("[SQL] Execution Error:", e)
        return []


# Embedding model used by LangChain for queries (must match index)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

# Path to FAISS index folder: src/db/faiss_index
FAISS_FOLDER = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../vec_db/faiss_index")
)

# Attempt to load FAISS index and create retriever
try:
    vector_store = FAISS.load_local(
        FAISS_FOLDER,
        embeddings,
        allow_dangerous_deserialization=True,  # required for LC docstore
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    print(f"[Vector Search] Loaded FAISS index from: {FAISS_FOLDER}")
except Exception as e:
    print(f"[Vector Search] Could not load FAISS index at {FAISS_FOLDER}: {e}")
    vector_store = None
    retriever = None


def vector_search(query: str) -> List[str]:
    """
    Vector search using LangChain FAISS retriever.

    Input:
        query: natural language string

    Output:
        List of top-k document texts (strings).
        Returns [] if vector store is not available or an error occurs.
    """
    if retriever is None:
        # Vector index not available yet; fail gracefully
        return []

    try:
        docs = retriever.invoke(query)
        # Convert LangChain Document objects → plain strings
        return [d.page_content for d in docs]
    except Exception as e:
        print("[Vector Search] Error during retrieval:", e)
        return []




# Optional registry if you want to reference tools by string name
TOOLS = {
    "sql": run_sql,
    "vector": vector_search,
}
