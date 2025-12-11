from langgraphagenticai.graph.graph import ASSISTANT_GRAPH

if __name__ == "__main__":
    history = []

    while True:
        q = input("\nYou: ")
        if q.lower() in {"exit", "quit"}:
            break

        initial_state = {
            "user_query": q,
            "history": history,
            "intent": None,
            "sql": None,
            "sql_result": None,
            "vector_result": None,
            "answer": None,
        }

        final_state = ASSISTANT_GRAPH.invoke(initial_state)
        answer = final_state["answer"]
        history = final_state["history"]

        print(f"\nAssistant: {answer}")
