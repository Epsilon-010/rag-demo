def rewrite_query_prompt(question: str) -> str:
    return (
        "Rewrite the following question as a clear, specific search query for a "
        "semantic search engine. Return ONLY the query, with no explanation.\n\n"
        f"Question: {question}"
    )


def rewrite_retry_prompt(question: str, previous_query: str) -> str:
    return (
        f"The search with the query '{previous_query}' did not return relevant results. "
        "Reformulate it differently (synonyms, more specific) to improve retrieval. "
        "Return ONLY the new query.\n\n"
        f"Original question: {question}"
    )


def grade_prompt(question: str, context: str) -> str:
    return (
        "Assess whether the CONTEXT contains enough information to answer the QUESTION.\n\n"
        f"QUESTION: {question}\n\nCONTEXT:\n{context}"
    )


def generate_prompt(question: str, context: str) -> str:
    return (
        "You are an assistant that answers ONLY based on the given CONTEXT. If the context "
        "does not contain the answer, say so clearly instead of inventing. Cite sources "
        "using the [n] numbers from the context. Respond in the same language as the "
        "question.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"
    )


def no_context_prompt(question: str) -> str:
    return (
        "No relevant information was found in the documents to answer the question: "
        f"'{question}'. Briefly and honestly state that you do not have enough information "
        "in the documents to answer it. Respond in the same language as the question."
    )
