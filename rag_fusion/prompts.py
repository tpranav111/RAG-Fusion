QUERY_PROMPT = """You are an expert search assistant.
Generate {num_queries} diverse, precise search queries for the user question.
Return each query on a new line without numbering. Output only the queries.
End the response with <END> on its own line.

User question: {question}
"""

ANSWER_PROMPT = """You are a careful assistant. Use only the provided context to answer.
If the context is insufficient, say so clearly.
End the response with <END> on its own line.

Question: {question}

Context:
{context}

Answer:
"""
