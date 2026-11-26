
from pathlib import Path
from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_chroma import Chroma

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "chroma_db"

FALLBACK = (
    "I don't have enough information in the provided "
    "company documents to answer that."
)


def answer_question(question, history=None):

    if not DB_DIR.exists():
        raise RuntimeError(
            "Vector database not found. Run ingestion first."
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

    db = Chroma(
        collection_name="company_documents",
        persist_directory=str(DB_DIR),
        embedding_function=embeddings
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0
    )

    # Include recent conversation for follow-up questions
    history = history or []
    history_text = "\n".join(
        f"{item['role']}: {item['content']}"
        for item in history[-6:]
    )

    rewrite_prompt = f"""
    Rewrite the latest question as a standalone question
    using the conversation history.

    If it is already standalone, return it unchanged.
    Do not answer it.

    Conversation:
    {history_text}

    Latest question: {question}

    Standalone question:
    """

    if history_text.strip():
        rewrite_response = llm.invoke(rewrite_prompt)
        standalone_question = extract_text(rewrite_response.content)
    else:
        standalone_question = question

    # Retrieve relevant document chunks
    results = db.similarity_search(
        standalone_question,
        k=4
    )

    if not results:
        return {"answer": FALLBACK, "citations": []}

    context = ""
    citations = []

    for doc in results:
        source = Path(
            doc.metadata.get("source", "Unknown")
        ).name

        context += (
            f"\nSource: {source}\n"
            f"Content: {doc.page_content}\n"
        )

        citation = {
            "source": source,
            "excerpt": doc.page_content[:250]
        }

        if citation not in citations:
            citations.append(citation)

    prompt = f"""
    You are a company knowledge assistant.

    Answer ONLY using the provided company documents.

    Rules:
    1. Never invent company facts or policies.
    2. Do not use outside knowledge.
    3. If the answer is unavailable, respond exactly:
       {FALLBACK}
    4. Give a clear and concise answer.

    DOCUMENT CONTEXT:
    {context}

    USER QUESTION:
    {standalone_question}

    ANSWER:
    """

    response = llm.invoke(prompt)
    answer = extract_text(response.content)

    if FALLBACK.lower() in answer.lower():
        citations = []

    return {
        "answer": answer,
        "citations": citations
    }


def extract_text(content):
    """Convert Gemini response content into plain text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            item["text"]
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
        )

    return str(content)
