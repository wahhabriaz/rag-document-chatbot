"""
core/rag/pipeline.py

RAG orchestration pipeline.

This is the central piece of the application. It wires together:
  - A retriever (finds relevant document chunks)
  - A prompt template (instructs the LLM how to use the context)
  - An LLM (generates the answer)

The RAGPipeline class exposes a single .query() method that accepts a
question and returns both the generated answer and the source chunks that
were used to produce it.

The pipeline itself has no knowledge of which LLM or embedding provider
is active — that is resolved upstream by the factory functions.
"""

from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import VectorStoreRetriever

from core.retrieval.retriever import format_docs
from utils.helpers import logger

# ── Prompt Template ───────────────────────────────────────────────────────────
# The system prompt is deliberately strict:
#   - Answer only from the provided context
#   - Acknowledge when the answer is not in the documents
#   - Never fabricate or infer beyond what is explicitly stated
#
# This is the most important lever for reducing hallucinations in a RAG system.

_SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly \
based on the provided document context.

Rules you must follow:
1. Answer ONLY using information found in the context below.
2. If the context does not contain enough information to answer the question, \
say clearly: "I couldn't find a specific answer to that in the uploaded documents."
3. Do not make up facts, infer beyond the context, or use outside knowledge.
4. When possible, indicate which source your answer comes from.
5. Keep your answer concise and well-structured.

Context:
{context}"""

_HUMAN_PROMPT = "{question}"

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM_PROMPT),
        ("human", _HUMAN_PROMPT),
    ]
)


# ── Response dataclass ────────────────────────────────────────────────────────

@dataclass
class RAGResponse:
    """
    Structured response from the RAG pipeline.

    Attributes:
        answer:  The LLM-generated answer string.
        sources: The Document chunks retrieved and used as context.
    """
    answer: str
    sources: list[Document] = field(default_factory=list)


# ── Pipeline ──────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Orchestrates retrieval and LLM generation for a single query.

    Typical usage:
        pipeline = RAGPipeline(llm=llm, retriever=retriever)
        response = pipeline.query("What are the key findings?")
        print(response.answer)
        for doc in response.sources:
            print(doc.metadata["source"])
    """

    def __init__(
        self,
        llm: BaseChatModel,
        retriever: VectorStoreRetriever,
    ) -> None:
        """
        Initialise the pipeline with an LLM and a retriever.

        Args:
            llm:       A configured LangChain chat model (any provider).
            retriever: A VectorStoreRetriever pointing at the indexed docs.
        """
        self._llm = llm
        self._retriever = retriever
        self._chain = self._build_chain()

    def _build_chain(self):
        """
        Assemble the LCEL chain: retrieve → format → prompt → LLM → parse.

        Returns:
            A compiled LangChain Runnable.
        """
        chain = (
            {
                "context": self._retriever | format_docs,
                "question": RunnablePassthrough(),
            }
            | _PROMPT
            | self._llm
            | StrOutputParser()
        )
        return chain

    def query(self, question: str) -> RAGResponse:
        """
        Run a question through the full RAG pipeline.

        Retrieves relevant chunks, injects them into the prompt, calls
        the LLM, and returns the answer alongside the source documents.

        Args:
            question: The user's question string.

        Returns:
            A RAGResponse with the answer text and source Documents.

        Raises:
            ValueError: If the question is empty.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        logger.info("RAG query: %s", question[:80])

        # Run the answer chain
        answer = self._chain.invoke(question)

        # Retrieve source docs separately for display in the UI
        # (the chain already used them internally — this is a second
        #  pass just to return them to the caller)
        sources = self._retriever.invoke(question)

        logger.info(
            "Query complete — answer length: %d chars, sources: %d chunk(s)",
            len(answer),
            len(sources),
        )

        return RAGResponse(answer=answer, sources=sources)


# ── Factory function ──────────────────────────────────────────────────────────

def build_rag_pipeline(
    llm: BaseChatModel,
    retriever: VectorStoreRetriever,
) -> RAGPipeline:
    """
    Convenience factory for constructing a RAGPipeline.

    Args:
        llm:       A configured LangChain chat model instance.
        retriever: A VectorStoreRetriever from the vector store layer.

    Returns:
        A ready-to-use RAGPipeline instance.
    """
    return RAGPipeline(llm=llm, retriever=retriever)
