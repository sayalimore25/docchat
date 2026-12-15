"""
rag/chain.py – LLM chain, question rewriting, and answer generation.

Uses google-genai SDK directly (supports AQ. format API keys from
Google AI Studio). LangChain is still used for prompts and message
history structures, but the actual LLM call goes through google.genai.

Two public functions:
  - rewrite_question(): condenses a follow-up question using chat history
    so it is self-contained before retrieval.
  - generate_answer(): calls Gemini with retrieved context and streams
    the response token by token.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Generator, Sequence

import google.genai as genai
from google.genai.types import HttpOptions
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

import config

# Ensure .env is loaded even when chain.py is imported standalone (e.g. evaluate.py)
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=False)

logger = logging.getLogger(__name__)


# ── Prompt templates ───────────────────────────────────────────────────────

_REWRITE_SYSTEM = (
    "You are a question rewriter. Given a conversation history and a "
    "follow-up question, rewrite the follow-up into a single, standalone "
    "question that contains all the context needed to answer it. "
    "Output ONLY the rewritten question, nothing else."
)

_ANSWER_SYSTEM = """You are DocChat, a helpful assistant that answers questions \
strictly based on the provided document excerpts.

Rules you MUST follow:
1. Answer only from the CONTEXT below. Do not use prior knowledge.
2. If the answer is not present in the context, respond with exactly:
   "I couldn't find this in the uploaded documents."
3. Cite page numbers when available, e.g. (Page 3).
4. Be concise and factual. Do not speculate.

CONTEXT:
{context}
"""


# ── API key ────────────────────────────────────────────────────────────────

def _resolve_api_key() -> str:
    """
    Return the Google API key from st.secrets or environment.

    Tries st.secrets first (Streamlit Cloud), then GOOGLE_API_KEY env var.
    """
    try:
        import streamlit as st
        key = st.secrets.get("GOOGLE_API_KEY", "")
        if key:
            return key
    except Exception:
        pass

    key = os.getenv("GOOGLE_API_KEY", "")
    if key:
        return key

    raise ValueError(
        "GOOGLE_API_KEY not found. "
        "Add it to your .env file or Streamlit secrets. "
        "Get a free key at https://aistudio.google.com/app/apikey"
    )


def _get_client() -> genai.Client:
    """Create a google-genai client with the resolved API key.
    
    Uses api_version='v1beta' which is required for AQ. format API keys
    issued by Google AI Studio.
    """
    return genai.Client(
        api_key=_resolve_api_key(),
        http_options=HttpOptions(api_version="v1beta"),
    )


# ── History helpers ────────────────────────────────────────────────────────

def _history_to_text(history: Sequence[BaseMessage]) -> str:
    """Convert LangChain message history to a plain text block for the prompt."""
    if not history:
        return ""
    lines = []
    for msg in history:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


# ── Public API ─────────────────────────────────────────────────────────────

def rewrite_question(
    question: str,
    history: Sequence[BaseMessage],
    temperature: float = 0.0,
) -> str:
    """
    Rewrite a follow-up question into a standalone question.

    If there is no history the original question is returned unchanged
    to avoid an unnecessary LLM call.
    """
    if not history:
        return question

    history_text = _history_to_text(history)
    prompt = (
        f"{_REWRITE_SYSTEM}\n\n"
        f"Conversation so far:\n{history_text}\n\n"
        f"Follow-up question: {question}"
    )

    try:
        client = _get_client()
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
        )
        rewritten = response.text.strip()
        logger.debug("Rewrite: '%s' → '%s'", question, rewritten)
        return rewritten or question
    except ValueError:
        raise
    except Exception as exc:
        logger.warning("Question rewrite failed (%s); using original.", exc)
        return question


def build_context(docs_with_scores: list[tuple[Document, float]]) -> str:
    """Format retrieved (Document, score) pairs into a context string for the LLM."""
    if not docs_with_scores:
        return ""

    parts: list[str] = []
    for i, (doc, score) in enumerate(docs_with_scores, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(
            f"[Excerpt {i} | {source} | Page {page} | score={score:.2f}]\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(parts)


def generate_answer(
    question: str,
    context: str,
    history: Sequence[BaseMessage],
    temperature: float = config.DEFAULT_TEMPERATURE,
) -> Generator[str, None, None]:
    """
    Stream the LLM answer token by token.

    Yields string tokens as they arrive from the Gemini API.
    Raises ValueError for missing key, RuntimeError for all other errors.
    """
    history_text = _history_to_text(history)
    system_prompt = _ANSWER_SYSTEM.format(context=context)

    # Build full prompt: system + history + question
    full_prompt = system_prompt
    if history_text:
        full_prompt += f"\n\nConversation so far:\n{history_text}"
    full_prompt += f"\n\nUser: {question}"

    try:
        client = _get_client()

        # AQ. format keys do not support the streaming endpoint.
        # Fetch the full response, then yield it so the caller interface
        # remains a generator (the UI handles both streaming and non-streaming).
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=full_prompt,
        )
        yield response.text

    except ValueError:
        raise
    except Exception as exc:
        err_str = str(exc).lower()
        if "429" in err_str or "quota" in err_str or "rate_limit" in err_str:
            raise RuntimeError(
                "Gemini API rate limit reached. Wait a moment and try again."
            ) from exc
        raise RuntimeError(f"LLM error: {exc}") from exc


def build_history_messages(chat_history: list[dict]) -> list[BaseMessage]:
    """Convert DocChat's chat history list to LangChain message objects."""
    messages: list[BaseMessage] = []
    for turn in chat_history:
        if turn["role"] == "user":
            messages.append(HumanMessage(content=turn["content"]))
        else:
            messages.append(AIMessage(content=turn["content"]))
    return messages
