"""
Conversational RAG health assistant.

Each turn:
  1. guardrail check (emergency symptoms → urgent-care notice first)
  2. build a retrieval query (follow-ups like "is that bad?" are combined with
     the previous user question so retrieval still finds the right topic)
  3. hybrid retrieval → numbered context
  4. MedGemma answers using: system rules + report/prediction context (if the
     chat is linked to a report) + last N turns + retrieved context
  5. streamed back with the source list
"""
import logging
import re

from config import config
from genai import llm
from genai.prompts import SYSTEM_ASSISTANT
from genai.safety import emergency_prefix
from rag.retriever import format_context

log = logging.getLogger(__name__)
_FOLLOWUP = re.compile(r"\b(it|that|this|those|these|they|them|its|mine|same|above|what about|and)\b", re.I)


def retrieval_query(message, history):
    prev_user = [m["content"] for m in history if m["role"] == "user"]
    if prev_user and (len(message.split()) < 8 or _FOLLOWUP.search(message)):
        return f"{prev_user[-1]} {message}"
    return message


def answer_stream(retriever, message, history=None, report_context="", diseases=None):
    history = (history or [])[-config.CHAT_HISTORY_TURNS * 2:]
    prefix = emergency_prefix(message)
    if prefix:
        yield {"type": "token", "text": prefix}

    q = retrieval_query(message, history)
    chunks = retriever.retrieve(q, diseases, k=config.FINAL_K)
    context, sources = format_context(chunks)
    yield {"type": "sources", "sources": sources}

    if not llm.available():
        yield {"type": "notice", "message": "Ollama is not running — showing the most relevant knowledge-base "
                                            "passages instead of an AI answer."}
        yield {"type": "token", "text": offline_answer(chunks)}
        yield {"type": "done", "model": "retrieval-only"}
        return

    user_turn = (f"{('PATIENT DATA (from the linked report)' + chr(10) + report_context + chr(10) + chr(10)) if report_context else ''}"
                 f"CONTEXT\n{context}\n\nQUESTION\n{message}")
    messages = [*history, {"role": "user", "content": user_turn}]
    try:
        for piece in llm.stream(SYSTEM_ASSISTANT, messages):
            yield {"type": "token", "text": piece}
        yield {"type": "done", "model": llm.resolve_model(config.CHAT_MODEL, config.CHAT_MODEL_FALLBACKS)}
    except Exception as e:
        log.exception("chat failed")
        yield {"type": "error", "message": f"The AI model failed to respond: {e}"}


def offline_answer(chunks):
    if not chunks:
        return "I couldn't find anything relevant in the knowledge base. Please rephrase your question."
    parts = ["Here is what the DocFlex knowledge base says:\n"]
    for i, c in enumerate(chunks[:3], start=1):
        body = c["text"].split("\n", 1)[-1].strip()
        if len(body) > 600:
            body = body[:600].rsplit(" ", 1)[0] + " …"
        parts.append(f"**{c['section']}** [{i}]\n\n{body}\n")
    parts.append("*Educational information only — please consult a doctor about your results.*")
    return "\n".join(parts)


SUGGESTED_QUESTIONS = [
    "Explain my abnormal results in simple words",
    "Why did the model give me this risk score?",
    "What lifestyle changes would help with these results?",
    "Which doctor should I see, and how urgently?",
    "What does a high creatinine level mean?",
    "What is the difference between SGPT and SGOT?",
]
