"""
Thin wrapper around local Ollama models (via LangChain's ChatOllama).

* resolves which model to use (preferred → fallbacks → anything pulled)
* exposes `chat()` (blocking) and `stream()` (token generator)
* `available()` lets the app degrade gracefully when Ollama is not running
"""
import logging
import re
import time

import requests

from config import config

log = logging.getLogger(__name__)
_THINK = re.compile(r"<think>.*?</think>", re.S)
_cache = {"t": 0, "models": None}


def list_local_models(ttl=30):
    """Names of models pulled into the local Ollama ([] if Ollama is down)."""
    now = time.time()
    if _cache["models"] is not None and now - _cache["t"] < ttl:
        return _cache["models"]
    try:
        r = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=3)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        models = []
    _cache.update(t=now, models=models)
    return models


def _match(name, pulled):
    if name in pulled:
        return name
    base = name.split(":")[0]
    if ":" not in name:            # "medgemma" matches "medgemma:latest" / "medgemma:4b"
        for p in pulled:
            if p.split(":")[0] == base:
                return p
    if name.endswith(":latest"):
        for p in pulled:
            if p.split(":")[0] == base:
                return p
    return None


def resolve_model(preferred, fallbacks=()):
    pulled = list_local_models()
    if not pulled:
        return None
    for cand in [preferred, *fallbacks]:
        m = _match(cand, pulled)
        if m:
            return m
    # last resort: any non-embedding model
    for p in pulled:
        if "embed" not in p:
            return p
    return None


def available():
    return bool(list_local_models())


def status():
    pulled = list_local_models(ttl=0)
    return {
        "ollama_running": bool(pulled),
        "base_url": config.OLLAMA_BASE_URL,
        "pulled_models": pulled,
        "chat_model_configured": config.CHAT_MODEL,
        "chat_model_in_use": resolve_model(config.CHAT_MODEL, config.CHAT_MODEL_FALLBACKS),
        "extract_model_configured": config.EXTRACT_MODEL,
        "extract_model_in_use": resolve_model(config.EXTRACT_MODEL, [config.CHAT_MODEL, *config.CHAT_MODEL_FALLBACKS]),
    }


class LLMUnavailable(RuntimeError):
    pass


def get_chat_model(purpose="chat", temperature=None, json_schema=None):
    from langchain_ollama import ChatOllama
    if purpose == "extract":
        name = resolve_model(config.EXTRACT_MODEL, [config.CHAT_MODEL, *config.CHAT_MODEL_FALLBACKS])
    else:
        name = resolve_model(config.CHAT_MODEL, config.CHAT_MODEL_FALLBACKS)
    if not name:
        raise LLMUnavailable(
            f"No Ollama model available at {config.OLLAMA_BASE_URL}. "
            f"Start Ollama and run: ollama pull {config.CHAT_MODEL}")
    kwargs = dict(model=name, base_url=config.OLLAMA_BASE_URL,
                  temperature=config.LLM_TEMPERATURE if temperature is None else temperature,
                  num_ctx=config.LLM_NUM_CTX, client_kwargs={"timeout": config.LLM_TIMEOUT})
    if json_schema is not None:
        kwargs["format"] = json_schema
    return ChatOllama(**kwargs)


def _to_messages(system, messages):
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
    out = [SystemMessage(content=system)] if system else []
    for m in messages:
        cls = HumanMessage if m["role"] == "user" else AIMessage
        out.append(cls(content=m["content"]))
    return out


def chat(system, messages, purpose="chat", temperature=None, json_schema=None):
    llm = get_chat_model(purpose, temperature, json_schema)
    resp = llm.invoke(_to_messages(system, messages))
    return _THINK.sub("", resp.content).strip()


def stream(system, messages, temperature=None):
    """Yields text pieces; hides <think>…</think> blocks of reasoning models."""
    llm = get_chat_model("chat", temperature)
    in_think = False
    for chunk in llm.stream(_to_messages(system, messages)):
        piece = chunk.content or ""
        if "<think>" in piece:
            in_think = True
            piece = piece.split("<think>")[0]
        if in_think:
            if "</think>" in piece:
                in_think = False
                piece = piece.split("</think>", 1)[1]
            else:
                continue
        if piece:
            yield piece
