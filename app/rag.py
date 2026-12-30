"""Thresholded RAG reply drafting with Gemini primary and Groq fallback.

Guarantees:
1. If top similarity < threshold -> returns 'not found' immediately (never invents a fix).
2. Prompts the LLM strictly with retrieved resolved tickets & help docs, requiring citations.
3. Handles missing keys, HTTP 429 rate limits, timeouts, and API errors without crashing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from app.config import Settings, load_settings
from app.search import retrieve_rag_context

NOT_FOUND_MESSAGE = (
    "not found — no similar resolved tickets or help documents met the "
    "minimum similarity threshold. Please investigate manually or add a help document."
)


class LLMCallError(RuntimeError):
    """Raised internally when a single LLM provider fails or is unconfigured."""


@dataclass
class RAGResult:
    status: str  # 'ok' | 'not_found' | 'llm_error'
    reply: str
    provider_used: str | None = None
    model_used: str | None = None
    max_similarity: float = 0.0
    threshold: float = 0.45
    cited_tickets: list[dict[str, Any]] = field(default_factory=list)
    cited_docs: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _is_placeholder(val: str) -> bool:
    if not val:
        return True
    low = val.lower()
    return "your_" in low and "_here" in low


def _call_gemini(prompt: str, cfg: Settings) -> tuple[str, str]:
    if _is_placeholder(cfg.gemini_api_key):
        raise LLMCallError("GEMINI_API_KEY is not configured in .env.local or Streamlit Secrets.")
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise LLMCallError("google-genai package is not installed.") from exc

    try:
        http_opts = types.HttpOptions(timeout=max(int(cfg.llm_timeout_seconds), 5) * 1000)
        client = genai.Client(api_key=cfg.gemini_api_key, http_options=http_opts)
        response = client.models.generate_content(
            model=cfg.gemini_model,
            contents=prompt,
        )
        text = getattr(response, "text", None) or ""
        if not text.strip():
            raise LLMCallError(f"Gemini ({cfg.gemini_model}) returned an empty response.")
        return text.strip(), cfg.gemini_model
    except LLMCallError:
        raise
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in low:
            raise LLMCallError(f"Gemini rate limit / quota exceeded (429): {msg[:200]}") from exc
        if "timeout" in low or "timed out" in low:
            raise LLMCallError(f"Gemini request timed out after {cfg.llm_timeout_seconds}s.") from exc
        raise LLMCallError(f"Gemini API error ({cfg.gemini_model}): {msg[:240]}") from exc


def _call_groq(prompt: str, cfg: Settings) -> tuple[str, str]:
    if _is_placeholder(cfg.groq_api_key):
        raise LLMCallError("GROQ_API_KEY is not configured in .env.local or Streamlit Secrets.")
    try:
        from groq import Groq
    except ImportError as exc:
        raise LLMCallError("groq package is not installed.") from exc

    try:
        client = Groq(
            api_key=cfg.groq_api_key,
            timeout=float(max(int(cfg.llm_timeout_seconds), 5)),
        )
        completion = client.chat.completions.create(
            model=cfg.groq_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful IT support assistant. Answer ONLY from the provided "
                        "sources. Always cite Ticket IDs and document names. Never invent fixes."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=512,
        )
        text = completion.choices[0].message.content or ""
        if not text.strip():
            raise LLMCallError(f"Groq ({cfg.groq_model}) returned an empty response.")
        return text.strip(), cfg.groq_model
    except LLMCallError:
        raise
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "429" in msg or "rate_limit" in low:
            raise LLMCallError(f"Groq rate limit exceeded (429): {msg[:200]}") from exc
        if "timeout" in low or "timed out" in low:
            raise LLMCallError(f"Groq request timed out after {cfg.llm_timeout_seconds}s.") from exc
        raise LLMCallError(f"Groq API error ({cfg.groq_model}): {msg[:240]}") from exc


def generate_with_fallback(
    prompt: str,
    cfg: Settings | None = None,
    provider_dispatch: dict[str, Callable[[str, Settings], tuple[str, str]]] | None = None,
) -> tuple[str, str, str, list[str]]:
    """Try primary provider, then fallback provider.

    Returns: (reply_text, provider_used, model_used, warnings)
    Raises LLMCallError with all provider errors combined if none succeed.
    """
    settings_obj = cfg or load_settings()
    providers: list[str] = []
    for p in (settings_obj.llm_provider, settings_obj.llm_fallback_provider):
        if p and p not in providers:
            providers.append(p)

    dispatch = provider_dispatch or {
        "gemini": _call_gemini,
        "groq": _call_groq,
    }
    warnings: list[str] = []
    errors: list[str] = []

    for provider in providers:
        caller = dispatch.get(provider)
        if caller is None:
            warnings.append(f"Unknown LLM provider '{provider}' ignored.")
            continue
        try:
            text, model_name = caller(prompt, settings_obj)
            return text, provider, model_name, warnings
        except LLMCallError as exc:
            err = str(exc)
            warnings.append(f"{provider} failed -> trying fallback ({err})")
            errors.append(f"[{provider}] {err}")

    raise LLMCallError("All configured LLM providers failed: " + " | ".join(errors))


def build_rag_prompt(
    query: str,
    tickets: list[dict[str, Any]],
    docs: list[dict[str, Any]],
) -> str:
    """Construct a strictly grounded prompt with explicit citations."""
    ticket_blocks = []
    for t in tickets:
        ticket_blocks.append(
            f"- Ticket #{t['ticket_id']} (similarity={t['similarity']:.2f}, area={t['product_area']}): "
            f"Issue: {t['description']} | Resolution: {t.get('resolution_note') or 'N/A'}"
        )
    doc_blocks = []
    for d in docs:
        doc_blocks.append(
            f"- Document `{d['doc_name']}` chunk #{d['chunk_index']} "
            f"(similarity={d['similarity']:.2f}): {d['chunk_text']}"
        )

    tickets_section = "\n".join(ticket_blocks) if ticket_blocks else "(none above threshold)"
    docs_section = "\n".join(doc_blocks) if doc_blocks else "(none above threshold)"

    return (
        "You are drafting a helpful, concise reply for an IT support agent.\n"
        "STRICT RULES:\n"
        "1. Use ONLY facts present in the Resolved Tickets and Help Documents below.\n"
        "2. Do NOT invent steps, URLs, credentials, policies, or fixes not in the sources.\n"
        "3. Cite exact sources inline using `Ticket #<ID>` and `<doc_name>`.\n"
        "4. If the sources do not actually solve the customer's issue, reply with 'not found' "
        "and explain briefly what is missing.\n"
        "5. End with a short `Sources:` bullet list.\n\n"
        f"CUSTOMER ISSUE:\n{query}\n\n"
        f"RESOLVED TICKETS:\n{tickets_section}\n\n"
        f"HELP DOCUMENTS:\n{docs_section}\n\n"
        "DRAFT SUPPORT REPLY:"
    )


def draft_rag_reply(
    query: str,
    *,
    threshold: float | None = None,
    top_k_tickets: int | None = None,
    top_k_docs: int | None = None,
    product_area_filter: str | None = None,
    retrieve_fn: Callable[..., dict[str, Any]] | None = None,
    llm_fn: Callable[[str, Settings], tuple[str, str, str, list[str]]] | None = None,
    cfg: Settings | None = None,
) -> RAGResult:
    """Retrieve context, enforce similarity threshold, and draft a cited reply."""
    settings_obj = cfg or load_settings()
    eff_threshold = settings_obj.rag_similarity_threshold if threshold is None else float(threshold)
    eff_k_tickets = settings_obj.rag_top_k_tickets if top_k_tickets is None else int(top_k_tickets)
    eff_k_docs = settings_obj.rag_top_k_docs if top_k_docs is None else int(top_k_docs)

    clean_query = (query or "").strip()
    if not clean_query:
        return RAGResult(
            status="not_found",
            reply="Please enter a customer issue or question first.",
            threshold=eff_threshold,
        )

    retriever = retrieve_fn or retrieve_rag_context
    ctx = retriever(
        clean_query,
        top_k_tickets=eff_k_tickets,
        top_k_docs=eff_k_docs,
        product_area_filter=product_area_filter,
    )

    max_sim = float(ctx.get("max_similarity", 0.0))
    qualified_tickets = [t for t in ctx.get("tickets", []) if float(t["similarity"]) >= eff_threshold]
    qualified_docs = [d for d in ctx.get("docs", []) if float(d["similarity"]) >= eff_threshold]

    if not qualified_tickets and not qualified_docs:
        return RAGResult(
            status="not_found",
            reply=NOT_FOUND_MESSAGE,
            max_similarity=max_sim,
            threshold=eff_threshold,
            cited_tickets=[],
            cited_docs=[],
        )

    prompt = build_rag_prompt(clean_query, qualified_tickets, qualified_docs)
    caller = llm_fn or generate_with_fallback
    try:
        reply_text, provider_used, model_used, warnings = caller(prompt, settings_obj)
        return RAGResult(
            status="ok",
            reply=reply_text,
            provider_used=provider_used,
            model_used=model_used,
            max_similarity=max_sim,
            threshold=eff_threshold,
            cited_tickets=qualified_tickets,
            cited_docs=qualified_docs,
            warnings=warnings,
        )
    except LLMCallError as exc:
        return RAGResult(
            status="llm_error",
            reply=(
                "Similar sources were found below, but no LLM API could draft the reply right now. "
                f"Reason: {exc}"
            ),
            max_similarity=max_sim,
            threshold=eff_threshold,
            cited_tickets=qualified_tickets,
            cited_docs=qualified_docs,
            warnings=[str(exc)],
        )
