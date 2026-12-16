"""Optional conversational replies grounded in retrieved catalogue records."""

import json
import os

import httpx

from .flags import gemini_enabled


def fallback_reply(query: str, products: list[dict], catalog_mode: bool = False, total: int | None = None) -> str:
    count = total if total is not None else len(products)
    if not products:
        if catalog_mode and any(word in query.lower() for word in ("under", "below", "budget", "less than")):
            return "These PDF catalogues do not provide verified prices for filtering. Try a visual search without a budget, then check the source catalogue for details."
        return "I couldn't find matching items in this sample catalogue. Try another category, style or budget."
    if catalog_mode:
        return f"I found {count} relevant catalogue images or pages for “{query}”. Open each source PDF to confirm the exact item and specifications."
    noun = "match" if count == 1 else "matches"
    return f"I found {count} catalogue {noun} for “{query}”. Prices and details below come from the sample catalogue."


def _prompt(query: str, products: list[dict], catalog_mode: bool = False, understanding: dict | None = None, total: int | None = None) -> str:
    facts = [
        {
            "id": item.get("id"), "name": item.get("name"),
            "category": item.get("category"), "price_inr": item.get("price_inr"),
            "style": item.get("style"), "color": item.get("color"),
            "material": item.get("material"), "dimensions_cm": item.get("dimensions_cm"),
            "in_stock": item.get("in_stock"),
            "catalog_name": item.get("catalog_name"), "page_number": item.get("page_number"),
            "kind": item.get("kind"), "matched": item.get("matched_requirements"),
            "scene": (item.get("scene") or {}).get("caption"),
        }
        for item in products[:10]
    ]
    context = (
        "These are PDF page and image matches, not verified product records. Cite catalogue name and page number. "
        "Do not claim an exact product identity, price, material, stock or dimensions when missing. "
        if catalog_mode else
        "These are fictional demo product records. Do not describe them as real store inventory. "
    )
    recommendation_rule = (
        "Mention at most three source catalogue pages or images, with their page numbers. "
        if catalog_mode else
        "Recommend at most three items, using exact product names and prices from the records. "
    )
    return (
        "You are a concise furniture shopping assistant. " + context +
        "Use only the supplied facts. Do not invent products, prices, dimensions, materials, "
        "stock, delivery details, or claims of quality. Keep the reply under 90 words. " + recommendation_rule +
        "If there are no matches, say so and suggest a broader search. "
        "\n\n"
        f"Customer request: {query}\n"
        + (f"The customer attached an image. Our vision model saw: {json.dumps(understanding, ensure_ascii=False)}. "
           "Start by briefly describing what you understood from their image, then recommend. "
           if understanding else "")
        + (f"Total verified matches: {total}.\n" if total is not None else "")
        + f"Retrieved catalogue records: {json.dumps(facts, ensure_ascii=False)}"
    )


async def _gemini_reply(prompt: str) -> str:
    key = os.getenv("GEMINI_API_KEY", "")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 400},
    }
    async with httpx.AsyncClient(timeout=25) as client:
        response = await client.post(url, headers={"x-goog-api-key": key}, json=body)
        response.raise_for_status()
        payload = response.json()
    parts = payload["candidates"][0]["content"]["parts"]
    reply = " ".join(part.get("text", "") for part in parts).strip()
    if not reply:
        raise ValueError("Gemini returned an empty reply")
    return reply


async def _ollama_reply(prompt: str) -> str:
    url = os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "qwen3:4b")
    body = {"model": model, "stream": False, "messages": [{"role": "user", "content": prompt}]}
    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(f"{url}/api/chat", json=body)
        response.raise_for_status()
        payload = response.json()
    reply = payload["message"]["content"].strip()
    if not reply:
        raise ValueError("Ollama returned an empty reply")
    return reply


async def make_reply(query: str, products: list[dict], catalog_mode: bool = False, total: int | None = None, understanding: dict | None = None) -> tuple[str, str]:
    provider = os.getenv("LLM_PROVIDER", "auto").lower()
    if provider == "auto":
        provider = "gemini" if os.getenv("GEMINI_API_KEY") else "template"
    if provider == "gemini" and not gemini_enabled():
        provider = "template"  # Gemini switched off (GEMINI_ENABLED=false)
    if provider == "template":
        return fallback_reply(query, products, catalog_mode, total), "template"
    if provider not in {"gemini", "ollama"}:
        return fallback_reply(query, products, catalog_mode, total), "template"
    try:
        prompt = _prompt(query, products, catalog_mode, understanding, total)
        reply = await (_gemini_reply(prompt) if provider == "gemini" else _ollama_reply(prompt))
        return reply, provider
    except (httpx.HTTPError, KeyError, IndexError, ValueError, RuntimeError):
        # Search remains useful when a free quota is exhausted or the local
        # model is offline. Provider errors never replace catalogue results.
        return fallback_reply(query, products, catalog_mode, total), "template"
