"""Feature switches. One env var turns every Gemini call on or off."""

import os


def gemini_enabled() -> bool:
    """GEMINI_ENABLED=true enables chat-reply generation, uploaded-image
    understanding and batch image description. Off by default: the app then
    runs on SigLIP + Qdrant + Neo4j only, with template replies."""
    return os.getenv("GEMINI_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
