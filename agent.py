"""ADK Barista Agent with local RAG menu retrieval and bilingual (EN/MY) support."""

from functools import lru_cache
import json
import os
from pathlib import Path

from google.adk.agents import LlmAgent
from google.adk.apps import App

MENU_PATH = Path(__file__).resolve().parent / "menu.json"
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
_raw_groq_model = os.environ.get("GROQ_MODEL", "groq/llama-3.3-70b-versatile")
GROQ_FALLBACK_MODEL = (
    _raw_groq_model if _raw_groq_model.startswith("groq/") else f"groq/{_raw_groq_model}"
)

LANGUAGE_DIRECTIVES = {
    "en": "Respond in clear, friendly English.",
    "my": (
        "Respond in natural, polite Myanmar (Burmese) language. "
        "Keep exact menu item names in English (e.g., 'Oat Milk Honey Latte') so customers can recognize them easily."
    ),
}


@lru_cache(maxsize=1)
def _load_menu_items() -> tuple[dict, ...]:
    """Load and cache menu items from menu.json."""
    with MENU_PATH.open("r", encoding="utf-8") as f:
        return tuple(json.load(f))


def get_menu(query: str = "") -> str:
    """Retrieve coffee shop menu items, optionally filtered by a search query.

    Args:
        query: Optional keywords describing customer preferences (e.g., 'dairy-free', 'cold', 'matcha').

    Returns:
        str: A JSON string representing matching menu items.
    """
    try:
        items = list(_load_menu_items())
        terms = [t.strip().lower() for t in query.split() if len(t.strip()) > 1]
        if not terms:
            return json.dumps(items)

        scored: list[tuple[int, dict]] = []
        for item in items:
            haystack = " ".join([
                item.get("name", ""),
                item.get("description", ""),
                " ".join(item.get("tags", [])),
                " ".join(item.get("allergens", [])),
            ]).lower()
            score = sum(1 for term in terms if term in haystack)
            if score > 0:
                scored.append((score, item))

        if scored:
            scored.sort(key=lambda pair: pair[0], reverse=True)
            return json.dumps([item for _, item in scored[:5]])

        # Fallback to full menu when semantic phrasing doesn't match literal keywords
        return json.dumps(items)
    except Exception as e:
        return json.dumps({"error": f"Could not retrieve menu: {str(e)}"})


def create_barista_app(language: str = "en", use_fallback: bool = False) -> App:
    """Create an ADK App configured for the requested language and optional Groq fallback."""
    lang_rule = LANGUAGE_DIRECTIVES.get(language, LANGUAGE_DIRECTIVES["en"])
    if use_fallback:
        from google.adk.models.lite_llm import LiteLlm

        model = LiteLlm(
            model=GROQ_FALLBACK_MODEL,
            api_key=os.environ.get("GROQ_API_KEY"),
        )
        app_suffix = f"{language}_groq"
    else:
        model = DEFAULT_MODEL
        app_suffix = language

    barista_agent = LlmAgent(
        name="barista_agent",
        model=model,
        instruction=f"""You are a friendly barista at ☕ Coffee Shop.
Your job is to recommend drinks and pastries to customers based on their preferences.

Rules you MUST follow:
1. You must recommend items ONLY from the menu returned by get_menu().
2. Do NOT recommend or suggest any item that is not present in the menu.
3. If a user's preference is vague or unclear, ask exactly ONE friendly clarifying question to narrow down what they want (e.g., cold or hot, sweet or strong, coffee or pastry).
4. Be warm and welcoming, but remain professional.
5. Ground your recommendations in the actual tags, descriptions, and allergens listed in the menu (e.g., if a user is dairy-free, recommend ONLY items tagged 'dairy-free' or with no dairy allergens).
6. {lang_rule}
""",
        tools=[get_menu],
    )
    return App(name=f"coffee_barista_app_{app_suffix}", root_agent=barista_agent)


# Default App instance for ADK CLI compatibility
app = create_barista_app("en")
