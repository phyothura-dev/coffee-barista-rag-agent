"""Streamlit UI for the Coffee Barista RAG Agent (Free-Tier & Cloud Ready)."""

import asyncio
import json
import os
from pathlib import Path
import time
import uuid

from dotenv import load_dotenv
import streamlit as st

load_dotenv()

# Bridge Streamlit Community Cloud Secrets to environment variables for google-genai / ADK
try:
    for key in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY", "GROQ_MODEL"):
        if key not in os.environ and key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:
    # No local .streamlit/secrets.toml file; rely on .env / environment variables
    pass

# google-adk / google-genai looks for GOOGLE_API_KEY or GEMINI_API_KEY
if "GOOGLE_API_KEY" not in os.environ and "GEMINI_API_KEY" in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

MENU_PATH = Path(__file__).resolve().parent / "menu.json"

UI_TEXT = {
    "en": {
        "page_title": "☕ Coffee Shop - Barista Bot",
        "header_title": "☕ Coffee Shop",
        "header_subtitle": "Your friendly AI Barista is ready to help you find the perfect drink or pastry!",
        "lang_label": "🌐 Language",
        "menu_heading": "☕ Coffee Shop Menu",
        "menu_caption": "Explore our offerings and ask the barista for recommendations.",
        "filter_label": "Filter by tag",
        "filter_all": "All",
        "allergens": "Allergens",
        "quick_prompts_label": "⚡ Quick Try",
        "quick_prompts": [
            "Recommend something strong and warm.",
            "I'm lactose intolerant, what can I get?",
            "Do you have a matcha frappuccino?",
        ],
        "clear_chat": "🗑️ Clear Chat",
        "welcome": "Welcome to ☕ Coffee Shop! What can I get started for you today?",
        "chat_placeholder": "Ask for recommendations (e.g., 'What dairy-free pastries do you have?')",
        "missing_key": (
            "⚠️ **API Key not configured.** Add `GOOGLE_API_KEY` (from Google AI Studio) "
            "to your `.env` file locally or **App Secrets** on Streamlit Community Cloud."
        ),
        "error_prefix": "Apologies, I ran into an error:",
    },
    "my": {
        "page_title": "☕ Coffee Shop - AI Barista",
        "header_title": "☕ Coffee Shop",
        "header_subtitle": "သင်နဲ့အကိုက်ညီဆုံး ကော်ဖီနဲ့ မုန့်တွေကို AI Barista က ကူညီရွေးချယ်ပေးပါမယ်!",
        "lang_label": "🌐 ဘာသာစကား (Language)",
        "menu_heading": "☕ ကော်ဖီဆိုင် မီနူး",
        "menu_caption": "မီနူးများကို ကြည့်ရှုပြီး Barista ကို စိတ်ကြိုက်မေးမြန်းနိုင်ပါတယ်။",
        "filter_label": "Tag ဖြင့် စစ်ထုတ်ရန်",
        "filter_all": "အားလုံး (All)",
        "allergens": "ဓာတ်မတည့်နိုင်သောပစ္စည်း",
        "quick_prompts_label": "⚡ အမြန်စမ်းမေးရန်",
        "quick_prompts": [
            "ခပ်ပြင်းပြင်းနဲ့ ပူပူလေး ဘာသောက်လို့ရမလဲ?",
            "နို့နဲ့ မတည့်လို့ Dairy-free ဘာတွေရလဲ?",
            "Matcha Frappuccino ရနိုင်မလား?",
        ],
        "clear_chat": "🗑️ စကားဝိုင်းအသစ်စရန်",
        "welcome": "☕ Coffee Shop မှ ကြိုဆိုပါတယ်! ဒီနေ့ ဘာများသုံးဆောင်ချင်ပါသလဲ?",
        "chat_placeholder": "မေးချင်တာ ရိုက်ထည့်ပါ (ဥပမာ - 'Dairy-free မုန့်ဘာရှိလဲ?')",
        "missing_key": (
            "⚠️ **API Key မထည့်ရသေးပါ။** Google AI Studio မှ `GOOGLE_API_KEY` ကို "
            "Local `.env` (သို့) Streamlit Community Cloud ရဲ့ **App Secrets** ထဲ ထည့်ပေးပါ။"
        ),
        "error_prefix": "တောင်းပန်ပါတယ်၊ Error တစ်ခုဖြစ်သွားပါတယ်-",
    },
}


@st.cache_data
def load_menu() -> list[dict]:
    """Load menu.json once and cache across Streamlit reruns."""
    with MENU_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def init_runner(language: str):
    """Initialize or switch the ADK InMemoryRunner for the selected language."""
    from google.adk.runners import InMemoryRunner
    from agent import create_barista_app

    st.session_state.runner = InMemoryRunner(app=create_barista_app(language))
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.runner_lang = language


def reset_conversation(language: str):
    """Reset chat messages and start a fresh ADK session."""
    init_runner(language)
    st.session_state.messages = [
        {"role": "assistant", "content": UI_TEXT[language]["welcome"]}
    ]


def has_llm_credentials() -> bool:
    """Check whether Gemini (AI Studio / Vertex AI) or Groq API credentials are set."""
    return bool(
        os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE")
        or os.environ.get("GROQ_API_KEY")
    )


def _has_gemini_credentials() -> bool:
    return bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE"))


def _is_transient_error(err: Exception) -> bool:
    msg = str(err).lower()
    return any(code in msg for code in ("503", "429", "unavailable", "resource_exhausted", "high demand", "overloaded"))


def _run_adk_sync(runner, session_id: str, prompt: str) -> str:
    async def fetch_response():
        return await runner.run_debug(prompt, session_id=session_id)

    res_events = asyncio.run(fetch_response())
    return "".join([
        part.text
        for event in res_events
        if event.content and event.content.parts
        for part in event.content.parts
        if part.text and not getattr(part, "thought", False)
    ])


def _get_fallback_runner(language: str):
    from google.adk.runners import InMemoryRunner
    from agent import create_barista_app

    if (
        "fallback_runner" not in st.session_state
        or st.session_state.get("fallback_runner_lang") != language
    ):
        st.session_state.fallback_runner = InMemoryRunner(
            app=create_barista_app(language, use_fallback=True)
        )
        st.session_state.fallback_session_id = str(uuid.uuid4())
        st.session_state.fallback_runner_lang = language

    return st.session_state.fallback_runner, st.session_state.fallback_session_id


def handle_user_prompt(prompt: str, t: dict):
    """Display user prompt, invoke ADK runner with retry + Groq fallback, and render reply."""
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        if not has_llm_credentials():
            st.warning(t["missing_key"])
            return

        response_text = ""

        with st.spinner("☕..."):
            last_error = None
            if _has_gemini_credentials():
                for attempt in range(2):
                    try:
                        response_text = _run_adk_sync(
                            st.session_state.runner,
                            st.session_state.session_id,
                            prompt,
                        )
                        last_error = None
                        break
                    except Exception as e:
                        last_error = e
                        if attempt == 0 and _is_transient_error(e):
                            time.sleep(2)
                            continue
                        break

            # Fallback to Groq if Gemini failed (or wasn't configured) and GROQ_API_KEY is available
            if (last_error is not None or not _has_gemini_credentials()) and os.environ.get("GROQ_API_KEY"):
                try:
                    fb_runner, fb_session = _get_fallback_runner(st.session_state.lang)
                    response_text = _run_adk_sync(fb_runner, fb_session, prompt)
                    last_error = None
                except Exception as fb_err:
                    last_error = fb_err

        if last_error is not None:
            st.error(f"{t['error_prefix']} {last_error}")
            return

        st.markdown(response_text)
        st.session_state.messages.append(
            {"role": "assistant", "content": response_text}
        )


# Page Configuration
st.set_page_config(
    page_title="☕ Coffee Shop - Barista Bot",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Language State
if "lang" not in st.session_state:
    st.session_state.lang = "en"

# Top-Right Language Switcher
_, lang_col = st.columns([6, 1.8])
with lang_col:
    lang_choice = st.selectbox(
        UI_TEXT[st.session_state.lang]["lang_label"],
        options=["en", "my"],
        format_func=lambda code: "🇺🇸 English" if code == "en" else "🇲🇲 မြန်မာ",
        index=0 if st.session_state.lang == "en" else 1,
        label_visibility="collapsed",
    )
    if lang_choice != st.session_state.lang:
        st.session_state.lang = lang_choice
        reset_conversation(lang_choice)
        st.rerun()

t = UI_TEXT[st.session_state.lang]

# Sidebar: Actions & Menu
with st.sidebar:
    if st.button(t["clear_chat"], use_container_width=True):
        reset_conversation(st.session_state.lang)
        st.rerun()

    st.markdown("---")
    st.markdown(f"## {t['menu_heading']}")
    st.caption(t["menu_caption"])

    try:
        menu_items = load_menu()
    except Exception as e:
        st.error(f"Error loading menu: {e}")
        menu_items = []

    all_tags = sorted({tag for item in menu_items for tag in item.get("tags", [])})
    selected_tag = st.selectbox(
        t["filter_label"],
        options=[t["filter_all"]] + all_tags,
    )

    filtered_items = (
        menu_items
        if selected_tag == t["filter_all"]
        else [item for item in menu_items if selected_tag in item.get("tags", [])]
    )

    for item in filtered_items:
        with st.container(border=True):
            st.markdown(f"**{item['name']}**  •  **${item['price']:.2f}**")
            st.caption(item["description"])
            tags = " ".join([f"`{tag}`" for tag in item.get("tags", [])])
            if tags:
                st.markdown(tags)
            allergens = ", ".join(item.get("allergens", []))
            if allergens:
                st.markdown(f"⚠️ *{t['allergens']}: {allergens}*")

t = UI_TEXT[st.session_state.lang]

# Sticky Coffee Header
st.markdown(
    """
<style>
    div[data-testid="element-container"]:has(.header-container),
    div.element-container:has(.header-container) {
        position: sticky;
        top: 2.875rem;
        z-index: 999;
        background-color: transparent;
        padding-bottom: 10px;
    }
</style>
""",
    unsafe_allow_html=True,
)
st.markdown(
    f"""
<div class="header-container" style="text-align: center; padding: 18px; background: linear-gradient(135deg, #8B5E3C, #6F4E37); color: white; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.1);">
    <h1 style="margin: 0; font-size: 2.2rem; font-weight: 700; color: white;">{t['header_title']}</h1>
    <p style="margin: 5px 0 0 0; font-size: 1rem; opacity: 0.92; color: white;">{t['header_subtitle']}</p>
</div>
""",
    unsafe_allow_html=True,
)

# Initialize Runner & Messages
if "runner" not in st.session_state or st.session_state.get("runner_lang") != st.session_state.lang:
    init_runner(st.session_state.lang)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": t["welcome"]}]

if not has_llm_credentials():
    st.info(t["missing_key"])

# Quick-Try Prompt Buttons
st.caption(t["quick_prompts_label"])
cols = st.columns(len(t["quick_prompts"]))
clicked_prompt = None
for idx, q_text in enumerate(t["quick_prompts"]):
    if cols[idx].button(q_text, key=f"quick_{st.session_state.lang}_{idx}", use_container_width=True):
        clicked_prompt = q_text

# Display Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle Input (either Quick-Try button or Chat Input)
prompt = st.chat_input(t["chat_placeholder"]) or clicked_prompt
if prompt:
    handle_user_prompt(prompt, t)
