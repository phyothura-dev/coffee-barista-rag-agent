# ☕ Coffee Barista RAG Agent

An interactive, bilingual AI Barista assistant built with **Google Agent Development Kit (ADK)** and **Streamlit**, grounded in a local menu dataset (`menu.json`) for accurate, allergen-aware recommendations.

## ✨ Features

- **🌐 Bilingual Language Switcher (`English` / `မြန်မာ`)**: Top-right selector that switches both the Streamlit UI and the AI Barista's responses between English and Myanmar (Burmese).
- **🤖 Dual-Model Resilience (Gemini + Groq Fallback)**:
  - **Primary**: `gemini-3.8-flash` via Google AI Studio (`GOOGLE_API_KEY`) with automatic retry on transient `503`/`429` errors.
  - **Fallback**: Automatic failover to Groq via `LiteLlm` (`GROQ_API_KEY`, default `groq/llama-3.3-70b-versatile`) with reasoning/thought output filtered cleanly.
- **🔍 Grounded Local RAG & Caching**: Uses `@lru_cache` + `@st.cache_data` and keyword-scored `get_menu(query)` retrieval over `menu.json` (9 items with tags and allergens) to minimize token usage and prevent hallucinations.
- **🏷️ Interactive Menu & Quick-Try Prompts**: Sidebar menu browser with dietary tag filtering (`dairy-free`, `vegan`, `hot`, `cold`, etc.), one-click Quick-Try buttons, and Clear Chat session reset.

## 📁 Project Structure

```text
├── agent.py              # ADK LlmAgent, get_menu() RAG tool, and Groq LiteLlm fallback
├── app.py                # Streamlit chat UI, language switcher, caching, and retry logic
├── menu.json             # Grounding dataset (9 coffee & pastry items with tags/allergens)
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template
└── .streamlit/
    └── config.toml       # Streamlit theme & server configuration
```

## 🚀 Run Locally

1. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Add your free API keys in `.env`:
   - `GOOGLE_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey)
   - `GROQ_API_KEY` (optional fallback) from [Groq Console](https://console.groq.com/keys)

3. **Start the app:**
   ```bash
   streamlit run app.py
   ```

## ☁️ Deploy on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io/) and select your repository, branch (`main`), and main file (`app.py`).
2. Under **Advanced settings → Secrets**, add your API keys:
   ```toml
   GOOGLE_API_KEY = "your_google_ai_studio_api_key_here"
   GROQ_API_KEY = "your_groq_api_key_here"
   # Optional model overrides:
   # GEMINI_MODEL = "gemini-3.8-flash"
   # GROQ_MODEL = "groq/llama-3.3-70b-versatile"
   ```
3. Click **Deploy**.
