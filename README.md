# StyleCraft Product Intelligence Agent 🧠👗

An AI-powered product intelligence dashboard for StyleCraft's catalog — built with LangChain, Groq (Llama 3), and Streamlit. Ask natural language questions about inventory, pricing, reviews, and more.

## Features

- 📈 **Daily Briefing** — auto-generated on startup: critical stock alerts, worst-rated product, pricing flags
- 💬 **Conversational Chat** — multi-turn Q&A with context-aware routing
- 🔀 **Intelligent Routing** — LLM classifies each query (INVENTORY / PRICING / REVIEWS / CATALOG / GENERAL) and dispatches to the right tool
- 📦 **6 Tool Functions** — inventory health, restock alerts, pricing analysis, review insights, category performance, product search

---

## Setup

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd <repo-folder>
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate       # macOS/Linux
venv\Scripts\activate          # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY="your_groq_api_key_here"
```

Get a free Groq API key at → **https://console.groq.com/keys**

### 5. Run the app

```bash
python run.py
```

Or directly via Streamlit:

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## Project Structure

```
.
├── app.py                            # Streamlit frontend
├── agent.py                          # LLM router + direct-dispatch agent
├── tools.py                          # 6 tool functions (pandas + Groq LLM)
├── run.py                            # Entry point: python run.py
├── requirements.txt                  # Python dependencies
├── .env                              # API keys (not committed)
├── Set-B retailmind_products.csv     # Product catalog dataset
└── Set-B retailmind_reviews.csv      # Customer reviews dataset
```

## Requirements

See `requirements.txt`:

```
streamlit
pandas
langchain
langchain-groq
langgraph
python-dotenv
```

---

## Example Queries

| Query | Routed To |
|---|---|
| Which dresses are low on stock? | INVENTORY |
| What's the gross margin on winter jackets? | PRICING |
| Give me reviews for Floral Summer Dress | REVIEWS |
| Show me all Tops | CATALOG |
| How many critical stock items do we have? | INVENTORY |

---

## Architecture

```
User Query
    │
    ▼
[Router LLM] ──► intent + entity (JSON)
    │
    ▼
[Python Dispatch] ──► calls tool functions directly
    │
    ▼
[Formatter LLM] ──► polished markdown response
    │
    ▼
Streamlit Chat UI
```

> **Note:** Tool execution is handled by Python directly (not model tool-calling APIs), making it fully compatible with any Groq model.
