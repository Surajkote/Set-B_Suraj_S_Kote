"""
agent.py — StyleCraft Product Intelligence Agent
Architecture: LLM-Router → Direct Python Tool Dispatch → LLM Formatter

We deliberately do NOT use create_react_agent / tool-calling APIs because Groq
models have inconsistent support for the OpenAI tool-call format. Instead:
  1. Router LLM  → classifies intent + extracts entity (product name / category)
  2. Python code → calls the right tool function directly with the entity
  3. Formatter LLM → turns raw tool output into a polished response
"""

import os
import re
import json
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv

import tools as T

load_dotenv()

_MODEL = "llama-3.3-70b-versatile"   # Groq general model – no tool-call API needed


def get_llm():
    return ChatGroq(
        model=_MODEL,
        temperature=0,
        api_key=os.environ.get("GROQ_API_KEY")
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content).strip()
    return str(content)


def _clean_history(history: list) -> list:
    """Keep only HumanMessage / AIMessage with non-empty text content."""
    out = []
    for m in history:
        if isinstance(m, HumanMessage):
            t = _text(m.content)
            if t:
                out.append(HumanMessage(content=t))
        elif isinstance(m, AIMessage):
            t = _text(m.content)
            if t:
                out.append(AIMessage(content=t))
    return out[-6:]


# ── Step 1: Classify intent + extract entity ──────────────────────────────────

_ROUTE_SYSTEM = """\
You are a routing agent for StyleCraft's Product Intelligence system.
Given the user's query, respond with a JSON object containing:
  "intent": one of INVENTORY | PRICING | REVIEWS | CATALOG | GENERAL
  "entity": the product name, category name, or search keyword mentioned.
            Use "ALL" if the user asks about the whole catalog.
            Use "" if it is a general question with no product/category.

Examples:
  "which dresses are low on stock?"             → {{"intent":"INVENTORY","entity":"dresses"}}
  "what's the gross margin on winter jackets?"  → {{"intent":"PRICING","entity":"winter jacket"}}
  "reviews for floral summer dress"             → {{"intent":"REVIEWS","entity":"Floral Summer Dress"}}
  "give me all 5 dresses reviews"               → {{"intent":"REVIEWS","entity":"Dresses"}}
  "show me all tops"                            → {{"intent":"CATALOG","entity":"Tops"}}
  "hello!"                                      → {{"intent":"GENERAL","entity":""}}
  "how many dresses do we have?"                → {{"intent":"CATALOG","entity":"Dresses"}}
  "list all outerwear"                          → {{"intent":"CATALOG","entity":"Outerwear"}}

Respond with ONLY the raw JSON, nothing else.
"""

def _classify(query: str, history: list) -> tuple[str, str]:
    """Returns (intent, entity)."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", _ROUTE_SYSTEM),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{query}")
    ])
    resp = (prompt | llm).invoke({"query": query, "history": _clean_history(history)})
    raw  = _text(resp.content).strip()
    # Strip markdown code fences
    raw  = re.sub(r"```json|```", "", raw).strip()
    try:
        data = json.loads(raw)
        intent = data.get("intent", "GENERAL").upper()
        entity = data.get("entity", "")
    except Exception:
        # Fallback: try to find intent keyword in raw text
        intent = "GENERAL"
        for v in ["INVENTORY", "PRICING", "REVIEWS", "CATALOG"]:
            if v in raw.upper():
                intent = v
                break
        entity = query
    return intent, entity


# ── Step 2: Dispatch to the right tool(s) ────────────────────────────────────

CATEGORIES = {"tops", "dresses", "bottoms", "outerwear", "accessories"}

def _is_category(entity: str) -> bool:
    return entity.strip().lower() in CATEGORIES or entity.strip().lower() == "all categories"

def _search_by_category(category: str) -> list:
    """Return list of (pid, name) for all products in a category."""
    import tools as T2
    df = T2.df_products
    if df.empty:
        return []
    filtered = df[df['category'].str.lower() == category.lower()]
    return list(zip(filtered['product_id'].tolist(), filtered['product_name'].tolist()))


def _dispatch(intent: str, entity: str) -> str:
    """Call the right tool(s) and return raw string output."""
    e = entity.strip()

    if intent == "INVENTORY":
        if not e or e.lower() == "all":
            return T.generate_restock_alert(7)
        if _is_category(e):
            # Filter restock alerts to only that category
            all_alerts = T.generate_restock_alert(30)
            cat_perf   = T.get_category_performance(e)
            return f"{cat_perf}\n\n{all_alerts}"
        search_result = T.search_products(e)
        pid = _extract_first_pid(search_result)
        if pid:
            return T.get_inventory_health(pid) + "\n\n" + search_result
        return search_result

    elif intent == "PRICING":
        if not e or e.lower() == "all":
            return T.get_category_performance("All Categories")
        if _is_category(e):
            return T.get_category_performance(e)
        search_result = T.search_products(e)
        pid = _extract_first_pid(search_result)
        if pid:
            return T.get_pricing_analysis(pid) + "\n\n" + search_result
        return search_result

    elif intent == "REVIEWS":
        if not e:
            return "Please specify a product name or category to get review insights."
        # Category-level reviews: get reviews for ALL products in the category
        if _is_category(e):
            products = _search_by_category(e)
            if not products:
                return f"No products found in category '{e}'."
            parts = [f"**Reviews for all {e} products ({len(products)} items):**\n"]
            for pid, pname in products:
                parts.append(T.get_review_insights(pid))
                parts.append("---")
            return "\n\n".join(parts)
        # Single product search
        search_result = T.search_products(e)
        pid = _extract_first_pid(search_result)
        if pid:
            return T.get_review_insights(pid)
        return f"No product found matching '{e}'. {search_result}"

    elif intent == "CATALOG":
        if not e or e.lower() == "all":
            return T.get_category_performance("All Categories")
        if _is_category(e):
            return T.get_category_performance(e) + "\n\n" + T.search_products("", e)
        return T.search_products(e)

    return ""


def _extract_first_pid(search_text: str) -> str:
    """Extract the first product ID (SCxxx) from a search result string."""
    match = re.search(r'\(ID:\s*(SC\d+)\)', search_text)
    return match.group(1) if match else ""


# ── Step 3: Format the tool output into a polished response ──────────────────

_FORMAT_SYSTEM = """\
You are StyleCraft's Product Intelligence assistant. 
You have been given raw tool output below. 
Rewrite it as a clear, concise, well-formatted markdown response for a product manager.
Add brief insights or recommendations where helpful.
Do NOT invent data not present in the tool output.
"""

def _format_response(query: str, tool_output: str, intent: str, history: list) -> str:
    if not tool_output:
        return "I couldn't find relevant data for your query. Please try rephrasing."
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", _FORMAT_SYSTEM),
        MessagesPlaceholder(variable_name="history"),
        ("human", "User asked: {query}\n\nTool output:\n{tool_output}\n\nNow write the final response:")
    ])
    resp = (prompt | llm).invoke({
        "query": query,
        "tool_output": tool_output,
        "history": _clean_history(history)
    })
    return _text(resp.content)


# ── GENERAL handler ───────────────────────────────────────────────────────────

_GENERAL_SYSTEM = """\
You are StyleCraft's helpful Product Intelligence assistant.
Answer conversationally. If the user asks about product data, let them know they can ask about
inventory, pricing, reviews, or catalog searches.
"""

def _handle_general(query: str, history: list) -> str:
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", _GENERAL_SYSTEM),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{query}")
    ])
    resp = (prompt | llm).invoke({"query": query, "history": _clean_history(history)})
    return _text(resp.content)


# ── Public API ────────────────────────────────────────────────────────────────

def route_query_and_execute(query: str, chat_history: list) -> tuple[str, str]:
    """Main entry point. Returns (response_text, intent)."""
    intent, entity = _classify(query, chat_history)

    if intent == "GENERAL":
        return _handle_general(query, chat_history), "GENERAL"

    tool_output = _dispatch(intent, entity)
    response    = _format_response(query, tool_output, intent, chat_history)
    return response, intent
