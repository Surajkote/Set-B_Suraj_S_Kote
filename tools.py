import pandas as pd
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os
import json
from dotenv import load_dotenv

load_dotenv()

# ── Load datasets ──────────────────────────────────────────────────────────────
_data_dir = os.path.dirname(os.path.abspath(__file__))

try:
    df_products = pd.read_csv(os.path.join(_data_dir, "Set-B retailmind_products.csv"))
    df_reviews  = pd.read_csv(os.path.join(_data_dir, "Set-B retailmind_reviews.csv"))
except Exception as e:
    print(f"[ERROR] Loading datasets failed: {e}")
    df_products = pd.DataFrame()
    df_reviews  = pd.DataFrame()


def _get_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.environ.get("GROQ_API_KEY")
    )


# ── Tool functions (all return plain strings for Groq ToolMessage compatibility) ──

def search_products(query: str, category: str = None) -> str:
    """Search products by name/keyword with optional category filter. Returns top 5 matches."""
    if df_products.empty:
        return "Error: product dataset not loaded."

    df = df_products.copy()
    if category and category.lower() not in ("all categories", "none", ""):
        df = df[df['category'].str.lower() == category.lower()]

    if query and query.lower() not in ("", "all", "any"):
        df = df[df['product_name'].str.contains(query, case=False, na=False)]

    if df.empty:
        return f"No products found matching '{query}'" + (f" in category '{category}'" if category else "") + "."

    rows = df.head(5)[['product_id', 'product_name', 'category', 'price', 'stock_quantity', 'avg_rating']]
    lines = ["**Search Results:**"]
    for _, r in rows.iterrows():
        lines.append(
            f"- **{r['product_name']}** (ID: {r['product_id']}) | "
            f"Category: {r['category']} | Price: ₹{r['price']} | "
            f"Stock: {r['stock_quantity']} units | Rating: {r['avg_rating']}⭐"
        )
    return "\n".join(lines)


def get_inventory_health(product_id: str) -> str:
    """Get inventory health for a product: stock, days-to-stockout, and status (Critical/Low/Healthy)."""
    if df_products.empty:
        return "Error: dataset not loaded."

    prod = df_products[df_products['product_id'] == product_id]
    if prod.empty:
        return f"Product ID '{product_id}' not found. Use search_products to find the correct ID."

    r = prod.iloc[0]
    stock     = int(r['stock_quantity'])
    avg_sales = float(r['avg_daily_sales'])
    days_to_stockout = (stock / avg_sales) if avg_sales > 0 else float('inf')

    if days_to_stockout < 7:
        status = "🔴 CRITICAL"
    elif days_to_stockout <= 14:
        status = "🟡 LOW"
    else:
        status = "🟢 HEALTHY"

    days_str = f"{days_to_stockout:.1f}" if days_to_stockout != float('inf') else "∞"
    return (
        f"**Inventory Health — {r['product_name']} ({product_id})**\n"
        f"- Status: {status}\n"
        f"- Current Stock: {stock} units\n"
        f"- Avg Daily Sales: {avg_sales} units/day\n"
        f"- Days to Stockout: {days_str} days\n"
        f"- Reorder Level: {r.get('reorder_level', 'N/A')} units"
    )


def get_pricing_analysis(product_id: str) -> str:
    """Get pricing intelligence for a product: gross margin %, price positioning, and low-margin flag."""
    if df_products.empty:
        return "Error: dataset not loaded."

    prod = df_products[df_products['product_id'] == product_id]
    if prod.empty:
        return f"Product ID '{product_id}' not found. Use search_products to find the correct ID."

    r   = prod.iloc[0]
    price = float(r['price'])
    cost  = float(r['cost'])
    cat   = r['category']

    gross_margin   = ((price - cost) / price) * 100 if price > 0 else 0
    cat_avg_price  = df_products[df_products['category'] == cat]['price'].mean()

    if price > 1.2 * cat_avg_price:
        positioning = "Premium"
    elif price < 0.8 * cat_avg_price:
        positioning = "Budget"
    else:
        positioning = "Mid-Range"

    flag = " ⚠️ MARGIN BELOW 20% — consider repricing or cost reduction!" if gross_margin < 20 else ""
    return (
        f"**Pricing Analysis — {r['product_name']} ({product_id})**\n"
        f"- Selling Price: ₹{price:.2f}\n"
        f"- Cost Price: ₹{cost:.2f}\n"
        f"- **Gross Margin: {gross_margin:.2f}%**{flag}\n"
        f"- Price Positioning: {positioning} (category avg: ₹{cat_avg_price:.2f})"
    )


def get_review_insights(product_id: str) -> str:
    """Summarize customer reviews for a product using an LLM — returns sentiment, rating, and key themes."""
    if df_reviews.empty or df_products.empty:
        return "Error: dataset not loaded."

    prod = df_products[df_products['product_id'] == product_id]
    if prod.empty:
        return f"Product ID '{product_id}' not found. Use search_products to find the correct ID."

    r            = prod.iloc[0]
    avg_rating   = float(r['avg_rating'])
    total_reviews = int(r['review_count'])
    prod_reviews = df_reviews[df_reviews['product_id'] == product_id]

    if prod_reviews.empty:
        return (
            f"**Review Insights — {r['product_name']} ({product_id})**\n"
            f"- Avg Rating: {avg_rating}⭐ | Total Reviews: {total_reviews}\n"
            f"- No review text available in dataset."
        )

    review_texts = "\n".join(prod_reviews['review_text'].dropna().head(15).tolist())

    try:
        llm = _get_llm()
        prompt = PromptTemplate.from_template(
            "You are a retail product analyst. Analyze the following customer reviews.\n"
            "Reviews:\n{reviews}\n\n"
            "Respond with ONLY a valid JSON object in this exact format:\n"
            '{{"sentiment_summary": "2-sentence summary", "positive_themes": ["theme1", "theme2"], "negative_themes": ["theme1", "theme2"]}}'
        )
        result = (prompt | llm).invoke({"reviews": review_texts}).content
        # Strip code fences if present
        clean = result.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(clean)
        pos = ", ".join(parsed.get("positive_themes", []))
        neg = ", ".join(parsed.get("negative_themes", []))
        return (
            f"**Review Insights — {r['product_name']} ({product_id})**\n"
            f"- Avg Rating: {avg_rating}⭐ | Total Reviews: {total_reviews}\n"
            f"- Sentiment: {parsed.get('sentiment_summary', 'N/A')}\n"
            f"- ✅ Positive Themes: {pos or 'None identified'}\n"
            f"- ❌ Negative Themes: {neg or 'None identified'}"
        )
    except Exception as e:
        return (
            f"**Review Insights — {r['product_name']} ({product_id})**\n"
            f"- Avg Rating: {avg_rating}⭐ | Total Reviews: {total_reviews}\n"
            f"- Could not generate LLM summary: {e}"
        )


def get_category_performance(category: str) -> str:
    """Get aggregated performance metrics for a product category."""
    if df_products.empty:
        return "Error: dataset not loaded."

    df = df_products.copy()
    if category.lower() != "all categories":
        df = df[df['category'].str.lower() == category.lower()]

    if df.empty:
        return f"No products found in category '{category}'."

    df = df.copy()
    df['margin']          = ((df['price'] - df['cost']) / df['price']) * 100
    df['days_to_stockout'] = df.apply(
        lambda x: x['stock_quantity'] / x['avg_daily_sales'] if x['avg_daily_sales'] > 0 else 99999, axis=1
    )
    df['revenue_gen'] = df['price'] * df['avg_daily_sales']

    total_skus   = len(df)
    avg_rating   = df['avg_rating'].mean()
    avg_margin   = df['margin'].mean()
    total_stock  = int(df['stock_quantity'].sum())
    low_crit     = int((df['days_to_stockout'] < 14).sum())

    top3 = df.nlargest(3, 'revenue_gen')[['product_name', 'revenue_gen']]
    top3_lines = [f"  {i+1}. {row['product_name']} (₹{row['revenue_gen']:.2f}/day)" for i, (_, row) in enumerate(top3.iterrows())]

    return (
        f"**Category Performance — {category}**\n"
        f"- Total SKUs: {total_skus}\n"
        f"- Avg Rating: {avg_rating:.2f}⭐\n"
        f"- Avg Gross Margin: {avg_margin:.2f}%\n"
        f"- Total Stock Units: {total_stock}\n"
        f"- Low/Critical Stock Items: {low_crit}\n"
        f"- Top 3 Revenue Generators:\n" + "\n".join(top3_lines)
    )


def generate_restock_alert(threshold_days: int = 7) -> str:
    """Scan all products and return those at risk of stockout within threshold_days, sorted by urgency."""
    if df_products.empty:
        return "Error: dataset not loaded."

    df = df_products.copy()
    df['days_to_stockout'] = df.apply(
        lambda x: x['stock_quantity'] / x['avg_daily_sales'] if x['avg_daily_sales'] > 0 else float('inf'), axis=1
    )

    at_risk = df[df['days_to_stockout'] <= threshold_days].sort_values('days_to_stockout')

    if at_risk.empty:
        return f"✅ No products at risk of stockout within {threshold_days} days."

    lines = [f"**⚠️ Restock Alert — Products at risk within {threshold_days} days ({len(at_risk)} items):**"]
    for _, row in at_risk.iterrows():
        shortfall       = max(0, (row['avg_daily_sales'] * threshold_days) - row['stock_quantity'])
        revenue_at_risk = row['price'] * shortfall
        status = "🔴 CRITICAL" if row['days_to_stockout'] < 7 else "🟡 LOW"
        lines.append(
            f"- {status} **{row['product_name']}** (ID: {row['product_id']}) | "
            f"{row['days_to_stockout']:.1f} days left | "
            f"Revenue at risk: ₹{revenue_at_risk:.2f}"
        )
    return "\n".join(lines)


# ── Daily Briefing (LLM-powered worst product summary) ──────────────────────────

def get_daily_briefing() -> dict:
    if df_products.empty:
        return {}

    df = df_products.copy()
    df['days_to_stockout'] = df.apply(
        lambda x: x['stock_quantity'] / x['avg_daily_sales'] if x['avg_daily_sales'] > 0 else 99999, axis=1
    )

    # Top 3 critically low-stock
    critical = df[df['days_to_stockout'] < 7].nsmallest(3, 'days_to_stockout')
    critical_list = []
    for _, row in critical.iterrows():
        shortfall = max(0, (row['avg_daily_sales'] * 7) - row['stock_quantity'])
        critical_list.append({
            "name": row['product_name'],
            "days": round(row['days_to_stockout'], 1),
            "risk": round(row['price'] * shortfall, 2)
        })

    # Worst rated product
    worst = df.nsmallest(1, 'avg_rating').iloc[0]
    prod_reviews = df_reviews[df_reviews['product_id'] == worst['product_id']]
    worst_reason = "No reviews available."
    if not prod_reviews.empty:
        try:
            texts = "\n".join(prod_reviews['review_text'].dropna().head(10).tolist())
            prompt = PromptTemplate.from_template(
                "In ONE sentence, explain the main reason customers are unhappy, based on these reviews:\n{reviews}"
            )
            worst_reason = (_get_llm() | (lambda m: m.content)).invoke(
                (prompt).format_prompt(reviews=texts).to_messages()[0].content
            ) if False else (prompt | _get_llm()).invoke({"reviews": texts}).content.strip()
        except Exception as e:
            worst_reason = f"Could not generate summary ({e})"

    # Pricing flag: lowest gross margin < 25%
    df['margin'] = ((df['price'] - df['cost']) / df['price']) * 100
    lm = df.nsmallest(1, 'margin').iloc[0]
    pricing_flag = None
    if lm['margin'] < 25:
        pricing_flag = {
            "name": lm['product_name'],
            "margin": round(lm['margin'], 2),
            "suggested_action": f"Consider increasing price or reducing cost for '{lm['product_name']}' (margin: {lm['margin']:.1f}%)."
        }

    return {
        "critical_stock": critical_list,
        "worst_product": {
            "name": worst['product_name'],
            "rating": float(worst['avg_rating']),
            "reason": worst_reason
        },
        "pricing_flag": pricing_flag
    }


def get_catalog_summary() -> dict:
    if df_products.empty:
        return {"total_skus": 0, "critical_skus": 0, "avg_margin": 0.0, "avg_rating": 0.0}

    df = df_products.copy()
    df['days_to_stockout'] = df.apply(
        lambda x: x['stock_quantity'] / x['avg_daily_sales'] if x['avg_daily_sales'] > 0 else 99999, axis=1
    )
    df['margin'] = ((df['price'] - df['cost']) / df['price']) * 100
    return {
        "total_skus":   len(df),
        "critical_skus": int((df['days_to_stockout'] < 7).sum()),
        "avg_margin":   round(df['margin'].mean(), 2),
        "avg_rating":   round(df['avg_rating'].mean(), 2)
    }
