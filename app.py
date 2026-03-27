import streamlit as st
import pandas as pd
from langchain_core.messages import HumanMessage, AIMessage

from tools import get_daily_briefing, get_catalog_summary
from agent import route_query_and_execute

@st.cache_data(show_spinner=False)
def cached_daily_briefing():
    return get_daily_briefing()

@st.cache_data(show_spinner=False)
def cached_catalog_summary():
    return get_catalog_summary()

# Page config
st.set_page_config(page_title="StyleCraft Product Intelligence", page_icon="👗", layout="wide")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "daily_briefing" not in st.session_state:
    st.session_state.daily_briefing = None
if "catalog_summary" not in st.session_state:
    st.session_state.catalog_summary = None

def init_app_data():
    if not st.session_state.daily_briefing:
        with st.spinner("Generating Daily Briefing..."):
            st.session_state.daily_briefing = cached_daily_briefing()
            st.session_state.catalog_summary = cached_catalog_summary()

def clear_chat():
    st.session_state.messages = []
    # Clear Streamlit cache so briefing re-runs
    cached_daily_briefing.clear()
    cached_catalog_summary.clear()
    st.session_state.daily_briefing = None
    st.session_state.catalog_summary = None

init_app_data()

# --- SIDEBAR ---
with st.sidebar:
    st.title("👗 StyleCraft Menu")
    
    st.button("Clear Chat 🗑️", on_click=clear_chat)
    
    st.divider()
    cat_filter = st.selectbox(
        "Category Filter",
        ["All Categories", "Tops", "Dresses", "Bottoms", "Outerwear", "Accessories"]
    )
    # Storing category filter in session state simply, though passing it directly to prompt is better.
    # We mainly rely on the LLM to use the category from user query.
    
    st.divider()
    st.subheader("📊 Catalog Summary")
    if st.session_state.catalog_summary:
        summary = st.session_state.catalog_summary
        col1, col2 = st.columns(2)
        col1.metric("Total SKUs", summary["total_skus"])
        col2.metric("Critical Stock", summary["critical_skus"], delta_color="inverse")
        col1.metric("Avg Margin", f"{summary['avg_margin']}%")
        col2.metric("Avg Rating", f"{summary['avg_rating']} ⭐")

# --- MAIN APP ---
st.title("StyleCraft Product Intelligence Agent 🧠")

# Daily Briefing Panel
if st.session_state.daily_briefing:
    db = st.session_state.daily_briefing
    with st.expander("📈 **Daily Briefing (Startup Scan)**", expanded=(len(st.session_state.messages) == 0)):
        st.write("#### 🚨 Top 3 Critically Low-Stock Products")
        for item in db.get("critical_stock", []):
            st.warning(f"**{item['name']}** - {item['days']} days left. Est Risk: ₹{item['risk']}")
            
        st.write("#### 👎 Worst-Rated Product")
        worst = db.get("worst_product", {})
        st.error(f"**{worst.get('name')}** ({worst.get('rating')} ⭐)\n\n*Why:* {worst.get('reason')}")
        
        p_flag = db.get("pricing_flag")
        if p_flag:
            st.write("#### 💸 Pricing Flag")
            st.info(f"**{p_flag.get('name')}** - Low Margin: {p_flag.get('margin')}%\n\n*Action:* {p_flag.get('suggested_action')}")


# Chat window
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# Input
if prompt := st.chat_input("Ask StyleCraft Agent anything..."):
    # Append user question
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)
        
    with st.chat_message("assistant"):
        with st.spinner("Thinking & Analyzing Data..."):
            try:
                # Add category context if not All Categories
                if cat_filter != "All Categories":
                    query_context = f"[User has selected '{cat_filter}' filter in UI] {prompt}"
                else:
                    query_context = prompt
                    
                response_text, intent = route_query_and_execute(query_context, st.session_state.messages[:-1])
                
                st.markdown(f"*(Routed via **{intent}** handler)*")
                st.markdown(response_text)
                st.session_state.messages.append(AIMessage(content=response_text))
            except Exception as e:
                err_msg = f"Sorry, I encountered an error connecting to the LLM or processing your request: {e}\n\nPlease make sure your GEMINI_API_KEY is set in the `.env` file."
                st.error(err_msg)
                st.session_state.messages.append(AIMessage(content=err_msg))

