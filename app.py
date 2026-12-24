"""Local Streamlit care console (synthetic knowledge base)."""
import json
from pathlib import Path
import streamlit as st
from guards import guard
from rag import chunk_store,answer
from mock_llm import FALLBACK,REFUSAL

st.title("Airtel Care and Retention Desk")
st.caption("Offline demo using fictional telecom policies")
st.info("Ask about the fictional telecom policies. General chat, greetings and unsupported questions intentionally get the fallback response.")
st.markdown("**Try:** What is the early closure fee on a two year contract?")
choice=json.loads(Path("outputs/rag_choice.json").read_text())


@st.cache_resource
def get_store(strategy):
    return chunk_store(strategy)


if "history" not in st.session_state:
    st.session_state.history=[]
question=st.text_input("Ask the care desk",key="question")
if st.button("Ask",key="ask"):
    decision=guard(question)
    if decision!="allow":
        outcome=f"Blocked: {decision}"
        st.warning(outcome)
    else:
        outcome=answer(question,get_store(choice["strategy"]),choice["k"],choice["threshold"])
        if outcome in (FALLBACK,REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append((question,outcome))
st.sidebar.header("History")
for query,response in reversed(st.session_state.history):
    st.sidebar.markdown(f"**Question:** {query}")
    st.sidebar.markdown(response)
    st.sidebar.divider()
