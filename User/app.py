import streamlit as st

from ui.sidebar import render_sidebar
from ui.chat import render_chat
from state.session import initialize_session


st.set_page_config(
    page_title="Company Chatbot",
    layout="centered"
)

st.title("Company Chatbot")

st.write("Ask questions about company documents.")

# Initialize session state
initialize_session()

# Render sidebar (document selection / upload)
selected_document_ids = render_sidebar()

# Render chat UI and handle interactions
render_chat(selected_document_ids)
