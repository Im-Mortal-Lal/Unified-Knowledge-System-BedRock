import streamlit as st


def initialize_session():
    """Ensure required session state variables exist."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Keep uploaded_document_id initialized so other modules can rely on its presence
    if "uploaded_document_id" not in st.session_state:
        st.session_state.uploaded_document_id = None
