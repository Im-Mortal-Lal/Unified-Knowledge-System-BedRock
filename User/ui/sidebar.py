import streamlit as st

from services.api_service import get_documents


def render_sidebar():
    """Display available documents and return all document IDs."""

    with st.sidebar:

        st.header("Available Documents")

        try:
            documents = get_documents()

        except Exception as e:

            st.error(
                f"Could not connect to backend: {e}"
            )

            return []


        if not documents:

            st.warning(
                "No documents found."
            )

            return []


        st.caption(
            f"{len(documents)} document(s) available"
        )


        st.divider()


        for document in documents:

            st.write(
                f"• {document['filename']}"
            )


        return [
            document["document_id"]
            for document in documents
        ]