import streamlit as st

from services.api_service import chat_with_documents
from ui.sources import render_sources


def render_chat(document_ids):

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    st.title("Company Chatbot")

    st.write(
        "Ask questions about the available company documents."
    )


    # --------------------------------------------------------
    # Chat history
    # --------------------------------------------------------

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.write(
                message["content"]
            )

            if message["role"] == "assistant":

                render_sources(
                    message.get("sources", [])
                )


    # --------------------------------------------------------
    # Chat input
    # --------------------------------------------------------

    question = st.chat_input(
        "Ask a question about the company documents..."
    )


    if not question:

        return


    # --------------------------------------------------------
    # Check documents
    # --------------------------------------------------------

    if not document_ids:

        st.warning(
            "No documents are available."
        )

        return


    # --------------------------------------------------------
    # User message
    # --------------------------------------------------------

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })


    with st.chat_message("user"):

        st.write(question)


    # --------------------------------------------------------
    # RAG
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching company documents..."
        ):

            try:

                result = chat_with_documents(
                    question=question,
                    document_ids=document_ids
                )


                answer = result["answer"]

                sources = result.get(
                    "sources",
                    []
                )


                st.write(answer)

                render_sources(
                    sources
                )


                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })


            except Exception as e:

                st.error(
                    f"Could not process question: {e}"
                )