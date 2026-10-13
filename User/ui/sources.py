import streamlit as st


def render_sources(sources):

    if not sources:
        return


    with st.expander(
        f"Sources ({len(sources)})"
    ):

        for source in sources:

            filename = source.get(
                "filename",
                "Unknown"
            )

            score = source.get(
                "score",
                0
            )

            st.write(
                f"Document: {filename}"
            )

            st.write(
                f"Similarity: {score:.3f}"
            )

            st.divider()