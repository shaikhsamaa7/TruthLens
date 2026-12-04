import streamlit as st


def apply_style():
    st.markdown(
        """
        <style>
        /* UI polish goes here */
        </style>
        """,
        unsafe_allow_html=True,
    )