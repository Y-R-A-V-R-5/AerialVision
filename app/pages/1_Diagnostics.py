import streamlit as st

from client import call

st.title("Measured results")
data = call("GET", "/metrics").json()
if not data:
    st.info("No evaluation runs yet.")
for name, value in data.items():
    st.subheader(name)
    st.dataframe(value) if isinstance(value, list) else st.json(value)
