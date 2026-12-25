import streamlit as st

from client import call

st.title("Inference history")
st.dataframe(call("GET", "/history").json())
