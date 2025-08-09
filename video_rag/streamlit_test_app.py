import streamlit as st

st.title("Test App")
st.write("If you see this, the app is working!")

if st.button("Test"):
    st.write("Button works!")