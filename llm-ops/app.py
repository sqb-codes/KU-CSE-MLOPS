import os
import streamlit as st
from dotenv import load_dotenv
from google import genai

# Load environment variables from .env file
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Configure the Streamlit app
st.set_page_config(
    page_title="Gemini LLM Ops",
    page_icon="🤖",
    layout="centered",
)

st.title("AI Support Copilot")
st.caption("Your AI-Powered customer support assistant")

if not API_KEY:
    st.error("Please set the GEMINI_API_KEY environment variable.")
    st.stop()

client = genai.Client(api_key=API_KEY)

question = st.text_input(
    "Ask your support question:",
    placeholder="Can I return a damaged product?",
)

if st.button("Generate Reponse"):
    if question:
        with st.spinner("Generating response..."):
            try:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=question,
                )
                st.subheader("Response:")
                st.write(response.text)
            except Exception as e:
                st.error(f"Error generating response: {e}")
    else:
        st.warning("Please enter a question before generating a response.")