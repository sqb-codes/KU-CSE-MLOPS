import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pathlib import Path
from rag import create_vector_store, retrieve_documents, get_context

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

# Load prompt templates
prompt_path = Path("prompts/support_prompt.txt")
prompt_template = prompt_path.read_text(encoding="utf-8")

# Create a vector store once per streamlit session
@st.cache_resource
def load_knowledge_base():
    return create_vector_store()

vector_store = load_knowledge_base()

question = st.text_input(
    "Ask your support question:",
    placeholder="Can I return a damaged product?",
)

if st.button("Generate Reponse"):
    if question:
        with st.spinner("Generating response..."):
            try:
                context, sources = get_context(vector_store, question)
                prompt = prompt_template.format(context=context, question=question)

                response = client.models.generate_content(
                    model=MODEL,
                    contents=prompt,
                )
                st.subheader("AI Response:")
                st.write(response.text)
                if sources:
                    st.subheader("Sources:")
                    for source in sources:
                        st.write(f"- {source}")
                else:
                    st.info("No sources found for the response.")
            except Exception as e:
                st.error(f"Error generating response: {e}")
    else:
        st.warning("Please enter a question before generating a response.")