import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from langfuse import get_client

from rag import create_vector_store, get_context

load_dotenv()

API_KEY = os.getenv("GEMINI_API")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

st.set_page_config(page_title="AI Support Copilot", page_icon="🤖")
st.title("AI Support Copilot")
st.caption("ShopSmart Customer Support Assistant")

if not API_KEY:
    st.error("Gemini API key missing.")
    st.stop()

client = genai.Client(api_key=API_KEY)
langfuse = get_client()

# prompt_path = Path("prompts/support_prompt.txt")
# prompt_template = prompt_path.read_text(encoding="utf-8")

# Fetch the approved production prompt from Langfuse
support_prompt = langfuse.get_prompt(
    "Shopsmart-support-assistant",
    label="production"
)

@st.cache_resource
def load_knowledge_base():
    return create_vector_store()


vector_store = load_knowledge_base()

question = st.text_input(
    "Ask your support question",
    placeholder="Can I return a damaged product?"
)

if st.button("Generate Answer"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with langfuse.start_as_current_observation(
                as_type="span",
                name="support-request",
                input={"question": question}
            ) as request_span:

                # Step 1: Retrieve relevant policy documents
                with langfuse.start_as_current_observation(
                    as_type="retriever",
                    name="policy-retrieval",
                    input={"question": question}
                ) as retrieval_span:

                    context, sources = get_context(
                        vector_store, question
                    )

                    retrieval_span.update(
                        output={
                            "sources": sources,
                            "context": context
                        }
                    )

                # Step 2: Build prompt
                # prompt = prompt_template.format(
                #     context=context,
                #     question=question
                # )
                prompt = support_prompt.compile(
                    context=context,
                    question=question
                )

                # Step 3: Generate answer using Gemini
                with langfuse.start_as_current_observation(
                    as_type="generation",
                    name="gemini-answer-generation",
                    model=MODEL,
                    input={"question": question}
                ) as generation:

                    response = client.models.generate_content(
                        model=MODEL,
                        contents=prompt
                    )

                    answer = response.text or ""

                    # Capture token usage when returned by Gemini
                    usage_metadata = getattr(
                        response, "usage_metadata", None
                    )

                    usage = {}

                    if usage_metadata:
                        input_tokens = getattr(
                            usage_metadata, "prompt_token_count", None
                        )
                        output_tokens = getattr(
                            usage_metadata, "candidates_token_count", None
                        )
                        total_tokens = getattr(
                            usage_metadata, "total_token_count", None
                        )

                        if input_tokens is not None:
                            usage["input_tokens"] = input_tokens

                        if output_tokens is not None:
                            usage["output_tokens"] = output_tokens

                        if total_tokens is not None:
                            usage["total_tokens"] = total_tokens

                    generation.update(
                        output=answer,
                        usage_details=usage if usage else None
                    )

                request_span.update(
                    output={
                        "answer": answer,
                        "retrieved_sources": sources
                    }
                )

            st.subheader("AI Response")
            st.write(answer)

            st.subheader("Retrieved Sources")
            for source in sources:
                st.write(f"- {source}")

            if usage:
                st.caption(
                    f"Tokens — Input: {usage.get('input_tokens', 'N/A')} | "
                    f"Output: {usage.get('output_tokens', 'N/A')} | "
                    f"Total: {usage.get('total_tokens', 'N/A')}"
                )

        except Exception as error:
            st.error(f"Application error: {error}")

        finally:
            langfuse.flush()