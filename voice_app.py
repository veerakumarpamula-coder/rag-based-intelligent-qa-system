
import streamlit as st
import logging
import asyncio

from modules.embeddings import create_embeddings
from modules.retriever import create_vector_store, retrieve_context
from modules.pdf_processor import extract_text_from_pdf
from modules.text_chunker import split_text
from modules.answer_generator import generate_answer
from modules.voice_assistant import (
    transcribe_voice,
    generate_voice_response
)

logging.basicConfig(level=logging.ERROR)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Nexora AI",
    page_icon="🤖",
    layout="wide"
)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "pdf_uploaded" not in st.session_state:
    st.session_state.pdf_uploaded = False

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

# --------------------------------------------------
# CUSTOM STYLE
# --------------------------------------------------

st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #6C63FF;
}
.subtitle {
    text-align: center;
    font-size: 17px;
    color: gray;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🤖 Nexora AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">An AI-Powered Multimodal Knowledge Retrieval and Response System</div>',
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# PDF UPLOAD
# --------------------------------------------------

st.subheader("📄 Upload Your PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    if (
        st.session_state.pdf_name != uploaded_file.name
        or not st.session_state.pdf_uploaded
    ):

        if st.button("Process PDF", type="primary"):

            try:
                with st.spinner("Extracting PDF content..."):

                    pages = extract_text_from_pdf(uploaded_file)

                    if not pages:
                        st.error(
                            "No readable text found in this PDF. "
                            "It may be a scanned document."
                        )
                        st.stop()

                    st.write(
                        "Pages extracted:",
                        len(pages)
                    )

                    chunks = split_text(pages)

                    if not chunks:
                        st.error("No text chunks were created.")
                        st.stop()

                    st.write(
                        "Text chunks created:",
                        len(chunks)
                    )

                    embeddings = create_embeddings(chunks)

                    if embeddings is None:
                        st.error("Embedding generation failed.")
                        st.stop()

                    vector_store = create_vector_store(
                        chunks,
                        embeddings
                    )

                    if vector_store is None:
                        st.error("Vector store creation failed.")
                        st.stop()

                    st.session_state.vector_store = vector_store
                    st.session_state.pdf_uploaded = True
                    st.session_state.pdf_name = uploaded_file.name

                    st.success(
                        f"Successfully processed {uploaded_file.name}!"
                    )

            except Exception as e:
                logging.exception("PDF processing error")

                st.error(
                    f"PDF processing failed: {type(e).__name__}: {e}"
                )

    elif st.session_state.pdf_uploaded:

        st.success(
            f"PDF ready: {st.session_state.pdf_name}"
        )

        if st.button("Remove PDF"):
            st.session_state.vector_store = None
            st.session_state.pdf_uploaded = False
            st.session_state.pdf_name = None
            st.rerun()

st.divider()

# --------------------------------------------------
# AI ANSWER FUNCTION
# --------------------------------------------------

def get_ai_answer(question):

    if st.session_state.vector_store is not None:

        context = retrieve_context(
            question,
            st.session_state.vector_store
        )

        return generate_answer(question, context)

    return generate_answer(question, "")


# --------------------------------------------------
# CHAT TABS
# --------------------------------------------------

text_tab, voice_tab, history_tab = st.tabs(
    ["💬 Text Chat", "🎤 Voice Assistant", "📚 Chat History"]
)

# --------------------------------------------------
# TEXT CHAT
# --------------------------------------------------

with text_tab:

    st.subheader("💬 Ask Nexora AI")

    question = st.text_area(
        "Enter your question:",
        placeholder="Example: What is Python?",
        height=100
    )

    if st.button("Generate Answer", type="primary"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner("Nexora AI is thinking..."):

                try:
                    answer = get_ai_answer(question)

                    st.session_state.messages.append({
                        "question": question,
                        "answer": answer,
                        "type": "Text"
                    })

                    st.markdown("### 🤖 Nexora AI Answer")
                    st.write(answer)

                except Exception as e:

                    logging.exception("Text chat error")

                    st.error(
                        f"Chat error: {type(e).__name__}: {e}"
                    )


# --------------------------------------------------
# VOICE ASSISTANT
# --------------------------------------------------

with voice_tab:

    st.subheader("🎤 Talk to Nexora AI")

    language = st.selectbox(
        "Choose response language:",
        ["English", "Telugu"]
    )

    audio_file = st.audio_input(
        "Record your question"
    )

    if audio_file is not None:

        if st.button("Process Voice", type="primary"):

            try:

                with st.spinner("Converting your voice to text..."):

                    transcribed_text = transcribe_voice(audio_file)

                if not transcribed_text.strip():

                    st.warning("Could not recognize your speech.")

                else:

                    st.success("Voice recognized successfully!")

                    st.write(
                        "**Your question:**",
                        transcribed_text
                    )

                    with st.spinner("Generating answer..."):

                        answer = get_ai_answer(transcribed_text)

                    st.markdown("### 🤖 Nexora AI Answer")

                    st.write(answer)

                    st.session_state.messages.append({
                        "question": transcribed_text,
                        "answer": answer,
                        "type": "Voice"
                    })

                    voice_language = (
                        "te" if language == "Telugu" else "en"
                    )

                    with st.spinner("Generating voice response..."):

                        audio_response = asyncio.run(
                            generate_voice_response(
                                answer,
                                voice_language
                            )
                        )

                    if audio_response:

                        st.audio(
                            audio_response,
                            format="audio/mp3"
                        )

            except Exception as e:

                logging.exception("Voice assistant error")

                st.error(
                    f"Voice error: {type(e).__name__}: {e}"
                )


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

with history_tab:

    st.subheader("📚 Your Chat History")

    if st.session_state.messages:

        for index, message in enumerate(
            reversed(st.session_state.messages),
            start=1
        ):

            st.markdown(
                f"**Question {index} ({message['type']}):**"
            )

            st.write(message["question"])

            st.markdown("**🤖 Answer:**")

            st.write(message["answer"])

            st.divider()

        if st.button("Clear Chat History"):

            st.session_state.messages = []

            st.success("Chat history cleared!")

            st.rerun()

    else:

        st.info("Your chat history will appear here.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center>🚀 Powered by Nexora AI | "
    "Intelligent AI Assistant</center>",
    unsafe_allow_html=True
)

