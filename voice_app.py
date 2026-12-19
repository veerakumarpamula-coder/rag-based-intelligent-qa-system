
import streamlit as st
import logging
import asyncio
from modules.embeddings import model, create_embeddings
from modules.retriever import create_vector_store, retrieve_context
from modules.pdf_processor import extract_text_from_pdf
from modules.text_chunker import chunk_text
from modules.answer_generator import generate_answer
from modules.voice_assistant import transcribe_voice, generate_voice_response

# Logging: technical details stay in server logs
logging.basicConfig(level=logging.ERROR)

st.set_page_config(
    page_title="Nexora AI",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Nexora AI")
st.caption("AI-Powered Multimodal Knowledge Retrieval and Response System")

# Session state
defaults = {
    "messages": [],
    "vector_store": None,
    "pdf_uploaded": False,
    "document_text": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def show_friendly_error(message):
    st.error(message)


# Sidebar: PDF upload
with st.sidebar:
    st.header("📄 Knowledge Base")

    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"]
    )

    if uploaded_file is not None:
        if st.button("Process PDF", use_container_width=True):
            try:
                with st.spinner("Processing your document..."):
                    text = extract_text_from_pdf(uploaded_file)

                    if not text or not text.strip():
                        show_friendly_error(
                            "No readable text was found in this PDF."
                        )
                    else:
                        chunks = chunk_text(text)
                        embeddings = create_embeddings(chunks)
                        st.session_state.vector_store = create_vector_store(
                            chunks, embeddings
                        )
                        st.session_state.document_text = text
                        st.session_state.pdf_uploaded = True

                        st.success("PDF processed successfully!")

            except Exception:
                logging.exception("PDF processing failed")
                show_friendly_error(
                    "We couldn't process your PDF. Please try another file."
                )

    if st.session_state.pdf_uploaded:
        st.success("Knowledge base is ready")


# Language selection
language = st.selectbox(
    "Choose your language",
    ["English", "Telugu"]
)

language_code = "en" if language == "English" else "te"


def get_ai_answer(question):
    if st.session_state.vector_store is not None:
        context = retrieve_context(
            question,
            st.session_state.vector_store
        )
        return generate_answer(question, context)

    return generate_answer(question, "")


def save_answer(question, answer):
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )


# Main interface
text_tab, voice_tab, history_tab = st.tabs(
    ["💬 Text Chat", "🎤 Voice Assistant", "📚 Chat History"]
)


# Text chat
with text_tab:
    st.subheader("Ask Nexora AI")

    question = st.text_area(
        "Enter your question",
        placeholder="Ask anything about your PDF or any general topic..."
    )

    if st.button("Generate Answer", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("Generating your answer..."):
                    answer = get_ai_answer(question)

                if answer:
                    st.markdown("### Answer")
                    st.write(answer)
                    save_answer(question, answer)
                else:
                    show_friendly_error(
                        "We couldn't generate an answer. Please try again."
                    )

            except Exception:
                logging.exception("Text answer generation failed")
                show_friendly_error(
                    "We couldn't generate your answer right now. "
                    "Please try again in a moment."
                )


# Voice assistant
with voice_tab:
    st.subheader("Talk with Nexora AI")

    audio_file = st.audio_input("Record your question")

    if audio_file is not None:
        if st.button("Process Voice", type="primary"):
            try:
                with st.spinner("Understanding your voice..."):
                    question = transcribe_voice(audio_file)

                if question:
                    st.write("**Your question:**")
                    st.write(question)

                    with st.spinner("Generating your answer..."):
                        answer = get_ai_answer(question)

                    if answer:
                        st.write("### AI Answer")
                        st.write(answer)
                        save_answer(question, answer)

                        st.session_state.voice_answer = answer
                    else:
                        show_friendly_error(
                            "We couldn't generate an answer right now."
                        )
                else:
                    show_friendly_error(
                        "We couldn't understand your recording. Please try again."
                    )

            except Exception:
                logging.exception("Voice processing failed")
                show_friendly_error(
                    "Voice processing is unavailable right now. "
                    "Please try again."
                )

    if st.session_state.get("voice_answer"):
        if st.button("🔊 Speak Answer"):
            try:
                with st.spinner("Preparing voice response..."):
                    audio = asyncio.run(
                        generate_voice_response(
                            st.session_state.voice_answer,
                            language_code
                        )
                    )

                if audio:
                    st.audio(audio, format="audio/mp3")
                else:
                    show_friendly_error(
                        "Voice output is unavailable right now."
                    )

            except Exception:
                logging.exception("Voice output failed")
                show_friendly_error(
                    "We couldn't play the voice response. Please try again."
                )


# Chat history
with history_tab:
    st.subheader("Conversation History")

    if st.session_state.messages:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    else:
        st.info("Your conversation history will appear here.")


st.divider()
st.caption(
    "Nexora AI | Intelligent Knowledge Retrieval and Multimodal AI Assistant"
)

