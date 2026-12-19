
import streamlit as st
import asyncio
from modules.voice_assistant import (
    transcribe_voice,
    generate_voice_response
)
from modules.embeddings import model
from modules.retriever import retrieve_context
from modules.answer_generator import (
    generate_answer,
    generate_general_answer
)

st.set_page_config(
    page_title="Voice AI Document Assistant",
    page_icon="🎙️",
    layout="wide"
)

st.title("🎙️ Voice-Based AI Document Assistant")
st.write("Speak your question and hear the AI answer.")

if "voice_history" not in st.session_state:
    st.session_state.voice_history = []

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "index" not in st.session_state:
    st.session_state.index = None

st.subheader("📄 Upload PDF")

uploaded_files = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    from modules.pdf_processor import extract_text_from_pdf
    from modules.text_chunker import split_text
    from modules.embeddings import create_embeddings
    from modules.retriever import create_vector_store

    if st.button("Process PDF Documents"):
        all_pages = []

        for pdf in uploaded_files:
            all_pages.extend(extract_text_from_pdf(pdf))

        chunks = split_text(all_pages)

        if chunks:
            embeddings = create_embeddings(chunks)
            index, chunks = create_vector_store(
                embeddings, chunks
            )

            st.session_state.chunks = chunks
            st.session_state.index = index

            st.success("PDF documents processed successfully!")
        else:
            st.error("No readable text found in the PDFs.")

st.divider()

st.subheader("🎤 Ask Using Your Voice")

language = st.selectbox(
    "Choose answer voice",
    ["English", "Telugu"],
)

language_code = "en" if language == "English" else "te"

audio_question = st.audio_input("Record your question")

if audio_question:
    if st.button("Convert Voice to Question"):
        try:
            question = transcribe_voice(audio_question)

            st.session_state.voice_question = question

            st.success("Your question:")
            st.write(question)

        except Exception as error:
            st.error(f"Voice recognition failed: {error}")

if "voice_question" in st.session_state:
    question = st.session_state.voice_question

    if st.button("Generate AI Answer"):
        try:
            if (
                st.session_state.index is not None
                and st.session_state.chunks
            ):
                contexts = retrieve_context(
                    question,
                    model,
                    st.session_state.index,
                    st.session_state.chunks
                )

                context = "\n\n".join(
                    item["text"] for item in contexts
                )

                answer = generate_answer(question, context)
            else:
                answer = generate_general_answer(question)

            st.session_state.voice_history.append({
                "question": question,
                "answer": answer
            })

            st.session_state.latest_voice_answer = answer

        except Exception as error:
            st.error(f"AI answer failed: {error}")

if "latest_voice_answer" in st.session_state:
    st.subheader("🤖 AI Answer")

    st.write(st.session_state.latest_voice_answer)

    if st.button("🔊 Speak Answer"):
        try:
            audio = asyncio.run(
                generate_voice_response(
                    st.session_state.latest_voice_answer,
                    language_code
                )
            )

            if audio:
                st.audio(audio.getvalue(), format="audio/mp3")

        except Exception as error:
            st.error(f"Voice output failed: {error}")

st.divider()

st.subheader("💬 Voice Conversation History")

for item in reversed(st.session_state.voice_history):
    with st.expander(item["question"]):
        st.write(item["answer"])

