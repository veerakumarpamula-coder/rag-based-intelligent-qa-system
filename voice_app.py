

import streamlit as st
import asyncio

from modules.voice_assistant import (
    transcribe_voice,
    generate_voice_response
)

from modules.embeddings import (
    model,
    create_embeddings
)

from modules.retriever import (
    retrieve_context,
    create_vector_store
)

from modules.answer_generator import (
    generate_answer,
    generate_general_answer
)

from modules.pdf_processor import extract_text_from_pdf
from modules.text_chunker import split_text


# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Intelligent AI Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Intelligent AI Document Assistant")

st.write(
    "Upload PDFs, ask questions using text or voice, "
    "and receive AI-powered answers."
)


# ---------------------------------
# SESSION STATE
# ---------------------------------

defaults = {
    "voice_history": [],
    "chunks": [],
    "index": None,
    "latest_question": "",
    "latest_answer": "",
    "audio_answer": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------
# PDF UPLOAD
# ---------------------------------

st.header("📄 Upload Your Documents")

uploaded_files = st.file_uploader(
    "Choose PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("📚 Process PDF Documents"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")

    else:
        try:
            with st.spinner("Processing your documents..."):

                all_pages = []

                for pdf in uploaded_files:
                    all_pages.extend(
                        extract_text_from_pdf(pdf)
                    )

                chunks = split_text(all_pages)

                if chunks:
                    embeddings = create_embeddings(chunks)

                    index, chunks = create_vector_store(
                        embeddings,
                        chunks
                    )

                    st.session_state.index = index
                    st.session_state.chunks = chunks

                    st.success(
                        "PDF documents processed successfully!"
                    )

                else:
                    st.warning(
                        "No readable text found in the PDF."
                    )

        except Exception as error:
            st.error(f"PDF processing error: {error}")


st.divider()


# ---------------------------------
# LANGUAGE SELECTION
# ---------------------------------

st.header("🌐 Answer Language")

language = st.selectbox(
    "Choose the language for spoken answers",
    ["English", "Telugu"]
)

language_code = (
    "en" if language == "English" else "te"
)


# ---------------------------------
# COMMON AI ANSWER FUNCTION
# ---------------------------------

def get_ai_answer(question):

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

        return generate_answer(question, context)

    return generate_general_answer(question)


def save_answer(question, answer):

    st.session_state.latest_question = question
    st.session_state.latest_answer = answer
    st.session_state.audio_answer = None

    st.session_state.voice_history.append({
        "question": question,
        "answer": answer
    })


# ---------------------------------
# TEXT AND VOICE INPUT
# ---------------------------------

st.header("💬 Ask Your Question")

text_tab, voice_tab = st.tabs([
    "⌨️ Ask with Text",
    "🎤 Ask with Voice"
])


# TEXT INPUT

with text_tab:

    text_question = st.text_area(
        "Type your question here",
        placeholder="Example: What is Python?",
        height=120
    )

    if st.button("🚀 Generate Text Answer"):

        if not text_question.strip():

            st.warning("Please enter a question.")

        else:

            try:
                with st.spinner("AI is generating your answer..."):

                    answer = get_ai_answer(
                        text_question.strip()
                    )

                    save_answer(
                        text_question.strip(),
                        answer
                    )

                st.success("Answer generated successfully!")

            except Exception as error:
                st.error(f"Answer generation error: {error}")


# VOICE INPUT

with voice_tab:

    st.write("Record your question in English or Telugu.")

    audio_question = st.audio_input(
        "🎙️ Record your question"
    )

    if st.button("🎤 Ask with Voice"):

        if audio_question is None:

            st.warning("Please record your question first.")

        else:

            try:
                with st.spinner("Understanding your voice..."):

                    question = transcribe_voice(
                        audio_question
                    ).strip()

                if not question:
                    st.warning("Could not recognize your question.")

                else:

                    st.success("Your voice was recognized!")

                    st.write("**Recognized question:**")
                    st.info(question)

                    with st.spinner("Generating AI answer..."):

                        answer = get_ai_answer(question)

                        save_answer(question, answer)

                    st.success("AI answer generated successfully!")

            except Exception as error:
                st.error(f"Voice processing error: {error}")


# ---------------------------------
# DISPLAY AI ANSWER
# ---------------------------------

if st.session_state.latest_answer:

    st.divider()

    st.header("🤖 AI Answer")

    st.write("**Your question:**")
    st.info(st.session_state.latest_question)

    st.write("**AI Response:**")
    st.markdown(st.session_state.latest_answer)

    # SPEAK ANSWER

    if st.button("🔊 Speak AI Answer"):

        try:
            with st.spinner("Generating voice response..."):

                audio = asyncio.run(
                    generate_voice_response(
                        st.session_state.latest_answer,
                        language_code
                    )
                )

                if audio:
                    st.session_state.audio_answer = (
                        audio.getvalue()
                    )

        except Exception as error:
            st.error(f"Voice output error: {error}")

    if st.session_state.audio_answer:

        st.audio(
            st.session_state.audio_answer,
            format="audio/mp3"
        )


# ---------------------------------
# CONVERSATION HISTORY
# ---------------------------------

st.divider()

st.header("💬 Conversation History")

if st.session_state.voice_history:

    for item in reversed(st.session_state.voice_history):

        with st.expander(item["question"]):

            st.write(item["answer"])

else:
    st.write("No conversations yet.")
