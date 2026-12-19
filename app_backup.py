
import streamlit as st

from modules.pdf_processor import extract_text_from_pdf
from modules.text_chunker import split_text
from modules.embeddings import create_embeddings, model
from modules.retriever import create_vector_store, retrieve_context

from modules.answer_generator import (
    generate_answer,
    generate_general_answer,
    generate_summary,
    compare_documents
)


# Page Configuration
st.set_page_config(
    page_title="RAG Intelligent QA System",
    page_icon="🤖",
    layout="wide"
)


# Main Title
st.title("🤖 RAG-Based Intelligent Question Answering System")

st.write(
    "Chat with AI normally or upload PDFs to ask questions "
    "about your documents."
)


# Initialize Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "general_chat_history" not in st.session_state:
    st.session_state.general_chat_history = []


# Select Mode
st.subheader("Choose Your Chat Mode")

mode = st.radio(
    "Select a mode:",
    ["General AI Chat", "PDF Chat"],
    horizontal=True
)


# =================================
# GENERAL AI CHAT
# =================================

if mode == "General AI Chat":

    st.subheader("💬 General AI Chat")

    st.write("Ask anything without uploading PDF documents.")

    if st.button("Clear General Chat"):
        st.session_state.general_chat_history = []
        st.rerun()

    for message in st.session_state.general_chat_history:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask anything...")

    if question:

        previous_history = st.session_state.general_chat_history.copy()

        st.session_state.general_chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.spinner("AI is thinking..."):

            try:

                answer = generate_general_answer(
                    question,
                    previous_history
                )

                st.session_state.general_chat_history.append({
                    "role": "assistant",
                    "content": answer
                })

                with st.chat_message("assistant"):
                    st.write(answer)

            except Exception as e:
                st.error(f"AI response failed: {e}")


# =================================
# PDF CHAT
# =================================

elif mode == "PDF Chat":

    st.subheader("📄 PDF Document Chat")

    st.write(
        "Upload PDFs to ask questions, generate summaries "
        "and compare documents."
    )

    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    # Process PDFs
    if uploaded_files:

        if st.button("Process Documents"):

            all_pages = []

            with st.spinner("Extracting PDF content..."):

                for pdf in uploaded_files:

                    pdf.seek(0)

                    pages = extract_text_from_pdf(pdf)

                    all_pages.extend(pages)

            all_chunks = split_text(all_pages)

            if not all_chunks:

                st.error("No readable text found in the PDFs.")

            else:

                with st.spinner("Creating embeddings and vector database..."):

                    embeddings = create_embeddings(all_chunks)

                    index, chunks = create_vector_store(
                        embeddings,
                        all_chunks
                    )

                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.session_state.chat_history = []

                    st.session_state.pop("document_summary", None)
                    st.session_state.pop("comparison_result", None)

                st.success(
                    f"Successfully processed {len(uploaded_files)} PDF(s) "
                    f"and created {len(all_chunks)} text chunks!"
                )

    # PDF Features
    if "index" in st.session_state:

        st.divider()

        # Document Summary
        st.subheader("📄 Document Summarization")

        if st.button("Generate Document Summary"):

            all_text = "\n\n".join(
                chunk["text"]
                for chunk in st.session_state.chunks
            )

            with st.spinner("Generating AI summary..."):

                try:

                    summary = generate_summary(all_text)

                    st.session_state.document_summary = summary

                except Exception as e:
                    st.error(f"Summary generation failed: {e}")

        if "document_summary" in st.session_state:

            st.subheader("📝 AI Document Summary")

            st.write(st.session_state.document_summary)

            st.download_button(
                "Download Summary",
                data=st.session_state.document_summary,
                file_name="document_summary.txt",
                mime="text/plain"
            )

        st.divider()

        # Multiple PDF Comparison
        st.subheader("🔍 Multiple PDF Comparison")

        document_names = sorted(set(
            chunk["filename"]
            for chunk in st.session_state.chunks
        ))

        if len(document_names) < 2:

            st.info(
                "Upload and process at least two PDF documents "
                "to compare them."
            )

        else:

            if st.button("Compare PDF Documents"):

                grouped_documents = {}

                for chunk in st.session_state.chunks:

                    filename = chunk["filename"]

                    if filename not in grouped_documents:
                        grouped_documents[filename] = []

                    grouped_documents[filename].append(chunk["text"])

                document_context = ""

                for filename, texts in grouped_documents.items():

                    document_text = "\n\n".join(texts)
                    document_text = document_text[:6000]

                    document_context += (
                        f"\n\nDOCUMENT: {filename}\n"
                        f"{document_text}\n"
                    )

                with st.spinner("Comparing PDF documents..."):

                    try:

                        result = compare_documents(document_context)

                        st.session_state.comparison_result = result

                    except Exception as e:
                        st.error(f"Document comparison failed: {e}")

            if "comparison_result" in st.session_state:

                st.subheader("📊 PDF Comparison Results")

                st.write(st.session_state.comparison_result)

                st.download_button(
                    "Download Comparison",
                    data=st.session_state.comparison_result,
                    file_name="pdf_comparison.txt",
                    mime="text/plain"
                )

        st.divider()

        # PDF Question Answering
        st.subheader("💬 Chat with Your Documents")

        if st.button("Clear PDF Chat"):

            st.session_state.chat_history = []
            st.rerun()

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.write(message["content"])

                if message["role"] == "assistant" and message.get("sources"):

                    with st.expander("📚 View PDF Sources"):

                        for source in message["sources"]:

                            st.write(
                                f"**File:** {source['filename']} | "
                                f"**Page:** {source['page']}"
                            )

                            st.write(source["text"])
                            st.divider()

        question = st.chat_input("Ask anything about your PDF...")

        if question:

            previous_history = st.session_state.chat_history.copy()

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.write(question)

            with st.spinner("AI is finding your answer..."):

                try:

                    context_chunks = retrieve_context(
                        question,
                        model,
                        st.session_state.index,
                        st.session_state.chunks
                    )

                    context = "\n\n".join(
                        chunk["text"]
                        for chunk in context_chunks
                    )

                    answer = generate_answer(
                        question,
                        context,
                        previous_history
                    )

                    sources = [
                        {
                            "filename": chunk["filename"],
                            "page": chunk["page"],
                            "text": chunk["text"]
                        }
                        for chunk in context_chunks
                    ]

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                    with st.chat_message("assistant"):

                        st.write(answer)

                        with st.expander("📚 View PDF Sources"):

                            for source in sources:

                                st.write(
                                    f"**File:** {source['filename']} | "
                                    f"**Page:** {source['page']}"
                                )

                                st.write(source["text"])
                                st.divider()

                except Exception as e:
                    st.error(f"Answer generation failed: {e}")

