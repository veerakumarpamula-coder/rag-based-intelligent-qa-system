import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Groq API Key
try:
    GROQ_API_KEY = st.secrets.get(
        "GROQ_API_KEY",
        os.getenv("GROQ_API_KEY", "")
    )
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Groq Model
GROQ_MODEL = "openai/gpt-oss-120b"

# Text Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval
TOP_K = 5

# Embedding Model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"



    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Groq Model
GROQ_MODEL = "openai/gpt-oss-120b"

# Text Chunking Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval Configuration
TOP_K = 5

# Embedding Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
