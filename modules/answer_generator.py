

import logging
from groq import Groq
from config import GROQ_API_KEY

try:
    from config import GROQ_MODEL
except ImportError:
    GROQ_MODEL = "llama-3.3-70b-versatile"


def generate_answer(question, context=""):

    try:
        if not GROQ_API_KEY:
            return "ERROR: Groq API key is not configured."

        client = Groq(api_key=GROQ_API_KEY)

        if context and context.strip():
            system_prompt = (
                "You are Nexora AI. Answer using the supplied "
                "document context. If the answer is missing, "
                "say it is not available in the document."
            )
            user_prompt = f"Document context:\n{context}\n\nQuestion:\n{question}"
        else:
            system_prompt = (
                "You are Nexora AI, a helpful general AI assistant. "
                "Answer questions clearly with useful examples."
            )
            user_prompt = question

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=1500
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        logging.exception("NEXORA AI ERROR")
        return f"ERROR: {type(e).__name__}: {e}"
