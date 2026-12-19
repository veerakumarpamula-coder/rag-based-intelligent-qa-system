

from groq import Groq
from config import GROQ_API_KEY, MODEL_NAME


def get_client():

    if not GROQ_API_KEY:
        raise ValueError("Groq API key is missing. Check your .env file.")

    return Groq(api_key=GROQ_API_KEY)


# PDF Question Answering
def generate_answer(question, context, chat_history=None):

    client = get_client()

    messages = [
        {
            "role": "system",
            "content": """
You are an intelligent document question-answering assistant.

Answer using only the provided document context.
Use previous conversation messages to understand follow-up questions.
If the answer is unavailable in the documents, clearly say so.
"""
        }
    ]

    if chat_history:
        for message in chat_history[-6:]:
            if message["role"] in ["user", "assistant"]:
                messages.append({
                    "role": message["role"],
                    "content": message["content"]
                })

    messages.append({
        "role": "user",
        "content": f"""
Document Context:
{context}

Current Question:
{question}

Answer:
"""
    })

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.2
    )

    return response.choices[0].message.content


# General AI Chat Without PDF
def generate_general_answer(question, chat_history=None):

    client = get_client()

    messages = [
        {
            "role": "system",
            "content": """
You are a helpful AI assistant.
Answer general questions clearly and accurately.
Use previous conversation messages to understand follow-up questions.
Explain difficult topics in simple language.
"""
        }
    ]

    if chat_history:
        for message in chat_history[-10:]:
            if message["role"] in ["user", "assistant"]:
                messages.append({
                    "role": message["role"],
                    "content": message["content"]
                })

    messages.append({
        "role": "user",
        "content": question
    })

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.3
    )

    return response.choices[0].message.content


# Document Summarization
def generate_summary(context):

    client = get_client()

    prompt = f"""
Summarize the following document content.

Include:
1. Main objective
2. Important concepts
3. Key findings
4. Important points
5. Overall conclusion

Use simple, clear language.

Document content:
{context}

Summary:
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )

    return response.choices[0].message.content


# Multiple PDF Comparison
def compare_documents(document_context):

    client = get_client()

    prompt = f"""
You are an intelligent document comparison assistant.

Compare the following PDF documents.

Explain:
1. Main topic of each document
2. Similarities
3. Differences
4. Important information unique to each document
5. Overall comparison

Use only the information provided.
Do not invent facts.

Documents:
{document_context}

Comparison:
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content
