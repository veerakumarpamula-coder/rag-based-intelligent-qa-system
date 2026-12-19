
from io import BytesIO
from groq import Groq
import edge_tts

from config import GROQ_API_KEY


def transcribe_voice(audio_file):
    client = Groq(api_key=GROQ_API_KEY)

    audio_file.seek(0)

    transcription = client.audio.transcriptions.create(
        file=(audio_file.name, audio_file.getvalue()),
        model="whisper-large-v3-turbo",
        response_format="text"
    )

    return str(transcription)


async def generate_voice_response(text, language="en"):

    if not text or not text.strip():
        return None

    voices = {
        "en": "en-US-AriaNeural",
        "te": "te-IN-ShrutiNeural"
    }

    voice = voices.get(language, voices["en"])

    audio_buffer = BytesIO()

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice
    )

    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_buffer.write(chunk["data"])

    audio_buffer.seek(0)

    return audio_buffer