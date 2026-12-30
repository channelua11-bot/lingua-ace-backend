import os
import asyncio
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

@app.get("/")
def home():
    return {"status": "LinguaAce AI Backend is running!"}

@app.post("/generate-question")
async def generate_question(target_language: str = Form("English (IELTS / TOEFL)")):
    try:
        prompt = (
            f"Generate ONE fresh, realistic speaking exam question for {target_language}. "
            "Write ONLY the question text in the target language (no translations, no quotes, no intro). "
            "Make it engaging for a student."
        )
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )
        return {"question": res.text.strip()}
    except Exception as e:
        return {"error": str(e)}

@app.post("/analyze")
async def analyze_audio(
    audio: UploadFile = File(...),
    target_language: str = Form("English (IELTS / TOEFL)"),
    ui_language: str = Form("Russian"),
    persona: str = Form("friendly"),
    question: str = Form("")
):
    audio_bytes = await audio.read()
    try:
        audio_part = types.Part.from_bytes(data=audio_bytes, mime_type="audio/webm")
        prompt = (
            f"You are an expert language tutor (style: {persona}). "
            f"Target exam & language: {target_language}. "
            f"Question asked: '{question}'.\n\n"
            "STRICT RULES:\n"
            "1. Transcribe internally what the student ACTUALLY said in the audio. NEVER invent phrases they did not say.\n"
            "2. If the audio is silent or unintelligible, say so in 'praise' and leave 'fixes' empty.\n"
            "3. In 'fixes', list 1 to 3 REAL mistakes from their actual speech (grammar, word choice, or pronunciation). "
            "If they spoke well, suggest 1–2 more natural/advanced ways to phrase something they actually said.\n"
            f"4. Write 'praise', 'reason', and 'meaning' strictly in {ui_language} in simple, everyday words.\n"
            f"5. Keep 'wrong', 'right', 'followup', 'model_answer', and 'word' in the target language ({target_language}).\n\n"
            "Return ONLY valid JSON:\n"
            '{"score": "7.0", "praise": "1-2 short sentences of genuine praise", '
            '"fixes": [{"wrong": "exact phrase student said", "right": "corrected natural phrase", "reason": "simple 1-sentence reason"}], '
            '"followup": "1 specific follow-up question directly related to what the student just talked about", '
            '"model_answer": "a concise, natural C1/Band 8.5 answer to the question", '
            '"word_of_day": {"word": "1 useful phrase for this topic", "meaning": "simple meaning"}}'
        )

        models_to_try = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3-flash"]
        response = None
        for model_name in models_to_try:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[audio_part, prompt],
                    config={"response_mime_type": "application/json"}
                )
                break
            except Exception:
                await asyncio.sleep(1)

        return {"result": response.text}
    except Exception as e:
        return {"error": str(e)}
