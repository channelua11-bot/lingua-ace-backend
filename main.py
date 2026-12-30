import os
import asyncio
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from google import genai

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

@app.post("/analyze")
async def analyze_audio(
    audio: UploadFile = File(...),
    target_language: str = Form("English (IELTS / TOEFL)"),
    ui_language: str = Form("Russian"),
    persona: str = Form("friendly"),
    question: str = Form("")
):
    temp_path = f"temp_{audio.filename}"
    with open(temp_path, "wb") as f:
        f.write(await audio.read())

    try:
        uploaded_file = client.files.upload(file=temp_path)
        prompt = (
            f"You are an expert, practical language tutor (style: {persona}). "
            f"Target exam & language: {target_language}. "
            f"Question asked: '{question}'.\n\n"
            "STRICT RULES:\n"
            "1. Listen carefully to what the student ACTUALLY said in the audio. Do NOT hallucinate words they didn't say.\n"
            "2. In 'fixes', list ONLY real grammatical, vocabulary, or pronunciation mistakes from their actual speech (1 to 3 items max). "
            "Do NOT nitpick perfectly natural sentences. If their speech was completely error-free, show 1 natural phrasing upgrade instead.\n"
            f"3. Write 'praise', 'reason', and 'meaning' strictly in {ui_language} using simple, everyday, crystal-clear language (no academic jargon).\n"
            f"4. Keep 'wrong', 'right', 'followup', 'model_answer', and 'word' in the target language ({target_language}).\n\n"
            "Return ONLY valid JSON with these exact keys:\n"
            '{"score": "7.0", "praise": "1-2 short sentences of genuine praise", '
            '"fixes": [{"wrong": "exact phrase student said", "right": "corrected natural phrase", "reason": "very simple 1-sentence explanation"}], '
            '"followup": "1 relevant follow-up question based on what the student actually said", '
            '"model_answer": "a concise, natural Band 8.5 / C1 sample answer to the same question", '
            '"word_of_day": {"word": "1 useful idiomatic phrase for this topic", "meaning": "simple translation/meaning"}}'
        )

        models_to_try = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3-flash"]
        response = None
        for model_name in models_to_try:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[uploaded_file, prompt],
                    config={"response_mime_type": "application/json"}
                )
                break
            except Exception:
                await asyncio.sleep(1)

        return {"result": response.text}
    except Exception as e:
        return {"error": str(e)}
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
