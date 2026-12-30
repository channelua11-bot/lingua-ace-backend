import os
import asyncio
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from google import genai

app = FastAPI()

# Разрешаем вашему сайту на Netlify обращаться к этому серверу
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
    persona: str = Form("Friendly Coach"),
    question: str = Form("")
):
    temp_path = f"temp_{audio.filename}"
    with open(temp_path, "wb") as f:
        f.write(await audio.read())

    try:
        uploaded_file = client.files.upload(file=temp_path)
        prompt = (
            f"You are an expert language examiner acting as: {persona}. "
            f"Target exam & language: {target_language}. "
            f"Question asked to student: '{question}'. "
            f"Listen to the student's audio response and provide feedback strictly in {ui_language} "
            f"(keep examples of target phrases in the target language). "
            "Format the response clearly in JSON with exact keys: "
            '{"score": "e.g. Band 7.0 or B2", "praise": "1-2 sentences what went great", '
            '"fixes": [{"wrong": "...", "right": "...", "reason": "short simple explanation"}], '
            '"followup": "1 smart follow-up question in target language", '
            '"model_answer": "a short ideal C1/Band 8.5 answer in target language", '
            '"word_of_day": {"word": "useful phrase", "meaning": "meaning in ui_language"}}'
        )

        models_to_try = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3-flash"]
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
