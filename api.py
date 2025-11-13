import os
import json
from datetime import datetime
from dotenv import load_dotenv
import google.generativeai as genai

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()
LOG_FILE = "qa_api.json"


def get_gemini_client():
    """
    Configure the Gemini client using the API key from environment variables.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Falta la variable de entorno GOOGLE_API_KEY")
    genai.configure(api_key=api_key)
    

def answer_question(question: str) -> str:
    """
    Send the user question to the Gemini model and return the generated answer.
    """
    get_gemini_client()
    model = genai.GenerativeModel("models/gemini-2.5-flash")
    prompt = f"Responde la siguiente pregunta de forma clara y concisa:\n\n{question}"
    response = model.generate_content(prompt)
    return response.text

def save_interaction(question: str, answer: str) -> None:
    """
    Store a question–answer interaction in the local JSON cache file.
    """
    record = {
        "question": question,
        "answer": answer,
        "timestamp": datetime.now().isoformat()
    }

    if not os.path.exists(LOG_FILE):
        data = []
    else:
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            data = []

    data.append(record)

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def load_history() -> list[dict]:
    """"
    Load all previously stored interactions from the JSON cache file.
    """
    if not os.path.exists(LOG_FILE):
        return []

    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            return []
    except json.JSONDecodeError:
        return []


def find_answer(question: str) -> str | None:
    """
    Search the JSON cache for an existing answer to the given question.
    Returns the answer if found, otherwise returns None.
    """

    data = load_history()

    for item in data:
        if item.get("question") == question:
            return item.get("answer")

    return None

def trim_cache(max_entries: int = 100) -> None:
    """
    Keep the cache file size under a maximum number of entries.
    If the cache exceeds `max_entries`, keep only the most recent ones.
    """
    data = load_history()

    if len(data) <= max_entries:
        return
    
    data = data[-max_entries:]

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


class Request(BaseModel):
    question: str

class Response(BaseModel):
    answer: str

app = FastAPI(title="API de Preguntas y Respuestas con Gemini con memoria cache")

@app.post("/ask", response_model=Response)
async def ask_endpoint(payload: Request):
    """
    Receives a question, check cache, query Gemini if needed, and return the answer.
    """
    question = payload.question.strip()
    if not question: 
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")
    
    saved_answer = find_answer(question)
    if saved_answer is not None:
        logger.info("Respuesta obtenida de la cache.")
        return Response(answer=saved_answer)

    try:
        answer = answer_question(question)
        save_interaction(question, answer)
        logger.info("Respuesta generada por Gemini.")
        trim_cache(max_entries=100) 
        return Response(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

