import os
import json
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()


def get_gemini_client():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Falta la variable de entorno GOOGLE_API_KEY")
    genai.configure(api_key=api_key)
    

def answer_question(question: str) -> str:
    try:
        get_gemini_client()
        model = genai.GenerativeModel("models/gemini-2.5-flash")
        prompt = f"Responde la siguiente pregunta de forma clara y concisa:\n\n{question}"
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error al responder la pregunta: {e}"

if __name__ == "__main__":
    ejemplo = "¿Cómo puedo mejorar mis habilidades de programación?"
    respuesta = answer_question(ejemplo)
    print("Respuesta:")
    print(respuesta)