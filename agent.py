import utils as Utils
import os as OS
from dotenv import load_dotenv
import google.generativeai as genai

class NewsChat:
    def __init__(self, article_id: str):
        load_dotenv()
        gemini_key = OS.getenv("GEMINI_API_KEY")
        genai.configure(api_key=gemini_key)
        # Use a valid model name from the list below:
        self.model = genai.GenerativeModel("gemini-2.5-pro")  # or use the correct name from list_models()
        self.session_id = article_id
        self.history = []

    def ask(self, question: str) -> str:
        self.history.append({"role": "user", "content": question})
        response = self.model.generate_content(question)
        answer = response.text if hasattr(response, 'text') else str(response)
        self.history.append({"role": "assistant", "content": answer})
        return answer
