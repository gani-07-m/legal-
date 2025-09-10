import utils as Utils
import os as OS
from dotenv import load_dotenv
from tqdm import tqdm
import requests
import fitz  # PyMuPDF
import google.generativeai as genai

def pdf_to_text(url):
    try:
        response = requests.get(url)
        pdf_data = response.content
        document = fitz.open(stream=pdf_data, filetype="pdf")
        text = ""
        for page_num in range(len(document)):
            page = document.load_page(page_num)
            text += page.get_text()
        return text
    except Exception as e:
        print(f"An error occurred: {e}")
        return ""

def split_text_into_sections(text, min_chars_per_section):
    paragraphs = text.split('\n')
    sections = []
    current_section = ""
    current_length = 0

    for paragraph in paragraphs:
        paragraph_length = len(paragraph)
        if current_length + paragraph_length + 2 <= min_chars_per_section:  # +2 for the double newline
            current_section += paragraph + '\n\n'
            current_length += paragraph_length + 2  # +2 for the double newline
        else:
            if current_section:
                sections.append(current_section.strip())
            current_section = paragraph + '\n\n'
            current_length = paragraph_length + 2  # +2 for the double newline

    if current_section:  # Add the last section
        sections.append(current_section.strip())

    return sections

def embed_text_in_chromadb(text, document_name, document_description, persist_directory=Utils.DB_FOLDER):
    load_dotenv()
    gemini_key = OS.getenv("GEMINI_API_KEY")
    genai.configure(api_key=gemini_key)
    model = genai.GenerativeModel('gemini-pro')
    documents = split_text_into_sections(text, 1000)
    embeddings = []
    for doc in tqdm(documents, desc="Embedding documents"):
        response = model.embed_content(doc)
        embedding = response['embedding'] if 'embedding' in response else None
        embeddings.append(embedding)
    # Save embeddings and metadata as needed (replace ChromaDB logic with file/database storage or your own vector DB)
    print(f"Embedded {len(embeddings)} documents with Gemini.")
   
if __name__ == "__main__":
    load_dotenv()
    # pdf_path = "TA-9-2024-0138_EN.pdf"
    document_name = "Artificial Intelligence Act"
    document_description = "Artificial Intelligence Act"
    text = pdf_to_text(Utils.EUROPEAN_ACT_URL)
    embed_text_in_chromadb(text, document_name, document_description)

