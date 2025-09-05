import fitz  #pymupdf
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

GROQ_API_KEY=os.getenv("GROQ_API_KEY")

# os.environ["GROQ_API_KEY"]=GROQ_API_KEY
# client=Groq(api_key=GROQ_API_KEY)
os.environ["OPENAI_API_KEY"]=GROQ_API_KEY
client=Groq(api_key="OPENAI_API_KEY")


def extract_text_from_pdf(uploaded_file):
    """TO Extract text from a PDF File"""
    doc=fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text=""

    for page in doc:
        text+=page.get_text()
    return text

def ask_gpt(prompt, max_tokens=500, temperature=0.5, model="gpt-4o"):
    """
    Sends a prompt to the Groq API and returns the response.
    
    Args:
        prompt (str): The prompt to send to OPENAI.
        max_tokens (int): The maximum number of tokens for the response.
        temperature (float): Sampling temperature.
        model (str): The Groq model to use (default: llama-3.1-8b-instant).
        
    Returns:
        str: The response from the OPENAI API.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )
    
    return response.choices[0].message.content

        



