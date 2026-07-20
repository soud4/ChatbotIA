import os
from dotenv import load_dotenv

# Cargar variables del .env
load_dotenv()

# Rutas de carpetas
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
CHROMA_DB_DIR = os.path.join(DATA_DIR, "chroma_db")

# Llaves API
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACEHUB_API_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Configurar el token moderno de HuggingFace
if HUGGINGFACE_API_KEY:
    os.environ["HF_TOKEN"] = HUGGINGFACE_API_KEY
