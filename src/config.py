import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT / "eldeber-dataset"
ARTICLES = DATASET_DIR / "eldeber_dataset.jsonl"
CHUNKS = DATASET_DIR / "eldeber_chunks.jsonl"

DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
CHUNKS_NER = DATA_DIR / "chunks_ner.jsonl"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"

QA_ALL = DATA_DIR / "qa_all.json"
QA_TRAIN = DATA_DIR / "qa_train.json"
QA_VAL = DATA_DIR / "qa_val.json"
QA_TEST = DATA_DIR / "qa_test.json"

EMBED_MODEL = "intfloat/multilingual-e5-base"
SPACY_MODEL = "es_core_news_lg"
SPACY_DISABLE = ["morphologizer", "parser", "attribute_ruler", "lemmatizer"]
TOP_K = 5

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter")  # "openrouter" | "ollama"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
QA_GEN_MODEL = os.getenv("QA_GEN_MODEL", "mistralai/mistral-nemo")
RAG_GEN_MODEL = os.getenv("RAG_GEN_MODEL", "mistralai/mistral-nemo")
GEN_MODEL_OLLAMA = os.getenv("GEN_MODEL_OLLAMA", "llama3.1:8b")  # modelo realmente instalado localmente

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

QA_SAMPLE_ARTICLES = 2000
QA_PAIRS_PER_ARTICLE = 3


def get_llm_client():
    """Cliente compatible con la API de OpenAI, apuntado a OpenRouter."""
    from openai import OpenAI

    return OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)


def get_ollama_client():
    """Cliente compatible con la API de OpenAI, apuntado al Ollama local."""
    from openai import OpenAI

    return OpenAI(api_key="ollama", base_url=OLLAMA_BASE_URL)


def get_rag_client_and_model():
    """Cliente + modelo de generación para FASE 6, según LLM_PROVIDER en .env."""
    if LLM_PROVIDER == "ollama":
        return get_ollama_client(), GEN_MODEL_OLLAMA
    return get_llm_client(), RAG_GEN_MODEL
