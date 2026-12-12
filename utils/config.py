"""Central settings. Change values here, not inside the modules."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = BASE_DIR / "data" / "sample_documents"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
MODEL_CACHE_DIR = BASE_DIR / "models"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500      # characters
CHUNK_OVERLAP = 80    # characters

TOP_K = 5             # results shown per method
CANDIDATE_K = 20      # results each retriever hands to RRF
RRF_K = 60

SUPPORTED_EXTENSIONS = (".pdf", ".txt")
MAX_FILE_MB = 20

# Category -> phrases used to guess the category of a document.
CATEGORY_KEYWORDS = {
    "Savings Accounts": ["savings account", "saving account", "minimum balance"],
    "Home Loans": ["home loan", "housing loan", "mortgage"],
    "Personal Loans": ["personal loan"],
    "Education Loans": ["education loan", "student loan", "tuition"],
    "Credit Cards": ["credit card", "card holder", "cardholder"],
    "Interest Rates": ["interest rate", "rate card", "rate sheet"],
    "Terms and Conditions": ["terms and conditions", "terms conditions", "policy", "grievance"],
}
DEFAULT_CATEGORY = "General Banking"

DISCLAIMER = ("Sample documents contain FICTIONAL demonstration data. "
              "They are not actual bank rates or financial offers.")
