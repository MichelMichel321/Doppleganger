"""
streamlit_app/config/settings.py
Configuration globale de l'application
"""

import os
from pathlib import Path

# Chemins
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATA_DIR / "embeddings_database.pkl"
ANIME_DATABASE_PATH = DATA_DIR / "anime_embeddings_database.pkl"

# Paramètres de l'application
APP_TITLE = "Doppelganger Finder"
APP_SUBTITLE = "Trouvez votre sosie grâce à l'Intelligence Artificielle"
APP_VERSION = "1.0.0"

# Paramètres de recherche
DEFAULT_TOP_K = 10
MAX_TOP_K = 20
DEFAULT_METRIC = "cosine"
AVAILABLE_METRICS = {
    "cosine": "Similarité Cosinus",
    "euclidean": "Distance Euclidienne"
}

# Paramètres d'affichage
GRID_COLUMNS = 5
IMAGE_SIZE = (160, 160)

# Messages
NO_FACE_DETECTED_MESSAGE = """
Aucun visage détecté dans votre photo.

Conseils :
- Assurez-vous que votre visage est bien visible
- Utilisez une photo avec un bon éclairage
- Préférez un visage de face plutôt qu'un profil
- Évitez les lunettes de soleil ou casquettes
"""

FILE_UPLOAD_HELP = "Formats acceptés : JPG, JPEG, PNG (taille max : 10 MB)"

# Styles
PRIMARY_COLOR = "#1f77b4"
SECONDARY_COLOR = "#ff7f0e"
BACKGROUND_COLOR = "#ffffff"
TEXT_COLOR = "#262730"