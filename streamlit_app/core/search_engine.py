"""
streamlit_app/core/search_engine.py
Moteur de recherche de sosies
VERSION CORRIGÉE - Cache par base de données
"""

import sys
from pathlib import Path
import streamlit as st

# Ajouter le dossier parent au path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.face_detector import FaceDetector
from models.face_encoder import FaceEncoder
from utils.similarity import DoppelgangerFinder


# CORRECTION : Fonctions globales avec cache qui prend database_path en paramètre
@st.cache_resource
def load_detector():
    """Charge le détecteur de visages (cached)"""
    return FaceDetector(image_size=160, margin=0)


@st.cache_resource
def load_encoder():
    """Charge l'encodeur FaceNet (cached)"""
    return FaceEncoder(pretrained='vggface2')


@st.cache_resource
def load_finder(database_path, metric='cosine'):
    """
    Charge le finder (cached par database_path)
    
    Args:
        database_path: Chemin vers la base (utilisé comme clé de cache)
        metric: Métrique de similarité
    """
    return DoppelgangerFinder(database_path, metric=metric)


class SearchEngine:
    """Moteur de recherche de sosies"""
    
    def __init__(self, database_path, metric='cosine'):
        """
        Initialise le moteur de recherche
        
        Args:
            database_path: Chemin vers la base d'embeddings
            metric: Métrique de similarité
        """
        self.database_path = database_path
        self.metric = metric
        
        # Charger les modèles (avec cache)
        self.detector = load_detector()
        self.encoder = load_encoder()
        
        # CORRECTION : Passer database_path au cache pour différencier les bases
        self.finder = load_finder(self.database_path, metric=self.metric)
    
    def search(self, image, top_k=10):
        """
        Recherche les sosies d'une image
        
        Args:
            image: PIL.Image
            top_k: Nombre de résultats
            
        Returns:
            (results, query_face) ou (None, None) si échec
        """
        # Sauvegarder temporairement l'image
        temp_path = PROJECT_ROOT / "temp_upload.jpg"
        image.save(temp_path)
        
        try:
            # Rechercher
            results, query_face = self.finder.search_by_image(
                str(temp_path),
                self.detector,
                self.encoder,
                top_k=top_k
            )
            
            return results, query_face
            
        except Exception as e:
            print(f"Erreur lors de la recherche : {e}")
            return None, None
        
        finally:
            # Nettoyer le fichier temporaire
            if temp_path.exists():
                temp_path.unlink()