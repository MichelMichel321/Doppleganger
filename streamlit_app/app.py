"""
streamlit_app/app.py
Point d'entrée principal de l'application Streamlit
"""

import streamlit as st
import sys
from pathlib import Path

# Ajouter le dossier parent au path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.components.header import render_header
from streamlit_app.components.sidebar import render_sidebar
from streamlit_app.views.home import render_home_page  # ← CHANGÉ
from streamlit_app.views.real_faces import render_real_faces_page  # ← CHANGÉ
from streamlit_app.views.manga_faces import render_manga_faces_page  # ← CHANGÉ
from streamlit_app.config import settings

# Configuration de la page
st.set_page_config(
    page_title=settings.APP_TITLE,
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
<style>
    /* Styles personnalisés */
    .main {
        padding: 2rem;
    }
    
    /* Boutons */
    .stButton > button {
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    /* Progress bars */
    .stProgress > div > div > div {
        border-radius: 10px;
    }
    
    /* File uploader */
    .uploadedFile {
        border-radius: 8px;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        padding: 2rem 1rem;
    }
    
    /* Images */
    img {
        border-radius: 8px;
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        border-radius: 8px;
    }
    
    /* Cacher la navigation automatique de Streamlit */
    [data-testid="stSidebarNav"] {
        display: none;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Fonction principale de l'application"""
    
    # Afficher l'en-tête
    render_header()
    
    # Afficher la sidebar et récupérer les paramètres
    params = render_sidebar()
    
    # Router vers la bonne page
    if params["page"] == "Accueil":
        render_home_page()
    
    elif params["page"] == "Sosies Réels":
        render_real_faces_page(
            metric=params["metric"],
            top_k=params["top_k"]
        )
    
    elif params["page"] == "Sosies Manga":
        render_manga_faces_page(
            metric=params["metric"],
            top_k=params["top_k"]
        )


if __name__ == "__main__":
    main()