"""
streamlit_app/components/sidebar.py
Barre latérale pour la navigation et les paramètres
"""

import streamlit as st
import sys
from pathlib import Path

# Ajouter le projet au path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.config import settings

def render_sidebar():
    """Affiche la barre latérale avec navigation et paramètres"""
    
    with st.sidebar:
        # Titre de la sidebar
        st.markdown(
            f"""
            <h3 style='color: {settings.PRIMARY_COLOR};'>
                Navigation
            </h3>
            """,
            unsafe_allow_html=True
        )
        
        # Menu de navigation
        page = st.radio(
            "Choisissez un mode",
            ["Accueil", "Sosies Réels", "Sosies Manga"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # Paramètres de recherche
        st.markdown("### Paramètres de recherche")
        
        # Choix de la métrique
        metric = st.selectbox(
            "Métrique de similarité",
            options=list(settings.AVAILABLE_METRICS.keys()),
            format_func=lambda x: settings.AVAILABLE_METRICS[x],
            index=0
        )
        
        # Nombre de résultats
        top_k = st.slider(
            "Nombre de résultats",
            min_value=1,
            max_value=settings.MAX_TOP_K,
            value=settings.DEFAULT_TOP_K,
            step=1
        )
        
        st.markdown("---")
        
        # Informations système
        st.markdown("### À propos")
        st.markdown(f"**Version** : {settings.APP_VERSION}")
        st.markdown("**Modèle** : FaceNet (InceptionResnetV1)")
        st.markdown("**Dataset** : LFW (13,233 images)")
        
        # Retourner les paramètres sélectionnés
        return {
            "page": page,
            "metric": metric,
            "top_k": top_k
        }