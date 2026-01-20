"""
streamlit_app/components/header.py
Composant pour l'en-tête de l'application
"""

import streamlit as st
import sys
from pathlib import Path

# Ajouter le projet au path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.config import settings

def render_header():
    """Affiche l'en-tête de l'application"""
    
    # Titre principal
    st.markdown(
        f"""
        <h1 style='text-align: center; color: {settings.PRIMARY_COLOR};'>
            {settings.APP_TITLE}
        </h1>
        """,
        unsafe_allow_html=True
    )
    
    # Sous-titre
    st.markdown(
        f"""
        <p style='text-align: center; font-size: 1.2em; color: {settings.TEXT_COLOR};'>
            {settings.APP_SUBTITLE}
        </p>
        """,
        unsafe_allow_html=True
    )
    
    # Séparateur
    st.markdown("---")


def render_page_header(title, description=None):
    """
    Affiche l'en-tête d'une page spécifique
    
    Args:
        title: Titre de la page
        description: Description optionnelle
    """
    st.markdown(
        f"""
        <h2 style='color: {settings.PRIMARY_COLOR};'>
            {title}
        </h2>
        """,
        unsafe_allow_html=True
    )
    
    if description:
        st.markdown(f"*{description}*")
    
    st.markdown("")  # Espacement