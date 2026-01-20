"""
streamlit_app/pages/real_faces.py
Page pour la recherche de sosies réels
"""

import streamlit as st
import sys
from pathlib import Path

# Ajouter le projet au path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.components.header import render_page_header
from streamlit_app.components.upload_section import render_upload_section
from streamlit_app.components.results_display import (
    render_results, 
    render_comparison_chart,
    render_no_face_message
)
from streamlit_app.core.search_engine import SearchEngine
from streamlit_app.core.image_processor import resize_image, validate_image
from streamlit_app.config import settings

def render_real_faces_page(metric, top_k):
    """
    Affiche la page de recherche de sosies réels
    
    Args:
        metric: Métrique de similarité
        top_k: Nombre de résultats
    """
    # En-tête de la page
    render_page_header(
        "Recherche de Sosies Réels",
        "Trouvez les personnes célèbres qui vous ressemblent le plus"
    )
    
    # Vérifier que la base de données existe
    if not settings.DATABASE_PATH.exists():
        st.error(
            "Base de données non trouvée. "
            "Veuillez exécuter `python build_database.py` pour construire la base."
        )
        return
    
    # Section d'upload
    uploaded_image = render_upload_section()
    
    if uploaded_image is not None:
        # Valider l'image
        is_valid, error_msg = validate_image(uploaded_image)
        if not is_valid:
            st.error(f"Image invalide : {error_msg}")
            return
        
        # Redimensionner si nécessaire
        uploaded_image = resize_image(uploaded_image)
        
        # Bouton de recherche
        st.markdown("")  # Espacement
        
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            search_button = st.button(
                "Rechercher mes sosies",
                type="primary",
                use_container_width=True
            )
        
        if search_button:
            # Afficher une barre de progression
            with st.spinner("Recherche en cours..."):
                # Initialiser le moteur de recherche
                engine = SearchEngine(
                    str(settings.DATABASE_PATH),
                    metric=metric
                )
                
                # Effectuer la recherche
                results, query_face = engine.search(uploaded_image, top_k=top_k)
            
            # Afficher les résultats
            if results is not None and query_face is not None:
                render_results(results, query_face, metric)
                render_comparison_chart(results, metric)
                
                # Message de succès
                st.success(f"Recherche terminée ! {len(results)} sosies trouvés.")
                
            else:
                render_no_face_message()