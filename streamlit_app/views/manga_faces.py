"""
streamlit_app/views/manga_faces.py
Page pour la recherche de sosies manga/anime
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

def render_manga_faces_page(metric, top_k):
    """
    Affiche la page de recherche de sosies manga
    
    Args:
        metric: Métrique de similarité
        top_k: Nombre de résultats
    """
    # En-tête de la page
    render_page_header(
        "Recherche de Sosies Manga/Anime",
        "Découvrez quel personnage d'anime vous ressemble"
    )
    
    # Vérifier que la base de données existe
    if not settings.ANIME_DATABASE_PATH.exists():
        st.warning(
            "⚠️ Base de données anime non trouvée. "
        )
        st.markdown("""
        Pour construire la base de données :
        
        1. **Test rapide (100 images)** :
```bash
        python build_anime_database.py --max-images 100
```
        
        2. **Base complète** :
```bash
        python build_anime_database.py
```
        
        Cela peut prendre de 10 minutes à 2 heures selon la taille du dataset.
        """)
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
                "Rechercher mon sosie anime",
                type="primary",
                use_container_width=True
            )
        
        if search_button:
            # Afficher une barre de progression
            with st.spinner("Recherche en cours..."):
                # Initialiser le moteur de recherche
                engine = SearchEngine(
                    str(settings.ANIME_DATABASE_PATH),
                    metric=metric
                )
                
                # Effectuer la recherche
                results, query_face = engine.search(uploaded_image, top_k=top_k)
            
            # Afficher les résultats
            if results is not None and query_face is not None:
                render_results(results, query_face, metric)
                render_comparison_chart(results, metric)
                
                # Message de succès
                st.success(f"Recherche terminée ! {len(results)} personnages trouvés.")
                
            else:
                render_no_face_message()