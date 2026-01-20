"""
streamlit_app/components/upload_section.py
Section pour l'upload de photos
"""

import streamlit as st
from PIL import Image
import sys
from pathlib import Path

# Ajouter le projet au path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.config import settings

def render_upload_section():
    """
    Affiche la section d'upload de photo
    
    Returns:
        PIL.Image ou None
    """
    st.markdown("### Votre photo")
    
    uploaded_file = st.file_uploader(
        "Choisissez une photo",
        type=["jpg", "jpeg", "png"],
        help=settings.FILE_UPLOAD_HELP,
        label_visibility="collapsed"
    )
    
    if uploaded_file is not None:
        try:
            # Charger l'image
            image = Image.open(uploaded_file)
            
            # Vérifier la taille
            file_size_mb = uploaded_file.size / (1024 * 1024)
            if file_size_mb > 10:
                st.error("La taille du fichier dépasse 10 MB. Veuillez choisir une image plus petite.")
                return None
            
            # Convertir en RGB si nécessaire
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Afficher un aperçu
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.image(image, caption="Photo uploadée", use_container_width=True)
            
            return image
            
        except Exception as e:
            st.error(f"Erreur lors du chargement de l'image : {str(e)}")
            return None
    
    else:
        # Message d'instruction
        st.info("Veuillez uploader une photo pour commencer la recherche.")
        return None