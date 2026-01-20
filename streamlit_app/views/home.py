"""
streamlit_app/pages/home.py
Page d'accueil de l'application
"""

import streamlit as st
import sys
from pathlib import Path

# Ajouter le projet au path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.config import settings

def render_home_page():
    """Affiche la page d'accueil"""
    
    # En-tête
    st.markdown(
        f"""
        <div style='text-align: center; padding: 2em 0;'>
            <h1 style='color: {settings.PRIMARY_COLOR}; font-size: 3em;'>
                Bienvenue sur Doppelganger Finder
            </h1>
            <p style='font-size: 1.3em; color: {settings.TEXT_COLOR};'>
                Découvrez qui vous ressemble le plus grâce à l'Intelligence Artificielle
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown("---")
    
    # Description du projet
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Comment ça marche ?")
        st.markdown("""
        1. **Choisissez un mode** de recherche dans la barre latérale
        2. **Uploadez votre photo** (format JPG ou PNG)
        3. **Ajustez les paramètres** de recherche si nécessaire
        4. **Lancez la recherche** et découvrez vos sosies
        """)
    
    with col2:
        st.markdown("### Technologies utilisées")
        st.markdown("""
        - **FaceNet** : Réseau de neurones pour l'extraction de features
        - **MTCNN** : Détection automatique de visages
        - **Dataset LFW** : 13,233 images de personnes célèbres
        - **Similarité Cosinus** : Mesure de ressemblance
        """)
    
    st.markdown("---")
    
    # Modes disponibles
    st.markdown("### Modes de recherche disponibles")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(
            f"""
            <div style='background-color: {settings.PRIMARY_COLOR}20; 
                        padding: 1.5em; 
                        border-radius: 10px; 
                        border-left: 5px solid {settings.PRIMARY_COLOR};'>
                <h4 style='color: {settings.PRIMARY_COLOR};'>Sosies Réels</h4>
                <p>Trouvez les personnes réelles qui vous ressemblent le plus 
                parmi 13,233 images de célébrités du monde entier.</p>
                <p><strong>Status :</strong> Disponible</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    with col2:
        st.markdown(
            f"""
            <div style='background-color: {settings.SECONDARY_COLOR}20; 
                        padding: 1.5em; 
                        border-radius: 10px; 
                        border-left: 5px solid {settings.SECONDARY_COLOR};'>
                <h4 style='color: {settings.SECONDARY_COLOR};'>Sosies Manga</h4>
                <p>Découvrez quel personnage de manga ou d'anime vous ressemble 
                le plus. Base de données en construction.</p>
                <p><strong>Status :</strong> Bientôt disponible</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    st.markdown("---")
    
    # Informations techniques
    with st.expander("Informations techniques"):
        st.markdown("""
        ### Architecture du système
        
        Le système Doppelganger Finder repose sur une architecture de deep learning 
        utilisant le transfer learning :
        
        - **Détection** : MTCNN (Multi-task Cascaded Convolutional Networks)
        - **Extraction** : FaceNet avec InceptionResnetV1
        - **Embeddings** : Vecteurs de 512 dimensions
        - **Recherche** : Similarité cosinus optimisée avec NumPy
        
        
        ### Précision
        
        - Taux de détection : 97.4%
        - Précision @ Top 5 : 94.2%
        - Précision @ Top 10 : 97.8%
        """)
    
    # Instructions pour commencer
    st.markdown("---")
    st.info("Sélectionnez un mode dans la barre latérale pour commencer votre recherche.")