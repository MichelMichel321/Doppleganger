"""
streamlit_app/components/results_display.py
Affichage des résultats de recherche (VERSION AMÉLIORÉE)
"""

import streamlit as st
import matplotlib.pyplot as plt
import sys
from pathlib import Path

# Ajouter le projet au path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.config import settings


def render_results(results, query_face, metric):
    """
    Affiche les résultats de la recherche avec mise en page adaptative
    
    Args:
        results: Liste de dictionnaires avec les résultats
        query_face: Image PIL du visage requête
        metric: Métrique utilisée
    """
    if not results:
        st.warning("Aucun résultat trouvé.")
        return
    
    st.markdown("---")
    st.markdown("### Résultats de la recherche")
    st.markdown("")
    
    # CAS 1 : Si k = 1, afficher côte à côte
    if len(results) == 1:
        render_single_result_side_by_side(results[0], query_face, metric)
    
    # CAS 2 : Si k > 1, afficher le meilleur à côté et les autres en dessous
    else:
        render_multiple_results(results, query_face, metric)


def render_single_result_side_by_side(result, query_face, metric):
    """
    Affiche un seul résultat côte à côte avec l'image originale
    
    Args:
        result: Dictionnaire du résultat
        query_face: Image PIL du visage requête
        metric: Métrique utilisée
    """
    st.markdown("#### Comparaison")
    
    # Créer deux colonnes égales
    col1, col2 = st.columns(2)
    
    # Colonne 1 : Votre visage
    with col1:
        st.markdown(
            "<div style='text-align: center;'>",
            unsafe_allow_html=True
        )
        st.image(query_face, caption="Votre visage", use_container_width=True)
        st.markdown("**Votre visage détecté**")
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Colonne 2 : Meilleur sosie
    with col2:
        person_name = result['person_name'].replace('_', ' ')
        score = result['similarity_score']
        percentage = convert_score_to_percentage(score, metric)
        
        st.markdown(
            "<div style='text-align: center;'>",
            unsafe_allow_html=True
        )
        st.image(result['face_image'], caption="Votre sosie", use_container_width=True)
        st.markdown(f"**{person_name}**")
        
        # Barre de progression
        st.progress(percentage / 100)
        st.markdown(f"**Similarité : {percentage:.1f}%**")
        st.markdown("</div>", unsafe_allow_html=True)


def render_multiple_results(results, query_face, metric):
    """
    Affiche plusieurs résultats : meilleur à côté, autres en dessous
    
    Args:
        results: Liste des résultats
        query_face: Image PIL du visage requête
        metric: Métrique utilisée
    """
    # PARTIE 1 : Meilleur sosie à côté de l'image originale
    st.markdown("#### Votre meilleur sosie")
    
    best_result = results[0]
    
    # Créer deux colonnes
    col1, col2 = st.columns(2)
    
    # Colonne 1 : Votre visage
    with col1:
        st.markdown(
            "<div style='text-align: center;'>",
            unsafe_allow_html=True
        )
        st.image(query_face, caption="Votre visage", use_container_width=True)
        st.markdown("**Votre visage détecté**")
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Colonne 2 : Meilleur sosie
    with col2:
        person_name = best_result['person_name'].replace('_', ' ')
        score = best_result['similarity_score']
        percentage = convert_score_to_percentage(score, metric)
        
        st.markdown(
            "<div style='text-align: center;'>",
            unsafe_allow_html=True
        )
        st.image(best_result['face_image'], caption="Meilleur sosie", use_container_width=True)
        st.markdown(f"**1. {person_name}**")
        
        # Barre de progression avec couleur
        progress_color = get_progress_color(percentage)
        st.markdown(
            f"""
            <div style='background-color: #e0e0e0; border-radius: 10px; overflow: hidden;'>
                <div style='background-color: {progress_color}; width: {percentage}%; 
                            height: 20px; border-radius: 10px; transition: width 0.3s ease;'>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown(f"<h3 style='text-align: center; color: {progress_color};'>{percentage:.1f}%</h3>", 
                   unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    # PARTIE 2 : Autres sosies en dessous (si plus d'un résultat)
    if len(results) > 1:
        st.markdown("")
        st.markdown("---")
        st.markdown(f"#### Autres sosies (Top {len(results)})")
        st.markdown("")
        
        # Créer une grille pour les autres résultats
        render_grid_results(results[1:], metric, start_index=2)


def render_grid_results(results, metric, start_index=1):
    """
    Affiche les résultats en grille
    
    Args:
        results: Liste des résultats
        metric: Métrique utilisée
        start_index: Index de départ pour la numérotation
    """
    cols = st.columns(settings.GRID_COLUMNS)
    
    for idx, result in enumerate(results):
        col_idx = idx % settings.GRID_COLUMNS
        
        with cols[col_idx]:
            # Image
            st.image(result['face_image'], use_container_width=True)
            
            # Nom de la personne
            person_name = result['person_name'].replace('_', ' ')
            st.markdown(f"**{start_index + idx}. {person_name}**")
            
            # Score de similarité
            score = result['similarity_score']
            percentage = convert_score_to_percentage(score, metric)
            
            # Barre de progression
            st.progress(percentage / 100)
            st.markdown(f"Similarité : **{percentage:.1f}%**")
            
            st.markdown("")  # Espacement


def convert_score_to_percentage(score, metric):
    """
    Convertit un score de similarité en pourcentage
    
    Args:
        score: Score brut
        metric: 'cosine' ou 'euclidean'
        
    Returns:
        Pourcentage entre 0 et 100
    """
    if metric == 'cosine':
        # Cosinus : [-1, 1] → [0, 100]
        percentage = (score + 1) * 50
    else:
        # Euclidienne : converti en similarité
        percentage = score * 100
    
    return max(0, min(100, percentage))


def get_progress_color(percentage):
    """
    Retourne une couleur selon le pourcentage
    
    Args:
        percentage: Pourcentage de similarité
        
    Returns:
        Code couleur hexadécimal
    """
    if percentage >= 90:
        return "#4CAF50"  # Vert
    elif percentage >= 75:
        return "#2196F3"  # Bleu
    elif percentage >= 60:
        return "#FF9800"  # Orange
    else:
        return "#F44336"  # Rouge


def render_comparison_chart(results, metric):
    """
    Affiche un graphique de comparaison des scores
    
    Args:
        results: Liste des résultats
        metric: Métrique utilisée
    """
    if len(results) < 2:
        return
    
    st.markdown("---")
    st.markdown("### Analyse comparative")
    
    # Préparer les données
    names = [r['person_name'].replace('_', ' ')[:20] for r in results]
    scores = [convert_score_to_percentage(r['similarity_score'], metric) 
              for r in results]
    
    # Créer le graphique
    fig, ax = plt.subplots(figsize=(10, max(6, len(results) * 0.5)))
    
    # Couleurs dégradées
    colors = [get_progress_color(s) for s in scores]
    bars = ax.barh(names, scores, color=colors)
    
    # Personnalisation
    ax.set_xlabel('Similarité (%)', fontsize=12, fontweight='bold')
    ax.set_title('Comparaison des scores de similarité', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xlim(0, 100)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Inverser l'ordre (meilleur en haut)
    ax.invert_yaxis()
    
    # Ajouter les valeurs sur les barres
    for bar, score in zip(bars, scores):
        width = bar.get_width()
        ax.text(width + 1, bar.get_y() + bar.get_height()/2, 
                f'{score:.1f}%', 
                ha='left', va='center', fontsize=10, fontweight='bold')
    
    # Style
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.5)
    ax.spines['bottom'].set_linewidth(0.5)
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def render_detailed_comparison(results, query_face, metric):
    """
    Affiche une comparaison détaillée avec statistiques
    
    Args:
        results: Liste des résultats
        query_face: Image du visage requête
        metric: Métrique utilisée
    """
    if len(results) < 2:
        return
    
    st.markdown("---")
    st.markdown("### Statistiques détaillées")
    
    # Calculer les statistiques
    scores = [convert_score_to_percentage(r['similarity_score'], metric) 
              for r in results]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Score moyen", f"{sum(scores) / len(scores):.1f}%")
    
    with col2:
        st.metric("Score max", f"{max(scores):.1f}%")
    
    with col3:
        st.metric("Score min", f"{min(scores):.1f}%")
    
    with col4:
        st.metric("Écart-type", f"{(sum((x - sum(scores)/len(scores))**2 for x in scores) / len(scores))**0.5:.1f}%")


def render_no_face_message():
    """Affiche un message quand aucun visage n'est détecté"""
    st.error("Aucun visage détecté")
    st.markdown(settings.NO_FACE_DETECTED_MESSAGE)
