"""
streamlit_app/core/image_processor.py
Utilitaires de traitement d'images
"""

from PIL import Image
import numpy as np

def resize_image(image, max_size=800):
    """
    Redimensionne une image si elle est trop grande
    
    Args:
        image: PIL.Image
        max_size: Taille maximale (largeur ou hauteur)
        
    Returns:
        PIL.Image redimensionnée
    """
    width, height = image.size
    
    if width <= max_size and height <= max_size:
        return image
    
    # Calculer le ratio
    if width > height:
        new_width = max_size
        new_height = int(height * (max_size / width))
    else:
        new_height = max_size
        new_width = int(width * (max_size / height))
    
    return image.resize((new_width, new_height), Image.LANCZOS)


def validate_image(image):
    """
    Valide qu'une image est correcte
    
    Args:
        image: PIL.Image
        
    Returns:
        (is_valid, error_message)
    """
    # Vérifier le format
    if image.mode not in ['RGB', 'RGBA', 'L']:
        return False, "Format d'image non supporté"
    
    # Vérifier la taille minimale
    width, height = image.size
    if width < 50 or height < 50:
        return False, "Image trop petite (minimum 50×50 pixels)"
    
    # Vérifier la taille maximale
    if width > 5000 or height > 5000:
        return False, "Image trop grande (maximum 5000×5000 pixels)"
    
    return True, ""


def convert_to_rgb(image):
    """
    Convertit une image en RGB
    
    Args:
        image: PIL.Image
        
    Returns:
        PIL.Image en mode RGB
    """
    if image.mode == 'RGB':
        return image
    
    return image.convert('RGB')