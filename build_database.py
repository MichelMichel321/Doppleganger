"""
build_database.py
Script pour construire la base de données d'embeddings complète
"""

import sys
from pathlib import Path

# Ajouter le dossier parent au path
sys.path.append(str(Path(__file__).parent))

from utils.dataset_loader import DatasetLoader
from utils.face_detector import FaceDetector
from models.face_encoder import FaceEncoder

def build_full_database(
    data_dir='data',
    save_path='data/embeddings_database.pkl',
    min_images_per_person=1,
    max_images=None
):
    """
    Construit la base de données complète d'embeddings
    
    Args:
        data_dir: Dossier des données
        save_path: Où sauvegarder la base
        min_images_per_person: Minimum d'images par personne
        max_images: Nombre maximum d'images à traiter (None = toutes)
    """
    print("="*70)
    print("🚀 CONSTRUCTION DE LA BASE DE DONNÉES DOPPELGANGER")
    print("="*70 + "\n")
    
    # 1. Charger le dataset
    print("📂 ÉTAPE 1/4 : Chargement du dataset")
    print("-" * 70)
    loader = DatasetLoader(data_dir=data_dir)
    image_data = loader.get_image_paths(min_images_per_person=min_images_per_person)
    
    # Limiter le nombre d'images si demandé
    if max_images is not None and max_images < len(image_data):
        print(f"⚠️  Limitation à {max_images} images (au lieu de {len(image_data)})")
        image_data = image_data[:max_images]
    
    print(f"✅ {len(image_data)} images chargées\n")
    
    # 2. Initialiser le détecteur
    print("🔍 ÉTAPE 2/4 : Initialisation du détecteur de visages")
    print("-" * 70)
    detector = FaceDetector(image_size=160, margin=0)
    
    # 3. Initialiser l'encodeur
    print("🧠 ÉTAPE 3/4 : Initialisation de l'encodeur FaceNet")
    print("-" * 70)
    encoder = FaceEncoder(pretrained='vggface2')
    
    # 4. Construire la base
    print("🏗️  ÉTAPE 4/4 : Construction de la base d'embeddings")
    print("-" * 70)
    database = encoder.build_database(
        image_data=image_data,
        face_detector=detector,
        save_path=save_path
    )
    
    print("="*70)
    print("✅ BASE DE DONNÉES CONSTRUITE AVEC SUCCÈS !")
    print("="*70)
    
    return database


if __name__ == '__main__':
    import argparse
    
    # Parser d'arguments
    parser = argparse.ArgumentParser(description='Construire la base de données d\'embeddings')
    parser.add_argument('--data-dir', type=str, default='data', 
                       help='Dossier contenant le dataset LFW')
    parser.add_argument('--save-path', type=str, default='data/embeddings_database.pkl',
                       help='Où sauvegarder la base')
    parser.add_argument('--min-images', type=int, default=1,
                       help='Minimum d\'images par personne')
    parser.add_argument('--max-images', type=int, default=None,
                       help='Maximum d\'images à traiter (None = toutes)')
    
    args = parser.parse_args()
    
    # Construire la base
    build_full_database(
        data_dir=args.data_dir,
        save_path=args.save_path,
        min_images_per_person=args.min_images,
        max_images=args.max_images
    )