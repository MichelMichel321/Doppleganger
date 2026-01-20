"""
build_anime_database.py
Construction de la base d'embeddings pour les personnages d'anime
"""

import sys
import pickle
from pathlib import Path
from tqdm import tqdm
import numpy as np

# Ajouter le projet au path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.face_detector import FaceDetector
from models.face_encoder import FaceEncoder


class AnimeDatasetLoader:
    """Chargeur pour le dataset Anime_characters"""
    
    def __init__(self, data_dir="data/Anime_characters"):
        self.data_dir = Path(data_dir)
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Le dossier {self.data_dir} n'existe pas!")
    
    def get_image_paths(self):
        """
        Récupère tous les chemins d'images avec leurs personnages
        
        Returns:
            Liste de tuples (image_path, character_name)
        """
        image_data = []
        
        # Parcourir tous les sous-dossiers (personnages)
        for char_dir in self.data_dir.iterdir():
            if not char_dir.is_dir():
                continue
            
            character_name = char_dir.name
            
            # Récupérer toutes les images
            for img_path in char_dir.iterdir():
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    image_data.append((str(img_path), character_name))
        
        return image_data
    
    def get_statistics(self):
        """Affiche les statistiques du dataset"""
        characters = [d for d in self.data_dir.iterdir() if d.is_dir()]
        total_chars = len(characters)
        
        image_data = self.get_image_paths()
        total_images = len(image_data)
        
        return {
            'total_characters': total_chars,
            'total_images': total_images,
            'avg_images_per_char': total_images / total_chars if total_chars > 0 else 0
        }


def build_anime_database(max_images=None, output_path="data/anime_embeddings_database.pkl"):
    """
    Construit la base d'embeddings pour les personnages d'anime
    
    Args:
        max_images: Limite le nombre d'images (pour tests rapides)
        output_path: Chemin de sauvegarde de la base
    """
    print("=" * 70)
    print("🎌 CONSTRUCTION DE LA BASE DE DONNÉES D'EMBEDDINGS - ANIME")
    print("=" * 70)
    print()
    
    # Charger le dataset
    print("📂 Chargement du dataset Anime_characters...")
    loader = AnimeDatasetLoader()
    image_data = loader.get_image_paths()
    
    stats = loader.get_statistics()
    print(f"✅ Dataset chargé !")
    print(f"   - Personnages : {stats['total_characters']}")
    print(f"   - Images totales : {stats['total_images']}")
    print(f"   - Moyenne : {stats['avg_images_per_char']:.2f} images/personnage")
    print()
    
    # Limiter si demandé
    if max_images:
        image_data = image_data[:max_images]
        print(f"⚠️  Mode test : limitation à {max_images} images")
        print()
    
    # Initialiser les modèles
    print("🔧 Initialisation des modèles...")
    detector = FaceDetector(image_size=160, margin=0)
    encoder = FaceEncoder(pretrained='vggface2')
    print("✅ Modèles initialisés !")
    print()
    
    # Traiter les images
    print("🔄 Extraction des embeddings...")
    print()
    
    embeddings = []
    image_paths = []
    character_names = []
    faces = []
    
    success_count = 0
    fail_count = 0
    
    for img_path, char_name in tqdm(image_data, desc="Extraction embeddings"):
        try:
            # Détecter le visage
            face_tensor, face_pil, detection_info = detector.detect_face(img_path)
            
            if face_tensor is None:
                fail_count += 1
                continue
            
            # Extraire l'embedding
            embedding = encoder.get_embedding(face_tensor)
            
            # Normaliser L2
            embedding = encoder.normalize_embedding(embedding)
            
            # Sauvegarder
            embeddings.append(embedding)
            image_paths.append(img_path)
            character_names.append(char_name)
            faces.append(face_pil)
            
            success_count += 1
            
        except Exception as e:
            fail_count += 1
            continue
    
    print()
    print("=" * 70)
    print("📊 STATISTIQUES DE CONSTRUCTION")
    print("=" * 70)
    print(f"✅ Images traitées avec succès : {success_count}/{len(image_data)} ({success_count/len(image_data)*100:.1f}%)")
    print(f"❌ Images échouées            : {fail_count}/{len(image_data)} ({fail_count/len(image_data)*100:.1f}%)")
    
    if success_count == 0:
        print()
        print("❌ ERREUR : Aucune image traitée avec succès!")
        print("   Raisons possibles :")
        print("   - Les images d'anime sont trop stylisées pour MTCNN")
        print("   - Les visages ne sont pas détectables")
        print("   - Le dataset est corrompu")
        return
    
    print(f"📐 Shape des embeddings       : ({success_count}, 512)")
    print("=" * 70)
    print()
    
    # Créer la base de données
    database = {
        'embeddings': np.array(embeddings, dtype=np.float32),
        'image_paths': image_paths,
        'character_names': character_names,
        'faces': faces
    }
    
    # Sauvegarder
    print(f"💾 Sauvegarde de la base de données...")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pickle.dump(database, f)
    
    # Vérifier la taille du fichier
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    
    print(f"✅ Base sauvegardée : {output_path}")
    print(f"   Taille : {file_size_mb:.2f} MB")
    print()
    print("=" * 70)
    print("✅ CONSTRUCTION TERMINÉE !")
    print("=" * 70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Construction de la base d'embeddings anime")
    parser.add_argument('--max-images', type=int, default=None,
                       help='Limite le nombre d\'images à traiter (pour tests)')
    parser.add_argument('--output', type=str, default='data/anime_embeddings_database.pkl',
                       help='Chemin de sauvegarde de la base')
    
    args = parser.parse_args()
    
    build_anime_database(
        max_images=args.max_images,
        output_path=args.output
    )