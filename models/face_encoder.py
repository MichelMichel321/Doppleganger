"""
models/face_encoder.py
Génère les embeddings des visages avec FaceNet
"""

import torch
import numpy as np
from facenet_pytorch import InceptionResnetV1
from pathlib import Path
import pickle
from tqdm import tqdm
from PIL import Image

class FaceEncoder:
    """
    Classe pour encoder les visages en embeddings
    """
    
    def __init__(self, pretrained='vggface2', device=None):
        """
        Initialise l'encodeur FaceNet
        
        Args:
            pretrained: Modèle pré-entraîné ('vggface2' ou 'casia-webface')
            device: 'cuda' pour GPU, 'cpu' pour CPU, None pour auto
        """
        # Déterminer le device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🧠 Initialisation de FaceNet...")
        print(f"   Modèle pré-entraîné : {pretrained}")
        print(f"   Device : {self.device}")
        
        # Charger le modèle FaceNet
        self.model = InceptionResnetV1(pretrained=pretrained).eval().to(self.device)
        
        # Mettre en mode évaluation (pas d'entraînement)
        self.model.eval()
        
        print("✅ FaceNet chargé\n")
        
        # Afficher les informations du modèle
        self._print_model_info()
    
    def _print_model_info(self):
        """Affiche les informations sur le modèle"""
        # Calculer le nombre de paramètres
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print("📊 Informations sur le modèle :")
        print(f"   Architecture      : InceptionResnetV1")
        print(f"   Taille embedding  : 512 dimensions")
        print(f"   Paramètres totaux : {total_params:,}")
        print(f"   Paramètres train. : {trainable_params:,}")
        print()
    
    def get_embedding(self, face_tensor):
        """
        Génère l'embedding d'un visage
        
        Args:
            face_tensor: Tensor du visage (3, 160, 160) normalisé
            
        Returns:
            embedding: Vecteur numpy de 512 dimensions
        """
        # Vérifier que le tensor est au bon format
        if face_tensor is None:
            return None
        
        # S'assurer que le tensor est sur le bon device
        face_tensor = face_tensor.to(self.device)
        
        # Ajouter une dimension batch si nécessaire
        if face_tensor.dim() == 3:
            face_tensor = face_tensor.unsqueeze(0)  # (1, 3, 160, 160)
        
        # Générer l'embedding (sans calcul de gradient)
        with torch.no_grad():
            embedding = self.model(face_tensor)
        
        # Convertir en numpy et retourner
        embedding = embedding.cpu().numpy().flatten()
        
        return embedding
    
    def normalize_embedding(self, embedding):
        """
        Normalise l'embedding (norme L2 = 1)
        Crucial pour la similarité cosinus
        
        Args:
            embedding: Vecteur numpy
            
        Returns:
            embedding_normalized: Vecteur normalisé
        """
        if embedding is None:
            return None
        
        # Normalisation L2
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return embedding
        
        return embedding / norm
    
    def encode_from_path(self, image_path, face_detector):
        """
        Pipeline complet : détection + embedding
        
        Args:
            image_path: Chemin vers l'image
            face_detector: Instance de FaceDetector
            
        Returns:
            embedding: Vecteur numpy ou None
            face_pil: Image PIL du visage ou None
        """
        # Détecter le visage
        face_tensor, face_pil, info = face_detector.detect_face(image_path)
        
        if face_tensor is None:
            return None, None
        
        # Générer l'embedding
        embedding = self.get_embedding(face_tensor)
        
        # Normaliser
        embedding = self.normalize_embedding(embedding)
        
        return embedding, face_pil
    
    def build_database(self, image_data, face_detector, save_path='data/embeddings_database.pkl'):
        """
        Construit la base de données d'embeddings pour tout le dataset
        
        Args:
            image_data: Liste de tuples (image_path, person_name)
            face_detector: Instance de FaceDetector
            save_path: Où sauvegarder la base
            
        Returns:
            database: Dictionnaire avec les embeddings
        """
        print("="*70)
        print("🏗️  CONSTRUCTION DE LA BASE DE DONNÉES D'EMBEDDINGS")
        print("="*70)
        print(f"📊 Nombre d'images à traiter : {len(image_data)}")
        print(f"💾 Sauvegarde : {save_path}\n")
        
        database = {
            'embeddings': [],      # Liste des embeddings
            'image_paths': [],     # Chemins des images
            'person_names': [],    # Noms des personnes
            'faces': []            # Images des visages (optionnel, pour debug)
        }
        
        # Statistiques
        stats = {
            'processed': 0,
            'successful': 0,
            'failed': 0
        }
        
        # Traiter chaque image
        print("🔄 Traitement en cours...\n")
        
        for img_path, person_name in tqdm(image_data, desc="Extraction embeddings"):
            stats['processed'] += 1
            
            # Encoder l'image
            embedding, face_pil = self.encode_from_path(img_path, face_detector)
            
            if embedding is not None:
                # Succès
                database['embeddings'].append(embedding)
                database['image_paths'].append(img_path)
                database['person_names'].append(person_name)
                database['faces'].append(face_pil)
                
                stats['successful'] += 1
            else:
                # Échec
                stats['failed'] += 1
        
        # Convertir les embeddings en numpy array
        database['embeddings'] = np.array(database['embeddings'])
        
        # Afficher les statistiques
        print("\n" + "="*70)
        print("📊 STATISTIQUES DE CONSTRUCTION")
        print("="*70)
        print(f"✅ Images traitées avec succès : {stats['successful']}/{stats['processed']} ({stats['successful']/stats['processed']*100:.1f}%)")
        print(f"❌ Images échouées            : {stats['failed']}/{stats['processed']} ({stats['failed']/stats['processed']*100:.1f}%)")
        print(f"📐 Shape des embeddings       : {database['embeddings'].shape}")
        print("="*70 + "\n")
        
        # Sauvegarder la base de données
        print(f"💾 Sauvegarde de la base de données...")
        save_dir = Path(save_path).parent
        save_dir.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'wb') as f:
            pickle.dump(database, f)
        
        # Taille du fichier
        file_size = Path(save_path).stat().st_size / (1024 * 1024)  # MB
        print(f"✅ Base sauvegardée : {save_path}")
        print(f"   Taille : {file_size:.2f} MB\n")
        
        return database
    
    def load_database(self, load_path='data/embeddings_database.pkl'):
        """
        Charge une base de données d'embeddings existante
        
        Args:
            load_path: Chemin vers la base
            
        Returns:
            database: Dictionnaire avec les embeddings
        """
        print(f"📂 Chargement de la base de données...")
        print(f"   Fichier : {load_path}")
        
        with open(load_path, 'rb') as f:
            database = pickle.load(f)
        
        print(f"✅ Base chargée")
        print(f"   Nombre d'embeddings : {len(database['embeddings'])}")
        print(f"   Shape : {database['embeddings'].shape}\n")
        
        return database
    
    def visualize_embedding(self, embedding, person_name=None):
        """
        Visualise un embedding
        
        Args:
            embedding: Vecteur numpy
            person_name: Nom de la personne (optionnel)
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        
        # Graphique 1 : Valeurs de l'embedding
        axes[0].plot(embedding, linewidth=0.5)
        axes[0].set_title(f'Embedding complet (512 dimensions)\n{person_name or ""}', 
                         fontweight='bold')
        axes[0].set_xlabel('Dimension')
        axes[0].set_ylabel('Valeur')
        axes[0].grid(True, alpha=0.3)
        axes[0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        # Graphique 2 : Histogramme des valeurs
        axes[1].hist(embedding, bins=50, edgecolor='black', alpha=0.7)
        axes[1].set_title('Distribution des valeurs', fontweight='bold')
        axes[1].set_xlabel('Valeur')
        axes[1].set_ylabel('Fréquence')
        axes[1].grid(True, alpha=0.3)
        axes[1].axvline(x=0, color='r', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        plt.show()
        
        # Statistiques
        print("📊 Statistiques de l'embedding :")
        print(f"   Min    : {embedding.min():.4f}")
        print(f"   Max    : {embedding.max():.4f}")
        print(f"   Mean   : {embedding.mean():.4f}")
        print(f"   Std    : {embedding.std():.4f}")
        print(f"   Norme  : {np.linalg.norm(embedding):.4f}")



# Script de test
if __name__ == '__main__':
    print("🧪 Test de l'encodeur FaceNet\n")
    
    # Importer le détecteur
    import sys
    from pathlib import Path
    
    # Ajouter le dossier parent au path Python
    parent_dir = Path(__file__).parent.parent
    sys.path.insert(0, str(parent_dir))
    
    from utils.face_detector import FaceDetector
    from utils.dataset_loader import DatasetLoader
    
    # Créer les instances
    detector = FaceDetector()
    encoder = FaceEncoder()
    
    # Charger quelques images de test
    loader = DatasetLoader(data_dir='data')
    image_data = loader.get_image_paths()[:10]  # 10 premières images
    
    print(f"📸 Test sur {len(image_data)} images...\n")
    
    # Tester l'encodage
    for img_path, person_name in image_data[:3]:
        print(f"Image : {person_name}")
        
        embedding, face_pil = encoder.encode_from_path(img_path, detector)
        
        if embedding is not None:
            print(f"   ✅ Embedding généré")
            print(f"   📐 Shape : {embedding.shape}")
            print(f"   📊 Min/Max : [{embedding.min():.3f}, {embedding.max():.3f}]")
            print(f"   🧮 Norme : {np.linalg.norm(embedding):.3f}")
        else:
            print(f"   ❌ Échec")
        
        print()
    
    # Visualiser un embedding
    if len(image_data) > 0:
        print("🖼️  Visualisation d'un embedding...\n")
        img_path, person_name = image_data[0]
        embedding, _ = encoder.encode_from_path(img_path, detector)
        
        if embedding is not None:
            encoder.visualize_embedding(embedding, person_name)