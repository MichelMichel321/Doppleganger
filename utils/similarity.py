"""
utils/similarity.py
Calculs de similarité et recherche de sosies
VERSION COMPATIBLE ANIME + RÉEL
"""

import numpy as np
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image


class SimilarityCalculator:
    """Calculateur de similarité entre embeddings"""
    
    def __init__(self, metric='cosine'):
        """
        Initialise le calculateur
        
        Args:
            metric: 'cosine' ou 'euclidean'
        """
        if metric not in ['cosine', 'euclidean']:
            raise ValueError("metric doit être 'cosine' ou 'euclidean'")
        
        self.metric = metric
    
    def cosine_similarity(self, emb1, emb2):
        """
        Calcule la similarité cosinus entre deux embeddings
        
        Args:
            emb1: Embedding 1 (normalisé)
            emb2: Embedding 2 (normalisé)
            
        Returns:
            Score de similarité [-1, 1]
        """
        return np.dot(emb1, emb2)
    
    def euclidean_distance(self, emb1, emb2):
        """
        Calcule la distance euclidienne entre deux embeddings
        
        Args:
            emb1: Embedding 1
            emb2: Embedding 2
            
        Returns:
            Distance [0, ∞]
        """
        return np.linalg.norm(emb1 - emb2)
    
    def euclidean_to_similarity(self, distance):
        """
        Convertit une distance euclidienne en score de similarité
        
        Args:
            distance: Distance euclidienne
            
        Returns:
            Score de similarité [0, 1]
        """
        return 1 / (1 + distance)
    
    def find_most_similar(self, query_embedding, database_embeddings, top_k=5):
        """
        Trouve les K embeddings les plus similaires
        
        Args:
            query_embedding: Embedding requête (512,)
            database_embeddings: Matrice d'embeddings (N, 512)
            top_k: Nombre de résultats
            
        Returns:
            (indices, scores) des top K
        """
        if self.metric == 'cosine':
            # Calcul vectorisé des similarités
            similarities = database_embeddings @ query_embedding
            
            # Trier par ordre décroissant
            sorted_indices = np.argsort(similarities)[::-1]
            
            # Prendre les top K
            top_k_indices = sorted_indices[:top_k]
            top_k_scores = similarities[top_k_indices]
            
        else:  # euclidean
            # Calcul vectorisé des distances
            distances = np.linalg.norm(database_embeddings - query_embedding, axis=1)
            
            # Trier par ordre croissant
            sorted_indices = np.argsort(distances)
            
            # Prendre les top K
            top_k_indices = sorted_indices[:top_k]
            top_k_distances = distances[top_k_indices]
            
            # Convertir en similarité
            top_k_scores = np.array([self.euclidean_to_similarity(d) for d in top_k_distances])
        
        return top_k_indices, top_k_scores


class DoppelgangerFinder:
    """Système complet de recherche de sosies"""
    
    def __init__(self, database_path, metric='cosine'):
        """
        Initialise le finder
        
        Args:
            database_path: Chemin vers la base d'embeddings (.pkl)
            metric: Métrique de similarité
        """
        self.database_path = Path(database_path)
        self.metric = metric
        
        # Charger la base de données
        self._load_database()
        
        # Initialiser le calculateur
        self.calculator = SimilarityCalculator(metric=metric)
    
    def _load_database(self):
        """Charge la base de données depuis le fichier pickle"""
        if not self.database_path.exists():
            raise FileNotFoundError(f"Base de données non trouvée : {self.database_path}")
        
        with open(self.database_path, 'rb') as f:
            self.database = pickle.load(f)
        
        # Vérifier la structure
        required_keys = ['embeddings', 'image_paths']
        for key in required_keys:
            if key not in self.database:
                raise KeyError(f"Clé manquante dans la base de données : {key}")
        
        # Récupérer les données
        self.embeddings = self.database['embeddings']
        self.image_paths = self.database['image_paths']
        
        # CORRECTION : Supporter les deux formats (person_names et character_names)
        if 'person_names' in self.database:
            self.names = self.database['person_names']
        elif 'character_names' in self.database:
            self.names = self.database['character_names']
        else:
            # Si aucun des deux n'existe, extraire depuis les chemins
            self.names = [Path(p).parent.name for p in self.image_paths]
        
        # Faces (optionnel)
        self.faces = self.database.get('faces', None)
        
        print(f"✅ Base de données chargée : {len(self.embeddings)} embeddings")
    
    def find_doppelganger(self, query_embedding, top_k=5):
        """
        Trouve les K sosies les plus proches
        
        Args:
            query_embedding: Embedding du visage requête (512,)
            top_k: Nombre de résultats
            
        Returns:
            Liste de dictionnaires avec les résultats
        """
        # Rechercher les plus proches
        indices, scores = self.calculator.find_most_similar(
            query_embedding,
            self.embeddings,
            top_k=top_k
        )
        
        # Construire les résultats
        results = []
        for idx, score in zip(indices, scores):
            result = {
                'index': int(idx),
                'similarity_score': float(score),
                'person_name': self.names[idx],  # Utiliser self.names au lieu de self.person_names
                'image_path': self.image_paths[idx],
                'face_image': self.faces[idx] if self.faces else None
            }
            results.append(result)
        
        return results
    
    def search_by_image(self, image_path, detector, encoder, top_k=5):
        """
        Pipeline complet : image → embedding → recherche
        
        Args:
            image_path: Chemin vers l'image requête
            detector: Instance de FaceDetector
            encoder: Instance de FaceEncoder
            top_k: Nombre de résultats
            
        Returns:
            (results, query_face) ou (None, None) si échec
        """
        # Détecter le visage
        face_tensor, face_pil, detection_info = detector.detect_face(image_path)
        
        if face_tensor is None:
            print("❌ Aucun visage détecté dans l'image")
            return None, None
        
        # Extraire l'embedding
        query_embedding = encoder.get_embedding(face_tensor)
        query_embedding = encoder.normalize_embedding(query_embedding)
        
        # Rechercher les sosies
        results = self.find_doppelganger(query_embedding, top_k=top_k)
        
        return results, face_pil
    
    def display_results(self, results, query_face=None):
        """
        Affiche les résultats en mode texte
        
        Args:
            results: Liste des résultats
            query_face: Image PIL du visage requête (optionnel)
        """
        if query_face:
            print("\n🔍 Visage requête détecté")
        
        print(f"\n🎯 Top {len(results)} sosies trouvés :\n")
        print("=" * 70)
        
        for i, result in enumerate(results, 1):
            name = result['person_name'].replace('_', ' ')
            score = result['similarity_score']
            
            if self.metric == 'cosine':
                percentage = (score + 1) * 50
            else:
                percentage = score * 100
            
            print(f"{i:2d}. {name:40s} | Similarité : {percentage:5.2f}%")
        
        print("=" * 70)
    
    def visualize_results(self, results, query_face, save_path=None):
        """
        Visualise les résultats avec matplotlib
        
        Args:
            results: Liste des résultats
            query_face: Image PIL du visage requête
            save_path: Chemin de sauvegarde (optionnel)
        """
        n_results = len(results)
        n_cols = min(5, n_results + 1)
        n_rows = (n_results + n_cols) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
        
        # Gérer le cas d'un seul axe
        if n_rows == 1 and n_cols == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)
        
        # Aplatir les axes
        axes_flat = axes.flatten()
        
        # Afficher le visage requête
        axes_flat[0].imshow(query_face)
        axes_flat[0].set_title("Votre visage", fontweight='bold')
        axes_flat[0].axis('off')
        
        # Afficher les résultats
        for i, result in enumerate(results, 1):
            if i >= len(axes_flat):
                break
            
            ax = axes_flat[i]
            
            # Charger l'image
            if result['face_image'] is not None:
                face_img = result['face_image']
            else:
                face_img = Image.open(result['image_path'])
            
            # Afficher
            ax.imshow(face_img)
            
            # Titre
            name = result['person_name'].replace('_', ' ')[:30]
            score = result['similarity_score']
            
            if self.metric == 'cosine':
                percentage = (score + 1) * 50
            else:
                percentage = score * 100
            
            ax.set_title(f"{i}. {name}\n{percentage:.1f}%", fontsize=10)
            ax.axis('off')
        
        # Masquer les axes inutilisés
        for i in range(len(results) + 1, len(axes_flat)):
            axes_flat[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Visualisation sauvegardée : {save_path}")
        
        plt.show()