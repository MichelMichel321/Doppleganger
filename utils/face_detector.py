"""
utils/face_detector.py
Détecte et extrait les visages dans les images
"""

import cv2
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN
import torch

class FaceDetector:
    """
    Classe pour détecter et extraire les visages
    """
    
    def __init__(self, image_size=160, margin=0, device=None):
        """
        Initialise le détecteur MTCNN
        
        Args:
            image_size: Taille de sortie du visage (160x160 pour FaceNet)
            margin: Marge autour du visage en pixels
            device: 'cuda' pour GPU, 'cpu' pour CPU, None pour auto-détection
        """
        # Déterminer le device (GPU si disponible, sinon CPU)
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🔧 Initialisation de MTCNN...")
        print(f"   Device : {self.device}")
        
        # Initialiser MTCNN
        self.mtcnn = MTCNN(
            image_size=image_size,  # Taille finale du visage
            margin=margin,          # Marge autour du visage
            min_face_size=20,       # Taille minimale du visage à détecter
            thresholds=[0.6, 0.7, 0.7],  # Seuils pour P-Net, R-Net, O-Net
            factor=0.709,           # Facteur de réduction pyramidale
            post_process=True,      # Normalisation automatique
            device=self.device,
            keep_all=False          # Garder seulement le meilleur visage
        )
        
        print("✅ MTCNN initialisé\n")
    
    def detect_face(self, image_path):
        """
        Détecte et extrait le visage d'une image
        
        Args:
            image_path: Chemin vers l'image
            
        Returns:
            face_tensor: Tensor du visage (160x160x3) normalisé ou None
            face_pil: Image PIL du visage ou None
            detection_info: Dictionnaire avec infos de détection ou None
        """
        try:
            # Charger l'image
            img = Image.open(image_path)
            
            # Convertir en RGB si nécessaire
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Détecter le visage et obtenir les détails
            boxes, probs, landmarks = self.mtcnn.detect(img, landmarks=True)
            
            # Vérifier si un visage a été détecté
            if boxes is None:
                return None, None, None
            
            # Extraire le visage
            face_tensor = self.mtcnn(img)
            
            if face_tensor is None:
                return None, None, None
            
            # Convertir le tensor en image PIL pour visualisation
            face_array = face_tensor.permute(1, 2, 0).cpu().numpy()
            face_array = ((face_array + 1) * 127.5).astype(np.uint8)  # Dénormaliser
            face_pil = Image.fromarray(face_array)
            
            # Informations de détection
            detection_info = {
                'box': boxes[0].tolist(),           # [x, y, width, height]
                'probability': float(probs[0]),      # Score de confiance
                'landmarks': landmarks[0].tolist()   # 5 points du visage
            }
            
            return face_tensor, face_pil, detection_info
            
        except Exception as e:
            print(f"⚠️  Erreur lors du traitement de {image_path}: {e}")
            return None, None, None
    
    def detect_face_opencv(self, image_path):
        """
        Détecte le visage en utilisant OpenCV (méthode alternative)
        Utile pour comprendre la différence avec MTCNN
        
        Args:
            image_path: Chemin vers l'image
            
        Returns:
            face_array: Array numpy du visage ou None
        """
        # Charger l'image
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        # Convertir en niveaux de gris
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Charger le classificateur Haar Cascade
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Détecter les visages
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        if len(faces) == 0:
            return None
        
        # Prendre le premier visage
        (x, y, w, h) = faces[0]
        face = img[y:y+h, x:x+w]
        
        # Redimensionner à 160x160
        face = cv2.resize(face, (160, 160))
        
        return face
    
    def batch_detect_faces(self, image_paths, show_progress=True):
        """
        Détecte les visages dans plusieurs images
        
        Args:
            image_paths: Liste des chemins d'images
            show_progress: Afficher la progression
            
        Returns:
            results: Liste de tuples (face_tensor, face_pil, detection_info)
        """
        results = []
        
        if show_progress:
            from tqdm import tqdm
            image_paths = tqdm(image_paths, desc="Détection des visages")
        
        for img_path in image_paths:
            face_tensor, face_pil, info = self.detect_face(img_path)
            results.append((face_tensor, face_pil, info))
        
        return results
    
    def visualize_detection(self, image_path, save_path=None):
        """
        Visualise la détection avec les landmarks
        
        Args:
            image_path: Chemin vers l'image
            save_path: Où sauvegarder la visualisation (optionnel)
        """
        import matplotlib.pyplot as plt
        
        # Charger l'image
        img = Image.open(image_path)
        
        # Détecter
        boxes, probs, landmarks = self.mtcnn.detect(img, landmarks=True)
        
        if boxes is None:
            print("❌ Aucun visage détecté")
            return
        
        # Créer la figure
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # Image originale avec box
        axes[0].imshow(img)
        axes[0].set_title('Image originale avec détection', fontweight='bold')
        axes[0].axis('off')
        
        # Dessiner le rectangle
        box = boxes[0]
        rect = plt.Rectangle(
            (box[0], box[1]), 
            box[2] - box[0], 
            box[3] - box[1],
            fill=False, 
            color='red', 
            linewidth=2
        )
        axes[0].add_patch(rect)
        
        # Dessiner les landmarks
        if landmarks is not None:
            axes[0].scatter(
                landmarks[0][:, 0], 
                landmarks[0][:, 1], 
                c='blue', 
                s=50, 
                marker='o'
            )
        
        # Afficher le score
        axes[0].text(
            box[0], box[1] - 10,
            f'Confiance: {probs[0]:.2%}',
            color='red',
            fontsize=10,
            bbox=dict(facecolor='white', alpha=0.7)
        )
        
        # Visage extrait
        face_tensor, face_pil, _ = self.detect_face(image_path)
        if face_pil is not None:
            axes[1].imshow(face_pil)
            axes[1].set_title('Visage extrait (160x160)', fontweight='bold')
            axes[1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Visualisation sauvegardée : {save_path}")
        
        plt.show()


# Script de test
if __name__ == '__main__':
    print("🔍 Test du détecteur de visages\n")
    
    # Créer le détecteur
    detector = FaceDetector(image_size=160, margin=0)
    
    # Tester avec une image du dataset
    from pathlib import Path
    
    lfw_dir = Path('data/lfw')
    
    # Trouver une image de test
    test_images = list(lfw_dir.glob('*/*.jpg'))[:5]
    
    print(f"📸 Test sur {len(test_images)} images...\n")
    
    for img_path in test_images:
        print(f"Image : {img_path.name}")
        
        face_tensor, face_pil, info = detector.detect_face(img_path)
        
        if face_tensor is not None:
            print(f"   ✅ Visage détecté")
            print(f"   📊 Confiance : {info['probability']:.2%}")
            print(f"   📐 Box : {info['box']}")
        else:
            print(f"   ❌ Aucun visage détecté")
        
        print()
    
    # Visualiser une détection
    if test_images:
        print("🖼️  Visualisation d'une détection...\n")
        detector.visualize_detection(
            test_images[0], 
            save_path='data/detection_example.png'
        )