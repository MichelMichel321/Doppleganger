"""
utils/dataset_loader.py
Télécharge et gère le dataset LFW (Labeled Faces in the Wild)
"""

import os
import urllib.request
import tarfile
from pathlib import Path
from tqdm import tqdm
import ssl

class DownloadProgressBar(tqdm):
    """Barre de progression pour le téléchargement"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


class DatasetLoader:
    """
    Classe pour télécharger et gérer le dataset LFW
    """
    
    def __init__(self, data_dir='data'):
        """
        Initialise le loader
        
        Args:
            data_dir: Dossier où stocker les données
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # URL du dataset LFW
        self.lfw_url = 'http://vis-www.cs.umass.edu/lfw/lfw.tgz'
        self.lfw_dir = self.data_dir / 'lfw'
        self.tgz_path = self.data_dir / 'lfw.tgz'
    
    def download_lfw(self, force=False):
        """
        Télécharge le dataset LFW
        
        Args:
            force: Si True, re-télécharge même si déjà présent
        """
        # Vérifier si déjà téléchargé
        if self.lfw_dir.exists() and not force:
            print("✅ Dataset LFW déjà téléchargé")
            print(f"   Emplacement : {self.lfw_dir}")
            return
        
        print("📥 Téléchargement du dataset LFW...")
        print(f"   Source : {self.lfw_url}")
        print(f"   Taille : ~180 MB")
        print(f"   Destination : {self.tgz_path}\n")
        
        # Créer un contexte SSL non vérifié (pour éviter les erreurs de certificat)
        ssl_context = ssl._create_unverified_context()
        
        try:
            # Téléchargement avec barre de progression
            with DownloadProgressBar(unit='B', unit_scale=True, 
                                     miniters=1, desc='Téléchargement') as t:
                urllib.request.urlretrieve(
                    self.lfw_url, 
                    self.tgz_path,
                    reporthook=t.update_to,
                    context=ssl_context
                )
            
            print("\n✅ Téléchargement terminé")
            
            # Extraction
            print("\n📦 Extraction des fichiers...")
            with tarfile.open(self.tgz_path, 'r:gz') as tar:
                tar.extractall(self.data_dir)
            
            print("✅ Extraction terminée")
            
            # Nettoyage (optionnel)
            print(f"\n🗑️  Suppression de l'archive...")
            self.tgz_path.unlink()
            print("✅ Nettoyage terminé")
            
        except Exception as e:
            print(f"\n❌ Erreur lors du téléchargement : {e}")
            if self.tgz_path.exists():
                self.tgz_path.unlink()
            raise
    
    def get_image_paths(self, min_images_per_person=1):
        """
        Récupère tous les chemins des images
        
        Args:
            min_images_per_person: Nombre minimum d'images par personne
            
        Returns:
            Liste de tuples (chemin_image, nom_personne)
        """
        if not self.lfw_dir.exists():
            raise FileNotFoundError(
                f"Dataset LFW non trouvé dans {self.lfw_dir}. "
                "Exécutez d'abord download_lfw()"
            )
        
        image_data = []
        
        # Parcourir tous les dossiers de personnes
        for person_dir in self.lfw_dir.iterdir():
            if not person_dir.is_dir():
                continue
            
            # Récupérer toutes les images de cette personne
            images = list(person_dir.glob('*.jpg'))
            
            # Filtrer selon le nombre minimum d'images
            if len(images) >= min_images_per_person:
                for img_path in images:
                    image_data.append((str(img_path), person_dir.name))
        
        return image_data
    
    def get_statistics(self):
        """
        Obtient les statistiques du dataset
        
        Returns:
            Dictionnaire avec les statistiques
        """
        if not self.lfw_dir.exists():
            return None
        
        stats = {
            'total_persons': 0,
            'total_images': 0,
            'images_per_person': {},
            'max_images_person': None,
            'min_images_person': None
        }
        
        for person_dir in self.lfw_dir.iterdir():
            if not person_dir.is_dir():
                continue
            
            images = list(person_dir.glob('*.jpg'))
            num_images = len(images)
            
            if num_images > 0:
                stats['total_persons'] += 1
                stats['total_images'] += num_images
                stats['images_per_person'][person_dir.name] = num_images
        
        # Trouver la personne avec le plus/moins d'images
        if stats['images_per_person']:
            max_person = max(stats['images_per_person'].items(), 
                           key=lambda x: x[1])
            min_person = min(stats['images_per_person'].items(), 
                           key=lambda x: x[1])
            
            stats['max_images_person'] = max_person
            stats['min_images_person'] = min_person
        
        return stats
    
    def display_statistics(self):
        """Affiche les statistiques du dataset"""
        stats = self.get_statistics()
        
        if stats is None:
            print("❌ Dataset non trouvé")
            return
        
        print("\n" + "="*60)
        print("📊 STATISTIQUES DU DATASET LFW")
        print("="*60)
        print(f"👥 Nombre total de personnes : {stats['total_persons']}")
        print(f"📸 Nombre total d'images     : {stats['total_images']}")
        print(f"📈 Moyenne d'images/personne : {stats['total_images'] / stats['total_persons']:.1f}")
        
        if stats['max_images_person']:
            name, count = stats['max_images_person']
            print(f"\n🏆 Personne avec le plus d'images :")
            print(f"   {name} : {count} images")
        
        if stats['min_images_person']:
            name, count = stats['min_images_person']
            print(f"\n📉 Personne avec le moins d'images :")
            print(f"   {name} : {count} image(s)")
        
        print("="*60 + "\n")


# Script de test
if __name__ == '__main__':
    print("🚀 Téléchargement et exploration du dataset LFW\n")
    
    # Créer le loader
    loader = DatasetLoader(data_dir='data')
    
    # Télécharger le dataset
    loader.download_lfw()
    
    # Afficher les statistiques
    loader.display_statistics()
    
    # Récupérer quelques exemples
    print("📋 Exemples de chemins d'images :")
    image_data = loader.get_image_paths()
    for i, (path, person) in enumerate(image_data[:5]):
        print(f"   {i+1}. {person} : {Path(path).name}")
    
    print(f"\n✅ Total : {len(image_data)} images disponibles")