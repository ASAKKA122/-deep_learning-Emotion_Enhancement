# 🎭 Emotional Speech Enhancement with Diffusion Models

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![ResNet](https://img.shields.io/badge/Model-ResNet--50-orange)
![Diffusion](https://img.shields.io/badge/Diffusion-Model-purple)

Une solution innovante de génération et d'amélioration de données vocales émotionnelles utilisant des autoencodeurs variationnels (VAE) et des modèles de diffusion. Ce projet augmente la clarté émotionnelle des signaux audio pour améliorer la reconnaissance et la synthèse des émotions.

---

## 🌟 Fonctionnalités

- 🎙️ **Amélioration émotionnelle** – Augmentation de la clarté des émotions dans les signaux audio
- 🔊 **Traitement de mel-spectrogrammes** – Conversion et génération de représentations audio
- 🧠 **Reconnaissance émotionnelle** – Classification à 6 émotions (colère, tristesse, joie, peur, neutralité, dégoût)
- 📊 **Diffusion stable** – Génération de données vocales de haute qualité
- ✨ **Augmentation de données** – Création de datasets émotionnels enrichis
- 📈 **Évaluation automatique** – Mesure de la qualité émotionnelle avec ResNet-50

---

## 🛠️ Technologies Utilisées

- **Deep Learning :** PyTorch, ResNet-50
- **Traitement Audio :** Librosa, mel-spectrograms, STFT
- **Modèles Génératifs :** Diffusion Models (DDPM), VAE
- **Embeddings :** Emotion embedding, Speaker embedding
- **Datasets :** EmoDB, RAVDESS
- **Évaluation :** Confusion Matrix, F1-Score, Precision, Recall

---

## 📦 Installation

### Prérequis

- Python 3.8+
- PyTorch 2.0+
- Jupyter Notebook

### Étapes d'installation

1. **Cloner le repository**
```bash
git clone https://github.com/votre-repo/emotional-speech-diffusion.git
cd emotional-speech-diffusion
```

2. **Installer les dépendances**
```bash
pip install torch torchvision torchaudio
pip install librosa soundfile numpy pandas matplotlib seaborn
pip install scikit-learn tqdm jupyter ipywidgets
```

3. **Lancer le notebook**
```bash
jupyter notebook emotional_speech_diffusion.ipynb
```

---

## 🚀 Utilisation

### Ouvrir le notebook Jupyter

Le fichier `emotional_speech_diffusion.ipynb` contient toutes les étapes du projet :

1. **Prétraitement des données** – Téléchargement et conversion des datasets EmoDB et RAVDESS
2. **Extraction de mel-spectrogrammes** – Transformation audio vers représentation visuelle
3. **Entraînement du modèle de reconnaissance** – ResNet-50 pour l'emotion embedding
4. **Entraînement du modèle de diffusion** – Génération de données vocales améliorées
5. **Évaluation et résultats** – Comparaison des performances avant/après amélioration

### Exécution pas à pas
```python
# Exemple d'utilisation dans le notebook

# 1. Charger les données
from utils import load_dataset
emodb_data = load_dataset('emodb')
ravdess_data = load_dataset('ravdess')

# 2. Générer des mel-spectrogrammes
from preprocessing import audio_to_melspec
melspec = audio_to_melspec(audio_path, sr=22025)

# 3. Entraîner le modèle de reconnaissance
from models import EmotionRecognitionModel
model = EmotionRecognitionModel()
model.train(train_data, epochs=800, lr=1e-4)

# 4. Générer des données améliorées
from diffusion import DiffusionModel
diffusion = DiffusionModel()
enhanced_audio = diffusion.generate(emotion='anger', intensity='high')

# 5. Évaluer les résultats
from evaluation import evaluate_model
results = evaluate_model(enhanced_audio)
print(f"Accuracy: {results['accuracy']:.2%}")
```

---

## 🎯 Modèles IA Utilisés

### Reconnaissance Émotionnelle (SER)
- **Architecture :** ResNet-50
- **Accuracy :** 98.31%
- **Loss Function :** CrossEntropyLoss
- **Optimizer :** Adam (lr=1e-4)

### Génération avec Diffusion
- **Type :** DDPM (Denoised Diffusion Probabilistic Model)
- **Steps :** 1000 (forward + reverse)
- **Architecture :** U-Net avec ResNet blocks
- **Embeddings :** Emotion + Utterance-style + Temporal

### Évaluation (LLM as Judge)
- **Modèle Juge :** ResNet-50 en mode inférence
- **Métriques :** WA, UA, F1-Score, Confusion Matrix
- **Validation :** Comparaison données originales vs générées

---

## 📊 Préparation du Prompt

Le modèle de diffusion utilise des embeddings conditionnels pour guider la génération :

### Structure des Embeddings
```python
conditional_input = {
    "emotion_embedding": emotion_vector,      # Vecteur 512D extrait par ResNet-50
    "utterance_style": style_vector,          # Caractéristiques de parole (intonation, rythme)
    "temporal_info": time_embedding,          # Position encoding pour le temps
    "speaker_id": speaker_embedding,          # Style du locuteur (optionnel)
    "intensity": intensity_level              # Niveau d'intensité émotionnelle (low/medium/high)
}
```

### Techniques Utilisées

- **Emotion Embedding** – Extraction de vecteurs émotionnels via SER pré-entraîné
- **Mel-Style Encoding** – Apprentissage des patterns de mel-spectrogrammes par émotion
- **Conditional Diffusion** – Génération guidée par les embeddings multiples
- **Attention Mechanism** – Focus sur les zones clés du mel-spectrogram

### Prompt Engineering pour Audio

Contrairement au texte, le "prompt" audio se fait via :
1. **Injection d'embeddings** dans les couches du U-Net
2. **Conditional scaling** des features à chaque étape de diffusion
3. **Cross-attention** entre emotion embedding et mel-spectrogram features

---

## ✅ Évaluation Automatique – Modèle Juge

### Système d'Évaluation en 2 Phases

#### Phase 1 : Génération avec Diffusion
```python
# Processus de génération
noise = torch.randn_like(melspec)
for t in reversed(range(1000)):
    noise = diffusion_step(noise, emotion_emb, style_emb, t)
enhanced_melspec = noise  # Résultat final
```

#### Phase 2 : Évaluation avec ResNet-50
```python
# Le modèle SER agit comme juge automatique
emotion_pred = emotion_model(enhanced_melspec)
confidence = torch.softmax(emotion_pred, dim=-1).max()

evaluation = {
    "predicted_emotion": emotion_pred.argmax(),
    "confidence": confidence.item(),
    "matches_target": (emotion_pred.argmax() == target_emotion),
    "quality_score": confidence * accuracy
}
```

### Métriques d'Évaluation

Après génération, le modèle juge évalue :

✅ **Clarté émotionnelle** – L'émotion est-elle bien détectée ?  
✅ **Confiance de prédiction** – Probabilité de la classe prédite  
✅ **Fidélité au style** – Conservation des caractéristiques vocales  
✅ **Qualité audio** – Absence d'artifacts, naturalité  
✅ **Amélioration mesurable** – Comparaison WA/UA avant/après  

### Résultats de l'Auto-Évaluation

| Dataset | WA Original | WA Généré | Amélioration | UA Original | UA Généré | Amélioration |
|---------|-------------|-----------|--------------|-------------|-----------|--------------|
| **EmoDB** | 82.1% | **94.3%** | **+12.2%** | 81.7% | **91.6%** | **+9.9%** |
| **RAVDESS** | 67.7% | **77.8%** | **+10.1%** | 65.1% | **79.7%** | **+14.6%** |

### Processus de Self-Assessment
```python
# Évaluation automatique des données générées
def auto_evaluate(generated_data, target_emotion):
    # 1. Prédiction
    pred = emotion_model(generated_data)
    
    # 2. Calcul des métriques
    accuracy = (pred.argmax(-1) == target_emotion).float().mean()
    confidence = torch.softmax(pred, dim=-1).max(dim=-1)[0].mean()
    
    # 3. Score de qualité composite
    quality_score = accuracy * confidence
    
    # 4. Rapport détaillé
    report = {
        "accuracy": accuracy.item(),
        "confidence": confidence.item(),
        "quality": quality_score.item(),
        "improvement": quality_score - baseline_score
    }
    
    return report
```

Cela correspond à une forme de **self-assessment** ou **QA automatisée** où le modèle juge (ResNet-50) valide que les émotions générées sont bien plus claires et reconnaissables que les données originales.

---

## 📈 Résultats Détaillés

### Confusion Matrix (EmoDB - Données Générées)

| Émotion | Neutralité | Joie | Tristesse | Colère | Peur | Dégoût |
|---------|-----------|------|-----------|--------|------|--------|
| **Neutralité** | **100%** | 0% | 2.9% | 0% | 0% | 0% |
| **Joie** | 0% | **87.3%** | 0% | 4.5% | 0% | 0% |
| **Tristesse** | 0% | 0% | **95.6%** | 0.1% | 0% | 0% |
| **Colère** | 0% | 2.5% | 0% | **95.1%** | 0% | 0% |
| **Peur** | 0% | 0% | 3.6% | 0% | **92.5%** | 2.4% |
| **Dégoût** | 0% | 0% | 0% | 1.4% | 4.1% | **86.6%** |

### Métriques Globales

| Métrique | EmoDB Généré | RAVDESS Généré |
|----------|--------------|----------------|
| **Accuracy** | 0.9831 | 0.8436 |
| **Precision** | 0.9834 | 0.8511 |
| **Recall** | 0.9831 | 0.8436 |
| **F1-Score** | 0.9831 | 0.8437 |

---

## 📚 Structure du Notebook

Le fichier `emotional_speech_diffusion.ipynb` est organisé en sections :

### 1️⃣ Installation et Imports
```python
# Installation des bibliothèques
!pip install torch librosa soundfile

# Imports
import torch
import librosa
import numpy as np
```

### 2️⃣ Téléchargement des Datasets
```python
# Téléchargement automatique d'EmoDB et RAVDESS
from utils import download_datasets
download_datasets()
```

### 3️⃣ Prétraitement Audio
```python
# Conversion WAV → Mel-spectrogram
melspec = librosa.feature.melspectrogram(y=audio, sr=22025, 
                                         n_fft=1024, hop_length=256)
```

### 4️⃣ Entraînement SER
```python
# Entraînement du modèle de reconnaissance émotionnelle
emotion_model.fit(train_data, epochs=800, batch_size=32)
```

### 5️⃣ Entraînement Diffusion
```python
# Entraînement du modèle de diffusion
diffusion_model.train(melspecs, emotion_embeddings, epochs=1000)
```

### 6️⃣ Génération et Évaluation
```python
# Génération de données améliorées
enhanced_data = diffusion_model.generate(emotion='anger', num_samples=100)

# Évaluation
results = evaluate(enhanced_data, original_data)
plot_confusion_matrix(results)
```

---

## 🎓 Applications

- 🎭 **Synthèse vocale émotionnelle** – Assistants virtuels expressifs
- 🎬 **Production audiovisuelle** – Doublage, jeux vidéo, animation
- 🧠 **Recherche en psychologie** – Étude des émotions vocales
- 🤖 **Interaction humain-machine** – Robots sociaux, chatbots vocaux
- 📚 **Éducation** – Outils d'apprentissage des langues

---

## 📝 Citation

Si vous utilisez ce code, veuillez citer :
```bibtex
@article{kim2024generation,
  title={A Generation of Enhanced Data by Variational Autoencoders and Diffusion Modeling},
  author={Kim, Young-Jun and Lee, Seok-Pil},
  journal={Electronics},
  volume={13},
  number={7},
  pages={1314},
  year={2024},
  doi={10.3390/electronics13071314}
}
```

---

## 📧 Contact

**Auteurs :**  
- Young-Jun Kim – [202231040@sangmyung.kr](mailto:202231040@sangmyung.kr)  
- Seok-Pil Lee – [esprit@smu.ac.kr](mailto:esprit@smu.ac.kr)

**Institution :** SangMyung University, Seoul, Republic of Korea

---

⭐ **Si ce projet vous a été utile, n'hésitez pas à lui donner une étoile !** ⭐
