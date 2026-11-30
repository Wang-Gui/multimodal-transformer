# Multimodal Transformer – Image Captioning für Tierbilder

Ein multimodales Image-Captioning-Projekt auf Basis einer Encoder-Decoder-Transformer-Architektur in PyTorch. Das Modell analysiert Tierbilder und generiert automatisch passende Bildbeschreibungen (Captions).

---

## Überblick

Ziel dieses Projekts ist die Entwicklung und Evaluierung eines multimodalen Transformers für die automatische Bildbeschreibung von Tieren. Da für viele frei verfügbare Tierbild-Datensätze keine Textbeschreibungen vorlagen, wurden die Trainingsdaten zunächst automatisiert mit **BLIP** (`Salesforce/blip-image-captioning-base`) annotiert und stichprobenartig manuell geprüft.

Im Projektverlauf wurden zwei Modellansätze umgesetzt und verglichen:

1. **From Scratch (`multimodal_transformer_from_scratch.ipynb`)**: Vollständige Eigenimplementierung von `SimpleTokenizer`, `PatchEmbedding`, `VisionEncoder` (Vision Transformer) und `TextDecoder` mit Cross-Attention-Schichten. Aufgrund begrenzter Trainingsdaten lieferte dieser Ansatz keine zufriedenstellenden Ergebnisse.
2. **Pretrained Backbone (`multimodal_transformer_pretrained.ipynb`)**: Finaler Ansatz auf Basis vortrainierter Modelle – **`google/vit-base-patch16-224`** als Vision Encoder und **`gpt2`** als Text Decoder. Zwischen die Transformer-Blöcke von GPT-2 wurden trainierbare `CrossAttention`-Schichten integriert, um visuelle Merkmale direkt in die Textgenerierung einzubinden. Das Training erfolgt mit Cross-Entropy-Loss, differentiellen Lernraten (`AdamW`) und `CosineAnnealingLR`.

### Verwendete Datensatz-Quellen

- [The Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (Hunde und Katzen; Annotationen in `annotations/oxford_iiit_pet_annotations.json` enthalten)
- [Kaggle Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10?resource=download) (10 Tierklassen)
- [Kaggle Choose Your Pet](https://www.kaggle.com/datasets/rafsunahmad/choose-your-pet) (Hunde, Katzen, Vögel, Säugetiere, Reptilien, Amphibien)

---

## Tech-Stack & Projektstruktur

### Tech-Stack

- **Deep Learning & Modelle:** PyTorch (`torch==2.9.1`, `torchvision==0.24.1`), Hugging Face `transformers==4.57.3`, `datasets`, `accelerate`
- **Datenverarbeitung:** `pillow==12.1.0`, `numpy`, `tqdm==4.67.1`
- **Visualisierung & Analyse:** `matplotlib`, `seaborn==0.13.2`, `scikit-learn==1.7.2` (t-SNE, PCA, Cosine Similarity)
- **Entwicklungsumgebung:** Python, Jupyter Notebooks

### Projektstruktur

```text
multimodal-transformer/
├── annotation.py                            # Automatische Caption-Generierung via BLIP
├── create_dataset_all.py                    # Zusammenführung von Bildern & JSON-Annotationen zu einem HF-Dataset
├── utils.py                                 # PyTorch-Dataset-Wrapper (HFImageCaptionDataset)
├── visualisation.py                         # Visualisierung & Inferenz für das Pretrained-Modell
├── visualisation_from_scratch.py            # Visualisierung & Inferenz für das From-Scratch-Modell
├── multimodal_transformer_pretrained.ipynb  # Training & Evaluation (ViT + GPT-2 mit Cross-Attention)
├── multimodal_transformer_from_scratch.ipynb# Training & Evaluation (Eigenimplementierung)
├── requirements.txt                         # Python-Abhängigkeiten
├── annotations/
│   └── oxford_iiit_pet_annotations.json     # Beispiel-Annotationen (Bildpfad -> Caption)
└── test_image/                              # Beispielbilder für Einzelbild-Tests (cat1, cow1, dog1, rabbit1)
```

---

## Installation & Start

### 1. Repository klonen & Abhängigkeiten installieren

```bash
git clone https://github.com/Wang-Gui/multimodal-transformer
cd multimodal-transformer
python -m venv .venv
```

Virtuelle Umgebung aktivieren und Pakete installieren:

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

### 2. Datensatz vorbereiten (optional, falls eigene Bilder genutzt werden)

1. Bilder unter `datasets/<dataset_name>/` ablegen.
2. Optional automatische Captions mit BLIP generieren (Standardpfade im Skript sind `datasets/kaggle_90_different_animals` und `annotations/kaggle_90_different_animals_annotations.json`):
   ```bash
   python annotation.py
   ```
3. Bilddateien und JSON-Annotationen aus `annotations/` in ein Hugging-Face-Dataset zusammenführen:
   ```bash
   python create_dataset_all.py
   ```
   *(Hinweis: `create_dataset_all.py` speichert standardmäßig nach `./dataset_all_2`, während die Notebooks `dataset_all` laden – die Pfade können bei Bedarf direkt im Skript bzw. Notebook angepasst werden.)*

### 3. Training & Evaluation starten

Die Trainings- und Evaluationspipelines sind in den Jupyter Notebooks implementiert:

- **Empfohlener Ansatz (Pretrained ViT + GPT-2):** `multimodal_transformer_pretrained.ipynb` öffnen und schrittweise ausführen.
- **From-Scratch-Ansatz:** `multimodal_transformer_from_scratch.ipynb` öffnen und ausführen.

---

## Wichtigste Features

- **Modulare Encoder-Decoder-Architektur (`GPT2WithCrossAttention`):** Integration von Multi-Head-Cross-Attention-Schichten in ein vortrainiertes GPT-2-Modell zur Konditionierung auf `ViTModel`-Bildfeatures.
- **Differentielles Training:** Einsatz von `AdamW` mit getrennten Lernraten für vortrainierte Backbones (`5e-6`) und neu initialisierte Cross-Attention-Layer (`5e-5`), kombiniert mit `CosineAnnealingLR` und Early Stopping.
- **Automatisierte Datenannotation (`annotation.py`):** Batch-basierte Bildbeschreibung mit `Salesforce/blip-image-captioning-base` (FP16-Unterstützung, Beam Search) inklusive Bereinigung von unerwünschten Begriffen und Wortwiederholungen.
- **Umfangreiche Modell- & Embedding-Visualisierung (`visualisation.py`, `visualisation_from_scratch.py`):**
  - **Loss-Kurven:** `plot_training_curves` für Trainings- und Validierungsverlust.
  - **Embedding-Analyse:** `extract_embeddings`, `plot_cross_modal_similarity_heatmap` (Kosinus-Ähnlichkeit), `plot_tsne_embeddings` (t-SNE) und `plot_pca_embeddings` (PCA).
  - **Attention-Inspektion:** `plot_attention_weights`, `plot_attention_heads` sowie `visualize_attention_overlay` zur Überlagerung der Cross-Attention-Maps auf den Originalbildern.
  - **Inferenz & Vergleich:** `generate_and_visualize_captions` zum Vergleich von Referenz- und generierten Captions sowie `generate_caption_from_file` für Einzelbild-Vorhersagen (z. B. mit den Bildern in `test_image/`).
