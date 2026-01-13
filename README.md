# Multimodal Transformer

## 1. Überblick
Der Multimodaler Transformer soll ein Tierbild erhalten und daraus eine geeignete Beschreibung (Captions) generieren. 
Zum Training werden verschiedene Tierbilder verwendet, die eine fertige Beschreibung enthalten.

Da anfangs keine fertige Beschreibung vorhanden waren, haben wir uns normale Tierbilder gesucht und mithilfe von BLIP(Salesforce/blip-image-captioning-base) eine geeignete Beschreibung generiert.
Die Beschreibungen wurden anschließend manuell stichprobenartig überprüft.


### Dataset Quellen
- The Oxford-IIIT Pet Dataset (cats and dogs) https://www.robots.ox.ac.uk/~vgg/data/pets/
  
- Kaggle Animals-10 (dog, cat, horse, spider, butterfly, chicken, sheep, cow, squirrel, elephant) https://www.kaggle.com/datasets/alessiocorrado99/animals10?resource=download

- Kaggle choose-your-pet (dogs, cats, birds, mammals, reptiles, amphibians) https://www.kaggle.com/datasets/rafsunahmad/choose-your-pet


## 2. Modelle

Wir haben einen Multimodalen Transformer implementiert, der auf einer Encoder-Decoder-Architektur basiert. Dabei fungiert ein Vision Transformer als Encoder für die Bilddaten und ein Text Decoder für die Generierung der Beschreibungen. Um den Informationsfluss zwischen der visuellen und der textuellen Modalität zu ermöglichen, wurde ein Cross-Attention-Mechanismus integriert.

### From Scratch 
Wir haben am Anfang versucht, ein Modell von Grund auf zu bauen. Hierfür wurden die einzelne Komponenten wie Tokenizer, Vision Encoder und Text Decoder implementiert und trainiert.
Hier waren die Ergebnisse nicht zufriedenstellend und haben uns gesawegen daszu entschieden vortrainierte Modelle zu verwenden.

### Pre-Trained
Im finalen Ansatz kommen folgende vortrainierte Komponenten zum Einsatz:

- Vision Encoder: Als Encoder verwenden wir das Modell google/vit-base-patch16-224.

- Text Decoder & Tokenizer: Für die Textgenerierung und Tokenisierung nutzen wir GPT-2.

Die Architektur wurde angepasst, indem Cross-Attention-Schichten zwischen die existierenden Transformer-Blöcke von GPT-2 eingefügt wurden, um die Bildinformationen des Vision Transformers zu verarbeiten. 
Als Verlustfunktion (Loss Function) für das Training wurde der Cross Entropy Loss gewählt.
