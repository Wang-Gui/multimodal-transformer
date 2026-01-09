import torch
import os
import json
from tqdm import tqdm
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


# CONFIGURATION
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

IMAGE_DIR = "datasets/oxford-iiit-pet/images"
JSON_PATH = "image_annotations.json"
# Supported image extensions
VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

# Load the BLIP processor and model from Hugging Face
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)

# Load existing JSON file if it exists to avoid re-processing images
if os.path.exists(JSON_PATH):
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)
    print(f"Resuming: {len(results)} images already annotated.")
else:
    results = {}

# Get list of all valid image files in the directory
all_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(VALID_EXTENSIONS)]
print(f"Found {len(all_files)} images in directory. Starting process...")

model.eval()
with torch.no_grad():
    for img_filename in tqdm(all_files):
        if img_filename in results:
            continue

        try:
            # Load and convert image to RGB
            img_path = os.path.join(IMAGE_DIR, img_filename)
            image = Image.open(img_path).convert('RGB')

            # Prepare inputs and move them to the specified device (GPU/CPU)
            inputs = processor(image, return_tensors="pt").to(device)

            # Generate caption using the model
            out = model.generate(**inputs, max_new_tokens=20)
            caption = processor.decode(out[0], skip_special_tokens=True)

            # Store the result
            results[img_filename] = caption

            # Save progress every 50 images
            if len(results) % 50 == 0:
                with open(JSON_PATH, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=4)

        except Exception as e:
            print(f"\nError processing {img_filename}: {e}")

# Final Save
with open(JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print(f"Total annotations saved: {len(results)} on {JSON_PATH}.")