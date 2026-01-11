import torch
import os
import json
import gc
from tqdm import tqdm
from PIL import Image
from transformers import BlipForConditionalGeneration, AutoProcessor
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'


def clean_caption(caption):
    if not caption:
        return ""
    # Begriffe, die wir gar nicht in der Caption haben wollen
    blacklist = ["stock photo", "shutterstock", "watermark", "getty images", "adobe stock"]

    caption = caption.lower()

    for phrase in blacklist:
        caption = caption.replace(phrase, "")

    words = caption.split()
    cleaned = []

    for i, word in enumerate(words):
        if i == 0 or word != words[i - 1]:
            cleaned.append(word)

    return " ".join(cleaned).strip()


class ImageDataset(Dataset):
    def __init__(self, image_paths, base_dir, transform, image_size):
        self.image_paths = image_paths
        self.base_dir = base_dir
        self.transform = transform
        self.image_size = image_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_filename = self.image_paths[idx]
        img_path = os.path.join(self.base_dir, img_filename)
        try:
            with Image.open(img_path) as image:
                image = image.convert('RGB')
                return self.transform(image), img_filename
        except Exception:
            return torch.zeros(3, self.image_size, self.image_size), img_filename


def main():
    IMAGE_DIR = "datasets/kaggle_90_different_animals"
    JSON_PATH = "annotations/kaggle_90_different_animals_annotations.json"
    VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    BATCH_SIZE = 48
    NUM_WORKERS = 0
    IMAGE_SIZE = 384
    SAVE_INTERVAL = 200

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base",
        torch_dtype=torch.float16
    ).to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
    ])

    results = {}
    if os.path.exists(JSON_PATH):
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            results = json.load(f)

    all_files = []
    for root, _, files in os.walk(IMAGE_DIR):
        for f in files:
            if f.lower().endswith(VALID_EXTENSIONS):
                rel_path = os.path.relpath(os.path.join(root, f), IMAGE_DIR).replace('\\', '/')
                if rel_path not in results:
                    all_files.append(rel_path)

    if not all_files:
        print(f"No new pictures. Total in JSON: {len(results)}")
        return

    dataset = ImageDataset(all_files, IMAGE_DIR, transform, IMAGE_SIZE)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=False)

    newly_processed = 0
    error_files = []

    try:
        with torch.no_grad():
            for batch_pixel_values, batch_filenames in tqdm(dataloader, desc="Generating"):
                try:
                    pixel_values = batch_pixel_values.to(device, dtype=torch.float16)
                    outputs = model.generate(
                        pixel_values=pixel_values,
                        max_new_tokens=15,
                        num_beams=5,
                        repetition_penalty=1.5,
                        no_repeat_ngram_size=2
                    )
                    captions = processor.batch_decode(outputs, skip_special_tokens=True)

                    for filename, caption in zip(batch_filenames, captions):
                        caption_clean = clean_caption(caption)
                        if caption_clean and len(caption_clean.split()) > 1:
                            results[filename] = caption_clean
                            newly_processed += 1
                        else:
                            error_files.append(filename)

                    if newly_processed % SAVE_INTERVAL == 0:
                        with open(JSON_PATH, "w", encoding="utf-8") as f:
                            json.dump(results, f, indent=4)
                        torch.cuda.empty_cache()
                        gc.collect()

                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
                        gc.collect()
                        continue
                    raise e
    except KeyboardInterrupt:
        pass
    finally:
        with open(JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)
        if error_files:
            with open(JSON_PATH.replace('.json', '_errors.txt'), 'w') as f:
                f.write('\n'.join(error_files))

        # Einziger Statistik-Print am Ende
        print(f"\n New: {newly_processed} | Total: {len(results)}")
        if error_files:
            print(f"Pictures with errors: {len(error_files)}")


if __name__ == '__main__':
    main()