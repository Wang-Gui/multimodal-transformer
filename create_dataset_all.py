import os
import json
from datasets import Dataset, Features, Image, Value

def create_image_caption_dataset(annotation_dir, image_root_dir, output_dir):
    def gen():
        dataset_subdirs = [
            d for d in os.listdir(image_root_dir) 
            if os.path.isdir(os.path.join(image_root_dir, d))
        ]

        json_files = [f for f in os.listdir(annotation_dir) if f.endswith('.json')]
        
        for json_file in json_files:
            json_path = os.path.join(annotation_dir, json_file)
            
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            for image_rel_path, caption in data.items():
                found_path = None
                
                for subdir in dataset_subdirs:
                    potential_path = os.path.join(image_root_dir, subdir, image_rel_path)
                    if os.path.exists(potential_path):
                        found_path = potential_path
                        break 
                
                if found_path:
                    yield {
                        "image": found_path,
                        "text": caption,
                        "source": json_file
                    }

    features = Features({
        "image": Image(),
        "text": Value("string"),
        "source": Value("string")
    })

    ds = Dataset.from_generator(gen, features=features)
    ds.save_to_disk(output_dir)

if __name__ == "__main__":
    ANNOTATIONS_PATH = "./annotations"
    IMAGES_PATH = "./datasets"
    OUTPUT_PATH = "./dataset_all_2"

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    create_image_caption_dataset(ANNOTATIONS_PATH, IMAGES_PATH, OUTPUT_PATH)