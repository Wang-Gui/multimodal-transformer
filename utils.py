from torch.utils.data import Dataset
from PIL import Image

class HFImageCaptionDataset(Dataset):
    def __init__(self, hf_dataset, tokenizer, processor, max_length=50):
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_length = max_length
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item['image'] if 'image' in item else item.get('img', None)
        caption = item['text'] if 'text' in item else item.get('caption', '')
        
        # Handle None or invalid image
        if image is None:
            image = Image.new('RGB', (224, 224))
        elif isinstance(image, Image.Image):
            image = image.convert('RGB')
        else:
            image = Image.fromarray(image).convert('RGB')
        
        # Check for tiny/corrupted images
        if image.size[0] < 8 or image.size[1] < 8:
            image = Image.new('RGB', (224, 224))
        
        pixel_values = self.processor(images=image, return_tensors='pt')['pixel_values'][0]
        encoding = self.tokenizer(
            caption,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'pixel_values': pixel_values,
            'input_ids': encoding['input_ids'][0],
            'labels': encoding['input_ids'][0].clone()
        }
