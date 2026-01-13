import os
import json
import textwrap
import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
import torch
from tqdm import tqdm
from PIL import Image
from transformers import ViTImageProcessor

# Plot training and validation loss curves.
def plot_training_curves(history, save_path='pretrained_outputs/training_loss_curves.png'):
    if isinstance(history, str):
        with open(history, 'r') as f:
            history = json.load(f)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    
    best_idx = np.argmin(history['val_loss'])
    best_epoch = epochs[best_idx]
    best_loss = history['val_loss'][best_idx]
    
    ax.scatter(best_epoch, best_loss, color='green', s=100, 
               label=f'Best Val Loss: {best_loss:.4f}', zorder=5)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training and Validation Loss', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Loss curves saved to {save_path}')
    plt.show()

# Extract vision and text embeddings from the model.
@torch.no_grad()
def extract_embeddings(model, dataloader, device, max_samples=500):
    model.eval()
    
    vision_embeddings = []
    text_embeddings = []
    
    samples_processed = 0
    
    for batch in tqdm(dataloader, desc='Extracting embeddings'):
        if samples_processed >= max_samples:
            break
        
        pixel_values = batch['pixel_values'].to(device)
        input_ids = batch['input_ids'].to(device)
        
        # Get vision embeddings
        vision_features = model.vision_encoder(pixel_values)
        # Average pool over sequence dimension
        vision_emb = vision_features.mean(dim=1)  # (batch, hidden_dim)
        
        # Get text embeddings AFTER cross-attention (so they contain visual information)
        # First get initial embeddings
        hidden = model.text_decoder.gpt2.transformer.wte(input_ids)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        hidden = hidden + model.text_decoder.gpt2.transformer.wpe(positions)
        hidden = model.text_decoder.gpt2.transformer.drop(hidden)
        
        # Pass through GPT-2 blocks with cross-attention
        cross_idx = 0
        for i, block in enumerate(model.text_decoder.gpt2.transformer.h):
            hidden = block(hidden)[0]
            # Apply cross-attention at specified positions
            if i in model.text_decoder.cross_positions and cross_idx < len(model.text_decoder.cross_attention):
                hidden = model.text_decoder.cross_attention[cross_idx](hidden, vision_features)
                cross_idx += 1
        
        # Final layer norm
        text_hidden = model.text_decoder.gpt2.transformer.ln_f(hidden)
        
        # Create attention mask (1 for real tokens, 0 for padding)
        pad_id = getattr(model.text_decoder.gpt2.config, 'pad_token_id', 50256)
        if pad_id is None: pad_id = 50256
        
        mask = (input_ids != pad_id).float().unsqueeze(-1) # (batch, seq_len, 1)
        
        # Mask out padding for average pooling
        # Avoid division by zero
        sum_mask = mask.sum(dim=1).clamp(min=1)
        text_emb = (text_hidden * mask).sum(dim=1) / sum_mask  # (batch, hidden_dim)
        
        vision_embeddings.append(vision_emb.cpu().numpy())
        text_embeddings.append(text_emb.cpu().numpy())
        
        samples_processed += pixel_values.size(0)
    
    vision_embeddings = np.vstack(vision_embeddings)
    text_embeddings = np.vstack(text_embeddings)
    
    print(f'Extracted embeddings: Vision {vision_embeddings.shape}, Text {text_embeddings.shape}')
    
    return vision_embeddings, text_embeddings


# Plot cross-modal similarity heatmap between vision and text embeddings.
def plot_cross_modal_similarity_heatmap(vision_emb, text_emb, 
                                        save_path='pretrained_outputs/cross_modal_similarity_heatmap.png',
                                        max_samples=50):
    # Load embeddings if paths are provided
    if isinstance(vision_emb, str):
        vision_emb = np.load(vision_emb)
    if isinstance(text_emb, str):
        text_emb = np.load(text_emb)

    vision_emb = vision_emb[:max_samples]
    text_emb = text_emb[:max_samples]
    
    # Compute cosine similarity
    similarity_matrix = cosine_similarity(vision_emb, text_emb)
    
    # Plot heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(similarity_matrix, cmap='coolwarm', center=0,
                xticklabels=False, yticklabels=False,
                cbar_kws={'label': 'Cosine Similarity'})
    plt.xlabel('Text Embeddings', fontsize=12)
    plt.ylabel('Vision Embeddings', fontsize=12)
    plt.title('Cross-Modal Similarity Matrix\n(Vision vs Text Embeddings)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Cross-modal similarity heatmap saved to {save_path}')
    plt.show()

# Plot t-SNE visualization of embeddings.
def plot_tsne_embeddings(vision_emb, text_emb, 
                         save_path='pretrained_outputs/tsne_embeddings.png',
                         max_samples=1000):

    # Load embeddings if paths are provided
    if isinstance(vision_emb, str):
        vision_emb = np.load(vision_emb)
    if isinstance(text_emb, str):
        text_emb = np.load(text_emb)

    vision_emb = vision_emb[:max_samples]
    text_emb = text_emb[:max_samples]
    
    # Combine embeddings
    combined = np.vstack([vision_emb, text_emb])
    labels = ['Vision'] * len(vision_emb) + ['Text'] * len(text_emb)
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(combined)//4))
    embeddings_2d = tsne.fit_transform(combined)
    
    # Plot
    plt.figure(figsize=(12, 10))
    
    for label, color in zip(['Vision', 'Text'], ['blue', 'red']):
        mask = [l == label for l in labels]
        plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                   c=color, label=label, alpha=0.6, s=20)
    
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.title('t-SNE Visualization of Embedding Space', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f't-SNE visualization saved to {save_path}')
    plt.show()

# Plot PCA visualization of embeddings.
def plot_pca_embeddings(vision_emb, text_emb, 
                        save_path='pretrained_outputs/pca_embeddings.png',
                        max_samples=1000):
    # Load embeddings if paths are provided
    if isinstance(vision_emb, str):
        vision_emb = np.load(vision_emb)
    if isinstance(text_emb, str):
        text_emb = np.load(text_emb)

    vision_emb = vision_emb[:max_samples]
    text_emb = text_emb[:max_samples]
    
    # Combine embeddings
    combined = np.vstack([vision_emb, text_emb])
    labels = ['Vision'] * len(vision_emb) + ['Text'] * len(text_emb)
    
    # Apply PCA
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(combined)
    
    # Plot
    plt.figure(figsize=(12, 10))
    
    for label, color in zip(['Vision', 'Text'], ['blue', 'red']):
        mask = [l == label for l in labels]
        plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                   c=color, label=label, alpha=0.6, s=20)
    
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    plt.title('PCA Visualization of Embedding Space', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'PCA visualization saved to {save_path}')
    plt.show()

# Visualize attention weights from cross-attention layers.
@torch.no_grad()
def plot_attention_weights(model, dataloader, device, num_samples=3,
                          save_path='pretrained_outputs/attention_weights.png',
                          model_path=None, layer_idx=-1, temperature=1.0):

    if model_path:
        state_dict = torch.load(model_path, map_location=device)
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
             state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict)
        model.to(device)

    model.eval()
    
    try:
        batch = next(iter(dataloader))
    except Exception as e:
        print(f"Error getting batch from dataloader: {e}")
        return

    if isinstance(batch, dict):
        pixel_values = batch['pixel_values']
        input_ids = batch['input_ids']
    else:
        pixel_values = batch[0]
        input_ids = batch[1]

    if pixel_values.dim() == 3:
        pixel_values = pixel_values.unsqueeze(0)
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)

    pixel_values = pixel_values[:num_samples].to(device)
    input_ids = input_ids[:num_samples].to(device)
    
    vision_features = model.vision_encoder(pixel_values)
    
    hidden = model.text_decoder.gpt2.transformer.wte(input_ids)
    positions = torch.arange(input_ids.shape[1], device=device).unsqueeze(0)
    hidden = hidden + model.text_decoder.gpt2.transformer.wpe(positions)
    hidden = model.text_decoder.gpt2.transformer.drop(hidden)
    
    target_cross_attn = None
    text_hidden_for_attn = None
    
    cross_positions = model.text_decoder.cross_positions
    num_cross_layers = len(model.text_decoder.cross_attention)
    
    if layer_idx < 0:
        layer_idx = num_cross_layers + layer_idx
        
    print(f"Debug: Visualizing Cross-Attention Layer Index: {layer_idx} (Total Cross Layers: {num_cross_layers})")
    print(f"Debug: Using Temperature: {temperature} (Lower = Sharper)")
    
    current_cross_idx = 0
    target_found = False

    for i, block in enumerate(model.text_decoder.gpt2.transformer.h):
        hidden = block(hidden)[0]
        
        if i in cross_positions and current_cross_idx < num_cross_layers:
            if current_cross_idx == layer_idx:
                target_cross_attn = model.text_decoder.cross_attention[current_cross_idx]
                text_hidden_for_attn = hidden
                target_found = True
                break
                
            hidden = model.text_decoder.cross_attention[current_cross_idx](hidden, vision_features)
            current_cross_idx += 1
            
    if not target_found or target_cross_attn is None:
        print(f"Error: Could not find cross-attention layer {layer_idx}.")
        return
        
    cross_attn = target_cross_attn
    text_hidden = text_hidden_for_attn
    
    B, T, _ = text_hidden.shape
    V = vision_features.shape[1]
    
    Q = cross_attn.q_proj(text_hidden).view(B, T, cross_attn.n_heads, cross_attn.head_dim).transpose(1, 2)
    K = cross_attn.k_proj(vision_features).view(B, V, cross_attn.n_heads, cross_attn.head_dim).transpose(1, 2)
    
    # Calculate scores with temperature
    attn_score = (Q @ K.transpose(-2, -1)) / (cross_attn.head_dim ** 0.5)
    
    print(f"\n--- Attn Stats ---")
    print(f"Raw Score Range: {attn_score.min().item():.2f} to {attn_score.max().item():.2f}")
    
    # Simple check if scores are too small
    if temperature != 1.0:
        attn_score = attn_score / temperature
        
    attn_weights = torch.softmax(attn_score, dim=-1)
    
    # Average over heads
    attn_weights = attn_weights.mean(dim=1)  # (B, T, V)
    
    print(f"Weight Range: {attn_weights.min().item():.4f} to {attn_weights.max().item():.4f}")
    
    # Plot attention heatmaps
    actual_samples = len(attn_weights)
    fig, axes = plt.subplots(1, actual_samples, figsize=(5*actual_samples, 6))
    if actual_samples == 1:
        axes = [axes]
    
    for i in range(actual_samples):
        # Allow seaborn to infer robust scaling range, but we can also log-scale if needed
        # Often attention has outliers. Robust is typically 2nd to 98th percentile.
        data = attn_weights[i].detach().cpu().numpy()
        vmin = np.percentile(data, 2)
        vmax = np.percentile(data, 98)
        
        sns.heatmap(data, 
                   cmap='viridis', ax=axes[i],
                   vmin=vmin, vmax=vmax,
                   xticklabels=False, yticklabels=False,
                   cbar_kws={'label': 'Attention Weight (Robust Scale)'})
        axes[i].set_xlabel('Vision Tokens', fontsize=10)
        axes[i].set_ylabel('Text Tokens', fontsize=10)
        axes[i].set_title(f'Sample {i+1}\nCross-Attention Weights', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Attention weights visualization saved to {save_path}')
    plt.show()

# Visualize comparison between original and generated captions.
def visualize_caption_comparison(results, save_path='pretrained_outputs/caption_comparison.png'):
    # Ensure output directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    n_samples = len(results)
    cols = 2
    rows = (n_samples + 1) // 2
    
    # Adjust height based on number of rows (approx 4 inches per row)
    fig, axes = plt.subplots(rows, cols, figsize=(10, 4*rows))
    axes = axes.flatten()
    
    for i, result in enumerate(results):
        if i >= len(axes): break
        
        axes[i].imshow(result['image'])
        axes[i].axis('off')
        
        # Wrap text to fit under image
        ref_wrapped = textwrap.fill(f"Original: {result['reference']}", width=30)
        gen_wrapped = textwrap.fill(f"Generated: {result['generated']}", width=30)
        
        # Set title with both captions
        title = f"{ref_wrapped}\n\n{gen_wrapped}"
        axes[i].set_title(title, fontsize=8, ha='center', va='top')
    
    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Caption comparison visualization saved to {save_path}")
    plt.show()


@torch.no_grad()
def generate_caption(model, pixel_values, tokenizer, max_length=50):
    model.eval()
    if pixel_values.dim() == 3:
        pixel_values = pixel_values.unsqueeze(0)
    
    vision_features = model.vision_encoder(pixel_values)
    
    start_token = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    generated = torch.tensor([[start_token]], device=pixel_values.device)
    
    for _ in range(max_length):
        logits, _ = model.text_decoder(generated, vision_features)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)
        if next_token.item() == tokenizer.eos_token_id:
            break
    
    return tokenizer.decode(generated[0], skip_special_tokens=True)


def generate_and_visualize_captions(model, dataset, tokenizer, device, num_samples=10, 
                                    save_path='pretrained_outputs/caption_comparison.png', seed=None):
    if seed is not None:
        random.seed(seed)
    results = []
    
    # Simple check for length
    try:
        total_len = len(dataset)
    except:
        total_len = 0
    
    if total_len > 0:
        indices = random.sample(range(total_len), min(num_samples, total_len))
    else:
        indices = []

    for idx in indices:
        sample = dataset[idx]
        pixel_values = sample['pixel_values'].to(device)
        
        # Generate caption
        generated_caption = generate_caption(model, pixel_values, tokenizer, max_length=50)
        
        # Get reference caption
        ref_caption = tokenizer.decode(sample['input_ids'], skip_special_tokens=True)
        
        # Get original image recovery logic
        original_data = dataset.dataset if hasattr(dataset, 'dataset') else dataset
        
        # Fallback to just recovering from tensor if we can't find original
        image = None
        try:
            item = original_data[idx]
            image = item.get('image', item.get('img', None))
        except:
            pass
            
        if isinstance(image, Image.Image):
            image = image.convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert('RGB')
        
        if image is None:
             # Basic recovery from tensor if original not found (simplified)
             pass 

        if image is not None:
            results.append({
                'image': image,
                'reference': ref_caption,
                'generated': generated_caption
            })
    
    # Visualize
    if results:
        visualize_caption_comparison(results, save_path=save_path)
    else:
        print("No results to visualize.")


def generate_caption_from_file(model, image_path, tokenizer, device, 
                               model_path='pretrained_outputs/best_pretrained_model.pt'):

    # Load model weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Load and process image
    image = Image.open(image_path).convert('RGB')
    processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    
    # Generate
    caption = generate_caption(model, pixel_values, tokenizer)
    
    plt.imshow(image)
    plt.axis('off')
    plt.title(f"Generated: {caption}")
    plt.show()
    
    return caption

# --------------------------------------------------------------------------
# New Advanced Visualization Functions
# --------------------------------------------------------------------------

@torch.no_grad()
def visualize_attention_overlay(model, dataloader, device, num_samples=3,
                               save_path='pretrained_outputs/attention_overlay.png',
                               model_path=None, layer_idx=-1, alpha=0.4, tokenizer=None, seed=None, temperature=1.0):
    
    # 1. Load Model
    if model_path:
        state_dict = torch.load(model_path, map_location=device)
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
             state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict)
        model.to(device)
    model.eval()
    
    # 2. Get Data
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
        
        # Try to access dataset for random sampling
        dataset = dataloader.dataset
        try:
            total_len = len(dataset)
            indices = random.sample(range(total_len), min(num_samples, total_len))
            
            # Manual batching
            batch_items = [dataset[i] for i in indices]
            
            # Collate (simplified)
            # Assuming processor/dataset returns dicts with 'pixel_values', 'input_ids'
            # We assume the dataset returns ready-to-stack tensors (as in HFImageCaptionDataset)
            first_item = batch_items[0]
            if isinstance(first_item, dict):
                 pixel_values = torch.stack([item['pixel_values'] for item in batch_items])
                 input_ids = torch.stack([item['input_ids'] for item in batch_items])
            else:
                 # Tuple
                 pixel_values = torch.stack([item[0] for item in batch_items])
                 input_ids = torch.stack([item[1] for item in batch_items])
                 
            pixel_values = pixel_values.to(device)
            input_ids = input_ids.to(device)
            
        except Exception as e:
            try:
                batch = next(iter(dataloader))
                pixel_values = batch['pixel_values'].to(device) if isinstance(batch, dict) else batch[0].to(device)
                input_ids = batch['input_ids'].to(device) if isinstance(batch, dict) else batch[1].to(device)
            except: return
            
    else:
        try:
            batch = next(iter(dataloader))
        except:
            return
            
        pixel_values = batch['pixel_values'].to(device) if isinstance(batch, dict) else batch[0].to(device)
        input_ids = batch['input_ids'].to(device) if isinstance(batch, dict) else batch[1].to(device)
        
        if pixel_values.dim() == 3: pixel_values = pixel_values.unsqueeze(0)
        if input_ids.dim() == 1: input_ids = input_ids.unsqueeze(0)
            
        pixel_values = pixel_values[:num_samples]
        input_ids = input_ids[:num_samples]
    
    # 3. Forward Pass & Capture Attention
    vision_features = model.vision_encoder(pixel_values)
    
    hidden = model.text_decoder.gpt2.transformer.wte(input_ids)
    positions = torch.arange(input_ids.shape[1], device=device).unsqueeze(0)
    hidden = hidden + model.text_decoder.gpt2.transformer.wpe(positions)
    hidden = model.text_decoder.gpt2.transformer.drop(hidden)
    
    target_cross_attn = None
    text_hidden = None
    
    # Locate layer
    cross_positions = model.text_decoder.cross_positions
    num_cross_layers = len(model.text_decoder.cross_attention)
    if layer_idx < 0: layer_idx = num_cross_layers + layer_idx
    
    current_cross_idx = 0
    for i, block in enumerate(model.text_decoder.gpt2.transformer.h):
        hidden = block(hidden)[0]
        if i in cross_positions and current_cross_idx < num_cross_layers:
            if current_cross_idx == layer_idx:
                target_cross_attn = model.text_decoder.cross_attention[current_cross_idx]
                text_hidden = hidden
                break
            hidden = model.text_decoder.cross_attention[current_cross_idx](hidden, vision_features)
            current_cross_idx += 1
            
    if target_cross_attn is None:
        print(f"Error: Layer {layer_idx} not found.")
        return

    # 4. Calculate Attention Maps
    B, T, _ = text_hidden.shape
    V = vision_features.shape[1]
    
    Q = target_cross_attn.q_proj(text_hidden).view(B, T, target_cross_attn.n_heads, target_cross_attn.head_dim).transpose(1, 2)
    K = target_cross_attn.k_proj(vision_features).view(B, V, target_cross_attn.n_heads, target_cross_attn.head_dim).transpose(1, 2)
    
    attn_score = (Q @ K.transpose(-2, -1)) / (target_cross_attn.head_dim ** 0.5)
    
    # Apply Temperature
    if temperature != 1.0:
        attn_score = attn_score / temperature
        
    attn_weights = torch.softmax(attn_score, dim=-1) # (B, Heads, T, V)
    
    # Average over heads -> (B, T, V)
    attn_avg = attn_weights.mean(dim=1)
    # Average over text tokens (Global Saliency) -> (B, V)
    attn_map = attn_avg.mean(dim=1)
    
    # Check CLS token dominance
    # Assuming V=197, index 0 is CLS
    if V > 1:
        cls_attn = attn_map[:, 0].mean().item()
        patch_attn = attn_map[:, 1:].mean().item()
        if cls_attn > 0.5:
             print("Note: High attention on CLS token. Patches might look noisy due to normalization.")
    
    # 5. Plot Overlay with Grid Layout (Max 2 cols)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)

    
    # Grid Logic
    n_images = len(pixel_values)
    cols = 2
    rows = (n_images + cols - 1) // cols
    if n_images == 1: 
        cols = 1
        rows = 1
    
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
    
    # Flatten axes for easy iteration
    if rows * cols > 1:
        axes = axes.flatten()
    else:
        axes = [axes]
    
    for i in range(len(axes)):
        ax = axes[i]
        
        if i < n_images:
            # Recover Image
            img_tensor = pixel_values[i] * std + mean
            img_np = img_tensor.cpu().permute(1, 2, 0).clamp(0, 1).numpy()
            
            # Reshape Attention
            att = attn_map[i] # (V,)
            
            # Assume ViT structure
            grid_size = int((V - 1)**0.5)
            if grid_size * grid_size == V - 1:
                att_grid = att[1:].view(grid_size, grid_size)
            else:
                grid_size = int(V**0.5)
                att_grid = att.view(grid_size, grid_size)
                
            att_grid = att_grid.unsqueeze(0).unsqueeze(0)
            att_resized = torch.nn.functional.interpolate(att_grid, size=(224, 224), mode='bilinear', align_corners=False)
            att_resized = att_resized.squeeze().cpu().numpy()
            
            # Normalize
            att_resized = (att_resized - att_resized.min()) / (att_resized.max() - att_resized.min() + 1e-8)
            
            ax.imshow(img_np)
            ax.imshow(att_resized, cmap='jet', alpha=alpha) 
            ax.axis('off')
            
            title_text = f'Sample {i+1}'
            if tokenizer:
                 caption_text = tokenizer.decode(input_ids[i], skip_special_tokens=True)
                 wrapped_caption = "\n".join(textwrap.wrap(caption_text, width=35))
                 title_text += f"\n\n{wrapped_caption}"
                 
            ax.set_title(title_text, fontsize=10)
        else:
            # Hide empty axes
            ax.axis('off')
        
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Overlay visualization saved to {save_path}')
    plt.show()


@torch.no_grad()
def plot_attention_heads(model, dataloader, device, num_samples=1, 
                         save_path='pretrained_outputs/attention_heads.png',
                         model_path=None, layer_idx=-1):
    
    # 1. Setup (Same as above)
    if model_path:
        state_dict = torch.load(model_path, map_location=device)
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
             state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict)
        model.to(device)
    model.eval()

    try:
        batch = next(iter(dataloader))
    except: return
    
    pixel_values = batch['pixel_values'].to(device) if isinstance(batch, dict) else batch[0].to(device)
    input_ids = batch['input_ids'].to(device) if isinstance(batch, dict) else batch[1].to(device)
    
    if pixel_values.dim() == 3: pixel_values = pixel_values.unsqueeze(0)
    if input_ids.dim() == 1: input_ids = input_ids.unsqueeze(0)
        
    # Only take first sample for head analysis to keep plot readable
    pixel_values = pixel_values[:1]
    input_ids = input_ids[:1]
    
    # 2. Forward
    vision_features = model.vision_encoder(pixel_values)
    hidden = model.text_decoder.gpt2.transformer.wte(input_ids)
    positions = torch.arange(input_ids.shape[1], device=device).unsqueeze(0)
    hidden = hidden + model.text_decoder.gpt2.transformer.wpe(positions)
    hidden = model.text_decoder.gpt2.transformer.drop(hidden)
    
    target_cross_attn = None
    text_hidden = None
    
    cross_positions = model.text_decoder.cross_positions
    num_cross_layers = len(model.text_decoder.cross_attention)
    if layer_idx < 0: layer_idx = num_cross_layers + layer_idx
    
    current_cross_idx = 0
    for i, block in enumerate(model.text_decoder.gpt2.transformer.h):
        hidden = block(hidden)[0]
        if i in cross_positions and current_cross_idx < num_cross_layers:
            if current_cross_idx == layer_idx:
                target_cross_attn = model.text_decoder.cross_attention[current_cross_idx]
                text_hidden = hidden
                break
            hidden = model.text_decoder.cross_attention[current_cross_idx](hidden, vision_features)
            current_cross_idx += 1
            
    if target_cross_attn is None: return

    # 3. Calculate Heads
    B, T, _ = text_hidden.shape
    V = vision_features.shape[1]
    
    Q = target_cross_attn.q_proj(text_hidden).view(B, T, target_cross_attn.n_heads, target_cross_attn.head_dim).transpose(1, 2)
    K = target_cross_attn.k_proj(vision_features).view(B, V, target_cross_attn.n_heads, target_cross_attn.head_dim).transpose(1, 2)
    
    attn_score = (Q @ K.transpose(-2, -1)) / (target_cross_attn.head_dim ** 0.5)
    attn_weights = torch.softmax(attn_score, dim=-1) # (B, Heads, T, V)
    
    # Take first batch item
    heads = attn_weights[0] # (Heads, T, V)
    
    # 4. Find most active heads (Max attention weight)
    # We measure "activity" by the max value in the map (sharpest focus)
    head_max_vals = heads.max(dim=1)[0].max(dim=1)[0] # (Heads,)
    top_k = min(4, len(heads))
    top_indices = torch.topk(head_max_vals, top_k).indices.tolist()
    
    print(f"Top {top_k} active heads indices: {top_indices}")
    
    # Plot
    fig, axes = plt.subplots(1, top_k, figsize=(4*top_k, 5))
    if top_k == 1: axes = [axes]
    
    for i, head_idx in enumerate(top_indices):
        data = heads[head_idx].detach().cpu().numpy()
        
        vmin = np.percentile(data, 1)
        vmax = np.percentile(data, 99)
        
        sns.heatmap(data, cmap='viridis', ax=axes[i], vmin=vmin, vmax=vmax,
                   xticklabels=False, yticklabels=False, cbar=False)
        axes[i].set_title(f'Head {head_idx}\nMax: {data.max():.4f}')
        axes[i].set_xlabel('Vision Tokens')
        if i == 0: axes[i].set_ylabel('Text Tokens')
        
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Head visualization saved to {save_path}')
    plt.show()