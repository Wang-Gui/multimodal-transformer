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
from torchvision import transforms

# Plot training and validation loss curves.
def plot_training_curves(history, save_path='from_scratch_outputs/training_loss_curves.png'):
    if isinstance(history, str):
        with open(history, 'r') as f:
            history = json.load(f)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Handle different history formats if necessary
    if 'train_loss' in history:
        train_loss = history['train_loss']
        val_loss = history['val_loss']
    else:
        # Fallback if keys are different
        train_loss = history.get('loss', [])
        val_loss = history.get('val_loss', [])
        
    epochs = range(1, len(train_loss) + 1)
    
    ax.plot(epochs, train_loss, 'b-', label='Training Loss', linewidth=2)
    ax.plot(epochs, val_loss, 'r-', label='Validation Loss', linewidth=2)
    
    if len(val_loss) > 0:
        best_idx = np.argmin(val_loss)
        best_epoch = epochs[best_idx]
        best_loss = val_loss[best_idx]
        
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
        
        # Determine keys based on dataset type
        if isinstance(batch, dict):
            if 'images' in batch:
                images = batch['images'].to(device)
            elif 'image' in batch:
                images = batch['image'].to(device)
            else:
                 # Fallback
                 images = list(batch.values())[0].to(device)

            if 'caption_tokens' in batch:
                captions = batch['caption_tokens'].to(device)
            elif 'input_ids' in batch:
                 captions = batch['input_ids'].to(device)
            else:
                 captions = list(batch.values())[1].to(device)
        else:
            # Assuming list/tuple [images, captions, ...]
            images = batch[0].to(device)
            captions = batch[1].to(device)
        
        # Get vision embeddings
        # Custom model vision_encoder returns [B, n_patches+1, embed_dim]
        # We need these features for the decoder attention
        vision_features = model.vision_encoder(images)
        # Average pooling for the Vision Embedding representation
        vision_emb = vision_features.mean(dim=1)  # (batch, embed_dim)
        
        # Get text embeddings using the LAST layer of the decoder
        # We need to run the full decoder with the image context
        
        # Hook to capture output of the last transformer layer
        last_layer_output = []
        def hook_fn(module, input, output):
            # output is usually the hidden state tensor [B, Seq, Dim]
            last_layer_output.append(output)

        handle = model.text_decoder.layers[-1].register_forward_hook(hook_fn)
        
        # Run decoder
        # model.text_decoder(captions, vision_features)
        try:
             _ = model.text_decoder(captions, vision_features)
        except Exception as e:
             print(f"Error extracting validation embeddings: {e}")
             
        handle.remove()
        
        if last_layer_output:
            # The hook might be called multiple times if internal logic splits batches? 
            # Usually once per batch call. Take the last one or concat?
            # In eval mode with one call, it should be one element.
            text_hidden = last_layer_output[0]
            if isinstance(text_hidden, tuple):
                 text_hidden = text_hidden[0]
        else:
             # Fallback
             text_hidden = model.text_decoder.token_embedding(captions)

        # Mask out padding for average pooling
        if hasattr(model, 'pad_idx'):
            pad_idx = model.pad_idx
        elif hasattr(model.text_decoder, 'pad_idx'):
            pad_idx = model.text_decoder.pad_idx
        else:
            pad_idx = 0
            
        mask = (captions != pad_idx).unsqueeze(-1).float()
        # Avoid division by zero
        sum_mask = mask.sum(dim=1).clamp(min=1)
        
        # We average the contextualized representations
        text_emb = (text_hidden * mask).sum(dim=1) / sum_mask  # (batch, hidden_dim)
        
        vision_embeddings.append(vision_emb.cpu().numpy())
        text_embeddings.append(text_emb.cpu().numpy())
        
        samples_processed += images.size(0)
    
    vision_embeddings = np.vstack(vision_embeddings)
    text_embeddings = np.vstack(text_embeddings)
    
    print(f'Extracted embeddings: Vision {vision_embeddings.shape}, Text {text_embeddings.shape}')
    
    return vision_embeddings, text_embeddings


# Plot cross-modal similarity heatmap between vision and text embeddings.
def plot_cross_modal_similarity_heatmap(vision_emb, text_emb, 
                                        save_path='from_scratch_outputs/cross_modal_similarity_heatmap.png',
                                        max_samples=100):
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
                         save_path='from_scratch_outputs/tsne_embeddings.png',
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
                        save_path='from_scratch_outputs/pca_embeddings.png',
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
                          save_path='from_scratch_outputs/attention_weights.png'):

    model.eval()
    # Get a batch
    batch = next(iter(dataloader))
    
    # Extract images and tokens based on key availability
    if isinstance(batch, dict):
        if 'images' in batch:
            images = batch['images'][:num_samples].to(device)
        else:
            images = batch['image'][:num_samples].to(device)
            
        if 'caption_tokens' in batch:
            input_ids = batch['caption_tokens'][:num_samples].to(device)
        else:
            input_ids = batch['caption_tokens'][:num_samples].to(device)
    else:
        images = batch[0][:num_samples].to(device)
        input_ids = batch[1][:num_samples].to(device)
    
    # Ensure images have correct dimensions [B, C, H, W]
    if images.dim() == 3:
        images = images.unsqueeze(0)
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)

    # Get vision features
    vision_features = model.vision_encoder(images)
    
    # Get text embeddings
    # model.text_decoder.token_embedding
    # To visualize the LAST layer, we need its input (which is the output of the second-to-last layer).
    # We use a forward hook to capture the input to the last layer.
    
    layer_inputs = {}
    def hook_fn(module, args):
        # args[0] is hidden state (tgt)
        layer_inputs['x'] = args[0]
        
    last_layer = model.text_decoder.layers[-1]
    handle = last_layer.register_forward_pre_hook(hook_fn)
    
    # Run forward pass through the decoder to populate the hook
    # model.text_decoder takes (captions, enc_out)
    # We suppress output or side effects if any (though usually clean)
    try:
        _ = model.text_decoder(input_ids, vision_features)
    except Exception as e:
        print(f"Warning during forward pass for visualization: {e}")
    
    handle.remove()
    
    if 'x' in layer_inputs:
        text_hidden = layer_inputs['x']
        target_layer = last_layer
    else:
        # Fallback to first layer if hook didn't capture (shouldn't happen if forward works)
        print("Warning: Could not capture last layer input. Visualizing first layer instead.")
        text_hidden = model.text_decoder.token_embedding(input_ids)
        if hasattr(model.text_decoder, 'pos_encoding'):
             text_hidden = model.text_decoder.pos_encoding(text_hidden)
        target_layer = model.text_decoder.layers[0]

    cross_attn = target_layer.cross_attn
    
    # We need to simulate the self-attention part to get the query for cross-attention
    # (DecoderLayer: norm1 -> self_attn -> add -> norm2 -> cross_attn)
    
    norm1_x = target_layer.norm1(text_hidden)
    
    # Create causal mask for self-attention
    seq_len = input_ids.shape[1]
    if hasattr(model.text_decoder, 'generate_square_subsequent_mask'):
        causal_mask = model.text_decoder.generate_square_subsequent_mask(seq_len).to(device)
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
    else:
        causal_mask = None
        
    attn_out = target_layer.self_attn(norm1_x, norm1_x, norm1_x, mask=causal_mask)
    x = text_hidden + target_layer.dropout(attn_out)
    
    # Prepare query for cross-attention
    query = target_layer.norm2(x)
    
    # Key and Value are vision_features
    key = vision_features
    # We don't perform the projection here, we use the internal weights
    
    B, T, _ = query.shape
    V_len = key.shape[1]
    
    # Manually compute Q, K
    q_proj = cross_attn.q_proj(query).view(B, T, cross_attn.n_heads, cross_attn.head_dim).transpose(1, 2)
    k_proj = cross_attn.k_proj(key).view(B, V_len, cross_attn.n_heads, cross_attn.head_dim).transpose(1, 2)
    
    # Attention scores
    attn_weights = (q_proj @ k_proj.transpose(-2, -1)) * cross_attn.scale
    attn_weights = torch.softmax(attn_weights, dim=-1)
    
    # Average over heads
    attn_weights = attn_weights.mean(dim=1)  # (B, T, V_len)
    
    # Plot attention heatmaps
    fig, axes = plt.subplots(1, len(images), figsize=(5*len(images), 6))
    if len(images) == 1:
        axes = [axes]
    
    for i in range(len(images)):
        sns.heatmap(attn_weights[i].cpu().numpy(), 
                   cmap='viridis', ax=axes[i],
                   xticklabels=False, yticklabels=False,
                   cbar_kws={'label': 'Attention Weight'})
        axes[i].set_xlabel('Vision Tokens', fontsize=10)
        axes[i].set_ylabel('Text Tokens', fontsize=10)
        axes[i].set_title(f'Sample {i+1}\nCross-Attention Weights (Last Layer)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Attention weights visualization saved to {save_path}')
    plt.show()

# Visualize comparison between original and generated captions.
def visualize_caption_comparison(results, save_path='from_scratch_outputs/caption_comparison.png'):
    # Ensure output directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    n_samples = len(results)
    cols = 2
    rows = (n_samples + 1) // 2
    if rows == 0: rows = 1
    
    fig, axes = plt.subplots(rows, cols, figsize=(10, 4*rows))
    if n_samples == 1:
        axes = np.array([axes])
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
def generate_caption(model, image, tokenizer, max_length=50):
    model.eval()
    # The custom model should have a generate method
    if hasattr(model, 'generate'):
        return model.generate(image, tokenizer, max_length=max_length)
    else:
        # Fallback implementation if model.generate is missing
        # Similar logic to notebook
        device = image.device
        vision_features = model.vision_encoder(image)
        generated = torch.tensor([[tokenizer.bos_idx]], device=device)
        
        for _ in range(max_length):
            logits = model.text_decoder(generated, vision_features)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if next_token.item() == tokenizer.eos_idx:
                break
        
        return tokenizer.decode(generated[0].tolist(), skip_special_tokens=True)


def generate_and_visualize_captions(model, dataset, tokenizer, device, num_samples=10, 
                                    save_path='from_scratch_outputs/caption_comparison.png', seed=None):
    if seed is not None:
        random.seed(seed)
    results = []
    
    # Handle different dataset types
    try:
        total_len = len(dataset)
    except:
        total_len = 0
    
    if total_len > 0:
        indices = random.sample(range(total_len), min(num_samples, total_len))
    else:
        indices = []

    # Define un-normalize transform for visualization 
    # (Assuming ImageNet stats were used as per the notebook)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)

    for idx in indices:
        sample = dataset[idx]
        
        # 'image' key from ImageCaptionDataset
        if 'image' in sample:
            image_obj = sample['image']
            if not isinstance(image_obj, torch.Tensor):
                # If it's not a tensor (e.g. PIL Image), apply standard transform
                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    )
                ])
                image_tensor = transform(image_obj).to(device)
            else:
                image_tensor = image_obj.to(device)

            if image_tensor.dim() == 3:
                image_input = image_tensor.unsqueeze(0) # Add batch dim
            else:
                image_input = image_tensor
        else:
            continue
            
        # Generate caption
        generated_caption = generate_caption(model, image_input, tokenizer, max_length=50)
        
        # Get reference caption
        if 'caption_text' in sample:
            ref_caption = sample['caption_text']
        elif 'text' in sample:
            ref_caption = sample['text']
        elif 'caption' in sample:
            ref_caption = sample['caption']
        elif 'caption_tokens' in sample:
            ref_caption = tokenizer.decode(sample['caption_tokens'].tolist(), skip_special_tokens=True)
        else:
            ref_caption = "Unknown"
        
        # Recover image for display (Un-normalize)
        img_disp = image_tensor * std + mean
        img_disp = img_disp.clip(0, 1).permute(1, 2, 0).cpu().numpy()
        img_disp = (img_disp * 255).astype(np.uint8)
        image_pil = Image.fromarray(img_disp)
        
        results.append({
            'image': image_pil,
            'reference': ref_caption,
            'generated': generated_caption
        })
    
    # Visualize
    if results:
        visualize_caption_comparison(results, save_path=save_path)
    else:
        print("No results to visualize.")


def generate_caption_from_file(model, image_path, tokenizer, device, 
                               model_path=None):
    
    if model_path:
        model.load_state_dict(torch.load(model_path, map_location=device))
    
    model.to(device)
    model.eval()
    
    # Load and process image
    # Use standard transform matching validation transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Generate
    caption = generate_caption(model, image_tensor, tokenizer)
    
    plt.imshow(image)
    plt.axis('off')
    plt.title(f"Generated: {caption}")
    plt.show()
    
    return caption
