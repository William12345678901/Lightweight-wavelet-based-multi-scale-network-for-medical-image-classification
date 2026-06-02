import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms # For potential normalization
from torch.utils.data import DataLoader, Dataset # For placeholder
import argparse
import os
from tqdm import tqdm

# Components from our SeDAR framework
from sedar_components import ContentEncoderEc, StyleEncoderEs, DecoderD
from sedar_transforms import get_sedar_phase1_transform

# --- Placeholder for Contrastive Loss (e.g., NT-Xent) ---
class NTXentLoss(nn.Module):
    """Placeholder for NT-Xent Loss for contrastive learning."""
    def __init__(self, temperature=0.5, device='cpu'):
        super().__init__()
        self.temperature = temperature
        self.device = device
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, z_i, z_j):
        """
        Args:
            z_i (torch.Tensor): Embeddings of the first set of augmented views (B, D).
            z_j (torch.Tensor): Embeddings of the second set of augmented views (B, D).
        Returns:
            torch.Tensor: Contrastive loss.
        """
        batch_size = z_i.shape[0]
        z_i = F.normalize(z_i, p=2, dim=1)
        z_j = F.normalize(z_j, p=2, dim=1)

        representations = torch.cat([z_i, z_j], dim=0)
        similarity_matrix = F.cosine_similarity(representations.unsqueeze(1), representations.unsqueeze(0), dim=2)
        
        sim_ij = torch.diag(similarity_matrix, batch_size)
        sim_ji = torch.diag(similarity_matrix, -batch_size)
        positives = torch.cat([sim_ij, sim_ji], dim=0)
        
        nominator = torch.exp(positives / self.temperature)
        
        # Create a mask to exclude self-comparisons (diagonal elements of full similarity_matrix)
        # and comparisons between (z_i, z_i) or (z_j, z_j) which are implicitly handled by how positives are selected.
        # We need to ensure that for each z_i, its positive pair is z_j from the *same original sample*,
        # and all other 2*(N-1) samples are negatives.
        
        # Simpler way for NT-Xent: create labels for CrossEntropyLoss
        # The diagonal elements of z_i @ z_j.T (after normalization) are positive pairs for z_i
        # The diagonal elements of z_j @ z_i.T are positive pairs for z_j
        
        # logits = (z_i @ z_j.T) / self.temperature # For z_i vs z_j
        # labels_ij = torch.arange(batch_size).to(self.device)
        # loss_ij = self.criterion(logits, labels_ij)
        
        # logits_ji = (z_j @ z_i.T) / self.temperature # For z_j vs z_i
        # labels_ji = torch.arange(batch_size).to(self.device)
        # loss_ji = self.criterion(logits_ji, labels_ji)
        # return (loss_ij + loss_ji) / 2

        # More general formulation for when representations are concatenated:
        mask = torch.ones_like(similarity_matrix).fill_diagonal_(0).bool()
        # Remove positive pairs from the denominator terms
        # For each z_i_k, its positive is z_j_k. In the concatenated representations (size 2B),
        # if z_i_k is at index k, z_j_k is at index k+B.
        for k in range(batch_size):
            mask[k, k+batch_size] = 0
            mask[k+batch_size, k] = 0
        
        denominator = torch.sum(torch.exp(similarity_matrix[mask].view(2*batch_size, -1)) / self.temperature, dim=1)
        if denominator.is_cuda:
             if torch.is_complex(denominator):
                 denominator = denominator.real
             if torch.is_complex(nominator):
                 nominator = nominator.real   
        loss = -torch.log(nominator / denominator).mean()
        return loss

# --- Placeholder for your Dataset --- 
class YourCustomDataset(Dataset):
    def __init__(self, data_paths, transform1, transform2, use_original=False):
        """
        Args:
            data_paths (list): List of paths to image files.
            transform1 (callable): Transform to be applied to get the first view.
            transform2 (callable): Transform to be applied to get the second view.
            use_original (bool): If True, also returns the original (minimally processed) image.
        """
        self.data_paths = data_paths
        self.transform1 = transform1
        self.transform2 = transform2
        self.use_original = use_original
        # self.to_tensor = transforms.ToTensor() # Assuming input is PIL
        # self.normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) # Example

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, idx):
        # img_path = self.data_paths[idx]
        # image_pil = Image.open(img_path).convert('RGB') # Or 'L' for grayscale
        
        # Placeholder: Replace with your actual image loading logic
        if torch.cuda.is_available():
            image_pil = torch.rand(3, 224, 224).cuda() # Dummy tensor data [C,H,W]
        else:
            image_pil = torch.rand(3, 224, 224) # Dummy tensor data [C,H,W]
        
        view1 = self.transform1(image_pil)
        view2 = self.transform2(image_pil)
        
        if self.use_original:
            # original_image = self.to_tensor(image_pil) # Basic processing for original
            # original_image = self.normalize(original_image)
            # For this placeholder, we'll just return one of the views as original for shape consistency
            original_image = view1.clone() 
            return view1, view2, original_image
        else:
            return view1, view2

def train_sedar_phase1(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_cuda else "cpu")
    print(f"Using device: {device}")

    # 1. Transforms (as defined in sedar_transforms.py)
    # We need two different transform pipelines for view1 and view2, 
    # or ensure a single transform pipeline behaves stochastically.
    # get_sedar_phase1_transform is stochastic, so calling it for each view is fine.
    # However, typically for contrastive learning, the base image is loaded once, 
    # and then two transform pipelines are applied to it.
    # For simplicity here, the dataset can handle applying two transforms.

    transform_view1 = get_sedar_phase1_transform(image_size=(args.img_size, args.img_size))
    transform_view2 = get_sedar_phase1_transform(image_size=(args.img_size, args.img_size))

    # 2. Dataset and DataLoader
    print("Setting up Dataloader (using placeholder YourCustomDataset)...")
    # Replace YourCustomDataset with your actual dataset class and image paths
    # dummy_data_paths = [f"dummy_img_{i}.png" for i in range(100)] 
    # train_dataset = YourCustomDataset(data_paths=dummy_data_paths, 
    #                                   transform1=transform_view1, 
    #                                   transform2=transform_view2,
    #                                   use_original=True) # if L_recon uses original
    # For this skeleton, let's use a simplified call for YourCustomDataset
    train_dataset = YourCustomDataset(data_paths=[None]*args.batch_size*2, # Dummy paths
                                      transform1=transform_view1,
                                      transform2=transform_view2,
                                      use_original=True if args.w_recon > 0 else False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    print(f"Dataloader created with batch size {args.batch_size}")

    # 3. Model Instantiation
    print("Initializing models...")
    ec = ContentEncoderEc(input_channels=args.input_channels, 
                          content_latent_dim=args.content_dim,
                          pretrained_backbone=args.backbone).to(device)
    es = StyleEncoderEs(input_channels=args.input_channels, 
                        style_latent_dim=args.style_dim).to(device)
    dec = DecoderD(output_channels=args.input_channels, 
                   content_latent_dim=args.content_dim, 
                   style_latent_dim=args.style_dim,
                   initial_upsample_size= args.img_size // (2**4) # Assuming 4 downsamples in Ec like ResNet50 to 224->14
                   ).to(device)
    
    # Optional: Projection head for contrastive loss (common practice)
    # feature_dim is z_c dimension, projection_dim is often smaller e.g. 128
    # contrastive_projection_head = nn.Sequential(
    #     nn.Linear(args.content_dim, args.content_dim // 2),
    #     nn.ReLU(),
    #     nn.Linear(args.content_dim // 2, 128) 
    # ).to(device)

    # 4. Loss Functions
    reconstruction_criterion = nn.L1Loss().to(device) # Or nn.MSELoss()
    contrastive_criterion = NTXentLoss(temperature=args.temperature, device=device).to(device)
    print("Loss functions initialized.")

    # 5. Optimizer
    # Collect all parameters that need to be optimized
    parameters = list(ec.parameters()) + list(es.parameters()) + list(dec.parameters())
    # if 'contrastive_projection_head' in locals():
    #     parameters += list(contrastive_projection_head.parameters())
    
    optimizer = optim.Adam(parameters, lr=args.lr, weight_decay=args.weight_decay)
    print(f"Optimizer initialized with learning rate {args.lr}")

    # Create directory for saving models if it doesn't exist
    os.makedirs(args.save_dir, exist_ok=True)

    # 6. Training Loop
    print("Starting Phase 1 training...")
    for epoch in range(args.epochs):
        ec.train()
        es.train()
        dec.train()
        # if 'contrastive_projection_head' in locals():
        #    contrastive_projection_head.train()
            
        total_loss_epoch = 0
        recon_loss_epoch = 0
        contrast_loss_epoch = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", leave=True)
        for batch_idx, data_batch in enumerate(progress_bar):
            if args.w_recon > 0:
                view1, view2, original_view = data_batch
                original_view = original_view.to(device)
            else:
                view1, view2 = data_batch
            
            view1 = view1.to(device)
            view2 = view2.to(device)

            optimizer.zero_grad()

            # --- Reconstruction Path ---
            loss_recon_total = torch.tensor(0.0).to(device)
            if args.w_recon > 0:
                # Reconstruct view1
                zc_v1 = ec(view1)
                zs_v1 = es(view1)
                reconstructed_v1 = dec(zc_v1, zs_v1)
                loss_recon_v1 = reconstruction_criterion(reconstructed_v1, original_view if args.recon_target_original else view1)
                
                # Reconstruct view2
                zc_v2 = ec(view2)
                zs_v2 = es(view2)
                reconstructed_v2 = dec(zc_v2, zs_v2)
                loss_recon_v2 = reconstruction_criterion(reconstructed_v2, original_view if args.recon_target_original else view2)
                
                loss_recon_total = (loss_recon_v1 + loss_recon_v2) / 2
            
            # --- Content Contrastive Path ---
            loss_contrast_total = torch.tensor(0.0).to(device)
            if args.w_contrast > 0:
                zc_v1_contrast = ec(view1) # Re-encode or use from above if not in-place modified
                zc_v2_contrast = ec(view2)
                
                # Apply projection head if used
                # if 'contrastive_projection_head' in locals():
                #     zc_v1_contrast = contrastive_projection_head(zc_v1_contrast)
                #     zc_v2_contrast = contrastive_projection_head(zc_v2_contrast)

                loss_contrast_total = contrastive_criterion(zc_v1_contrast, zc_v2_contrast)

            # --- Total Loss ---
            loss = (args.w_recon * loss_recon_total) + (args.w_contrast * loss_contrast_total)
            
            loss.backward()
            optimizer.step()

            total_loss_epoch += loss.item()
            if args.w_recon > 0: recon_loss_epoch += loss_recon_total.item()
            if args.w_contrast > 0: contrast_loss_epoch += loss_contrast_total.item()
            
            progress_bar.set_postfix({
                'Total Loss': f'{loss.item():.4f}', 
                'Recon Loss': f'{loss_recon_total.item() if args.w_recon > 0 else 0:.4f}', 
                'Contrast Loss': f'{loss_contrast_total.item() if args.w_contrast > 0 else 0:.4f}'
            })
        
        avg_total_loss = total_loss_epoch / len(train_loader)
        avg_recon_loss = recon_loss_epoch / len(train_loader) if args.w_recon > 0 else 0
        avg_contrast_loss = contrast_loss_epoch / len(train_loader) if args.w_contrast > 0 else 0
        
        print(f"Epoch {epoch+1} Summary: Avg Total Loss: {avg_total_loss:.4f}, Avg Recon Loss: {avg_recon_loss:.4f}, Avg Contrast Loss: {avg_contrast_loss:.4f}")

        # 7. Model Saving (example: save every few epochs or at the end)
        if (epoch + 1) % args.save_interval == 0 or (epoch + 1) == args.epochs:
            print(f"Saving models at epoch {epoch+1}...")
            torch.save(ec.state_dict(), os.path.join(args.save_dir, f"ec_epoch_{epoch+1}.pth"))
            torch.save(es.state_dict(), os.path.join(args.save_dir, f"es_epoch_{epoch+1}.pth"))
            torch.save(dec.state_dict(), os.path.join(args.save_dir, f"dec_epoch_{epoch+1}.pth"))
            # if 'contrastive_projection_head' in locals():
            #    torch.save(contrastive_projection_head.state_dict(), os.path.join(args.save_dir, f"proj_head_epoch_{epoch+1}.pth"))
    
    print("Phase 1 training finished.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SeDAR Phase 1 Self-Supervised Disentanglement Training')
    # Data args
    parser.add_argument('--data_dir', type=str, default='./data/your_dataset', help='Directory for your dataset') # Placeholder
    parser.add_argument('--input_channels', type=int, default=3, help='Number of input image channels (e.g., 1 for grayscale, 3 for RGB)')
    parser.add_argument('--img_size', type=int, default=224, help='Image size for transforms')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of dataloader workers')
    
    # Model args
    parser.add_argument('--backbone', type=str, default='resnet50', help='Pretrained backbone for ContentEncoderEc')
    parser.add_argument('--content_dim', type=int, default=256, help='Dimension of content latent space z_c')
    parser.add_argument('--style_dim', type=int, default=128, help='Dimension of style latent space z_s')
    
    # Training args
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay for optimizer')
    parser.add_argument('--temperature', type=float, default=0.1, help='Temperature for NT-Xent contrastive loss')
    parser.add_argument('--use_cuda', action='store_true', help='Use CUDA if available')

    # Loss weights
    parser.add_argument('--w_recon', type=float, default=1.0, help='Weight for reconstruction loss')
    parser.add_argument('--recon_target_original', action='store_true', help='Reconstruct the original minimally processed image instead of the augmented view for L_recon')
    parser.add_argument('--w_contrast', type=float, default=1.0, help='Weight for content contrastive loss')
    
    # Save args
    parser.add_argument('--save_dir', type=str, default='./sedar_phase1_models', help='Directory to save trained models')
    parser.add_argument('--save_interval', type=int, default=10, help='Save models every N epochs')

    args = parser.parse_args()
    print("Arguments:", args)

    train_sedar_phase1(args) 