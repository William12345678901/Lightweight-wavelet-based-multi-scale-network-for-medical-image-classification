import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import random
import math

class AddGaussianNoise(object):
    """Adds Gaussian noise to a tensor image.

    Args:
        mean (float): Mean of the Gaussian distribution.
        std (float): Standard deviation of the Gaussian distribution.
        p (float): Probability of applying the transform.
    """
    def __init__(self, mean=0., std=0.01, p=0.5):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if random.random() < self.p:
            return tensor + torch.randn(tensor.size()) * self.std + self.mean
        return tensor

    def __repr__(self):
        return self.__class__.__name__ + f'(mean={self.mean}, std={self.std}, p={self.p})'

def get_sedar_phase1_transform(image_size=(224, 224), for_medical_imaging=True):
    """
    Returns a composed transform for generating a view in SeDAR phase 1.
    This includes a variety of style-proxy augmentations.

    Args:
        image_size (tuple): Target size (H, W) for RandomResizedCrop.
        for_medical_imaging (bool): If True, uses more conservative geometric augmentations
                                    and potentially avoids flips if orientation is critical.

    Returns:
        transforms.Compose: A composition of transforms.
    """
    transform_list = []

    # 1. Geometric Perturbations
    if for_medical_imaging:
        # More conservative for medical images where fine details/orientation might be crucial
        transform_list.extend([
            transforms.RandomResizedCrop(size=image_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            transforms.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.98, 1.02), shear=(-3, 3, -3, 3)),
            # Consider if flips are appropriate for your specific medical images
            # transforms.RandomHorizontalFlip(p=0.5), 
            # transforms.RandomVerticalFlip(p=0.0), # Vertical flips are rarer in medical contexts
        ])
    else: # More aggressive for general CV
        transform_list.extend([
            transforms.RandomResizedCrop(size=image_size, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
            transforms.RandomHorizontalFlip(p=0.5),
        ])

    # 2. Intensity and Appearance Transformations
    # ColorJitter acts on intensity for single-channel images if they are [C, H, W]
    # If input is [H,W], it needs to be unsqueezed first or handle single channel differently.
    # Assuming input to ColorJitter will be 3-channel (e.g. replicated grayscale) or it handles single channel.
    transform_list.extend([
        transforms.ColorJitter(brightness=0.2, contrast=0.2), # saturation and hue are no-op for grayscale
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3),
        AddGaussianNoise(mean=0., std=0.01, p=0.3),
    ])
    
    # Ensure the output is a tensor
    transform_list.append(transforms.ToTensor()) # This should be at the end if input is PIL

    # Note: Normalization should typically be applied *after* all augmentations,
    # and consistently for all views and during inference.
    # It's often handled in the dataset or main training script.
    # Example: transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    return transforms.Compose(transform_list)

if __name__ == '__main__':
    # Example usage:
    # Assume we have a PIL Image or a [H, W, C] numpy array initially
    # For simplicity, let's create a dummy tensor and convert to PIL for transform testing
    try:
        from PIL import Image
        # Create a dummy PIL image (e.g., grayscale)
        dummy_pil_image_gray = Image.fromarray((torch.rand(224, 224) * 255).byte().numpy(), mode='L')
        # Create a dummy PIL image (e.g., RGB)
        dummy_pil_image_rgb = Image.fromarray((torch.rand(224, 224, 3) * 255).byte().numpy(), mode='RGB')

        print("--- Testing transform for medical imaging (grayscale input) ---")
        # For single channel, ToTensor() will make it [1, H, W].
        # ColorJitter might need 3 channels or specific handling for 1 channel.
        # Let's assume we'd replicate it to 3 channels before ColorJitter if needed,
        # or that ColorJitter is applied carefully.
        
        # To test ToTensor correctly, let's assume the input to the transform pipeline is PIL
        medical_transform = get_sedar_phase1_transform(image_size=(224,224), for_medical_imaging=True)
        
        # We need to remove ToTensor from the pipeline if we're applying to a tensor directly for this test.
        # Or, apply to PIL image. Let's use PIL for a more standard test.
        
        print("Applied to Grayscale PIL Image:")
        view1_gray = medical_transform(dummy_pil_image_gray.copy())
        view2_gray = medical_transform(dummy_pil_image_gray.copy())
        print(f"View 1 (from gray) shape: {view1_gray.shape}, dtype: {view1_gray.dtype}")
        print(f"View 2 (from gray) shape: {view2_gray.shape}, dtype: {view2_gray.dtype}")
        # Assertions (ToTensor makes it [1, H, W] for grayscale PIL)
        assert view1_gray.shape[0] == 1 or view1_gray.shape[0] == 3 # Depends on if ToTensor converts L to 1 or 3 channels
        assert view1_gray.dim() == 3

        print("\nApplied to RGB PIL Image:")
        view1_rgb = medical_transform(dummy_pil_image_rgb.copy())
        view2_rgb = medical_transform(dummy_pil_image_rgb.copy())
        print(f"View 1 (from rgb) shape: {view1_rgb.shape}, dtype: {view1_rgb.dtype}")
        print(f"View 2 (from rgb) shape: {view2_rgb.shape}, dtype: {view2_rgb.dtype}")
        assert view1_rgb.shape[0] == 3 
        assert view1_rgb.dim() == 3


        print("\n--- Testing individual AddGaussianNoise ---")
        noise_transform = AddGaussianNoise(std=0.1, p=1.0)
        # Create a dummy tensor [C, H, W]
        dummy_tensor = torch.zeros(1, 64, 64) 
        noised_tensor = noise_transform(dummy_tensor)
        print(f"Original tensor sum: {dummy_tensor.sum()}")
        print(f"Noised tensor sum: {noised_tensor.sum()}") # Should be different due to noise
        assert not torch.allclose(dummy_tensor, noised_tensor)
        
        print("\nTransforms defined successfully.")

    except ImportError:
        print("PIL (Pillow) is not installed. Skipping PIL-based transform tests.")
        print("Define a dummy tensor and test AddGaussianNoise.")
        noise_transform = AddGaussianNoise(std=0.1, p=1.0)
        dummy_tensor = torch.zeros(1, 64, 64) 
        noised_tensor = noise_transform(dummy_tensor)
        assert not torch.allclose(dummy_tensor, noised_tensor)
        print("\nAddGaussianNoise tested with dummy tensor.")
        print("\nTransforms defined (PIL tests skipped).")
    except Exception as e:
        print(f"An error occurred during testing: {e}") 