import torch
import torch.nn as nn
import torch.nn.functional as F
import timm # Added for pretrained models

class ContentEncoderEc(nn.Module):
    def __init__(self, input_channels=3, content_latent_dim=256, pretrained_backbone='resnet50'):
        """
        Content Encoder E_c.
        Encodes an image into a content latent representation z_c.
        This representation should be invariant to style changes.

        Args:
            input_channels (int): Number of channels in the input image. 
                                  Note: ResNet50 expects 3 input channels.
                                  Adjustments needed if input_channels is not 3.
            content_latent_dim (int): Dimensionality of the content latent space.
            pretrained_backbone (str): Name of the pretrained backbone to use from timm.
        """
        super().__init__()
        self.input_channels = input_channels
        self.content_latent_dim = content_latent_dim
        
        # Load pretrained backbone (e.g., resnet50) using timm
        # num_classes=0 removes the original classifier head
        self.backbone = timm.create_model(pretrained_backbone, pretrained=True, num_classes=0)
        
        # Get the dimensionality of the backbone's output features
        # For ResNet-50, this is typically 2048 (after the avgpool layer)
        backbone_output_features = self.backbone.num_features # timm models usually have num_features attribute
        
        # Linear layer to project backbone features to content_latent_dim
        self.projection_head = nn.Linear(backbone_output_features, content_latent_dim)
        
        print(f"ContentEncoderEc initialized with {pretrained_backbone} (pretrained) backbone.")
        print(f"Backbone output features: {backbone_output_features}, projecting to content_latent_dim: {content_latent_dim}")

        if input_channels != 3:
            print(f"WARNING: Pretrained {pretrained_backbone} expects 3 input channels, but got {input_channels}.")
            print("You might need to adapt the first convolutional layer of the backbone or your input data.")
            # Example: How to adapt the first layer if needed (requires careful handling)
            # current_first_conv = self.backbone.conv1
            # self.backbone.conv1 = nn.Conv2d(input_channels, current_first_conv.out_channels,
            #                                 kernel_size=current_first_conv.kernel_size,
            #                                 stride=current_first_conv.stride,
            #                                 padding=current_first_conv.padding,
            #                                 bias=current_first_conv.bias is not None)
            # print("Adapted first conv layer for different input channels. Weights are reinitialized for this layer.")


    def forward(self, x):
        """
        Forward pass of the content encoder.

        Args:
            x (torch.Tensor): Input image tensor (B, C, H, W).

        Returns:
            torch.Tensor: Content latent vector z_c (B, content_latent_dim).
        """
        # If input_channels is 1 and backbone expects 3, replicate channels
        if self.input_channels == 1 and x.shape[1] == 1 and self.backbone.conv1.in_channels == 3:
            x = x.repeat(1, 3, 1, 1) # B, 1, H, W -> B, 3, H, W

        features = self.backbone(x) # Output of ResNet-50 backbone (after avgpool, before FC)
        z_c = self.projection_head(features)
        return z_c

class StyleEncoderEs(nn.Module):
    def __init__(self, input_channels=3, style_latent_dim=128):
        """
        Style Encoder E_s.
        Encodes an image into a style latent representation z_s.
        This representation should capture the visual style of the image.

        Args:
            input_channels (int): Number of channels in the input image.
            style_latent_dim (int): Dimensionality of the style latent space.
        """
        super().__init__()
        self.input_channels = input_channels
        self.style_latent_dim = style_latent_dim

        # Placeholder for the actual network architecture
        # Example: Similar to ContentEncoder, but could be different or lighter
        self.network = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten(),
            nn.Linear(128, style_latent_dim) 
        )
        print(f"StyleEncoderEs initialized with input_channels={input_channels}, style_latent_dim={style_latent_dim}")

    def forward(self, x):
        """
        Forward pass of the style encoder.

        Args:
            x (torch.Tensor): Input image tensor (B, C, H, W).

        Returns:
            torch.Tensor: Style latent vector z_s (B, style_latent_dim).
        """
        z_s = self.network(x)
        return z_s

class DecoderD(nn.Module):
    def __init__(self, output_channels=3, content_latent_dim=256, style_latent_dim=128, initial_upsample_size=14):
        """
        Decoder D.
        Reconstructs an image from a content latent vector z_c and a style latent vector z_s.

        Args:
            output_channels (int): Number of channels in the reconstructed image.
            content_latent_dim (int): Dimensionality of the content latent space.
            style_latent_dim (int): Dimensionality of the style latent space.
            initial_upsample_size (int): The spatial size (H and W) to which the latent vectors are initially projected.
                                         This should correspond to the spatial size after the last conv layer in encoders.
        """
        super().__init__()
        self.output_channels = output_channels
        self.content_latent_dim = content_latent_dim
        self.style_latent_dim = style_latent_dim
        self.initial_upsample_size = initial_upsample_size
        
        # Combined latent dimension
        combined_latent_dim = content_latent_dim + style_latent_dim
        
        # Placeholder for the actual network architecture
        # Example: A series of transposed convolutional layers
        self.initial_projection = nn.Linear(combined_latent_dim, 512 * initial_upsample_size * initial_upsample_size)
        
        self.network = nn.Sequential(
            # Reshape and then Transposed Convolutions
            # Assuming starting from 512 channels at initial_upsample_size x initial_upsample_size
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1), # Example: 14->28
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), # Example: 28->56
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # Example: 56->112
            nn.ReLU(),
            nn.ConvTranspose2d(64, output_channels, kernel_size=4, stride=2, padding=1), # Example: 112->224
            nn.Tanh() # Or nn.Sigmoid() depending on image normalization
        )
        print(f"DecoderD initialized with output_channels={output_channels}, content_latent_dim={content_latent_dim}, style_latent_dim={style_latent_dim}")

    def forward(self, z_c, z_s):
        """
        Forward pass of the decoder.

        Args:
            z_c (torch.Tensor): Content latent vector (B, content_latent_dim).
            z_s (torch.Tensor): Style latent vector (B, style_latent_dim).

        Returns:
            torch.Tensor: Reconstructed image tensor (B, C, H, W).
        """
        z_combined = torch.cat((z_c, z_s), dim=1)
        projected = self.initial_projection(z_combined)
        # Reshape to (B, Channels, H, W) for convolutional layers
        reshaped = projected.view(projected.size(0), 512, self.initial_upsample_size, self.initial_upsample_size)
        reconstructed_image = self.network(reshaped)
        return reconstructed_image

if __name__ == '__main__':
    # Example Usage (for testing the components individually)
    batch_size = 2
    # Test with 3 channels first as ResNet50 expects it
    img_channels_3 = 3
    img_channels_1 = 1 # For testing single channel input
    img_height = 224
    img_width = 224
    
    content_dim = 256
    style_dim = 128

    # Create dummy input image (3 channels)
    dummy_image_3c = torch.randn(batch_size, img_channels_3, img_height, img_width)
    print(f"\n--- Testing ContentEncoderEc (3-channel input) ---")
    ec_3c = ContentEncoderEc(input_channels=img_channels_3, content_latent_dim=content_dim, pretrained_backbone='resnet50')
    z_content_3c = ec_3c(dummy_image_3c)
    print(f"Input image shape: {dummy_image_3c.shape}")
    print(f"Content latent z_c shape: {z_content_3c.shape}")
    assert z_content_3c.shape == (batch_size, content_dim)

    # Test with 1 channel input (ContentEncoderEc should handle channel replication)
    dummy_image_1c = torch.randn(batch_size, img_channels_1, img_height, img_width)
    print(f"\n--- Testing ContentEncoderEc (1-channel input) ---")
    # If you expect to train with 1-channel input and want to adapt the first conv layer,
    # you'd pass input_channels=1 to the constructor.
    # For this test, we'll assume the ContentEncoderEc handles the replication internally in forward.
    ec_1c_test = ContentEncoderEc(input_channels=img_channels_1, # Inform constructor about the original input
                                content_latent_dim=content_dim, 
                                pretrained_backbone='resnet50')
    z_content_1c = ec_1c_test(dummy_image_1c)
    print(f"Input image shape (1-channel): {dummy_image_1c.shape}")
    print(f"Content latent z_c shape (from 1-channel input): {z_content_1c.shape}")
    assert z_content_1c.shape == (batch_size, content_dim)

    print(f"\n--- Testing StyleEncoderEs ---")
    es = StyleEncoderEs(input_channels=img_channels_3, style_latent_dim=style_dim)
    z_style = es(dummy_image_3c)
    print(f"Input image shape: {dummy_image_3c.shape}")
    print(f"Style latent z_s shape: {z_style.shape}")
    assert z_style.shape == (batch_size, style_dim)

    print(f"\n--- Testing DecoderD ---")
    # For Decoder, we assume an initial upsample size that matches the output of encoders before flattening.
    # Based on the example Ec, after 4 strides of 2, 224 -> 112 -> 56 -> 28 -> 14. So initial_upsample_size = 14.
    decoder_initial_size = img_height // (2**4) # Assuming 4 downsampling layers with stride 2
    
    dec = DecoderD(output_channels=img_channels_3, 
                   content_latent_dim=content_dim, 
                   style_latent_dim=style_dim,
                   initial_upsample_size=decoder_initial_size)
    reconstructed = dec(z_content_3c, z_style)
    print(f"Content latent z_c shape: {z_content_3c.shape}")
    print(f"Style latent z_s shape: {z_style.shape}")
    print(f"Reconstructed image shape: {reconstructed.shape}")
    assert reconstructed.shape == (batch_size, img_channels_3, img_height, img_width)
    
    print("\nAll component shapes seem correct based on example architectures!") 