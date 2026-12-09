import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List
from pathlib import Path


class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) layer.

    Applies affine transformation to features conditioned on class embedding:
    FiLM(x, gamma, beta) = gamma * x + beta
    """

    def __init__(self, num_features: int, embedding_dim: int):
        super(FiLMLayer, self).__init__()
        self.gamma_fc = nn.Linear(embedding_dim, num_features)
        self.beta_fc = nn.Linear(embedding_dim, num_features)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        """
        Apply FiLM modulation.

        Parameters:
        - x: Feature maps (B, C, D, H, W)
        - embedding: Class embedding (B, embedding_dim)

        Returns:
        - Modulated features (B, C, D, H, W)
        """
        gamma = self.gamma_fc(embedding).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta_fc(embedding).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return gamma * x + beta


class ConditionalVoxel3DAutoencoder(nn.Module):
    """
    Class-conditional 3D voxel autoencoder.

    Extends the standard Voxel3DAutoencoder with class conditioning via FiLM layers.
    Allows classification via generative discrimination (reconstruction error).

    Architecture:
    - Encoder: 3D CNN (mask -> latent)
    - Class Embedding: Learnable embeddings for each class
    - Decoder: 3D CNN with FiLM conditioning (latent + class -> reconstruction)
    """

    def __init__(
        self,
        latent_dim: int = 32,
        input_size: int = 64,
        n_classes: int = None,
        embedding_dim: int = 64,
        use_film: bool = True
    ):
        """
        Initialize conditional autoencoder.

        Parameters:
        - latent_dim: Dimensionality of latent space
        - input_size: Input voxel grid size (assumes cubic)
        - n_classes: Number of classes for embedding
        - embedding_dim: Dimension of class embeddings
        - use_film: If True, use FiLM conditioning; else concatenation
        """
        super(ConditionalVoxel3DAutoencoder, self).__init__()

        self.input_size = input_size
        self.latent_dim = latent_dim
        self.n_classes = n_classes
        self.embedding_dim = embedding_dim
        self.use_film = use_film

        self.latent_spatial_size = input_size // 16
        if self.latent_spatial_size < 1:
            self.latent_spatial_size = 1

        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU()
        )

        self.encoded_size = 128 * self.latent_spatial_size ** 3
        self.fc_encode = nn.Linear(self.encoded_size, latent_dim)

        if n_classes is not None:
            self.class_embedding = nn.Embedding(n_classes, embedding_dim)
        else:
            self.class_embedding = None

        if use_film:
            self.fc_decode = nn.Linear(latent_dim, self.encoded_size)

            self.decoder_conv1 = nn.ConvTranspose3d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1)
            self.film1 = FiLMLayer(64, embedding_dim) if n_classes else None
            self.bn1 = nn.BatchNorm3d(64)

            self.decoder_conv2 = nn.ConvTranspose3d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1)
            self.film2 = FiLMLayer(32, embedding_dim) if n_classes else None
            self.bn2 = nn.BatchNorm3d(32)

            self.decoder_conv3 = nn.ConvTranspose3d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1)
            self.film3 = FiLMLayer(16, embedding_dim) if n_classes else None
            self.bn3 = nn.BatchNorm3d(16)

            self.decoder_conv4 = nn.ConvTranspose3d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1)
        else:
            self.fc_decode = nn.Linear(latent_dim + embedding_dim, self.encoded_size)

            self.decoder = nn.Sequential(
                nn.ConvTranspose3d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm3d(64),
                nn.ReLU(),
                nn.ConvTranspose3d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm3d(32),
                nn.ReLU(),
                nn.ConvTranspose3d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm3d(16),
                nn.ReLU(),
                nn.ConvTranspose3d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.Sigmoid()
            )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input to latent space.

        Parameters:
        - x: Input voxel grid (B, 1, D, H, W)

        Returns:
        - latent: Latent representation (B, latent_dim)
        """
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        latent = self.fc_encode(x)
        return latent

    def decode(
        self,
        latent: torch.Tensor,
        class_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Decode latent representation to reconstruction.

        Parameters:
        - latent: Latent code (B, latent_dim)
        - class_ids: Class labels (B,) for conditioning

        Returns:
        - reconstructed: Reconstructed voxel grid (B, 1, D, H, W)
        """
        if self.class_embedding is not None and class_ids is not None:
            embedding = self.class_embedding(class_ids)
        else:
            embedding = None

        if self.use_film and embedding is not None:
            x = self.fc_decode(latent)
            x = x.view(x.size(0), 128, self.latent_spatial_size, self.latent_spatial_size, self.latent_spatial_size)

            x = self.decoder_conv1(x)
            x = self.film1(x, embedding)
            x = self.bn1(x)
            x = F.relu(x)

            x = self.decoder_conv2(x)
            x = self.film2(x, embedding)
            x = self.bn2(x)
            x = F.relu(x)

            x = self.decoder_conv3(x)
            x = self.film3(x, embedding)
            x = self.bn3(x)
            x = F.relu(x)

            x = self.decoder_conv4(x)
            reconstructed = torch.sigmoid(x)
        else:
            if embedding is not None:
                latent = torch.cat([latent, embedding], dim=1)

            x = self.fc_decode(latent)
            x = x.view(x.size(0), 128, self.latent_spatial_size, self.latent_spatial_size, self.latent_spatial_size)
            reconstructed = self.decoder(x)

        return reconstructed

    def forward(
        self,
        x: torch.Tensor,
        class_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: encode then decode.

        Parameters:
        - x: Input voxel grid (B, 1, D, H, W)
        - class_ids: Class labels (B,) for conditioning

        Returns:
        - reconstructed: Reconstructed voxel grid
        - latent: Latent representation
        """
        latent = self.encode(x)
        reconstructed = self.decode(latent, class_ids)
        return reconstructed, latent

    def compute_reconstruction_error(
        self,
        x: torch.Tensor,
        class_id: int,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute reconstruction error for a specific class.

        Used for generative discrimination classification.

        Parameters:
        - x: Input voxel grid (B, 1, D, H, W)
        - class_id: Class to test
        - reduction: 'mean', 'sum', or 'none'

        Returns:
        - error: Reconstruction error
        """
        batch_size = x.size(0)
        class_ids = torch.full((batch_size,), class_id, dtype=torch.long, device=x.device)

        reconstructed, _ = self.forward(x, class_ids)

        mse = F.mse_loss(reconstructed, x, reduction='none')

        if reduction == 'mean':
            return mse.view(batch_size, -1).mean(dim=1)
        elif reduction == 'sum':
            return mse.view(batch_size, -1).sum(dim=1)
        else:
            return mse


def train_conditional_autoencoder(
    model: ConditionalVoxel3DAutoencoder,
    train_data: List[Tuple[np.ndarray, int]],
    val_data: Optional[List[Tuple[np.ndarray, int]]] = None,
    epochs: int = 100,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    device: str = 'cuda',
    save_path: Optional[Path] = None,
    verbose: bool = True
) -> dict:
    """
    Train class-conditional autoencoder.

    Parameters:
    - model: ConditionalVoxel3DAutoencoder instance
    - train_data: List of (mask, class_id) tuples
    - val_data: Optional validation data
    - epochs: Number of training epochs
    - batch_size: Batch size
    - learning_rate: Learning rate
    - device: 'cuda' or 'cpu'
    - save_path: Path to save best model
    - verbose: Print progress

    Returns:
    - history: Dict with training history
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {
        'train_loss': [],
        'val_loss': [],
        'epoch': []
    }

    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        n_batches = 0

        np.random.shuffle(train_data)

        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i+batch_size]

            masks = torch.stack([torch.from_numpy(m).float().unsqueeze(0) for m, _ in batch]).to(device)
            class_ids = torch.tensor([c for _, c in batch], dtype=torch.long).to(device)

            optimizer.zero_grad()

            reconstructed, _ = model(masks, class_ids)
            loss = F.mse_loss(reconstructed, masks)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        train_loss /= n_batches
        history['train_loss'].append(train_loss)
        history['epoch'].append(epoch)

        if val_data is not None:
            model.eval()
            val_loss = 0.0
            n_val_batches = 0

            with torch.no_grad():
                for i in range(0, len(val_data), batch_size):
                    batch = val_data[i:i+batch_size]

                    masks = torch.stack([torch.from_numpy(m).float().unsqueeze(0) for m, _ in batch]).to(device)
                    class_ids = torch.tensor([c for _, c in batch], dtype=torch.long).to(device)

                    reconstructed, _ = model(masks, class_ids)
                    loss = F.mse_loss(reconstructed, masks)

                    val_loss += loss.item()
                    n_val_batches += 1

            val_loss /= n_val_batches
            history['val_loss'].append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                if save_path is not None:
                    torch.save(model.state_dict(), save_path)

            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch+1}/{epochs}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
        else:
            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch+1}/{epochs}: Train Loss = {train_loss:.6f}")

        scheduler.step()

    return history
