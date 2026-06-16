import torch
from torch import nn


class PatchTST(nn.Module):
    def __init__(
        self,
        seq_len,
        pred_len,
        input_channels=1,
        patch_len=16,
        stride=8,
        d_model=128,
        n_heads=8,
        num_layers=3,
        dropout=0.1,
        dim_feedforward=256,
    ):
        super().__init__()

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_channels = input_channels
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model

        # Use only value channel
        self.value_channels = 1

        # Number of patches
        if seq_len < patch_len:
            raise ValueError(f"seq_len={seq_len} must be >= patch_len={patch_len}")

        self.num_patches = ((seq_len - patch_len) // stride) + 1

        # Patch embedding: each patch of length patch_len -> d_model
        self.patch_embedding = nn.Linear(patch_len, d_model)

        # Learnable positional encoding
        self.positional_embedding = nn.Parameter(
            torch.zeros(1, self.num_patches, d_model)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.dropout = nn.Dropout(dropout)

        # Flatten encoded patches and predict horizon
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(self.num_patches * d_model, pred_len),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.positional_embedding, mean=0.0, std=0.02)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _create_patches(self, x):
        patches = x.unfold(
            dimension=1,
            size=self.patch_len,
            step=self.stride,
        )

        return patches

    def forward(self, x):
        # Use only value channel
        x = x[:, :, 0]

        # Create patches
        # shape: (batch, num_patches, patch_len)
        patches = self._create_patches(x)

        # Patch embedding
        # shape: (batch, num_patches, d_model)
        z = self.patch_embedding(patches)

        # Add positional embedding
        z = z + self.positional_embedding

        z = self.dropout(z)

        # Transformer encoder
        z = self.encoder(z)

        # Forecast
        out = self.head(z)

        return out
