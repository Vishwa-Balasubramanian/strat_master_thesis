from torch import nn


class Autoencoder(nn.Module):
    def __init__(self, seq_len, input_channels=1, latent_dim=32):
        super().__init__()

        self.seq_len = seq_len
        self.input_channels = input_channels
        input_dim = seq_len * input_channels

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
        )

    def encode(self, x):
        batch_size = x.shape[0]
        x = x.reshape(batch_size, -1)
        return self.encoder(x)

    def forward(self, x):
        batch_size = x.shape[0]
        z = self.encode(x)
        recon = self.decoder(z)
        return recon.reshape(batch_size, self.seq_len, self.input_channels)
