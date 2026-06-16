import torch
from torch import nn


class InceptionBlock1D(
    nn.Module
):  # Defines a multi-kernel 1D convolution block that captures short, medium, and longer local time-series patterns.
    # Initializes parallel Conv1D branches with different kernel sizes, a 1×1 projection layer, and dropout.
    def __init__(self, in_channels, out_channels, kernel_sizes=(3, 5, 7), dropout=0.1):
        super().__init__()

        self.branches = nn.ModuleList()

        for kernel_size in kernel_sizes:
            padding = kernel_size // 2
            self.branches.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        padding=padding,
                    ),
                    nn.GELU(),
                    nn.BatchNorm1d(out_channels),
                )
            )

        self.projection = nn.Conv1d(
            in_channels=out_channels * len(kernel_sizes),
            out_channels=out_channels,
            kernel_size=1,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Applies all convolution branches to the input, concatenates their outputs, projects them back to the desired channel size, and applies dropout.
        branch_outputs = [branch(x) for branch in self.branches]
        out = torch.cat(branch_outputs, dim=1)
        out = self.projection(out)
        out = self.dropout(out)
        return out


class TimesBlock(
    nn.Module
):  # Defines one residual temporal feature extraction block using two Inception-style 1D convolution layers.
    def __init__(self, d_model, d_ff=256, dropout=0.1):
        # Initializes two Inception blocks, layer normalization, and dropout for one TimesNet-inspired processing block.
        super().__init__()

        self.inception_1 = InceptionBlock1D(
            in_channels=d_model,
            out_channels=d_ff,
            kernel_sizes=(3, 5, 7),
            dropout=dropout,
        )

        self.inception_2 = InceptionBlock1D(
            in_channels=d_ff,
            out_channels=d_model,
            kernel_sizes=(3, 5, 7),
            dropout=dropout,
        )

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Converts the sequence to Conv1D format, applies multi-scale convolution, adds a residual connection, and normalizes the output.
        """
        X shape: (batch, seq_len, d_model)
        """
        residual = x

        # Conv1d expects (batch, channels, seq_len)
        x_conv = x.permute(0, 2, 1)

        out = self.inception_1(x_conv)
        out = self.inception_2(out)

        # Back to (batch, seq_len, d_model)
        out = out.permute(0, 2, 1)

        out = self.dropout(out)
        out = self.norm(out + residual)

        return out


class TimesNet(nn.Module):
    # Converts the sequence to Conv1D format, applies multi-scale convolution, adds a residual connection, and normalizes the output.
    def __init__(
        self,
        seq_len,
        pred_len,
        input_channels=1,
        d_model=64,
        d_ff=128,
        num_layers=3,
        dropout=0.1,
    ):  # Converts the sequence to Conv1D format, applies multi-scale convolution, adds a residual connection, and normalizes the output.
        super().__init__()

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_channels = input_channels
        self.d_model = d_model

        # Use only value channel
        self.value_projection = nn.Linear(1, d_model)

        self.blocks = nn.ModuleList(
            [
                TimesBlock(
                    d_model=d_model,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d_model)

        # Forecasting head
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(seq_len * d_model, pred_len),
        )

        self._init_weights()

    def _init_weights(
        self,
    ):  # Initializes linear and convolution layers with suitable weight initialization for stable training.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        # Selects the value channel, projects it to hidden features, processes it through TimesBlocks, and predicts the future horizon.
        """
        X shape: (batch, seq_len, input_channels)
        """
        # Use only the actual value channel.
        x = x[:, :, 0:1]

        # Project value to hidden dimension.
        # shape: (batch, seq_len, d_model)
        x = self.value_projection(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        out = self.head(x)

        return out
