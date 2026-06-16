from .dlinear import DLinear
from .lstm import LSTMForecaster
from .patchtst import PatchTST
from .timesnet import TimesNet


def get_model(name, seq_len, pred_len, input_channels=1, **kwargs):
    name = name.lower()

    if name == "lstm":
        return LSTMForecaster(
            input_size=input_channels,
            hidden_size=kwargs.get("hidden_size", 64),
            num_layers=kwargs.get("num_layers", 2),
            pred_len=pred_len,
            dropout=kwargs.get("dropout", 0.2),
        )

    if name == "dlinear":
        return DLinear(
            seq_len=seq_len,
            pred_len=pred_len,
            input_channels=input_channels,
            moving_avg_kernel=kwargs.get("moving_avg_kernel", 25),
            individual=kwargs.get("individual", False),
        )

    if name == "patchtst":
        return PatchTST(
            seq_len=seq_len,
            pred_len=pred_len,
            input_channels=input_channels,
            patch_len=kwargs.get("patch_len", 16),
            stride=kwargs.get("stride", 8),
            d_model=kwargs.get("d_model", 128),
            n_heads=kwargs.get("n_heads", 8),
            num_layers=kwargs.get("num_layers", 3),
            dropout=kwargs.get("dropout", 0.1),
            dim_feedforward=kwargs.get("dim_feedforward", 256),
        )

    if name == "timesnet":
        return TimesNet(
            seq_len=seq_len,
            pred_len=pred_len,
            input_channels=input_channels,
            d_model=kwargs.get("d_model", 64),
            d_ff=kwargs.get("d_ff", 128),
            num_layers=kwargs.get("num_layers", 3),
            dropout=kwargs.get("dropout", 0.1),
        )

    raise ValueError(f"Unknown model: {name}")
