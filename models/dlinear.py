import torch
from torch import nn


class MovingAverage(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(
            kernel_size=kernel_size,
            stride=1,
            padding=0,
        )

    def forward(self, x):
        # Padding at both ends to preserve sequence length
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)

        x_padded = torch.cat([front, x, end], dim=1)

        # AvgPool1d expects (batch, channels, seq_len)
        x_padded = x_padded.permute(0, 2, 1)
        trend = self.avg(x_padded)
        trend = trend.permute(0, 2, 1)

        return trend


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_average = MovingAverage(kernel_size)

    def forward(self, x):
        trend = self.moving_average(x)
        seasonal = x - trend
        return seasonal, trend


class DLinear(nn.Module):
    def __init__(
        self,
        seq_len,
        pred_len,
        input_channels=1,
        moving_avg_kernel=25,
        individual=False,
    ):
        super().__init__()

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_channels = input_channels
        self.individual = individual

        # We forecast only the actual value channel
        self.value_channels = 1

        # Kernel size must be odd for symmetric padding
        if moving_avg_kernel % 2 == 0:
            moving_avg_kernel += 1

        self.decomposition = SeriesDecomposition(kernel_size=moving_avg_kernel)

        if self.individual:
            self.linear_seasonal = nn.ModuleList()
            self.linear_trend = nn.ModuleList()

            for _ in range(self.value_channels):
                self.linear_seasonal.append(nn.Linear(seq_len, pred_len))
                self.linear_trend.append(nn.Linear(seq_len, pred_len))
        else:
            self.linear_seasonal = nn.Linear(seq_len, pred_len)
            self.linear_trend = nn.Linear(seq_len, pred_len)

        self._init_weights()

    def _init_weights(self):
        if self.individual:
            for seasonal_layer, trend_layer in zip(
                self.linear_seasonal,
                self.linear_trend,
            ):
                seasonal_layer.weight.data.fill_(1.0 / self.seq_len)
                trend_layer.weight.data.fill_(1.0 / self.seq_len)
        else:
            self.linear_seasonal.weight.data.fill_(1.0 / self.seq_len)
            self.linear_trend.weight.data.fill_(1.0 / self.seq_len)

    def forward(self, x):

        # Use only the value channel.
        # If X has mask channel, ignore it here.
        x = x[:, :, 0:1]

        seasonal, trend = self.decomposition(x)

        # Convert to (batch, channels, seq_len)
        seasonal = seasonal.permute(0, 2, 1)
        trend = trend.permute(0, 2, 1)

        if self.individual:
            seasonal_output = torch.zeros(
                seasonal.size(0),
                self.value_channels,
                self.pred_len,
                device=seasonal.device,
            )
            trend_output = torch.zeros(
                trend.size(0),
                self.value_channels,
                self.pred_len,
                device=trend.device,
            )

            for i in range(self.value_channels):
                seasonal_output[:, i, :] = self.linear_seasonal[i](seasonal[:, i, :])
                trend_output[:, i, :] = self.linear_trend[i](trend[:, i, :])
        else:
            seasonal_output = self.linear_seasonal(seasonal)
            trend_output = self.linear_trend(trend)

        output = seasonal_output + trend_output

        # output shape: (batch, 1, pred_len)
        output = output.squeeze(1)

        return output
