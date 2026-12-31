"""The neural network: three small convolutions and one output (4849 numbers in total)."""
import torch
from torch import nn


class WingbeatNet(nn.Module):
    def __init__(self):
        super().__init__()

        def block(inputs, outputs):       # each block halves the picture in time and in pitch
            return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride=2, padding=1),
                                 nn.BatchNorm2d(outputs), nn.ReLU())

        self.blocks = nn.Sequential(block(1, 8), block(8, 16), block(16, 24))
        self.dropout = nn.Dropout(0.2)
        self.output = nn.Linear(24 * 5, 1)

    def forward(self, x):                             # x: (batch, 32 frames, 40 bands)
        x = self.blocks(x.unsqueeze(1))               # (batch, 24, 4 frames, 5 bands)
        x = x.mean(dim=2)                             # average over time, keep the pitch
        return self.output(self.dropout(x.flatten(1))).squeeze(1)      # > 0 means mosquito


def plain_layers(model):
    """[(weights, bias)] as numpy arrays, with batch norm folded into the convolutions."""
    layers = []
    for conv, norm, _ in model.blocks:
        gain = norm.weight / torch.sqrt(norm.running_var + norm.eps)
        weights = conv.weight * gain[:, None, None, None]
        bias = (conv.bias - norm.running_mean) * gain + norm.bias
        layers.append((weights.detach().numpy(), bias.detach().numpy()))
    layers.append((model.output.weight.detach().numpy(), model.output.bias.detach().numpy()))
    return layers
