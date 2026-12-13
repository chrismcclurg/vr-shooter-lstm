"""PyTorch ports of the Chapter 4 networks and autoencoders (originally Keras).

Port details that matter for equivalence with the published weights:
  * LSTM gate order (input, forget, cell, output) is the same in both libraries; Keras has one
    bias vector, stored here in `bias_ih` with `bias_hh` zero.
  * Keras LSTM dropout masks are drawn once per sequence and shared across time steps, and the
    recurrent mask is applied to the previous hidden state. `SharedMaskLSTM` reproduces both.
  * Keras adds L1/L2 weight penalties to the loss; `penalty()` does the same.
  * BatchNorm: Keras momentum 0.6 / epsilon 1e-3  <->  PyTorch momentum 0.4 / eps 1e-3.
  * Keras "same" padding is asymmetric for stride 2; `SameConv` reproduces it.
"""
import torch
import torch.nn.functional as F
from torch import nn

L1_DENSE = 1e-6


class SharedMaskLSTM(nn.Module):
    def __init__(self, inputs, hidden, l2=0.0, dropout=0.0, recurrent_dropout=0.0):
        super().__init__()
        self.hidden, self.l2 = hidden, l2
        self.dropout, self.recurrent_dropout = dropout, recurrent_dropout
        self.cell = nn.LSTM(inputs, hidden, batch_first=True)
        nn.init.zeros_(self.cell.bias_hh_l0)

    def forward(self, x, state=None, force_manual=False):
        """x (B, T, F) -> (sequence (B, T, H), (h, c))"""
        manual = force_manual or (self.training and (self.dropout or self.recurrent_dropout))
        if not manual:
            hc = None if state is None else (state[0][None].contiguous(), state[1][None].contiguous())
            seq, (h, c) = self.cell(x, hc)
            return seq, (h[0], c[0])
        batch, steps, features = x.shape
        if self.dropout and self.training:
            x = x * F.dropout(x.new_ones(batch, 1, features), self.dropout)
        h, c = state if state is not None else (x.new_zeros(batch, self.hidden),) * 2
        mask = F.dropout(x.new_ones(batch, self.hidden), self.recurrent_dropout) \
            if self.recurrent_dropout and self.training else None
        w_ih, w_hh = self.cell.weight_ih_l0, self.cell.weight_hh_l0
        inputs = x @ w_ih.T + self.cell.bias_ih_l0 + self.cell.bias_hh_l0
        out = []
        for t in range(steps):
            gates = inputs[:, t] + (h if mask is None else h * mask) @ w_hh.T
            i, f, g, o = gates.chunk(4, 1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            out.append(h)
        return torch.stack(out, 1), (h, c)

    def penalty(self):
        p = self.cell
        return self.l2 * ((p.weight_ih_l0 ** 2).sum() + (p.weight_hh_l0 ** 2).sum()
                          + ((p.bias_ih_l0 + p.bias_hh_l0) ** 2).sum()) if self.l2 else 0.0


class L1Linear(nn.Linear):
    def __init__(self, inputs, outputs, l1=L1_DENSE):
        super().__init__(inputs, outputs)
        self.l1 = l1

    def penalty(self):
        return self.l1 * (self.weight.abs().sum() + self.bias.abs().sum()) if self.l1 else 0.0


def batch_norm(features):
    return nn.BatchNorm1d(features, eps=1e-3, momentum=0.4)


class Head(nn.Module):
    """Dense refinement stack: 512 (ReLU) -> 256 -> 2, applied at every time step."""

    def __init__(self, inputs=512, l1_output=False):
        super().__init__()
        self.fc1, self.fc2 = L1Linear(inputs, 512), L1Linear(512, 256)
        self.out = L1Linear(256, 2) if l1_output else nn.Linear(256, 2)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        x = self.drop(F.relu(self.fc1(x)))
        return self.out(self.drop(self.fc2(x)))


class Model(nn.Module):
    """Shared helpers. Subclasses set `self.horizon`."""

    def penalty(self):
        return sum(m.penalty() for m in self.modules() if hasattr(m, "penalty") and m is not self)

    def repeat(self, state):
        return state[:, None, :].expand(-1, self.horizon, -1)


class BA(Model):
    """Velocity only. Encoder 32 -> decoder 512 -> dense stack."""

    def __init__(self, horizon, hp):
        super().__init__()
        self.horizon = horizon
        self.encoder = SharedMaskLSTM(2, 32, hp["l2"])
        self.drop = nn.Dropout(hp["enc_dropout"])
        self.decoder = SharedMaskLSTM(32, 512, hp["l2"], hp["dec_dropout"], 0.2)
        self.head = Head()

    def forward(self, velocity):
        h = self.drop(self.encoder(velocity)[1][0])
        return self.head(self.decoder(self.repeat(h))[0])


class DD(Model):
    """Velocity, encoded wall map (64) and 72-sector pedestrian grid."""

    def __init__(self, horizon, hp):
        super().__init__()
        self.horizon = horizon
        l2, drop = hp["l2"], hp["enc_dropout"]
        self.pg_fc = L1Linear(72, 128)
        self.ve = SharedMaskLSTM(2, 32, l2)
        self.og = SharedMaskLSTM(64, 256, l2)
        self.pg = SharedMaskLSTM(128, 128, l2)
        self.drop, self.bn, self.ctx_drop = nn.Dropout(drop), batch_norm(416), nn.Dropout(0.3)
        self.decoder = SharedMaskLSTM(416, 512, l2, hp["dec_dropout"], 0.2)
        self.head = Head()

    def forward(self, velocity, occupancy, pedestrians):
        parts = [self.ve(velocity)[1][0], self.og(occupancy)[1][0],
                 self.pg(self.pg_fc(pedestrians))[1][0]]
        ctx = self.ctx_drop(self.bn(torch.cat([self.drop(p) for p in parts], 1)))
        return self.head(self.decoder(self.repeat(ctx))[0])


class RO(Model):
    """Six encoders (velocity, walls, four polar grids) with 64 units each."""

    def __init__(self, horizon, hp):
        super().__init__()
        self.horizon = horizon
        l2 = hp["l2"]
        self.encoders = nn.ModuleList(
            [SharedMaskLSTM(n, 64, l2, hp["enc_dropout"]) for n in (2, 441, 400, 400, 400, 400)])
        self.bn_h, self.bn_c = batch_norm(384), batch_norm(384)
        self.proj_h, self.proj_c = L1Linear(384, 256), L1Linear(384, 256)
        self.decoder = SharedMaskLSTM(256, 256, l2, hp["dec_dropout"])
        self.out = L1Linear(256, 2)

    def forward(self, *streams):
        states = [e(x)[1] for e, x in zip(self.encoders, streams)]
        h = torch.tanh(self.proj_h(self.bn_h(torch.cat([s[0] for s in states], 1))))
        c = torch.tanh(self.proj_c(self.bn_c(torch.cat([s[1] for s in states], 1))))
        return self.out(self.decoder(self.repeat(h), (h, c))[0])


class ST(Model):
    """Velocity (64) and encoded six-channel map (256)."""

    def __init__(self, horizon, hp):
        super().__init__()
        self.horizon = horizon
        l2 = hp["l2"]
        self.ve, self.lat = SharedMaskLSTM(2, 64, l2), SharedMaskLSTM(256, 256, l2)
        self.drop, self.bn, self.ctx_drop = nn.Dropout(hp["enc_dropout"]), batch_norm(320), nn.Dropout(0.3)
        self.decoder = SharedMaskLSTM(320, 512, 0.0, hp["dec_dropout"], 0.2)   # no L2 on this decoder
        self.head = Head()

    def forward(self, velocity, latent):
        parts = [self.ve(velocity)[1][0], self.lat(latent)[1][0]]
        ctx = self.ctx_drop(self.bn(torch.cat([self.drop(p) for p in parts], 1)))
        return self.head(self.decoder(self.repeat(ctx))[0])


BUILDERS = {"ba": BA, "dd": DD, "ro": RO, "st": ST}


def build(name, horizon, hp):
    return BUILDERS[name](horizon, hp)


# ---------------------------------------------------------------- autoencoders

def _same_padding(size, kernel, stride):
    out = -(-size // stride)
    total = max((out - 1) * stride + kernel - size, 0)
    return total // 2, total - total // 2


class SameConv(nn.Module):
    """Conv2d with TensorFlow-style 'same' padding (extra padding goes after)."""

    def __init__(self, inputs, outputs, kernel, stride=1, l2=1e-4):
        super().__init__()
        self.conv, self.kernel, self.stride, self.l2 = nn.Conv2d(inputs, outputs, kernel, stride), kernel, stride, l2

    def forward(self, x):
        top, bottom = _same_padding(x.shape[2], self.kernel, self.stride)
        left, right = _same_padding(x.shape[3], self.kernel, self.stride)
        return self.conv(F.pad(x, (left, right, top, bottom)))

    def penalty(self):
        return self.l2 * (self.conv.weight ** 2).sum()


class DenseL2(nn.Linear):
    def __init__(self, inputs, outputs, l2=1e-4):
        super().__init__(inputs, outputs)
        self.l2 = l2

    def penalty(self):
        return self.l2 * (self.weight ** 2).sum()


class Encoder(nn.Module):
    """(B, 60, 60, C) grids (channels last, as stored) -> (B, latent)."""

    def __init__(self, channels, latent):
        super().__init__()
        self.conv1, self.conv2 = SameConv(channels, 64, 5, 2), SameConv(64, 32, 3, 2)
        self.conv3, self.latent = SameConv(32, 8, 3), DenseL2(15 * 15 * 8, latent)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        x = F.relu(self.conv3(F.relu(self.conv2(F.relu(self.conv1(x))))))
        return F.relu(self.latent(x.permute(0, 2, 3, 1).flatten(1)))   # Keras flattens NHWC


class Autoencoder(nn.Module):
    def __init__(self, channels, latent):
        super().__init__()
        self.encoder = Encoder(channels, latent)
        self.dense = DenseL2(latent, 15 * 15 * 8)
        self.conv1, self.conv2 = SameConv(8, 32, 3), SameConv(32, 64, 5)
        self.out = SameConv(64, channels, 1)

    def forward(self, x):
        h = F.relu(self.dense(self.encoder(x)))
        h = h.view(-1, 15, 15, 8).permute(0, 3, 1, 2)
        h = F.relu(self.conv1(F.interpolate(h, scale_factor=2)))
        h = F.relu(self.conv2(F.interpolate(h, scale_factor=2)))
        return torch.sigmoid(self.out(h)).permute(0, 2, 3, 1)

    def penalty(self):
        return sum(m.penalty() for m in self.modules() if hasattr(m, "penalty") and m is not self)


def stack_loss(pred, target):
    """ST autoencoder: cross-entropy on walls and access, squared error on distance channels.
    Argument order follows PyTorch (prediction first), as for every other loss here."""
    binary = sum(F.binary_cross_entropy(pred[..., c], target[..., c]) for c in (0, 1))
    distance = sum(F.mse_loss(pred[..., c], target[..., c]) for c in (2, 3, 4, 5))
    return 0.3 / 2 * binary + 0.7 / 4 * distance
