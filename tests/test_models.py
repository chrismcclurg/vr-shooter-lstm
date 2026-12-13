"""Model tests that need no data or weights."""
import torch

from models import BUILDERS, Autoencoder, Encoder, SharedMaskLSTM, build, stack_loss
from settings import CFG

SHAPES = {"ba": [2], "dd": [2, 64, 72], "ro": [2, 441, 400, 400, 400, 400], "st": [2, 256]}


def test_manual_lstm_loop_matches_cudnn_path():
    torch.manual_seed(0)
    lstm = SharedMaskLSTM(5, 7).eval()
    x = torch.randn(3, 11, 5)
    fast, (h1, c1) = lstm(x)
    slow, (h2, c2) = lstm(x, force_manual=True)
    assert torch.allclose(fast, slow, atol=1e-6) and torch.allclose(c1, c2, atol=1e-6)


def test_every_model_runs_and_has_a_penalty():
    for name, dims in SHAPES.items():
        net = build(name, 10, CFG["models"][name]).train()
        out = net(*[torch.randn(4, 10, d) for d in dims])
        assert out.shape == (4, 10, 2), name
        assert float(net.penalty()) > 0, name
        out.mean().backward()


def test_dropout_makes_training_stochastic_and_eval_deterministic():
    net = build("ba", 10, CFG["models"]["ba"])
    x = torch.randn(4, 10, 2)
    net.train()
    assert not torch.allclose(net(x), net(x))
    net.eval()
    assert torch.allclose(net(x), net(x))


def test_autoencoder_shapes_and_same_padding():
    for channels, latent in ((1, 64), (6, 256)):
        ae = Autoencoder(channels, latent)
        x = torch.rand(2, 60, 60, channels)
        assert ae.encoder(x).shape == (2, latent)
        assert ae(x).shape == x.shape


def test_stack_loss_prefers_the_right_answer_and_training_reduces_it():
    torch.manual_seed(0)
    target = (torch.rand(8, 60, 60, 6) > 0.5).float()
    good, bad = target * 0.9 + 0.05, (1 - target) * 0.9 + 0.05
    assert stack_loss(good, target) < stack_loss(bad, target)
    ae = Autoencoder(6, 256)
    optimizer = torch.optim.Adam(ae.parameters(), 1e-3)
    first = None
    for _ in range(15):
        loss = stack_loss(ae(target), target) + ae.penalty()
        first = float(loss) if first is None else first
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss)
    assert float(loss) < first
    assert isinstance(Encoder(1, 64), torch.nn.Module) and set(BUILDERS) == set(SHAPES)
