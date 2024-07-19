"""Simple English notes for `production_rl_framework/tests/test_networks.py`."""
import torch

from prl.networks.encoders import CNNEncoder, MLP, RecurrentEncoder, ResNetEncoder, TransformerEncoder
from prl.networks.heads import ActorCritic, QNetwork


def test_network_shapes() -> None:
    assert MLP(4, 2, [8])(torch.zeros(3, 4)).shape == (3, 2)
    assert QNetwork(4, 3, [16, 16], dueling=True)(torch.zeros(5, 4)).shape == (5, 3)
    ac = ActorCritic(4, 2, [16], continuous=False)
    assert ac.value(torch.zeros(5, 4)).shape == (5,)
    assert CNNEncoder(3, 32)(torch.zeros(2, 3, 64, 64)).shape == (2, 32)
    assert ResNetEncoder(3, 32)(torch.zeros(2, 3, 32, 32)).shape == (2, 32)
    assert TransformerEncoder(6, 16)(torch.zeros(2, 4, 6)).shape == (2, 16)
    assert RecurrentEncoder(6, 16, "gru")(torch.zeros(2, 4, 6)).shape == (2, 16)
