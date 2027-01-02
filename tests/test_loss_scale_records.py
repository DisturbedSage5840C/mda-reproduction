import torch

from mdarepro.training import train_step


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(8, 4)
        self.head = torch.nn.Linear(4, 8)

    def forward(self, input_ids, use_cache=False):
        return type("Out", (), {"logits": self.head(self.embed(input_ids))})


def _step(scaled_records):
    torch.manual_seed(0)
    model = _Tiny()
    seen = []
    model.head.weight.register_hook(lambda g: seen.append(g.norm().item()))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batch = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 1, 2], [3, 4, 5]])
    train_step(model, optimizer, batch, lr=0.1, loss_scale=8.0, clip_norm=1e9,
               micro_batch_size=1, scaled_loss_records=scaled_records)
    return sum(seen), model.head.weight.detach()


def test_backward_is_scaled_as_a_mean_over_the_official_device_batch():
    whole_batch, _ = _step(4)
    half_batch, _ = _step(2)

    assert half_batch / whole_batch == torch.tensor(2.0).item()


def test_the_update_does_not_depend_on_how_the_loss_is_scaled():
    _, whole_batch = _step(4)
    _, half_batch = _step(2)

    assert torch.allclose(whole_batch, half_batch)
