import pytest
import torch

from mdarepro.checkpoints import load_checkpoint


@pytest.mark.network
@pytest.mark.parametrize("size", ["14m", "31m", "70m", "160m"])
def test_patched_library_matches_hugging_face_on_a_public_checkpoint(size):
    from transformers import GPTNeoXForCausalLM

    tokens = torch.randint(1, 50000, (2, 24), generator=torch.Generator().manual_seed(0))
    reference = GPTNeoXForCausalLM.from_pretrained(f"EleutherAI/pythia-{size}", revision="step2000")

    model = load_checkpoint(f"pythia-{size}", 2000, "cpu")

    with torch.no_grad():
        ours = model(tokens, prepend_bos=False).log_softmax(-1)
        theirs = reference(tokens).logits.log_softmax(-1)
    assert torch.allclose(ours, theirs, atol=1e-3)
