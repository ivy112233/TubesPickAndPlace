"""Check the opt-in ACT decoder readout using the same upstream code as training."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
torch = pytest.importorskip("torch")
pytest.importorskip("h5py")
from train_placement import ACT, build_policy


def test_invalid_readout_fails_before_build():
    with pytest.raises(ValueError, match="decoder readout"):
        build_policy("act", dict(ACT, decoder_readout="unknown"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ACT builder uses CUDA")
def test_decoder_output_and_loss_path():
    pytest.importorskip("policy")
    torch.manual_seed(42)
    images = torch.rand(2, 2, 3, 120, 160, device="cuda")
    q = torch.randn(2, 7, device="cuda")
    target = torch.randn(2, 50, 7, device="cuda")
    pad = torch.zeros(2, 50, device="cuda", dtype=torch.bool)
    for last in (False, True):
        torch.manual_seed(42)
        config = dict(ACT, decoder_readout="last") if last else ACT
        model = build_policy("act", config).cuda().eval()
        decoder = model.model.transformer.decoder
        assert len(decoder.layers) == 7 and decoder.return_intermediate is not last
        # Compare to explicitly selecting from the complete intermediate stack.
        with torch.no_grad():
            actual = model(q, images)
            decoder.return_intermediate = True
            hook = decoder.register_forward_hook(lambda _, args, out: out[-1:] if last else out[:1])
            try:
                expected = model(q, images)
            finally:
                hook.remove()
                decoder.return_intermediate = not last
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        model.train()
        model(q, images, target, pad)["loss"].backward()
        for idx, layer in enumerate(decoder.layers):
            norm = sum(p.grad.square().sum() for p in layer.parameters() if p.grad is not None).sqrt()
            assert torch.isfinite(norm) and (norm.item() > 0) == (last or idx == 0)
