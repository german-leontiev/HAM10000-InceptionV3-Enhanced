from importlib.util import find_spec

import pytest

torch_available = find_spec("torch") is not None
torchvision_available = find_spec("torchvision") is not None


@pytest.mark.skipif(not (torch_available and torchvision_available), reason="model extra absent")
def test_model_shape_and_auxiliary_filter():
    import torch

    from ham10000_inception.model import build_model, filter_legacy_auxiliary_state_dict

    model = build_model()
    model.eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 299, 299))
    assert output.shape == (1, 7)
    state = {"Mixed_7c.example": torch.zeros(1), "AuxLogits.fc.weight": torch.zeros(1)}
    assert set(filter_legacy_auxiliary_state_dict(state)) == {"Mixed_7c.example"}
