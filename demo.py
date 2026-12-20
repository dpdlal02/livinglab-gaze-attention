"""Check the model interface with synthetic sequences only."""
import torch

from model import CrossAttentionFusionNet


def main():
    torch.manual_seed(42)
    model = CrossAttentionFusionNet(gaze_input_dim=6, maui_input_dim=4).eval()
    gaze = torch.randn(2, 32, 6)
    maui = torch.randn(2, 32, 4)
    with torch.no_grad():
        scores, weights = model(gaze, maui, return_attn=True, per_head_attn=True)
        torch.testing.assert_close(scores, model(gaze, maui), atol=1e-6, rtol=1e-5)
    assert scores.shape == (2, 3)
    assert ((scores >= 0) & (scores <= 1)).all()
    assert set(weights) == {"g_self", "m_self", "g2m", "m2g"}
    for name, matrix in weights.items():
        assert matrix.shape == (2, 4, 32, 32)
        torch.testing.assert_close(matrix.sum(-1), torch.ones_like(matrix[..., 0]))
        print(name, tuple(matrix.shape))
    print("Synthetic test passed. Output shape", tuple(scores.shape))


if __name__ == "__main__":
    main()
