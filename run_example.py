"""Synthetic smoke test. No files, network access or trained weights required."""
import torch
from early_fusion import scale_by_task, EarlyFusionBiLSTM, leave_one_out, saes, task_signal, windows


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    for train, test in leave_one_out(list(range(7))):
        assert test not in train and len(train) == 6

    # Three synthetic tasks with two overlapping windows each.
    gaze = windows(torch.randn(75, 9)).repeat(3, 1, 1)
    screen = windows(torch.randn(75, 5)).repeat(3, 1, 1)
    scenario = torch.eye(3).repeat_interleave(2, dim=0)[:, None].expand(-1, 50, -1)
    signals = {
        "paper": task_signal("paper", x=gaze[:2, :, 7]),
        "lecture": task_signal("lecture", video_mask=torch.rand(2, 50) > 0.3),
        "coding": task_signal("coding", mouse_xy=torch.rand(2, 50, 2),
                              seconds=torch.arange(50.0)),
    }
    targets = torch.cat([saes(task, torch.rand(2), signal, torch.rand(2))
                         for task, signal in signals.items()])
    codes = scenario[:, 0].argmax(-1)
    targets = scale_by_task(targets, codes, targets, codes)
    assert torch.allclose(targets.reshape(3, 2).sum(1), torch.ones(3))
    for use_screen in (True, False):
        model = EarlyFusionBiLSTM(use_screen)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scores = model(gaze, screen, scenario)
        assert scores.shape == targets.shape == (6,)
        assert ((scores >= 0) & (scores <= 1)).all()
        loss = torch.nn.functional.mse_loss(scores, targets)
        assert torch.isfinite(loss)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print("Synthetic training step passed, screen features =", use_screen)


if __name__ == "__main__":
    main()
