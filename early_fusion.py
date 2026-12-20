"""Early Fusion for SAES, adapted from the project encoder and paper §6."""
import torch
from torch import nn

GAZE = ("feat_horizontal_consistency", "feat_backtrack_ratio", "feat_gaze_dispersion",
        "feat_saccade_velocity_mean", "feat_fixation_duration_mean",
        "feat_iris_movement", "feat_revisit_rate", "gaze_x", "gaze_y")
SCREEN = ("screen_x_px", "screen_y_px", "feat_section_score_mean",
          "feat_top_seg_score_mean", "feat_section_consistency")
TASKS = ("paper", "lecture", "coding")
WEIGHTS = {"paper": (0.50, 0.30, 0.20), "lecture": (0.40, 0.35, 0.25),
           "coding": (0.45, 0.25, 0.30)}


def task_signal(task, *, x=None, video_mask=None, mouse_xy=None, seconds=None):
    """One scalar per window. Use evenly spaced samples for video_mask."""
    if task == "paper":
        dx = x.diff(dim=-1)
        return ((dx > 0).float().sum(-1) - (dx < 0).float().sum(-1)) / x.size(-1)
    if task == "lecture":
        return video_mask.float().mean(-1)
    if task == "coding":
        dt = seconds.diff(dim=-1)
        if (dt <= 0).any():
            raise ValueError("Expected strictly increasing timestamps")
        distance = mouse_xy.diff(dim=-2).norm(dim=-1)
        return (distance / dt).sum(-1) / mouse_xy.size(-2)
    raise ValueError(task)


def saes(task, dispersion_norm, signal, backtrack_norm, center=None):
    """Equation 1. Supply a training-set center for unseen samples."""
    a, b, c = WEIGHTS[task]
    raw = a * (1 - dispersion_norm) + b * signal + c * (1 - backtrack_norm)
    if center is None:
        center = torch.quantile(raw, 0.5)
    return torch.sigmoid(raw - center)


def windows(sequence, size=50, stride=25):
    """Slice one session only. Never join participants across a window."""
    return sequence.unfold(0, size, stride).transpose(1, 2)


def leave_one_out(sessions):
    """Pass one session per participant as in the seven-fold experiment."""
    for index, held_out in enumerate(sessions):
        yield sessions[:index] + sessions[index + 1:], held_out


class StreamBiLSTM(nn.Module):
  # 단일 스트림 BiLSTM 인코더
  def __init__(self, input_dim, hidden_dim, num_layers, dropout):
    super().__init__()
    self.bilstm = nn.LSTM(
        input_size=input_dim,
        hidden_size=hidden_dim,
        num_layers=num_layers,
        batch_first=True,
        dropout=dropout if num_layers > 1 else 0.0,
        bidirectional=True
    )
    self.out_dim = hidden_dim * 2  # bidirectional

  def forward(self, x):
    # x: (B, T, F)
    out, _ = self.bilstm(x)
    return out[:, -1, :]  # (B, hidden * 2) - last timestep's output, concatenated bidirectional


class EarlyFusionBiLSTM(nn.Module):
    def __init__(self, use_screen=True):
        super().__init__()
        self.use_screen = use_screen
        dim = len(GAZE) + len(TASKS) + (len(SCREEN) if use_screen else 0)
        self.fusion_bilstm = StreamBiLSTM(dim, 128, 2, 0.3)
        self.head = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 1), nn.Sigmoid()
        )

    def forward(self, gaze, screen, scenario):
        streams = (gaze, screen, scenario) if self.use_screen else (gaze, scenario)
        combined_input = torch.cat(streams, dim=2)
        return self.head(self.fusion_bilstm(combined_input)).squeeze(-1)


def scale_by_task(train_y, train_task, y, task):
    """Fit bounds on training labels only. Do not clip held-out values."""
    scaled = torch.empty_like(y)
    for code in task.unique():
        ref = train_y[train_task == code]
        if not ref.numel():
            raise ValueError("Missing scenario in training fold")
        low, high = ref.amin(), ref.amax()
        if high == low:
            raise ValueError("Constant training labels for scenario")
        mask = task == code
        scaled[mask] = (y[mask] - low) / (high - low)
    return scaled
