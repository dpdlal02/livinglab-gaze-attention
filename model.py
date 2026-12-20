"""Two-stream model for gaze and screen segment features."""

import torch
from torch import nn


class StreamBiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True
        )
        self.out_dim = hidden_dim * 2

    def forward(self, x):
        out, _ = self.lstm(x)
        return out


class CrossAttentionFusionNet(nn.Module):
    def __init__(
        self,
        gaze_input_dim,
        maui_input_dim,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        dropout=0.2,
        num_outputs=3
    ):
        super().__init__()

        self.gaze_encoder = StreamBiLSTM(
            input_dim=gaze_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )
        self.maui_encoder = StreamBiLSTM(
            input_dim=maui_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )

        enc_dim = hidden_dim * 2

        # Pre-LN 구조: norm → attn → dropout → residual
        self.norm_g1 = nn.LayerNorm(enc_dim)
        self.norm_m1 = nn.LayerNorm(enc_dim)
        self.norm_g2 = nn.LayerNorm(enc_dim)
        self.norm_m2 = nn.LayerNorm(enc_dim)

        self.gaze_self_attn = nn.MultiheadAttention(
            embed_dim=enc_dim, num_heads=num_heads, batch_first=True, dropout=dropout
        )
        self.maui_self_attn = nn.MultiheadAttention(
            embed_dim=enc_dim, num_heads=num_heads, batch_first=True, dropout=dropout
        )
        self.cross_attn_g2m = nn.MultiheadAttention(
            embed_dim=enc_dim, num_heads=num_heads, batch_first=True, dropout=dropout
        )
        self.cross_attn_m2g = nn.MultiheadAttention(
            embed_dim=enc_dim, num_heads=num_heads, batch_first=True, dropout=dropout
        )

        # Attn 출력 이후 dropout (attention weight dropout과 별개)
        self.attn_drop = nn.Dropout(dropout)

        self.head = nn.Sequential(
            nn.Linear(enc_dim * 2, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_outputs),
            nn.Sigmoid()
        )

    def forward(self, gaze, maui, return_attn=False, per_head_attn=False):
        """
        Parameters
        ----------
        return_attn    : True이면 attention weight dict도 반환
        per_head_attn  : True이면 head별 weight 반환 (average_attn_weights=False),
                         False이면 head 평균 반환
        """
        h_g = self.gaze_encoder(gaze)
        h_m = self.maui_encoder(maui)

        # Pre-LN Self-Attention
        g_self, g_self_w = self.gaze_self_attn(
            self.norm_g1(h_g), self.norm_g1(h_g), self.norm_g1(h_g),
            need_weights=return_attn,
            average_attn_weights=(not per_head_attn)
        )
        m_self, m_self_w = self.maui_self_attn(
            self.norm_m1(h_m), self.norm_m1(h_m), self.norm_m1(h_m),
            need_weights=return_attn,
            average_attn_weights=(not per_head_attn)
        )
        h_g = h_g + self.attn_drop(g_self)
        h_m = h_m + self.attn_drop(m_self)

        # Pre-LN Cross-Attention
        g_cross, g2m_w = self.cross_attn_g2m(
            self.norm_g2(h_g), self.norm_m2(h_m), self.norm_m2(h_m),
            need_weights=return_attn,
            average_attn_weights=(not per_head_attn)
        )
        m_cross, m2g_w = self.cross_attn_m2g(
            self.norm_m2(h_m), self.norm_g2(h_g), self.norm_g2(h_g),
            need_weights=return_attn,
            average_attn_weights=(not per_head_attn)
        )
        h_g = h_g + self.attn_drop(g_cross)
        h_m = h_m + self.attn_drop(m_cross)

        g_pool = h_g.mean(dim=1)
        m_pool = h_m.mean(dim=1)

        fused = torch.cat([g_pool, m_pool], dim=-1)
        out = self.head(fused)

        if return_attn:
            return out, {
                "g_self": g_self_w,
                "m_self": m_self_w,
                "g2m":    g2m_w,
                "m2g":    m2g_w
            }
        return out


