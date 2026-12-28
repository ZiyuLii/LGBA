from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LCMTFusion(nn.Module):
    def __init__(
        self,
        awd_dim: int = 400,
        dmpnn_dim: int = 128,
        hidden_dim: int = 256,
        K: int = 4,
        L: int = 2,
        heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.K = int(K)
        self.H = int(hidden_dim)
        self.gen_awd = nn.Sequential(
            nn.Linear(awd_dim, self.K * self.H), nn.GELU(), nn.Dropout(dropout)
        )
        self.gen_dmpnn = nn.Sequential(
            nn.Linear(dmpnn_dim, self.K * self.H), nn.GELU(), nn.Dropout(dropout)
        )
        self.blocks = nn.ModuleList(
            [
                _CoAttnBlock(self.H, heads=heads, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(L)
            ]
        )
        self.q_awd = nn.Parameter(torch.randn(1, 1, self.H))
        self.q_dmpnn = nn.Parameter(torch.randn(1, 1, self.H))
        nn.init.trunc_normal_(self.q_awd, std=0.02)
        nn.init.trunc_normal_(self.q_dmpnn, std=0.02)
        self.norm_pool = nn.LayerNorm(self.H)
        self.readout = nn.Sequential(
            nn.Linear(self.H * 3, self.H),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.H, self.H),
        )

    def _attn_pool(self, tokens: torch.Tensor, q_param: torch.Tensor) -> torch.Tensor:
        B = tokens.size(0)
        q = q_param.expand(B, -1, -1)
        attn = q @ tokens.transpose(1, 2) / self.H**0.5
        w = attn.softmax(dim=-1)
        pooled = w @ tokens
        return pooled.squeeze(1)

    def forward(self, awd_vec: torch.Tensor, dmpnn_vec: torch.Tensor) -> torch.Tensor:
        assert awd_vec.dim() == 2 and dmpnn_vec.dim() == 2, "Expect 2D tensors [B, D]."
        B = awd_vec.size(0)
        T_awd = self.gen_awd(awd_vec).view(B, self.K, self.H).contiguous()
        T_dmpnn = self.gen_dmpnn(dmpnn_vec).view(B, self.K, self.H).contiguous()
        for blk in self.blocks:
            T_awd, T_dmpnn = blk(T_awd, T_dmpnn)
        p_awd = self._attn_pool(self.norm_pool(T_awd), self.q_awd)
        p_dmpnn = self._attn_pool(self.norm_pool(T_dmpnn), self.q_dmpnn)
        hadamard = p_awd * p_dmpnn
        fused = torch.cat([p_awd, p_dmpnn, hadamard], dim=-1)
        fused = self.readout(fused)
        return fused


class _CoAttnBlock(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        H = hidden_dim
        I = int(mlp_ratio * H)
        self.ln_a1 = nn.LayerNorm(H)
        self.ln_b1 = nn.LayerNorm(H)
        self.cross_ab = nn.MultiheadAttention(
            H, heads, dropout=dropout, batch_first=True
        )
        self.cross_ba = nn.MultiheadAttention(
            H, heads, dropout=dropout, batch_first=True
        )
        self.ln_a2 = nn.LayerNorm(H)
        self.ln_b2 = nn.LayerNorm(H)
        self.ffn_a = nn.Sequential(
            nn.Linear(H, I), nn.GELU(), nn.Dropout(dropout), nn.Linear(I, H)
        )
        self.ffn_b = nn.Sequential(
            nn.Linear(H, I), nn.GELU(), nn.Dropout(dropout), nn.Linear(I, H)
        )
        self.film_a = nn.Linear(H, 2 * H)
        self.film_b = nn.Linear(H, 2 * H)
        self.gate_mlp = nn.Sequential(
            nn.Linear(4 * H, H),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(H, H),
            nn.Sigmoid(),
        )

    def forward(
        self, Ta: torch.Tensor, Tb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Qa = self.ln_a1(Ta)
        Qb = self.ln_b1(Tb)
        a2, _ = self.cross_ab(Qa, Qb, Qb)
        b2, _ = self.cross_ba(Qb, Qa, Qa)
        Ta = Ta + a2
        Tb = Tb + b2
        Ta = Ta + self.ffn_a(self.ln_a2(Ta))
        Tb = Tb + self.ffn_b(self.ln_b2(Tb))
        ma = Ta.mean(dim=1)
        mb = Tb.mean(dim=1)
        ga, ba = self.film_a(mb).chunk(2, dim=-1)
        gb, bb = self.film_b(ma).chunk(2, dim=-1)
        Ta = Ta * ga.tanh().unsqueeze(1) + ba.unsqueeze(1)
        Tb = Tb * gb.tanh().unsqueeze(1) + bb.unsqueeze(1)
        had = ma * mb
        diff = (ma - mb).abs()
        g = self.gate_mlp(torch.cat([ma, mb, had, diff], dim=-1)).unsqueeze(1)
        Ta = Ta * (0.9 + 0.1 * g)
        Tb = Tb * (0.9 + 0.1 * g)
        return (Ta, Tb)


CrossModalAttentionFusion = LCMTFusion
