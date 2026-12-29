from typing import Tuple, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from .awd_lstm_encoder import BiLSTMEncoder
from .dmpnn_wrapper_encoder import DMPNNWrapperEncoder
from .cross_modal_fusion import CrossModalAttentionFusion


class SqueezeExcite(nn.Module):
    def __init__(self, dim: int, ratio: int = 4):
        super().__init__()
        hidden = max(8, dim // ratio)
        self.fc = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x)
        return x * w


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        keep = 1.0 - self.p
        mask = torch.empty(
            (x.size(0),) + (1,) * (x.dim() - 1), device=x.device
        ).bernoulli_(keep)
        return x * mask / keep


class DeepRegressionHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int = 512,
        depth: int = 3,
        dropout: float = 0.2,
        use_uncertainty: bool = False,
        use_quantile: bool = False,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        droppath: float = 0.0,
        use_se: bool = True,
    ):
        super().__init__()
        assert not (use_uncertainty and use_quantile), (
            "use_uncertainty and use_quantile are mutually exclusive."
        )
        self.use_uncertainty = use_uncertainty
        self.use_quantile = use_quantile
        self.quantiles = tuple(quantiles)
        self.norm_in = nn.LayerNorm(in_dim)
        self.blocks = nn.ModuleList()
        self.res_proj = nn.Linear(in_dim, hidden) if in_dim != hidden else nn.Identity()
        for _ in range(depth):
            self.blocks.append(
                nn.Sequential(
                    nn.Linear(hidden if _ > 0 else in_dim, hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.LayerNorm(hidden),
                )
            )
        self.se = SqueezeExcite(hidden) if use_se else nn.Identity()
        self.droppath = DropPath(droppath) if droppath > 0 else nn.Identity()
        if use_uncertainty:
            self.out_mu = nn.Linear(hidden, 1)
            self.out_logvar = nn.Linear(hidden, 1)
        elif use_quantile:
            self.out_q = nn.Linear(hidden, len(self.quantiles))
        else:
            self.out = nn.Linear(hidden, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.2)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        z0 = self.norm_in(x)
        z = z0
        for i, blk in enumerate(self.blocks):
            h = blk(z if i > 0 else z0)
            if i == 0:
                z = self.droppath(h + self.res_proj(z0))
            else:
                z = self.droppath(h + z)
        z = self.se(z)
        if self.use_uncertainty:
            mu = self.out_mu(z).squeeze(-1)
            logvar = self.out_logvar(z).clamp_(-10, 5).squeeze(-1)
            return (mu, logvar)
        elif self.use_quantile:
            q = self.out_q(z)
            return q
        else:
            y = self.out(z).squeeze(-1)
            return y


class DeepClassificationHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int = 512,
        depth: int = 3,
        dropout: float = 0.2,
        num_classes: int = 1,
        droppath: float = 0.0,
        use_se: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.norm_in = nn.LayerNorm(in_dim)
        self.blocks = nn.ModuleList()
        self.res_proj = nn.Linear(in_dim, hidden) if in_dim != hidden else nn.Identity()
        for _ in range(depth):
            self.blocks.append(
                nn.Sequential(
                    nn.Linear(hidden if _ > 0 else in_dim, hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.LayerNorm(hidden),
                )
            )
        self.se = SqueezeExcite(hidden) if use_se else nn.Identity()
        self.droppath = DropPath(droppath) if droppath > 0 else nn.Identity()
        self.out = nn.Linear(hidden, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.2)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z0 = self.norm_in(x)
        z = z0
        for i, blk in enumerate(self.blocks):
            h = blk(z if i > 0 else z0)
            if i == 0:
                z = self.droppath(h + self.res_proj(z0))
            else:
                z = self.droppath(h + z)
        z = self.se(z)
        logits = self.out(z).squeeze(-1) if self.num_classes == 1 else self.out(z)
        return logits


class _MultiModalBase(nn.Module):
    def __init__(
        self,
        spe_tokens: list[str],
        vocabulary: list[str],
        fusion_dim: int = 256,
        dropout: float = 0.1,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.awd_encoder = BiLSTMEncoder(
            spe_tokens=spe_tokens, vocabulary=vocabulary, device=self.device
        ).to(self.device)
        self.dmpnn_encoder = DMPNNWrapperEncoder(
            hidden_dim=128, depth=3, device=self.device
        ).to(self.device)
        self.fusion = CrossModalAttentionFusion(
            awd_dim=400, dmpnn_dim=128, hidden_dim=fusion_dim, dropout=dropout
        ).to(self.device)

    def encode_fuse(self, smiles_list: list) -> torch.Tensor:
        awd_vec = self.awd_encoder(smiles_list)
        dmpnn_vec = self.dmpnn_encoder(smiles_list)
        assert awd_vec.device == dmpnn_vec.device, (
            f"Device mismatch: AWD {awd_vec.device} vs DMPNN {dmpnn_vec.device}"
        )
        if awd_vec.dtype != dmpnn_vec.dtype:
            try:
                target_dtype = next(self.fusion.parameters()).dtype
            except StopIteration:
                target_dtype = awd_vec.dtype
            awd_vec = awd_vec.to(target_dtype)
            dmpnn_vec = dmpnn_vec.to(target_dtype)
        fused = self.fusion(awd_vec, dmpnn_vec)
        return fused


class MultiModalRegressionModel(_MultiModalBase):
    def __init__(
        self,
        spe_tokens: list[str],
        vocabulary: list[str],
        fusion_dim: int = 256,
        dropout: float = 0.1,
        device: Optional[torch.device] = None,
        head_hidden: int = 512,
        head_depth: int = 3,
        head_dropout: float = 0.2,
        head_uncertainty: bool = False,
        head_use_quantile: bool = False,
        head_quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        head_droppath: float = 0.0,
        head_use_se: bool = True,
    ):
        super().__init__(spe_tokens, vocabulary, fusion_dim, dropout, device)
        self.regressor = DeepRegressionHead(
            in_dim=fusion_dim,
            hidden=head_hidden,
            depth=head_depth,
            dropout=head_dropout,
            use_uncertainty=head_uncertainty,
            use_quantile=head_use_quantile,
            quantiles=head_quantiles,
            droppath=head_droppath,
            use_se=head_use_se,
        ).to(self.device)

    def forward(self, smiles_list: list):
        fused = self.encode_fuse(smiles_list)
        out = self.regressor(fused)
        return out


class MultiModalClassifier(_MultiModalBase):
    def __init__(
        self,
        spe_tokens: list[str],
        vocabulary: list[str],
        fusion_dim: int = 256,
        dropout: float = 0.1,
        device: Optional[torch.device] = None,
        head_hidden: int = 512,
        head_depth: int = 3,
        head_dropout: float = 0.2,
        num_classes: int = 1,
        head_droppath: float = 0.0,
        head_use_se: bool = True,
    ):
        super().__init__(spe_tokens, vocabulary, fusion_dim, dropout, device)
        self.classifier = DeepClassificationHead(
            in_dim=fusion_dim,
            hidden=head_hidden,
            depth=head_depth,
            dropout=head_dropout,
            num_classes=num_classes,
            droppath=head_droppath,
            use_se=head_use_se,
        ).to(self.device)

    def forward(self, smiles_list: list) -> torch.Tensor:
        fused = self.encode_fuse(smiles_list)
        logits = self.classifier(fused)
        return logits
