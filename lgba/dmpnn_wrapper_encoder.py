import torch
import torch.nn as nn
from .smiles_graph_preprocess import smiles_to_graph
from .dmpnn_encoder import DMPNNEncoder


class DMPNNWrapperEncoder(nn.Module):
    def __init__(
        self, atom_feat_dim=6, bond_feat_dim=3, hidden_dim=128, depth=3, device=None
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.encoder = DMPNNEncoder(
            atom_feat_dim=atom_feat_dim,
            bond_feat_dim=bond_feat_dim,
            hidden_dim=hidden_dim,
            depth=depth,
        ).to(self.device)

    def forward(self, smiles_list):
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]
        device = next(self.encoder.parameters()).device
        batch_embeddings = []
        for smi in smiles_list:
            graph = smiles_to_graph(smi)
            a = graph.atom_features.to(device)
            b = graph.bond_features.to(device)
            e = graph.edge_index.to(device)
            with torch.amp.autocast("cuda", enabled=torch.is_autocast_enabled()):
                h = self.encoder(a, b, e)
            batch_embeddings.append(h)
        return torch.stack(batch_embeddings, dim=0).contiguous()
