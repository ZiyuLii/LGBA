import torch
import torch.nn as nn
import torch.nn.functional as F


class DMPNNEncoder(nn.Module):
    def __init__(self, atom_feat_dim, bond_feat_dim, hidden_dim, depth):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.edge_init = nn.Linear(atom_feat_dim + bond_feat_dim, hidden_dim)
        self.edge_update = nn.Linear(2 * hidden_dim, hidden_dim)
        self.node_readout = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, atom_features, bond_features, edge_index):
        device = atom_features.device
        src, dst = edge_index
        init_input = torch.cat([atom_features[src], bond_features], dim=-1)
        h = F.relu(self.edge_init(init_input))
        E = h.size(0)
        rev_idx = torch.arange(E, device=device, dtype=torch.long) ^ 1
        sum_in = torch.zeros(
            atom_features.size(0), self.hidden_dim, device=device, dtype=h.dtype
        )
        for _ in range(max(1, self.depth)):
            N = atom_features.size(0)
            sum_in.zero_()
            sum_in.index_add_(0, dst, h)
            m = sum_in[src] - h[rev_idx]
            h = F.relu(self.edge_update(torch.cat([h, m], dim=-1)))
        atom_embed = torch.zeros_like(sum_in, memory_format=torch.contiguous_format)
        atom_embed = atom_embed.index_add(0, dst, h)
        atom_embed = F.relu(self.node_readout(atom_embed))
        mol_embed = atom_embed.sum(dim=0)
        return mol_embed
