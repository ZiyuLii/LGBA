import torch
from rdkit import Chem

ATOM_FEATURES = {
    "atomic_num": lambda atom: atom.GetAtomicNum(),
    "degree": lambda atom: atom.GetDegree(),
    "formal_charge": lambda atom: atom.GetFormalCharge(),
    "chiral_tag": lambda atom: int(atom.GetChiralTag()),
    "num_hs": lambda atom: atom.GetTotalNumHs(),
    "is_aromatic": lambda atom: int(atom.GetIsAromatic()),
}
BOND_FEATURES = {
    "bond_type": lambda bond: int(bond.GetBondTypeAsDouble()),
    "is_conjugated": lambda bond: int(bond.GetIsConjugated()),
    "is_in_ring": lambda bond: int(bond.IsInRing()),
}


class MolecularGraph:
    def __init__(self, atom_feats, bond_feats, edge_index):
        self.atom_features = atom_feats
        self.bond_features = bond_feats
        self.edge_index = edge_index


def smiles_to_graph(smiles: str) -> MolecularGraph:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    atom_list = []
    for atom in mol.GetAtoms():
        atom_list.append([fn(atom) for fn in ATOM_FEATURES.values()])
    atom_feats = torch.tensor(atom_list, dtype=torch.float32)
    if torch.cuda.is_available():
        atom_feats = atom_feats.pin_memory()
    bond_list = []
    edges = []
    for bond in mol.GetBonds():
        i, j = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        feats = [fn(bond) for fn in BOND_FEATURES.values()]
        bond_list.append(feats)
        edges.append((i, j))
        bond_list.append(feats)
        edges.append((j, i))
    if len(bond_list) == 0:
        bond_feats = torch.zeros((0, len(BOND_FEATURES)), dtype=torch.float32)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        bond_feats = torch.tensor(bond_list, dtype=torch.float32)
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        if torch.cuda.is_available():
            bond_feats = bond_feats.pin_memory()
            edge_index = edge_index.pin_memory()
    return MolecularGraph(atom_feats, bond_feats, edge_index)
