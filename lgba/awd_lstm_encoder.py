import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class BiLSTMEncoder(nn.Module):
    def __init__(self, spe_tokens, vocabulary, device=None, pad_token=1, max_len=72):
        super().__init__()
        self.pad_token = pad_token
        self.max_len = max_len
        spe_list = spe_tokens
        self.spe_tokens = tuple(sorted(spe_list, key=len, reverse=True))
        self._spe_buckets = {}
        for tok in self.spe_tokens:
            self._spe_buckets.setdefault(tok[0], []).append(tok)
        awd_list = vocabulary
        self.index_to_token = list(awd_list)
        self.vocab_size = len(self.index_to_token)
        self.token_to_index = {}
        for i, tok in enumerate(self.index_to_token):
            if tok not in self.token_to_index:
                self.token_to_index[tok] = i
        self.embedding = nn.Embedding(self.vocab_size, 400, padding_idx=pad_token)
        self.encoder = nn.LSTM(
            400, 200, num_layers=4, bidirectional=True, batch_first=True, dropout=0.1
        )
        self.to(device or "cpu")

    def spe_tokenize(self, smiles: str):
        tokens = []
        i, n = (0, len(smiles))
        while i < n:
            matched = False
            bucket = self._spe_buckets.get(smiles[i], self.spe_tokens)
            for tok in bucket:
                L = len(tok)
                if i + L <= n and smiles[i : i + L] == tok:
                    tokens.append(tok)
                    i += L
                    matched = True
                    break
            if not matched:
                tokens.append(smiles[i])
                i += 1
        return tokens

    def encode_tokens(self, tokens: list[str]):
        unk_id = self.token_to_index.get("xxunk", None)
        if unk_id is None:
            encoded = [
                self.token_to_index[tok] for tok in tokens if tok in self.token_to_index
            ]
        else:
            encoded = [self.token_to_index.get(tok, unk_id) for tok in tokens]
        return encoded

    def forward(self, smiles_list):
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]
        rows = [
            self.encode_tokens(self.spe_tokenize(s))[: self.max_len]
            for s in smiles_list
        ]
        if not rows or not all(rows):
            raise ValueError("Empty batch or empty sequence")
        lengths = [len(row) for row in rows]
        ids = torch.tensor(
            [row + [self.pad_token] * (max(lengths) - len(row)) for row in rows],
            dtype=torch.long,
            device=self.embedding.weight.device,
        )
        packed = pack_padded_sequence(
            self.embedding(ids), lengths, batch_first=True, enforce_sorted=False
        )
        _, (h, _) = self.encoder(packed)
        return torch.cat([h[-2], h[-1]], dim=-1)
