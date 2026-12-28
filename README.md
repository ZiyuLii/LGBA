# LGBA 2.1

Language–Graph Bidirectional Attention for molecular property prediction.

A four-layer bidirectional LSTM and a directed message-passing network encode each molecule. Two cross-attention blocks exchange information between latent tokens. Attention pooling and a prediction head produce classification logits or regression values.

## Quick start

Use Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python example.py
```

The example uses a small vocabulary and random initialization to check output shapes. Supply an SPE token list and an ordered embedding vocabulary with xxunk and xxpad at indices 0 and 1. The sequence limit is 72 tokens.

## Scope

This release contains the reconstructed architecture. It excludes datasets, trained weights and experiment scripts. The example does not reproduce reported benchmark scores.
