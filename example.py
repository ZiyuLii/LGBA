import torch
from lgba import MultiModalClassifier, MultiModalRegressionModel

tokens = ["C", "O", "N", "Cl"]
vocab = ["xxunk", "xxpad", *tokens]
smiles = ["CCO", "CCN", "CCl"]

if __name__ == "__main__":
    torch.manual_seed(42)
    for model_type in (MultiModalClassifier, MultiModalRegressionModel):
        model = model_type(tokens, vocab, device=torch.device("cpu")).eval()
        with torch.no_grad():
            print(model_type.__name__, model(smiles).shape)
