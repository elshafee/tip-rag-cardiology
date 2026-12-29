"""Mean-pooled PubMedBERT embeddings. Run in its own process: PyTorch and XGBoost OpenMP runtimes clash."""
import numpy as np

MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
TOKENIZER_REVISION = "e1354b7a3a09615f6aba48dfad4b7a613eef7062"
MODEL_REVISION = "afacb1883d9f62557c2473f0ddbc5007e54d0c6f"


def embed(texts, batch=32):
    """Return an array of shape (len(texts), 768)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=TOKENIZER_REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=MODEL_REVISION, use_safetensors=True).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tokenizer(texts[i:i + batch], padding=True, truncation=True, max_length=512, return_tensors="pt")
            hidden = model(**enc).last_hidden_state
            keep = enc["attention_mask"][..., None]
            out.append(((hidden * keep).sum(1) / keep.sum(1)).numpy())
    return np.concatenate(out)
