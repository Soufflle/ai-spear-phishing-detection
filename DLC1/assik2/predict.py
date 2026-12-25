"""Score new URLs or HDFS log blocks with the saved detectors.

Usage:   python predict.py input.csv output.csv
Input:   a CSV with a column `url` (scored by the CNN) or a column `events` (scored by the GRU).
         Events look like "E5 E22 E5 E11"; commas and brackets are also accepted.
Output:  the same rows plus `score` (0 to 1) and `alert` (1 = phishing / anomaly, 0 = no alert).
URLs are treated as text only: nothing is opened, visited or resolved.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / 'models'   # works from any current folder


class CharCNN(nn.Module):
    """Same architecture as in 02_char_cnn.ipynb."""
    def __init__(self, n_chars, emb=32, filters=128, kernel=5):
        super().__init__()
        self.emb = nn.Embedding(n_chars, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel)
        self.drop = nn.Dropout(.3)
        self.out = nn.Linear(filters, 1)

    def forward(self, x, n):
        # n (true length) is not needed: global max pooling handles padding
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2))).amax(dim=2)
        return self.out(self.drop(h)).squeeze(1)


class LogGRU(nn.Module):
    """Same architecture as in 04_hdfs_rnn.ipynb."""
    def __init__(self, n_tokens, emb=16, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(n_tokens, emb, padding_idx=0)
        self.rnn = nn.GRU(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, n):
        packed = pack_padded_sequence(self.emb(x), n, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        return self.out(h[-1]).squeeze(1)


def load(kind):
    """Load a checkpoint: weights, vocabulary, maximum length L and validation threshold."""
    name, cls = {'url': ('char_cnn.pt', CharCNN), 'events': ('log_gru.pt', LogGRU)}[kind]
    ckpt = torch.load(MODELS / name, weights_only=True)
    model = cls(len(ckpt['vocab']) + 2)               # +2 for padding (0) and unknown (1)
    model.load_state_dict(ckpt['state'])
    return model.eval(), ckpt


@torch.no_grad()
def predict(values, kind):
    """Return (scores, alerts) for a list of URL strings or event strings."""
    model, ckpt = load(kind)
    vocab, L = ckpt['vocab'], ckpt['L']
    scores = []
    for start in range(0, len(values), 2048):         # score in batches to limit memory use
        batch = [str(v).strip() for v in values[start:start + 2048]]
        tokens = [list(v) if kind == 'url' else re.findall(r'E\d+', v) for v in batch]
        x = torch.zeros(len(batch), L, dtype=torch.long)
        n = torch.ones(len(batch), dtype=torch.long)
        for i, tok in enumerate(tokens):
            ids = [vocab.get(t, 1) for t in tok[:L]] or [1]   # an empty row becomes one unknown token
            x[i, :len(ids)] = torch.tensor(ids)
            n[i] = len(ids)
        scores.append(model(x, n).sigmoid().numpy())
    scores = np.concatenate(scores) if scores else np.array([])
    return scores, (scores >= ckpt['threshold']).astype(int)


def main():     
    if len(sys.argv) != 3:
        sys.exit('Usage: python predict.py input.csv output.csv')
    # stop with a clear message if the input file does not exist
    if not Path(sys.argv[1]).exists():
        sys.exit('File not found: ' + sys.argv[1])
    df = pd.read_csv(sys.argv[1], encoding='utf-8-sig', keep_default_na=False)
    # remove old results if the file was already scored before
    df = df.drop(columns=['score', 'alert'], errors='ignore')
    columns = {c.strip().lower(): c for c in df.columns}
    kind = next((k for k in ('url', 'events') if k in columns), None)
    if kind is None:
        sys.exit('The input needs a column named url or events. Found: ' + ', '.join(df.columns))
    scores, df['alert'] = predict(df[columns[kind]].tolist(), kind)
    df.insert(len(df.columns) - 1, 'score', scores.round(4))
    df.to_csv(sys.argv[2], index=False, encoding='utf-8')
    print(f'{len(df)} rows scored with the {"CNN" if kind == "url" else "GRU"}, {df.alert.sum()} alerts ({df.alert.mean():.0%}) -> {sys.argv[2]}')


if __name__ == '__main__':
    main()
