import os
import json
import random
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
from transformers import ViTImageProcessor
from model.vit_transformer_caption import ViTTransformerCaption

# -----------------
# Config
# -----------------
DATA_PREP = 'data/prepared'
FEATURE_DIR = 'features/vit'
BATCH_SIZE = 16
EPOCHS = 5
LR = 1e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# -----------------
# Dataset
# -----------------
class FlickrDataset(Dataset):
    def __init__(self, split='train'):
        with open(os.path.join(DATA_PREP, 'records.json')) as f:
            records = json.load(f)
        with open(os.path.join(DATA_PREP, 'word2idx.json')) as f:
            self.word2idx = json.load(f)
        self.pad_id = self.word2idx['<pad>']
        self.records = records[split]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img_name = rec['image']
        caps = rec['captions']
        caption = random.choice(caps)
        tokens = [self.word2idx.get(w, self.word2idx['<unk>']) for w in caption.split()]
        feat_path = os.path.join(FEATURE_DIR, img_name.replace('.jpg', '.npy'))
        feats = np.load(feat_path)
        return torch.tensor(feats, dtype=torch.float32), torch.tensor(tokens, dtype=torch.long)


def collate_fn(batch):
    feats, caps = zip(*batch)
    max_len = max(len(c) for c in caps)
    padded_caps = torch.full((len(caps), max_len), fill_value=0)
    for i, c in enumerate(caps):
        padded_caps[i, :len(c)] = c
    feats = torch.stack(feats)
    return feats, padded_caps


# -----------------
# Train Function
# -----------------
def train():
    print("🚀 Starting training...")

    # Dataset + Dataloader
    train_ds = FlickrDataset('train')
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    vocab_size = len(train_ds.word2idx)
    model = ViTTransformerCaption(vocab_size=vocab_size).to(DEVICE)
    criterion = nn.CrossEntropyLoss(ignore_index=train_ds.pad_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for feats, caps in train_loader:
            feats, caps = feats.to(DEVICE), caps.to(DEVICE)
            tgt_in = caps[:, :-1]
            tgt_out = caps[:, 1:]
            # Inside train() loop, before `logits = model(feats, tgt_in)`
            if torch.any(tgt_in >= vocab_size) or torch.any(tgt_in < 0):
                bad_ids = tgt_in[(tgt_in >= vocab_size) | (tgt_in < 0)]
                print("🚨 Invalid token IDs found:", bad_ids)
                print("Max token id:", torch.max(tgt_in), "Vocab size:", vocab_size)
                raise ValueError("Token ID out of range!")

            logits = model(feats, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/vit_caption_final.pth")
    print("✅ Training complete! Model saved at checkpoints/vit_caption_final.pth")


# -----------------
# Run
# -----------------
if __name__ == "__main__":
    train()
