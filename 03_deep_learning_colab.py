"""CNN maison et ResNet18 (Transfer Learning). À lancer sur Google Colab avec GPU.
Usage : python 03_deep_learning_colab.py base resultats"""
import os, sys
import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

P = 224
XS = np.linspace(0, 1000 - P, 6).astype(int)
YS = np.linspace(0, 1414 - P, 8).astype(int)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def page_patches(base, name):
    img = cv2.cvtColor(cv2.imread(f"{base}/images/{name}"), cv2.COLOR_BGR2RGB)
    m = cv2.imread(f"{base}/masques/{name[:-4]}.png", 0) > 0
    xs, t = [], []
    for y in YS:
        for x in XS:
            xs.append(img[y:y + P, x:x + P])
            inside = m[y:y + P, x:x + P].sum()
            t.append(inside > 0 and inside >= min(600, 0.5 * m.sum()))
    return np.stack(xs), np.array(t)


def tensor(batch, augment=False):
    x = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255
    if augment:  # luminosité seulement : on ne déforme pas les traces de retouche
        x = (x * (0.9 + 0.2 * torch.rand(len(x), 1, 1, 1))).clamp(0, 1)
    return ((x - MEAN) / STD).to(DEV)


def small_cnn():
    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*block(3, 16), *block(16, 32), *block(32, 64), *block(64, 128),
                         nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))


def resnet():
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


@torch.no_grad()
def doc_scores(model, pages):
    model.eval()
    out = []
    for x in pages:
        s = torch.cat([model(tensor(x[i:i + 48])) for i in range(0, len(x), 48)]).sigmoid().cpu().numpy().ravel()
        out.append(np.sort(s)[-3:].mean())
    return np.array(out)


def main(base="base", out="resultats", epochs=12):
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs(out, exist_ok=True)
    L = pd.read_csv(f"{base}/labels.csv")
    data = [page_patches(base, n) for n in L.fichier]
    pages = [d[0] for d in data]
    y = L.classe.to_numpy()
    tr, va, te = (np.where(L.groupe == g)[0] for g in ("train", "val", "test"))
    pos = [(i, j) for i in tr if y[i] == 1 for j in np.where(data[i][1])[0]]
    neg = [(i, j) for i in tr if y[i] == 0 for j in range(len(pages[i]))]
    rows = []
    for name, build, lr in (("CNN", small_cnn, 1e-3), ("ResNet18", resnet, 1e-4)):
        model = build().to(DEV)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        best = -1
        for ep in range(epochs):
            model.train()
            # à chaque époque : tous les positifs (x3) et autant de négatifs tirés au hasard
            sample = [(p, 1) for p in pos * 3]
            sample += [(neg[k], 0) for k in np.random.choice(len(neg), len(sample), replace=False)]
            np.random.shuffle(sample)
            total = 0
            for i in range(0, len(sample), 32):
                b = sample[i:i + 32]
                x = tensor(np.stack([pages[a][c] for (a, c), _ in b]), augment=True)
                t = torch.tensor([[lab] for _, lab in b], dtype=torch.float32, device=DEV)
                loss = nn.functional.binary_cross_entropy_with_logits(model(x), t)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            auc = roc_auc_score(y[va], doc_scores(model, [pages[i] for i in va]))
            print(f"{name} époque {ep + 1}/{epochs} perte {total / len(sample):.3f} AUC validation {auc:.3f}")
            if auc > best:
                best = auc
                torch.save(model.state_dict(), f"{out}/{name}.pt")
        model.load_state_dict(torch.load(f"{out}/{name}.pt", map_location=DEV))
        sv = doc_scores(model, [pages[i] for i in va])
        st = doc_scores(model, [pages[i] for i in te])
        thr = max(np.unique(sv), key=lambda t: accuracy_score(y[va], sv >= t))
        pred = (st >= thr).astype(int)
        rows.append(dict(modele=name, seuil=thr, accuracy=accuracy_score(y[te], pred),
                         precision=precision_score(y[te], pred, zero_division=0), recall=recall_score(y[te], pred),
                         f1=f1_score(y[te], pred), auc=roc_auc_score(y[te], st)))
        print(name, "matrice de confusion (test) :", confusion_matrix(y[te], pred).tolist())
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/scores_deep.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
