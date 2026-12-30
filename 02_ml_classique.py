"""SVM et Random Forest sur des patchs 224x224 (texture, contours, histogrammes, Fourier).
Usage : python 02_ml_classique.py [dossier_base] [dossier_resultats]"""
import os, sys
import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

P = 224
XS = np.linspace(0, 1000 - P, 6).astype(int)
YS = np.linspace(0, 1414 - P, 8).astype(int)


def features(g):
    lbp = local_binary_pattern(g, 8, 1, "uniform")
    f = list(np.histogram(lbp, bins=10, range=(0, 10), density=True)[0])
    glcm = graycomatrix(g // 8, [1], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
    f += [graycoprops(glcm, p).mean() for p in ("contrast", "homogeneity", "energy", "correlation")]
    edges = cv2.Canny(g, 60, 150)
    sob = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    f += [edges.mean() / 255, sob.mean(), sob.std(), np.percentile(sob, 99)]
    f += list(np.histogram(g, bins=16, range=(0, 256))[0] / g.size)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g.astype(np.float32)))))
    yy, xx = np.indices(spec.shape)
    r = np.hypot(yy - P / 2, xx - P / 2)
    f += [spec[(r >= a) & (r < a + 14)].mean() for a in range(0, 112, 14)]
    res = g.astype(np.float32) - cv2.medianBlur(g, 3)
    blocks = res.reshape(14, 16, 14, 16).std(axis=(1, 3))  # bruit par bloc 16x16
    f += [res.std(), blocks.min(), blocks.max(), np.median(blocks), (blocks < 0.5 * np.median(blocks)).mean()]
    return f


def patches(path, mask_path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 0
    feats, touched = [], []
    for y in YS:
        for x in XS:
            feats.append(features(g[y:y + P, x:x + P]))
            inside = m[y:y + P, x:x + P].sum()
            touched.append(inside >= min(600, 0.5 * max(m.sum(), 1)) and inside > 0)
    f = np.array(feats, np.float32)
    # valeurs brutes + écart à la médiane de la page (ce qui "détonne" dans le document)
    return np.hstack([f, f - np.median(f, axis=0)]), np.array(touched)


def metrics(y, s, thr):
    p = (s >= thr).astype(int)
    return dict(accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                recall=recall_score(y, p), f1=f1_score(y, p), auc=roc_auc_score(y, s))


def main(base="base", out="resultats"):
    os.makedirs(out, exist_ok=True)
    L = pd.read_csv(f"{base}/labels.csv")
    X, T = [], []
    for name in L.fichier:
        x, t = patches(f"{base}/images/{name}", f"{base}/masques/{name[:-4]}.png")
        X.append(x)
        T.append(t)
    X, T = np.stack(X), np.stack(T)
    y = L.classe.to_numpy()
    tr, va, te = (np.where(L.groupe == g)[0] for g in ("train", "val", "test"))
    # entraînement : tous les patchs des originaux (0) + patchs réellement touchés des falsifiés (1)
    keep = (y[tr][:, None] == 0) | T[tr]
    Xtr, ytr = X[tr][keep], np.repeat(y[tr][:, None], X.shape[1], 1)[keep]
    print("patchs d'entraînement :", len(ytr), "dont modifiés :", int(ytr.sum()))
    models = {
        "SVM": make_pipeline(StandardScaler(), SVC(C=3, gamma="scale", class_weight="balanced")),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=0),
    }
    rows, preds = [], L.loc[te, ["fichier", "classe", "falsification"]].copy()
    for name, m in models.items():
        m.fit(Xtr, ytr)
        score = m.decision_function if name == "SVM" else (lambda a, m=m: m.predict_proba(a)[:, 1])
        # score d'un document = moyenne de ses 3 patchs les plus suspects
        doc = np.array([np.sort(score(x))[-3:].mean() for x in X])
        # seuil choisi sur la validation seulement
        cands = np.unique(doc[va])
        thr = max(cands, key=lambda t: accuracy_score(y[va], doc[va] >= t))
        rows.append(dict(modele=name, seuil=thr, **{f"val_{k}": v for k, v in metrics(y[va], doc[va], thr).items()},
                         **metrics(y[te], doc[te], thr)))
        preds[name] = (doc[te] >= thr).astype(int)
        preds[f"score {name}"] = doc[te]
        print(name, "matrice de confusion (test) :", confusion_matrix(y[te], preds[name]).tolist())
        joblib.dump(m, f"{out}/{name.replace(' ', '_')}.joblib", compress=3)
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/scores_ml_classique.csv", index=False)
    preds.to_csv(f"{out}/predictions_test.csv", index=False)
    print(res.round(3).T.to_string())
    for name in models:
        print(name, "- détection par type de falsification (test) :",
              preds[preds.classe == 1].groupby("falsification")[name].agg(["sum", "count"]).to_dict("index"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
