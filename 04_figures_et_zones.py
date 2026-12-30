"""Comparaison des 4 modèles : tableau, matrices de confusion, courbes ROC, erreurs, zones suspectes.
Usage (après 02 et 03) : python 04_figures_et_zones.py base resultats"""
import importlib.util, os, sys
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Rectangle
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ml = load("ml", "02_ml_classique.py")
dl = load("dl", "03_deep_learning_colab.py")
NOMS = ["SVM", "Random Forest", "CNN", "ResNet18"]


def load_models(res):
    """Retourne {nom: (fonction image->scores des 48 patchs, seuil)}."""
    seuils = pd.concat([pd.read_csv(f"{res}/scores_ml_classique.csv"), pd.read_csv(f"{res}/scores_deep.csv")])
    seuils = dict(zip(seuils.modele, seuils.seuil))
    out = {}
    for name in NOMS[:2]:
        m = joblib.load(f"{res}/{name.replace(' ', '_')}.joblib")
        fn = m.decision_function if name == "SVM" else (lambda a, m=m: m.predict_proba(a)[:, 1])
        out[name] = ("ml", fn, seuils[name])
    for name, build in (("CNN", dl.small_cnn), ("ResNet18", dl.resnet)):
        net = build().to(dl.DEV)
        net.load_state_dict(torch.load(f"{res}/{name}.pt", map_location=dl.DEV))
        net.eval()

        def fn(x, net=net):
            with torch.no_grad():
                return torch.cat([net(dl.tensor(x[i:i + 48])) for i in range(0, len(x), 48)]).sigmoid().cpu().numpy().ravel()
        out[name] = ("dl", fn, seuils[name])
    return out


def doc_score(patch_scores):
    return float(np.sort(patch_scores)[-3:].mean())


def heatmap(shape, scores):
    acc, n = np.zeros(shape[:2]), np.zeros(shape[:2])
    k = 0
    for y in ml.YS:
        for x in ml.XS:
            acc[y:y + ml.P, x:x + ml.P] += scores[k]
            n[y:y + ml.P, x:x + ml.P] += 1
            k += 1
    return acc / np.maximum(n, 1)


def main(base="base", res="resultats"):
    L = pd.read_csv(f"{base}/labels.csv")
    T = L[L.groupe == "test"].reset_index(drop=True)
    y = T.classe.to_numpy()
    models = load_models(res)
    feats = [ml.patches(f"{base}/images/{n}", f"{base}/masques/{n[:-4]}.png")[0] for n in T.fichier]
    imgs = [dl.page_patches(base, n)[0] for n in T.fichier]
    patch = {n: [fn(a) for a in (feats if kind == "ml" else imgs)] for n, (kind, fn, _) in models.items()}
    score = {n: np.array([doc_score(s) for s in patch[n]]) for n in NOMS}
    pred = {n: (score[n] >= models[n][2]).astype(int) for n in NOMS}

    rng = np.random.default_rng(0)
    pairs = T.paire.unique()
    idx = {p: np.where(T.paire == p)[0] for p in pairs}
    rows = []
    for n in NOMS:
        # intervalle à 95 % par rééchantillonnage des paires (un original et sa copie restent ensemble)
        boot = []
        for _ in range(2000):
            s = np.concatenate([idx[p] for p in rng.choice(pairs, len(pairs))])
            boot.append(accuracy_score(y[s], pred[n][s]))
        rows.append(dict(modele=n, accuracy=accuracy_score(y, pred[n]), acc_bas=np.percentile(boot, 2.5),
                         acc_haut=np.percentile(boot, 97.5), precision=precision_score(y, pred[n], zero_division=0),
                         recall=recall_score(y, pred[n]), f1=f1_score(y, pred[n]), auc=roc_auc_score(y, score[n])))
    table = pd.DataFrame(rows)
    table.to_csv(f"{res}/comparaison_4_modeles.csv", index=False)
    print(table.round(3).to_string(index=False))
    detail = T[["fichier", "classe", "falsification"]].copy()
    for n in NOMS:
        detail[n] = pred[n]
    detail.to_csv(f"{res}/predictions_4_modeles.csv", index=False)
    print(detail[detail.classe == 1].groupby("falsification")[NOMS].sum().to_string())
    print(detail[detail.classe == 1].falsification.value_counts().to_string())

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), layout="constrained")
    for ax, n in zip(axes, NOMS):
        cm = confusion_matrix(y, pred[n])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max((y == 0).sum(), (y == 1).sum()))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                        color="white" if cm[i, j] > len(y) / 4 else "black")
        ax.set_xticks([0, 1], ["original", "modifié"])
        ax.set_yticks([0, 1], ["original", "modifié"])
        ax.set_title(n)
        ax.set_xlabel("Prédit")
    axes[0].set_ylabel("Réel")
    fig.savefig(f"{res}/matrices_confusion.png", dpi=200)

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    for n, ls, c in zip(NOMS, ["-", "--", "-.", ":"], ["#0072B2", "#D55E00", "#333333", "#7B3294"]):
        fpr, tpr, _ = roc_curve(y, score[n])
        ax.plot(fpr, tpr, ls, color=c, lw=2, label=f"{n} (AUC {roc_auc_score(y, score[n]):.2f})")
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, label="hasard")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de modifiés détectés")
    ax.set_title(f"Courbes ROC ({len(y)} documents de test)")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(f"{res}/courbes_roc.png", dpi=200)

    best = max(("CNN", "ResNet18"), key=lambda n: roc_auc_score(y, score[n]))
    errors = np.where(pred[best] != y)[0][:4]
    if len(errors):
        fig, axes = plt.subplots(1, len(errors), figsize=(3 * len(errors), 4.6), layout="constrained", squeeze=False)
        for ax, i in zip(axes[0], errors):
            ax.imshow(cv2.cvtColor(cv2.imread(f"{base}/images/{T.fichier[i]}"), cv2.COLOR_BGR2RGB))
            if y[i]:
                r = T.loc[i]
                ax.add_patch(Rectangle((r.x1, r.y1), r.x2 - r.x1, r.y2 - r.y1, fill=False, color="red", lw=2))
            ax.set_title(f"Réel : {'modifié' if y[i] else 'original'}\nPrédit : {'modifié' if pred[best][i] else 'original'}", fontsize=10)
            ax.axis("off")
        fig.suptitle(f"Exemples d'erreurs ({best})")
        fig.savefig(f"{res}/exemples_erreurs.png", dpi=150)

    # pour chaque type : un exemple détecté s'il en existe, et le décompte complet dans le titre
    chosen = []
    for k in ("texte", "remplacement", "ajout", "suppression"):
        docs = np.where((T.falsification == k).to_numpy())[0]
        if len(docs):
            chosen.append(max(docs, key=lambda i: pred[best][i]))
    fig, axes = plt.subplots(1, len(chosen), figsize=(3 * len(chosen), 4.6), layout="constrained")
    for ax, i in zip(axes, chosen):
        img = cv2.cvtColor(cv2.imread(f"{base}/images/{T.fichier[i]}"), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        im = ax.imshow(heatmap(img.shape, patch[best][i]), cmap="magma_r", alpha=0.45, vmin=0, vmax=1)
        r = T.loc[i]
        ax.add_patch(Rectangle((r.x1, r.y1), r.x2 - r.x1, r.y2 - r.y1, fill=False, color="#00A0FF", lw=2))
        same = (T.falsification == r.falsification).to_numpy()
        ax.set_title(f"{r.falsification} : {pred[best][same].sum()}/{same.sum()} détectés\n"
                     f"ici score {score[best][i]:.2f} (seuil {models[best][2]:.2f})", fontsize=10)
        ax.axis("off")
    fig.colorbar(im, ax=axes, label="score de suspicion", shrink=0.7)
    fig.suptitle(f"Zones suspectes ({best}), cadre bleu = vraie retouche")
    fig.savefig(f"{res}/zones_suspectes.png", dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
