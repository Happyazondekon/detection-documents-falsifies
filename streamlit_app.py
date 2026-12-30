"""Démo : on charge l'image d'un document, on obtient le verdict et les zones suspectes.
Lancer : streamlit run streamlit_app.py"""
import importlib.util, os, sys
import cv2
import gdown
import matplotlib
import numpy as np
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "resultats")
# modèles entraînés, partagés en lecture dans le dossier « Ressources » du projet
MODELES = {"SVM.joblib": "1663Cz9eAmAnbKSxIoC8nR-62Ko7kbIHH",
           "Random_Forest.joblib": "1OaKKEPiS-9Rsiy38L0hIUZon1YjGlhz7",
           "CNN.pt": "1Hi-yWU-WoR922mbEzFuf-CII3itfbwCd",
           "ResNet18.pt": "1znj7bBe0XLRDZgBzNxWrv__yHDguJXKA"}


@st.cache_resource
def modeles():
    for nom_fichier, ident in MODELES.items():
        chemin = os.path.join(RES, nom_fichier)
        if not os.path.exists(chemin):
            gdown.download(id=ident, output=chemin, quiet=True)
    spec = importlib.util.spec_from_file_location("fz", os.path.join(HERE, "04_figures_et_zones.py"))
    fz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fz)
    return fz, fz.load_models(RES)


st.title("Détection de documents falsifiés · Groupe 2")
st.caption("Prototype universitaire, entraîné sur des documents fictifs. Ne pas utiliser pour juger un vrai document.")
fz, mods = modeles()
nom = st.selectbox("Modèle", list(mods), index=3)
f = st.file_uploader("Image du document (JPG ou PNG)", type=["jpg", "jpeg", "png"])
exemples = sorted(os.listdir(os.path.join(HERE, "exemples")))
ex = st.selectbox("... ou un document fictif d'exemple (jeu de test)", ["aucun"] + exemples)
if f or ex != "aucun":
    if f:
        bgr = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    else:
        bgr = cv2.imread(os.path.join(HERE, "exemples", ex))
    bgr = cv2.resize(bgr, (1000, 1414))
    kind, fn, seuil = mods[nom]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if kind == "ml":
        x = np.array([fz.ml.features(gray[y:y + fz.ml.P, x:x + fz.ml.P]) for y in fz.ml.YS for x in fz.ml.XS], np.float32)
        x = np.hstack([x, x - np.median(x, axis=0)])
    else:
        x = np.stack([rgb[y:y + fz.ml.P, x:x + fz.ml.P] for y in fz.ml.YS for x in fz.ml.XS])
    patch = fn(x)
    score = fz.doc_score(patch)
    if score >= seuil:
        st.error(f"Document MODIFIÉ (score {score:.2f}, seuil {seuil:.2f})")
    else:
        st.success(f"Document ORIGINAL (score {score:.2f}, seuil {seuil:.2f})")
    h = fz.heatmap(rgb.shape, patch)
    h = (h - h.min()) / (h.max() - h.min() + 1e-9)
    color = (matplotlib.colormaps["magma_r"](h)[..., :3] * 255).astype(np.uint8)
    a, b = st.columns(2)
    a.image(rgb, caption="Document")
    b.image(cv2.addWeighted(rgb, 0.55, color, 0.45, 0), caption="Zones les plus suspectes (échelle relative à cette page)")
