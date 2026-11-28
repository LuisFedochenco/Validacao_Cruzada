import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, roc_auc_score, auc, RocCurveDisplay

SEED = 42
X, y = load_breast_cancer(return_X_y=True)
print("Amostras:", X.shape[0], "| Atributos:", X.shape[1])
print("Classes:", dict(zip(*np.unique(y, return_counts=True))))

modelos = {
    "Regressão Logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
}

def avalia(cv_cls, modelo, Xa, ya, repeticoes=5, k=10):
    return np.concatenate([cross_val_score(modelo, Xa, ya, scoring="roc_auc",
            cv=cv_cls(n_splits=k, shuffle=True, random_state=SEED + r)) for r in range(repeticoes)])

linhas = []
for nome, m in modelos.items():
    for cv_nome, cv_cls in [("KFold", KFold), ("StratifiedKFold", StratifiedKFold)]:
        s = avalia(cv_cls, m, X, y)
        linhas.append({"Modelo": nome, "Validação": cv_nome, "AUC média": s.mean(), "Desvio padrão": s.std()})
tabela = pd.DataFrame(linhas).round(4)
print(tabela.to_string(index=False))
tabela.to_csv("tabela_auc.csv", index=False)

def prop_folds(cv): return [y[te].mean() for _, te in cv.split(X, y)]
pk = prop_folds(KFold(10, shuffle=True, random_state=SEED))
ps = prop_folds(StratifiedKFold(10, shuffle=True, random_state=SEED))
print(f"Prop classe 1 -> KFold: {min(pk):.3f}-{max(pk):.3f} | Strat: {min(ps):.3f}-{max(ps):.3f} | global {y.mean():.3f}")

plt.figure(figsize=(7, 4))
plt.plot(range(1, 11), pk, "o-", label="KFold")
plt.plot(range(1, 11), ps, "s-", label="StratifiedKFold")
plt.axhline(y.mean(), color="gray", ls="--", label="Proporção global")
plt.xlabel("Fold"); plt.ylabel("Proporção da classe 1"); plt.legend()
plt.title("Proporção de classes por fold"); plt.tight_layout()
plt.savefig("proporcao_folds.png", dpi=150); plt.show()

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
modelo = modelos["Regressão Logística"]
fpr_base = np.linspace(0, 1, 100); tprs, aucs = [], []
fig, ax = plt.subplots(figsize=(7, 6))
for i, (tr, te) in enumerate(cv.split(X, y)):
    modelo.fit(X[tr], y[tr]); prob = modelo.predict_proba(X[te])[:, 1]
    fpr, tpr, _ = roc_curve(y[te], prob)
    tprs.append(np.interp(fpr_base, fpr, tpr)); tprs[-1][0] = 0
    aucs.append(auc(fpr, tpr))
    ax.plot(fpr, tpr, alpha=0.3, label=f"Fold {i+1} (AUC={aucs[-1]:.3f})")
tpr_m = np.mean(tprs, axis=0); tpr_m[-1] = 1
ax.plot(fpr_base, tpr_m, "b", lw=2, label=f"Média (AUC={np.mean(aucs):.3f} ± {np.std(aucs):.3f})")
ax.fill_between(fpr_base, np.maximum(tpr_m - np.std(tprs, axis=0), 0), np.minimum(tpr_m + np.std(tprs, axis=0), 1), color="b", alpha=0.15)
ax.plot([0, 1], [0, 1], "k--", label="Aleatório (AUC=0,5)")
ax.set(xlabel="Taxa de Falsos Positivos", ylabel="Taxa de Verdadeiros Positivos", title="Curvas ROC – Regressão Logística (StratifiedKFold, 5 folds)")
ax.legend(loc="lower right"); plt.tight_layout(); plt.savefig("roc_por_fold.png", dpi=150); plt.show()
print("AUC por fold:", np.round(aucs, 4), "média", round(np.mean(aucs), 4))

fig, ax = plt.subplots(figsize=(7, 6))
for nome, m in modelos.items():
    prob = cross_val_predict(m, X, y, cv=StratifiedKFold(10, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    RocCurveDisplay.from_predictions(y, prob, name=f"{nome} (AUC={roc_auc_score(y, prob):.3f})", ax=ax)
    print(nome, "AUC OOF:", round(roc_auc_score(y, prob), 4))
ax.plot([0, 1], [0, 1], "k--", label="Aleatório")
ax.set_title("Comparação de ROC entre modelos (10-fold estratificado)")
plt.tight_layout(); plt.savefig("roc_comparacao.png", dpi=150); plt.show()

rng = np.random.RandomState(SEED)
idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
n1 = int(0.05 / 0.95 * len(idx0))
idx = np.concatenate([idx0, rng.choice(idx1, n1, replace=False)])
Xd, yd = X[idx], y[idx]
print(f"Desbalanceado: {len(yd)} amostras, {yd.mean():.1%} positivos (n1={n1})")
for cv_nome, cv_cls in [("KFold", KFold), ("StratifiedKFold", StratifiedKFold)]:
    s = np.concatenate([cross_val_score(modelos["Regressão Logística"], Xd, yd, scoring="roc_auc", error_score=np.nan,
            cv=cv_cls(10, shuffle=True, random_state=SEED + r)) for r in range(5)])
    invalidos = int(np.isnan(s).sum())
    print(f"{cv_nome:16s} folds sem AUC (1 só classe): {invalidos}/{len(s)} | AUC média = {np.nanmean(s):.4f} | desvio = {np.nanstd(s):.4f} | mín = {np.nanmin(s):.4f}")
