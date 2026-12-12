"""Analyse de la difficulté des questions + modèle de prédiction des étudiants en difficulté."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/responses.csv")

# ---------- 1. Difficulté des questions ----------
q = df.groupby(["question_id", "question_type"]).agg(
    taux_reussite=("correct", "mean"), temps_moyen=("time_sec", "mean")).reset_index()
q.to_csv("data/question_stats.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.boxplot(data=q, x="question_type", y="taux_reussite", ax=ax[0])
ax[0].set_title("Taux de réussite par type de question"); ax[0].tick_params(axis="x", rotation=20)
sns.scatterplot(data=q, x="temps_moyen", y="taux_reussite", hue="question_type", ax=ax[1])
ax[1].set_title("Temps de réponse vs réussite")
plt.tight_layout(); plt.savefig("figures/difficulte_questions.png", dpi=130); plt.close()

# ---------- 2. Prédiction : étudiants en difficulté au quiz 4 ----------
# Features calculées UNIQUEMENT sur les quiz 1 à 3 ; cible = score au quiz 4 < 50 %.
past, last = df[df.quiz_id <= 3], df[df.quiz_id == 4]
X = past.groupby("student_id").agg(
    score_moyen=("correct", "mean"),
    temps_moyen=("time_sec", "mean"),
    changements_ecran=("tab_switches", "sum"))
X["progression"] = (past[past.quiz_id == 3].groupby("student_id")["correct"].mean()
                    - past[past.quiz_id == 1].groupby("student_id")["correct"].mean())
y = (last.groupby("student_id")["correct"].mean() < 0.5).astype(int)
print(f"Part d'étudiants en difficulté : {y.mean():.1%}")

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

models = {
    "Régression logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42),
}
results = {}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    proba = m.predict_proba(X_te)[:, 1]
    results[name] = roc_auc_score(y_te, proba)
    print(f"\n=== {name} (AUC = {results[name]:.3f}) ===")
    print(classification_report(y_te, m.predict(X_te), target_names=["OK", "En difficulté"]))

best = max(results, key=results.get)
print(f"\nMeilleur modèle : {best}")
joblib.dump({"model": models[best], "features": list(X.columns), "name": best,
             "auc": results[best]}, "model/model.pkl")
pd.Series(results).to_csv("data/model_scores.csv", header=["auc"])

ConfusionMatrixDisplay.from_estimator(models[best], X_te, y_te,
                                      display_labels=["OK", "En difficulté"], cmap="Blues")
plt.title(f"Matrice de confusion – {best}"); plt.tight_layout()
plt.savefig("figures/matrice_confusion.png", dpi=130); plt.close()
