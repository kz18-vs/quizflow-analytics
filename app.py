import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="QuizFlow Analytics", page_icon="📊")
st.title("📊 QuizFlow Analytics")
st.warning("⚠️ Données **simulées** : ce projet est une démonstration, pas des résultats réels.")

tab1, tab2, tab3 = st.tabs(["Difficulté des questions", "Performance du modèle", "Prédire un étudiant"])

with tab1:
    q = pd.read_csv("data/question_stats.csv")
    st.image("figures/difficulte_questions.png")
    st.subheader("Les 5 questions les plus difficiles")
    st.dataframe(q.sort_values("taux_reussite").head(5), hide_index=True)
    st.subheader("Réussite moyenne par type")
    st.bar_chart(q.groupby("question_type")["taux_reussite"].mean())

bundle = joblib.load("model/model.pkl")
with tab2:
    st.metric(f"AUC – {bundle['name']}", f"{bundle['auc']:.3f}")
    st.image("figures/matrice_confusion.png")

with tab3:
    st.write("Renseigne les résultats d'un étudiant sur les 3 premiers quiz :")
    score = st.slider("Score moyen (%)", 0, 100, 60) / 100
    temps = st.slider("Temps moyen par question (s)", 5, 60, 25)
    sw = st.slider("Changements d'écran (total)", 0, 60, 5)
    prog = st.slider("Progression quiz 1 → quiz 3 (points de %)", -50, 50, 0) / 100
    X = pd.DataFrame([[score, temps, sw, prog]], columns=bundle["features"])
    p = bundle["model"].predict_proba(X)[0, 1]
    st.metric("Risque d'être en difficulté au prochain quiz", f"{p:.0%}")
    st.error("Étudiant à accompagner") if p > 0.5 else st.success("Étudiant sur la bonne voie")
