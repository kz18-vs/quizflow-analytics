"""Génère des données SIMULÉES de réponses à des quiz, au format proche de QuizFlow."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N_STUDENTS, N_QUIZZES, Q_PER_QUIZ = 300, 4, 10
TYPES = ["QCM", "Vrai/Faux", "Réponse courte", "Choix multiple"]
TYPE_SHIFT = {"QCM": 0.0, "Vrai/Faux": -0.5, "Réponse courte": 0.7, "Choix multiple": 0.5}

n_q = N_QUIZZES * Q_PER_QUIZ
questions = pd.DataFrame({
    "question_id": range(n_q),
    "quiz_id": np.repeat(range(1, N_QUIZZES + 1), Q_PER_QUIZ),
    "question_type": rng.choice(TYPES, n_q),
})
questions["difficulty"] = rng.normal(0, 1, n_q) + questions["question_type"].map(TYPE_SHIFT)

ability = rng.normal(0, 1, N_STUDENTS)
engagement = np.clip(rng.normal(0.7, 0.2, N_STUDENTS), 0.1, 1)  # propension à tricher/se distraire (inverse)

rows = []
for s in range(N_STUDENTS):
    for _, q in questions.iterrows():
        p = 1 / (1 + np.exp(-(ability[s] * 1.2 - q.difficulty + 0.3)))
        correct = int(rng.random() < p)
        time_sec = max(3, rng.normal(25 + 10 * q.difficulty - 6 * ability[s], 8))
        switches = rng.poisson(max(0.05, 1.2 * (1 - engagement[s]) + 0.3 * (ability[s] < -0.5)))
        rows.append((s, q.quiz_id, q.question_id, q.question_type, correct, round(time_sec, 1), switches))

df = pd.DataFrame(rows, columns=["student_id", "quiz_id", "question_id", "question_type",
                                 "correct", "time_sec", "tab_switches"])
df.to_csv("data/responses.csv", index=False)
print(f"{len(df)} réponses simulées pour {N_STUDENTS} étudiants -> data/responses.csv")
