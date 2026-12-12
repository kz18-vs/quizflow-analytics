# QuizFlow Analytics

Analyse de données et prédiction des étudiants en difficulté, en complément de l'application mobile [QuizFlow](https://github.com/kz18-vs/quizflow_app).

>  **Les données sont simulées** (`generate_data.py`) : 300 étudiants, 4 quiz de 10 questions, 12 000 réponses. Les résultats illustrent la méthode, pas un cas réel.

## Problème
Peut-on repérer tôt, à partir des 3 premiers quiz, les étudiants qui seront en difficulté (< 50 %) au quiz suivant ? Quelles questions posent le plus de problèmes ?

## Données
Une ligne = une réponse : `student_id, quiz_id, question_id, question_type, correct, time_sec, tab_switches`.

## Méthode
1. **Difficulté des questions** : taux de réussite et temps moyen par question et par type.
2. **Features par étudiant** (quiz 1 à 3 uniquement, pour éviter toute fuite de données) : score moyen, temps moyen, changements d'écran, progression.
3. **Cible** : score au quiz 4 < 50 %.
4. Séparation train/test stratifiée (75/25), comparaison régression logistique / Random Forest.

## Résultats
| Modèle | AUC |
|---|---|
| Régression logistique | 0,88 |
| Random Forest | 0,88 |

Accuracy ≈ 79 % sur le jeu de test. Voir `figures/`.

## Lancer le projet
```bash
pip install -r requirements.txt
python generate_data.py
python analysis.py
streamlit run app.py
```

## Limites et pistes
- Données simulées : à remplacer par de vraies données exportées de Firebase.
- Peu de features ; on pourrait ajouter le type de question, l'heure, le nombre de tentatives.
- Piste : système de recommandation de quiz.
Démo en ligne : https://ton-lien.streamlit.app
