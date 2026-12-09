# Guide de démo du code (entretien de jeudi, 17h)

Ce fichier sert à t'y retrouver pendant le partage d'écran. Les numéros de ligne renvoient à `03_model_python/mmbert_vs_modernbert.py`. Pendant la démo, ouvre de préférence ce fichier `.py`, qui est plus lisible que le notebook.

## Ordre conseillé (environ 15 minutes)

| Étape | Fichier | Où | Ce que tu montres | Phrase en anglais |
|---|---|---|---|---|
| 1 | `README.md` | Haut du fichier | La structure du dossier et le pipeline | "Let me start with the structure, labels first, then the model." |
| 2 | `02_annotation_R/Annotation_phrases_francaise.Rmd` | Section *Merge* | La jointure sur la phrase plutôt que sur la position | "Rows were misaligned between annotators, so I join on the sentence text." |
| 3 | Même fichier | Section *Raw agreement and Cohen's kappa* | La fonction kappa | "Kappa corrects agreement for chance, which matters with imbalanced labels." |
| 4 | Même fichier | Section *Extract and export disagreements* | Le `merge`, le `filter` et le type de désaccord | "Every disagreement is exported with its type, then resolved jointly." |
| 5 | `mmbert_vs_modernbert.py` | l. 101, `class MmBertClassifier` | Le vecteur CLS concaténé à l'embedding de source, puis la couche linéaire | "The CLS vector is concatenated with a source vector before the linear head." |
| 6 | Même fichier | l. 311, `load_pdfe_data` | La validation des labels et le split stratifié | "I validate labels and stratify the split so both sets keep the class ratio." |
| 7 | Même fichier | l. 358, `prepare_datasets` | La tokenisation et le padding dynamique (`DataCollatorWithPadding`) | "Padding is done per batch, which is faster than padding everything to 256." |
| 8 | Même fichier | l. 418, `optimize_hyperparameters` | La grid search, `set_seed` et la sélection sur F1 | "Each trial is a full fine-tune, so I kept the grid small." |
| 9 | Même fichier | l. 925, test de McNemar | La comparaison des prédictions appariées | "McNemar tests whether two models make different errors on the same examples." |
| 10 | `03_model_python/run_output.txt` | Bas du fichier | Les résultats et la conclusion de la comparaison | "The gap was not significant, so multilinguality decided." |

## Points faibles à annoncer toi-même

Si tu les annonces avant que l'expert les trouve, ils deviennent des preuves d'esprit critique.

| Point | Où | Ce que tu dis |
|---|---|---|
| Fuite du jeu de test | l. 693 et 710, `load_best_model_at_end=True` avec `eval_dataset=test` | "The best epoch is selected on the test set, so scores are slightly optimistic. I'd add a separate validation split." |
| F1 binaire sur la mauvaise classe | l. 411, `average='binary'` | "This F1 is for class 1, the uninformative class. Macro F1 is the fairer metric, so I report it in the slides." |
| Messages console inversés | l. 311 à 350 | "The console messages swap the label names. The data follow the guidelines, 1 means uninformative." |
| Code peu modulaire | Tout le fichier | "Everything sits in one script with hard-coded paths. In production I'd split it into modules, add a config file, tests and a CLI." |
| Source non utilisée dans le pilote | l. 358, `source_id = 0` partout | "In the pilot there is only one source, so the source vector is constant. The final model uses four sources with one-hot encoding." |

## Questions probables sur le code

| Question | Réponse |
|---|---|
| Pourquoi le token CLS et pas un mean pooling ? | C'est le choix standard en classification de phrases. Un mean pooling serait une expérience facile à ajouter et à comparer. |
| Pourquoi `fp16` ? | L'entraînement va environ deux fois plus vite et prend moitié moins de mémoire sur GPU, sans perte notable de précision. |
| Pourquoi `warmup_ratio=0.1` ? | Le learning rate monte progressivement au début, ce qui évite de dégrader les poids pré-entraînés pendant les premières étapes. |
| Comment rendre le code testable ? | Séparer le chargement, le modèle et l'entraînement en modules. Ajouter des tests unitaires sur la préparation des données et sur la forme des sorties du modèle (`pytest`). |
| Comment le déployer ? | Charger les poids avec `from_pretrained`, exposer un endpoint FastAPI `/classify`, conteneuriser avec Docker et appeler le service en batch. |
