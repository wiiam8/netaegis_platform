# projet-gnn-ids

Projet de détection d'intrusions réseau par graphes de neurones.

## Installation sous WSL2

Depuis le terminal WSL2, placez-vous dans le dépôt, créez un environnement virtuel et installez les dépendances :

```bash
python3 --version  # Python 3.10 ou supérieur
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pour PyTorch, choisissez au besoin la commande d'installation adaptée à votre matériel et à votre version de CUDA dans la documentation officielle de PyTorch avant d'installer les autres dépendances.

## Données factices

Sous PowerShell, créez l'environnement, installez les dépendances puis générez `data/interim/fake_flows.parquet` :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.data.fake
```

## Pipeline données

Guide complet : [docs/DONNEES.md](docs/DONNEES.md).

**Récupérer les données (elles ne sont pas sur GitHub).** Chacun les régénère en local :

1. Télécharger `GeneratedLabelledFlows.zip` (CIC-IDS2017) et le décompresser dans
   `data/raw/GeneratedLabelledFlows/TrafficLabelling/` (8 CSV).
2. Lancer, dans cet ordre :

```powershell
python -m src.data.build --force
python -m src.data.folds
python -m src.data.p2
python -m src.data.relabel
python -m src.data.redundancy
python -m src.data.verify_final
```

3. Dans le code, charger les données avec `src/data/access.py`
   (`load_split`, `feature_names`, `multiclass_classes`, `get_fold`, `load_p2`),
   sans chemin en dur.

Chiffres de contrôle : 2 827 677 lignes dans `clean.parquet` ; train 1 515 755,
val 151 714, test 882 784.
Depuis la racine du dépôt sous PowerShell, la commande unique exécute nettoyage, horodatages, split final,
normalisation et diagnostic de fuite. Les étapes dont toutes les sorties existent sont ignorées ; `--force`
les régénère.

Sorties principales : `data/interim/clean_raw.parquet`, `data/interim/clean.parquet`,
`data/processed/{train,val,test,meta}.parquet`, `configs/classes.yaml`, `models/scaler.joblib`,
`models/features.json`, `reports/leakage_report.{md,csv}`, `reports/leakage_histogram.png` et
`reports/data_card.md`.

```powershell
python -m pip install -r requirements.txt
python -m src.data.build
python -m src.data.build --force
```

## M3 : auto-supervisé, dashboard, démo Zeek

Partie M3 du guide (masked autoencoder inspiré de GraphIDS, dashboard Streamlit, démo Zeek sur un jour).
Détails, choix et limites : [docs/M3.md](docs/M3.md). Configuration : `configs/m3.yaml` (aucun chemin en dur).

**Ce que fait M3**

- `src/models/ssl_mae.py`, `ssl_train.py` : MAE Transformer entraîné sur le bénin du train, score d'anomalie = erreur de
  reconstruction, seuil choisi sur la validation, plusieurs graines, prédictions au format commun.
- `src/zeek/` : lecteur `conn.log`, mapping de features CIC/Zeek, transfert de labels, démo batch.
- `app/` : dashboard Streamlit (vue d'ensemble, flux et hôtes suspects, graphe, résultats des modèles, scores et seuil,
  explications, démo Zeek).

**Faire tourner M3 avec les vraies données** (PowerShell, depuis la racine du dépôt, venv activé)

```powershell
python -m pip install -r requirements.txt
python -m src.models.check_real                 # diagnostic : dit ce qui manque et la commande pour le corriger
python -m src.models.check_real --run --seeds 42 --epochs 5   # essai rapide (embeddings factices + MAE)
python -m streamlit run app/streamlit_app.py    # source « Réel (test) »
```

`check_real` exige que les splits de M4 existent (`data/processed/{train,val,test}.parquet`, voir « Pipeline données »).
Tant que l'encodeur de M1 n'est pas livré, le MAE tourne sur des embeddings factices (règle R1) : résultats de
développement, non publiables. Quand M1 livre ses embeddings dans `data/processed/embeddings/egraphsage/<split>.npz` :
`python -m src.models.ssl_train --source real --encoder egraphsage`.

**Essayer sans données réelles** (jeu factice de M4)

```powershell
python -m src.data.fake
python -m src.models.embeddings --dummy --source fake
python -m src.models.ssl_train --source fake --seeds 42 --epochs 5
python -m src.models.fake_predictions
python -m streamlit run app/streamlit_app.py    # source « Factice »
```

**Démo Zeek** (un jour à la fois ; Zeek sous WSL2 ou Docker, PCAP téléchargé à part)

```powershell
python -m src.zeek.run_zeek --pcap data/zeek/Friday-WorkingHours.pcap
python -m src.zeek.feature_cost --source real
python -m src.zeek.demo_batch --conn-log data/zeek/Friday-WorkingHours/conn.log
```

**Tests** : `python -m pytest tests/test_m3_*.py`

## Structure

```text
configs/              Configuration YAML du projet
data/raw/             Données sources (non versionnées)
data/interim/         Données intermédiaires (non versionnées)
data/processed/       Données préparées (non versionnées)
src/data/             Chargement et préparation des données
src/graph/            Construction et traitement des graphes
src/models/           Modèles
src/eval/             Évaluation
src/explain/          Explicabilité
src/zeek/             Intégration Zeek
src/utils/            Utilitaires partagés
app/                  Application (dashboard Streamlit, M3)
tests/                Tests
reports/              Rapports générés
```

## Règles de travail

- Ne pas coder de chemin de données en dur : déclarer les chemins et paramètres dans `configs/*.yaml` et les charger depuis la configuration.
- Chaque membre travaille sur sa propre branche.
- Toute modification doit être proposée dans une pull request (PR) relue avant intégration.


## Projet complet (E1–E7, explications, robustesse)

Pipeline entier codé et testé sur données synthétiques au schéma réel. Mode d'emploi, commandes pour les vraies données, décisions à valider
et limites : voir [`docs/PROJET.md`](docs/PROJET.md).

```powershell
python -m src.data.synthetic                                              # données de test au schéma réel
python -m src.experiments.run e1 e2 e3 e4 e5 e6 e7 --source synthetic --quick
python -m src.explain.shap_analysis --model xgboost --task multi --source synthetic
python -m src.explain.gnn_explainer --source synthetic
python -m src.eval.robustness --source synthetic
python -m pytest -q
```


## NetAegis : la plateforme web (remplace Streamlit)

API FastAPI + console web (accueil, vue d'ensemble, direct 24/7, analyse de PCAP/CSV, incidents, modèles, capteurs, administration).
Mode d'emploi, 24/7, entraînement, production et limites : [`docs/PLATEFORME.md`](docs/PLATEFORME.md).

```powershell
pip install torch ; pip install -r requirements-platform.txt
python -m uvicorn netaegis.main:app --port 8000      # puis http://localhost:8000  (admin / netaegis-demo)
python -m pytest -q tests/test_platform.py
docker compose up -d --build                          # production, après avoir rempli .env
```
