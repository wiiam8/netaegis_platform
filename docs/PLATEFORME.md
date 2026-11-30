# NetAegis : la plateforme (API + console web)

NetAegis remplace le prototype Streamlit. C'est une application FastAPI qui sert aussi l'interface web (aucun build front, aucune dépendance CDN).

## Démarrer en 3 commandes

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install torch ; pip install -r requirements-platform.txt
python -m uvicorn netaegis.main:app --port 8000        # 1re mise en route : ~1 min (chargement du modèle)
```

Ouvrir <http://localhost:8000> (page d'accueil) puis **console**. Compte de démonstration : `admin` / `netaegis-demo` (en développement seulement).

## Ce que vous pouvez faire

| Besoin | Où | Détail |
|---|---|---|
| Analyser une capture | Console > Analyser | `.pcap/.pcapng` (flux reconstruits par la plateforme), `.csv` CICFlowMeter, `.parquet`, `.json`. Trois exemples fournis dans `samples/`. |
| Surveiller en continu | Console > Direct 24/7 | Capteurs qui envoient leurs flux à `POST /api/ingest` (clé d'API), ou simulation d'une semaine accélérée. |
| Comprendre une alerte | Analyse > clic sur un flux | Valeurs de Shapley exactes (XGBoost) + position par rapport au trafic bénin. |
| Traiter les incidents | Console > Incidents | Statuts, notes, actions groupées, journal d'audit. |
| Régler la sensibilité | Console > Modèles | Profils strict / équilibré / sensible, calibration sur votre trafic, liste d'exceptions. |
| Rapport | Analyse > PDF / CSV / JSON | |

## Détection

1. **Flux** : PCAP -> flux (extracteur Python, `netaegis/flows/pcap.py`) ou CSV CIC. 69 features (schéma du projet).
2. **Trois détecteurs** : XGBoost (supervisé, multiclasse + binaire), E-GraphSAGE (contexte de voisinage, optionnel), détecteur d'anomalies (flux inconnus).
3. **Seuils** appris sur la validation, par profil. Recalibrables sur du trafic normal de votre réseau.
4. **Incidents** : les flux suspects sont regroupés par (type, source/cible) dans une fenêtre de 15 min. **Un incident ne s'ouvre qu'à partir d'un nombre minimal de flux par type** (`netaegis/incidents.py: MIN_FLOWS`). Sans ce seuil, un hôte légitime bruyant produisait ~450 incidents par semaine pour 16 vraies campagnes ; avec, le test de semaine donne une vingtaine d'incidents. Compromis : une attaque très lente (moins de N flux par quart d'heure) n'ouvre pas d'incident, mais ses flux restent visibles.

## Le problème « 24 h/24, 7 j/7 »

CIC-IDS2017 ne contient que des heures de bureau (lundi-vendredi). Ce que la plateforme fait pour ne pas en dépendre :

- **Aucune feature temporelle** dans les modèles (ni heure, ni jour) : pas de biais « il fait jour donc c'est normal ».
- **Simulateur de semaine complète** (`netaegis/sim/week.py`) : trafic de bureau, nuits calmes, week-ends, sauvegardes nocturnes, 14 campagnes d'attaques cachées. Sert à entraîner (démo) et à tester le flux continu.
- **Volume attendu par heure de semaine**, appris en continu (semaine / week-end) : alerte « chute » ou « pic » de trafic, alerte « capteur silencieux ».
- **Dérive (PSI)** des scores par rapport à la validation : signale quand le trafic n'a plus la même forme que l'entraînement.
- **Moteur sans dépendance à l'horloge** : le temps est celui des flux, donc un trou de capture, un rejeu ou un capteur en retard ne cassent pas les fenêtres. Les lots rejoués sont dédupliqués par `flow_id`.
- **Calibration sur votre trafic** (Console > Modèles) : c'est la vraie solution. Les nuits d'un vrai réseau ne ressemblent pas à celles d'une simulation.

## Entraîner les modèles

```powershell
# démonstration (données simulées, quelques minutes, déjà fait dans models/netaegis)
python -m netaegis.ml.train --source sim --out models/netaegis
# vraies données CIC-IDS2017
python -m netaegis.ml.train --source cic --csv-dir data/raw/GeneratedLabelledFlows/TrafficLabelling --out models/netaegis
```

Le split est chronologique (60 / 15 / 25 % par segment jour-classe), les seuils sont calibrés sur la validation, jamais sur le test. Redémarrez ensuite le serveur.

## Production

```bash
cp .env.example .env     # remplir NETAEGIS_SECRET (>= 32 car.) et NETAEGIS_ADMIN_PASSWORD (>= 12 car.)
docker compose up -d --build
```

- En `NETAEGIS_ENV=production` le serveur **refuse de démarrer** sans secret ni mot de passe forts.
- Jetons signés (JWT), mots de passe hachés, rôles viewer / analyst / admin, clés de capteurs hachées, journal d'audit, limites de taille d'upload, en-têtes de sécurité (CSP stricte), `/metrics` Prometheus, webhook d'alerte.
- Un seul worker : l'état du moteur temps réel est en mémoire. Pour plusieurs répliques il faut un bus (Redis) : non fait.
- HTTPS : à placer derrière un reverse proxy (Caddy, Nginx, Traefik).
- `DATABASE_URL` accepte PostgreSQL ; SQLite par défaut.

## Limites à connaître (honnêteté)

- **Les modèles livrés sont des modèles de démonstration**, entraînés sur du trafic simulé (PR-AUC ~0,999 : la simulation est facile). Ces chiffres ne disent rien de la performance sur CIC-IDS2017 ni sur votre réseau. Réentraînez et calibrez.
- Le checkpoint E-GraphSAGE livré a été entraîné en 2 secondes sur la simulation : il montre que la chaîne fonctionne, pas qu'il apporte quelque chose. En `NETAEGIS_USE_GNN=0` le moteur utilise seulement XGBoost et le détecteur d'anomalies. Voir aussi `docs/PROJET.md` : les GNN n'utilisaient presque pas la structure sur les données synthétiques.
- L'extracteur PCAP reconstruit une partie des features CIC de façon approximative (pas de CICFlowMeter) : les scores sur un PCAP ne sont pas strictement comparables à ceux d'un CSV CIC.
- Zeek `conn.log` n'est pas accepté directement par l'analyse de fichiers (23 features sur 69) ; voir `docs/M3.md` pour la démonstration Zeek.
- Non testé : charge réelle (> quelques centaines de milliers de flux par lot), PostgreSQL, plusieurs capteurs simultanés, et tout ce qui touche à de vraies données.

## Dépannage

- **`XGBoostError: input stream corrupted` / `BundleError` au démarrage** : les modèles ont été entraînés avec d'autres versions de xgboost / scikit-learn que les vôtres. Les modèles XGBoost sont désormais sauvegardés en UBJSON (portable) ; pour les objets scikit-learn, si le fichier reste illisible : en développement, le serveur entraîne tout seul un modèle de démonstration dans `data/platform/models_auto` (≈ 1 min, une fois) ; sinon lancez `python -m netaegis.ml.train --source sim --no-gnn`. En production (`NETAEGIS_ENV=production`) l'entraînement automatique est désactivé pour ne jamais remplacer un modèle réel par une démo : `NETAEGIS_AUTO_TRAIN=1` pour le forcer.

## Détection en temps réel : brancher un capteur

La plateforme reçoit des flux sur `POST /api/ingest` avec une clé d'API. L'agent `netaegis/agent/sensor.py` fabrique ces flux à partir du trafic réel :

```bash
# 1. Console > Capteurs & API > « créer la clé » (elle n'est affichée qu'une fois)
# 2a. capture directe sur une machine Linux (root) : fichiers de 30 s, envoi dès qu'un fichier est fermé
sudo python -m netaegis.agent.sensor --url https://netaegis.example.com --key na_xxx --iface eth0 --delete
# 2b. ou surveillance d'un dossier alimenté par votre propre sonde (tcpdump -G 30, miroir de port, TAP…)
python -m netaegis.agent.sensor --url ... --key na_xxx --watch /var/captures
# 2c. démonstration : rejeu accéléré d'une capture comme si elle arrivait en direct
python -m netaegis.agent.sensor --key na_xxx --pcap samples/demo_capture.pcap --speed 60 --window 30 --shift-to-now
```

Testé : le rejeu de `samples/demo_capture.pcap` (785 flux) fait apparaître en direct, dans la console, les 3 incidents attendus (DDoS, SSH-Patator, PortScan).
Les incidents arrivent aussi par `GET /api/live/stream` (SSE) et par webhook (`NETAEGIS_WEBHOOK_URL`).

**Ce que « temps réel » veut dire ici.** La détection a lieu environ 30 s à 1 min après la fin d'un flux (durée d'un fichier de capture + reconstruction + lot), pas paquet par paquet. Un flux à cheval sur deux fichiers est coupé en deux. Pour un NIDS en ligne à haut débit il faudrait un capteur dédié (Zeek, CICFlowMeter, Suricata) qui exporte les flux ; l'API les accepte tels quels du moment qu'ils portent les 69 features.
**Non testé** : capture `--iface` sur une vraie interface (pas de tcpdump ni de root dans mon environnement), débit soutenu, perte de paquets.
**Point d'honnêteté sur la précision** : les 69 features d'un PCAP sont reconstruites par notre extracteur, pas par CICFlowMeter ; les scores ne sont donc pas strictement ceux du CSV CIC. Calibrez sur votre trafic.
