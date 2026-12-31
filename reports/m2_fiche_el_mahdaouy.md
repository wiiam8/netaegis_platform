# Fiche de lecture M2 : El Mahdaouy et al., 2026

**Référence.** A. El Mahdaouy, I. Ait Yahia, S. Oualil, I. Berrada. *Deep Learning for Contextualized NetFlow-Based Network Intrusion Detection: Methods, Data, Evaluation and Deployment.* arXiv:2602.05594 [cs.CR], version 3 du 3 mars 2026 (première version du 5 février 2026).

**Nature de l'article.** C'est un **article de synthèse** (état de l'art). À ma lecture du texte complet, il ne présente aucune expérience originale : tous les chiffres qu'il cite viennent d'autres travaux, que je n'ai pas lus. Son apport pour le projet est donc **méthodologique** (règles d'évaluation, critique des jeux de données, contraintes de déploiement), pas un résultat à reproduire.

*Rédaction : brouillon de M2, à relire avant la soutenance. Paraphrase de l'article, sans citation.*

---

## 1. Le problème posé

La plupart des détecteurs d'intrusion sur flux traitent chaque flux comme un échantillon indépendant. Or beaucoup d'attaques sont réparties sur plusieurs flux, plusieurs machines et plusieurs échelles de temps : reconnaissance puis exploitation, balises périodiques, déplacement latéral, exfiltration lente. Un classifieur par flux ignore cette structure.

L'article ajoute un second problème, la **base-rate fallacy** (Axelsson, 2000) : avec des attaques très rares dans le trafic réel, même un faible taux de faux positifs produit une avalanche d'alertes. Une bonne exactitude par flux ne suffit donc pas.

## 2. La taxonomie proposée : quatre types de contexte

| Dimension | Idée | Dans notre projet |
|---|---|---|
| **Temporel** | séquences et fenêtres de flux (RNN, TCN, Transformers) | fenêtres glissantes causales de 60 s (E4) |
| **Graphe / relationnel** | hôtes et flux comme graphe (GraphSAGE, GAT, GNN hétérogènes ou dynamiques) | cœur du projet : E-GraphSAGE (M1), GraphSAGE/GAT/GCN (M2) |
| **Multimodal** | flux, DNS, TLS, journaux, alertes | hors périmètre (CIC-IDS2017 ne fournit que des flux) |
| **Multi-résolution** | paquet, flux, session, hôte | hors périmètre |

Pour les GNN homogènes, le tableau de l'article liste comme limites le sur-lissage quand la profondeur augmente, et comme exigence d'évaluation une **construction causale du graphe, sans arête ni attribut venant du futur**. Pour les méthodes auto-supervisées sur graphe (famille de GraphIDS), il signale un risque de fuite structurelle : le masquage ne doit pas révéler toute l'adjacence, et une validation entre jeux de données est attendue.

## 3. Ce que dit l'article sur l'évaluation

**Bonnes pratiques recommandées**
- Découpage **chronologique** plutôt qu'aléatoire.
- Normalisation calculée **uniquement sur le train**. (Nuance : la section 3.5 parle de statistiques « par découpage, avec le passé seulement », la section 6.2 d'un ajustement sur le train seul ; notre pratique suit la seconde.)
- Statistiques retardées et masquage causal pour les modèles séquentiels et de graphe.
- **Validation entre jeux de données** différents.
- Métriques complètes : macro-F1, AUROC, précision et rappel à K, taux de fausses alertes, **performance par type d'attaque**, en plus de l'exactitude.

**Constat central.** De nombreux gains rapportés disparaissent dès que l'on impose un découpage chronologique, une normalisation sans fuite et des caractéristiques construites de façon causale. Le contexte aide quand l'attaque a une structure temporelle ou relationnelle mesurable, mais l'ampleur du gain dépend fortement de la rigueur de l'évaluation.

**Défauts des jeux de données.** CIC-IDS-2017 et CSE-CIC-IDS-2018 contiennent des erreurs de labels et une séparation temporelle artificielle entre trafic bénin et attaques. Flood et al. (2024) relèvent six défauts de conception récurrents sur sept jeux de référence. La diversité du jeu (mesurée par le score de Vendi ou la divergence de Jensen-Shannon) est présentée comme un déterminant majeur de la généralisation. Les modèles entraînés sur CIC-IDS-2017 transfèrent mal vers CTU-13 (Cantone et al., 2024).

## 4. Ce que dit l'article sur le déploiement

- **État en flux continu** : fenêtres glissantes, caches par hôte avec durée de vie, élagage ou échantillonnage du graphe, tampons de retard pour les statistiques causales.
- **Coût de calcul** : latence visée inférieure à quelques millisecondes par flux ; quantification et élagage ; GraphSAGE présenté comme plus rapide à l'inférence que les GNN à attention.
- **Dérive des données** : apprentissage continu, auto-supervisé, adaptation par fenêtres.
- **Robustesse adverse** et **confidentialité** (apprentissage fédéré).
- **Intégration opérationnelle** : explications pour les analystes, boucle humaine.

## 5. Règles à appliquer à notre projet

| Règle tirée de l'article | Où dans le projet | État |
|---|---|---|
| Découpage chronologique | split intra-journée 60/15/25 avec écart (M4) | appliqué ; limite : l'attaque d'une journée se retrouve dans train et test |
| Normalisation sur le train seul | normaliseur ajusté sur le train, sauvegardé (M4) | prévu par le guide ; **à confirmer par M4** |
| Graphe causal, sans arête future | `assert_causal` de M1 et de M2, test automatique | appliqué ; fuite résiduelle bornée par le pas (15 s), documentée |
| Seuils et hyperparamètres sur validation | seuil choisi sur val ; accumulation/clipping choisis sur la courbe de val | appliqué ; un diagnostic sur le test a été consulté (déclaré) |
| Métriques complètes, rappel par attaque | PR-AUC, ROC-AUC, TPR@FPR, FPR@TPR, rappel par attaque | appliqué ; macro-F1 et précision à K **à vérifier** dans `m2_summary_v3.csv` |
| Validation entre jeux de données | E5 par groupe (indication seulement) ; second jeu en option | **non réalisé** ; généralisation annoncée comme non démontrée |
| Qualité des labels CIC-IDS-2017 | version corrigée ou limite annoncée (M4) | **à confirmer par M4** ; cas de la classe Bot à éclaircir |
| Base-rate fallacy | FPR à TPR fixé | partiel : voir l'illustration ci-dessous |
| Reproductibilité des GNN | runs déterministes, 5 graines, tests, configs | appliqué (vérifié sur des essais courts, voir la section validité) |
| Auto-supervisé : isolation temporelle, masquage | MAE de M3 (règle R1) | côté M3 |
| Explications pour l'analyste | GNNExplainer (prototype M2, version finale M1) | prototype seulement |

**Illustration de la base-rate fallacy** (calcul de M2, hors article). Précision = TPR·π / (TPR·π + FPR·(1−π)), où π est la part d'attaques. Avec TPR = 0,95 et FPR = 0,0002 (ordre de grandeur de XGBoost dans notre test) : π = 8,27 % (notre test) donne une précision d'environ 0,998 ; π = 0,1 % (hypothèse de trafic réel) donne environ 0,83. Le même détecteur produit donc beaucoup plus de fausses alertes relatives en trafic réel, et notre test, riche en attaques, ne le montre pas. Notre propre test en donne pourtant un aperçu : le jeudi, seulement 0,27 % des flux sont des attaques (335 sur 123 644). Avec un FPR de 0,5 % et un rappel de 0,99 au seuil de validation, XGBoost produit environ 620 fausses alertes pour 330 vraies détections, soit à peu près une alerte vraie sur trois (estimation à partir de taux arrondis ; voir `m2_section_resultats.md`, section 4 bis).

## 6. Liens avec les autres membres

- **M1** : les exigences de la table des GNN (causalité, pas d'attribut futur) correspondent à sa construction causale.
- **M3** : l'article cite une étude de la même équipe sur l'effet des timeouts de flux sur les performances (Idrissi et al., *Future Generation Computer Systems*, 166:107641, 2025). Elle éclaire la différence de découpage des connexions entre CICFlowMeter et Zeek, source du transfert de labels imparfait.
- **M4** : la partie de l'article sur les défauts de CIC-IDS-2017 donne les références pour la section limites.

## 7. Zones d'incertitude

- Les chiffres de performance cités dans l'article (par exemple pour GraphIDS) viennent des publications d'origine, que je n'ai pas relues : ne pas les reprendre sans vérification.
- Notre cas diffère de l'article sur un point : nous utilisons des fichiers CSV de CICFlowMeter, pas des enregistrements NetFlow/IPFIX bruts.
- L'article n'est pas la reproduction d'une expérience : on n'en tire pas de valeur de référence à comparer à nos scores.

## 8. Références sur les défauts de CIC-IDS-2017 (telles que citées par l'article, à vérifier dans les publications d'origine)

- G. Engelen, V. Rimmer, W. Joosen. *Troubleshooting an intrusion detection dataset: the CICIDS2017 case study.* IEEE Security and Privacy Workshops (SPW), 2021.
- M. Lanvin et al. *Errors in the CICIDS2017 dataset and the significant differences in detection performances it makes.* CRiSIS, 2022.
- L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen. *Error prevalence in NIDS datasets: a case study on CIC-IDS-2017 and CSE-CIC-IDS-2018.* IEEE CNS, 2022.
- R. Flood, G. Engelen, D. Aspinall, L. Desmet. *Bad design smells in benchmark NIDS datasets.* IEEE EuroS&P, 2024.
- D. Arp et al. *Dos and don'ts of machine learning in computer security.* USENIX Security, 2022 (source des recommandations sur le découpage et la normalisation).

## 9. Pour la soutenance : questions probables

1. Pourquoi un découpage chronologique, et que se passe-t-il avec un découpage aléatoire ?
2. Votre graphe est-il vraiment causal ? Que reste-t-il comme fuite ? (Réponse : bornée par le pas de 15 s.)
3. Pourquoi les GNN ne battent-ils pas XGBoost ? Que dit l'article des gains de contexte sous évaluation rigoureuse ?
4. Que vaut un score élevé sur CIC-IDS-2017 ? (Labels imparfaits, banc de test, pas de validation entre jeux.)
5. Qu'est-ce que la base-rate fallacy, et comment s'applique-t-elle à vos résultats ?
