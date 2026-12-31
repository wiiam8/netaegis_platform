# M2 : section résultats (brouillon)

Auteur : M2 (évaluation). À relire par l'équipe avant assemblage du rapport final.

## 1. Protocole

- **Test** : 631 557 flux, dont 52 200 attaques (8,27 %), identique pour tous les modèles.
- **Graines** : 42 à 46 (5 par modèle). XGBoost et Random Forest disposent de 10 graines dans le tableau 2 ; les comparaisons appariées (tableau 3) n'utilisent que les graines 42 à 46.
- **GNN (GraphSAGE, GAT, GCN)** : graphe d'hôtes (représentation A), fenêtres causales de 60 s avec un pas de 15 s, 25 % du train, accumulation de 8 snapshots par pas de gradient, clipping à 1,0, 15 époques au plus, early stopping (patience 5), exécution déterministe (1 thread, algorithmes déterministes). Le seuil de décision est choisi sur la validation.
- **Incertitude** : bootstrap apparié par blocs temporels de 5 minutes (162 blocs non vides), 2000 tirages, sur la **différence** de métrique entre deux modèles. Deux intervalles à 95 % : blocs seuls, puis blocs et graines rééchantillonnés. Correction de Holm sur 16 comparaisons (dont 2 pour E4), par métrique.
- **E4** : GCN réentraîné avec une fenêtre causale de 300 s, pas de glissement de 75 s (W/4), et avec une fenêtre de 15 s, pas de 15 s. Même protocole que les runs à 60 s (5 graines, 25 % du train, 15 époques au plus, patience 5, accumulation 8, clipping 1,0, exécution déterministe).

## 2. Résultats globaux (moyenne ± écart-type sur les graines)

| Modèle | PR-AUC | TPR @ FPR 1 % | FPR @ TPR 95 % |
|---|---|---|---|
| XGBoost (10 graines) | 0,9936 ± 0,0004 | 0,9881 ± 0,0003 | 0,0002 ± 0,0000 |
| GCN | 0,9896 ± 0,0020 | 0,9831 ± 0,0031 | 0,0009 ± 0,0011 |
| Random Forest (10 graines) | 0,9885 ± 0,0002 | 0,9818 ± 0,0013 | 0,0005 ± 0,0000 |
| GAT | 0,9852 ± 0,0048 | 0,9653 ± 0,0182 | 0,0041 ± 0,0080 |
| E-GraphSAGE (M1, hôtes) | 0,9671 ± 0,0059 | 0,9356 ± 0,0041 | 0,0219 ± 0,0126 |
| GraphSAGE | 0,9665 ± 0,0143 | 0,9349 ± 0,0828 | 0,0180 ± 0,0261 |
| MLP sans graphe (M1) | 0,7145 ± 0,0414 | 0,4109 ± 0,0592 | 0,1632 ± 0,0230 |

Le F1 n'est pas comparé : il dépend d'un seuil qui varie d'une graine à l'autre (écarts-types de 0,07 à 0,13 pour les GNN).

## 2 bis. Test complet et test strict

Le test strict (`seen_in_train == False`, défini par M4) retire les flux dont le vecteur est identique à un flux du train. D'après M4, la part de flux identiques au train vaut 22,7 % pour le bénin, 98,5 % pour PortScan, 45 % pour SSH-Patator et 31 % pour FTP-Patator. **Le test strict n'est donc pas seulement plus difficile : sa composition diffère** (très peu de PortScan, moins de bénin), ce qui peut faire monter ou descendre un score.

| Modèle | PR-AUC complet | PR-AUC strict | TPR @ FPR 1 % complet | TPR @ FPR 1 % strict |
|---|---|---|---|---|
| XGBoost (10 graines) | 0,9936 | 0,9872 | 0,9881 | 0,9784 |
| GCN | 0,9896 | 0,9849 | 0,9831 | 0,9761 |
| Random Forest (10 graines) | 0,9885 | 0,9790 | 0,9818 | 0,9759 |
| GAT | 0,9852 | 0,9817 | 0,9653 | 0,9748 |
| E-GraphSAGE (M1) | 0,9671 | 0,9590 | 0,9356 | 0,9240 |
| GraphSAGE | 0,9665 | 0,9743 | 0,9349 | 0,9518 |
| MLP sans graphe (M1) | 0,7145 | 0,7650 | 0,4109 | 0,5971 |

Lectures (valeurs ponctuelles, moyennes sur 5 graines sauf mention) :
- **L'écart entre arbres et GNN se resserre sur le test strict.** Les arbres perdent plus que les GNN (PR-AUC : XGBoost −0,006, Random Forest −0,010, GCN −0,005, GAT −0,004). GCN (0,985) est à 0,002 d'XGBoost (0,987), et GCN et GAT dépassent le Random Forest (0,985 et 0,982 contre 0,979). En TPR à FPR 1 %, XGBoost, GCN, Random Forest et GAT sont entre 0,975 et 0,978.
- **Le gain apparent du graphe chez M1 est plus petit sur le test strict** : +0,19 de PR-AUC (0,959 contre 0,765) au lieu de +0,25, et +0,33 de TPR à FPR 1 % au lieu de +0,52.
- **Recoupement avec M1** : ses TPR à FPR 1 % sur le test strict (0,924, 0,886 et 0,597) concordent avec les valeurs de M2.
- **Précautions** : aucun intervalle de confiance sur le test strict (le bootstrap apparié n'a été fait que sur le test complet) ; pas de version stricte du FPR@TPR 95 % ni du F1 ; 5 graines. Ces écarts ne permettent pas de conclure à une supériorité des GNN. Les lignes `xgb_bin_v2a` et `xgb_bin_v2b` du résumé portent sur un autre jeu de test (87 589 attaques) et ne sont pas comparables.

## 3. Comparaisons appariées (différence A moins B, PR-AUC)

| A | B | Δ | IC 95 % (blocs + graines) | p (Holm) |
|---|---|---|---|---|
| GCN | XGBoost | −0,0041 | [−0,0244 ; +0,0012] | 1,000 |
| GAT | XGBoost | −0,0084 | [−0,0451 ; −0,0009] | 0,143 |
| GraphSAGE | XGBoost | −0,0272 | [−0,1055 ; −0,0052] | 0,060 |
| GCN | Random Forest | +0,0011 | [−0,0151 ; +0,0078] | 1,000 |
| GAT | Random Forest | −0,0033 | [−0,0349 ; +0,0039] | 1,000 |
| GraphSAGE | Random Forest | −0,0220 | [−0,0973 ; +0,0008] | 0,649 |
| E-GraphSAGE (M1) | XGBoost | −0,0266 | [−0,0824 ; −0,0067] | 0,070 |
| GCN | E-GraphSAGE (M1) | +0,0225 | [−0,0007 ; +0,0708] | 0,649 |
| GAT | E-GraphSAGE (M1) | +0,0181 | [−0,0112 ; +0,0602] | 1,000 |
| GraphSAGE | E-GraphSAGE (M1) | −0,0006 | [−0,0706 ; +0,0414] | 1,000 |
| E-GraphSAGE (M1) | MLP sans graphe (M1) | +0,2526 | [+0,1014 ; +0,4302] | **0,016** |
| GCN | GAT | +0,0044 | [−0,0024 ; +0,0255] | 1,000 |
| GCN | GraphSAGE | +0,0231 | [+0,0028 ; +0,0895] | 0,180 |
| GAT | GraphSAGE | +0,0187 | [−0,0059 ; +0,0811] | 1,000 |
| GCN, fenêtre 5 min | GCN, fenêtre 60 s | −0,0078 | [−0,0644 ; +0,0124] | 1,000 |
| GCN, fenêtre 5 min | XGBoost | −0,0119 | [−0,0763 ; +0,0022] | 1,000 |

Seule comparaison significative après correction de Holm (16 comparaisons par métrique) : E-GraphSAGE contre le MLP sans graphe de M1, en PR-AUC et en FPR@TPR95 % (p Holm = 0,016 dans les deux cas). Pour la valeur de cet écart, voir les réserves de la section 6.

### E4 : fenêtre de 5 minutes contre 60 s (GCN seulement)

| Métrique | 5 min − 60 s (GCN) : Δ [IC 95 %] | 5 min (GCN) − XGBoost : Δ [IC 95 %] |
|---|---|---|
| PR-AUC | −0,0078 [−0,0644 ; +0,0124] | −0,0119 [−0,0763 ; +0,0022] |
| TPR @ FPR 1 % | −0,0429 [−0,1781 ; +0,0095] | −0,0481 [−0,1967 ; +0,0030] |
| FPR @ TPR 95 % | +0,0069 [−0,0053 ; +0,0244] | +0,0076 [−0,0003 ; +0,0280] |

Les six comparaisons ont une p-value corrigée (Holm) de 1,000. **Aucune amélioration détectable avec la fenêtre de 5 minutes** ; les estimations vont même dans le sens d'une légère dégradation (PR-AUC d'environ 0,982 contre 0,990, valeur déduite de la différence), non significative. Conditions et limites : un seul modèle (GCN) ; la fenêtre de 60 s a été fixée a priori par la décision de l'équipe, non choisie sur la validation (aucun score de validation n'a été conservé pour comparer les deux fenêtres) : la fenêtre de 5 minutes est donc une analyse de sensibilité sur le test, qui ne modifie pas le choix retenu ; le cas « sans fenêtre » n'est pas évalué, son sens n'étant pas décidé à quatre.

**Sensibilité à la fenêtre (GCN seul, 5 graines, moyenne ± écart-type).**

| Fenêtre (pas) | PR-AUC | TPR @ FPR 1 % |
|---|---|---|
| 15 s (15 s) | 0,9264 ± 0,0494 | 0,8172 ± 0,1504 |
| 60 s (15 s), référence | 0,9896 ± 0,0020 | 0,9831 ± 0,0031 |
| 5 min (75 s) | 0,9817 ± 0,0200 | 0,9402 ± 0,0809 |

Le contexte de 15 s est en retrait en estimation ponctuelle, avec une forte dispersion entre graines ; 5 min n'améliore pas 60 s (bootstrap apparié ci-dessus). **Aucun bootstrap apparié n'a été fait pour 15 s** : cette ligne reste descriptive. La fenêtre de 60 s a été fixée a priori. Limite : le rapport pas/fenêtre diffère (15/15, 15/60, 75/300), donc la comparaison ne sépare pas l'effet de la fenêtre de celui du pas.

## 4. Recall par attaque (au seuil de décision de chaque famille de modèles, moyenne sur 5 graines)

| Classe (flux de test) | XGBoost | RF | GCN | GAT | GraphSAGE | E-GraphSAGE (M1) |
|---|---|---|---|---|---|---|
| PortScan (20 046) | 1,000 | 0,998 | 0,829 | 0,980 | 0,360 | 0,996 |
| DoS Hulk (14 152) | 0,991 | 0,986 | 0,997 | 0,992 | 0,896 | 0,669 |
| DDoS (12 501) | 0,998 | 0,997 | 1,000 | 1,000 | 0,904 | 0,789 |
| FTP-Patator (1 579) | 0,996 | 0,997 | 0,993 | 0,999 | 0,998 | 0,999 |
| DoS Slowhttptest (1 205) | 0,998 | 0,916 | 0,883 | 0,883 | 0,885 | 0,894 |
| SSH-Patator (1 192) | 0,990 | 0,975 | 0,723 | 0,656 | 0,743 | 0,995 |
| DoS slowloris (714) | 0,990 | 0,982 | 0,883 | 0,855 | 0,721 | 0,996 |
| Bot (476) | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,117 |
| Web Attack - Brute Force (260) | 1,000 | 1,000 | 0,941 | 0,932 | 0,938 | 0,942 |
| Web Attack - XSS (66) | 0,970 | 0,906 | 0,858 | 0,821 | 0,858 | 0,827 |
| Infiltration (9) | non interprété | | | | | |

Seuils de décision : fixe à 0,5 pour E-GraphSAGE (M1), maximisant le F1 sur la validation (par graine) pour les GNN de M2, calibré pour XGBoost (M4) : ils ne sont pas comparables entre familles. Ces recalls n'ont pas d'intervalle de confiance. Web Attack - XSS (66 flux) se lit avec prudence ; Infiltration (9 flux) n'est pas interprétable.

## 4 bis. Performance par jour (prédictions existantes, sans réentraînement)

Le test est le dernier quart de chaque journée (5 jours, du lundi 3 au vendredi 7 juillet 2017). Les attaques diffèrent d'un jour à l'autre : lundi, aucune ; mardi, FTP-Patator (1 579 flux) et SSH-Patator (1 192) ; mercredi, DoS Hulk (14 152), Slowhttptest (1 205) et slowloris (714) ; jeudi, Web Brute Force (260), XSS (66) et Infiltration (9), soit **335 attaques sur 123 644 flux (0,27 %)** ; vendredi, PortScan (20 046), DDoS (12 501) et Bot (476). Un écart entre jours reflète donc autant la composition des attaques que la stabilité d'un modèle.

**PR-AUC par jour** (moyenne ± écart-type sur 5 graines ; lundi sans attaque, donc non défini)

| Modèle | Mar. 04 | Mer. 05 | Jeu. 06 | Ven. 07 |
|---|---|---|---|---|
| XGBoost | 0,997 ± 0,000 | 0,997 ± 0,000 | 0,963 ± 0,005 | 0,997 ± 0,000 |
| RF | 0,988 ± 0,001 | 0,993 ± 0,001 | 0,860 ± 0,016 | 0,990 ± 0,000 |
| GCN | 0,972 ± 0,011 | 0,990 ± 0,005 | 0,922 ± 0,041 | 0,997 ± 0,000 |
| GAT | 0,977 ± 0,012 | 0,987 ± 0,006 | 0,879 ± 0,023 | 0,995 ± 0,001 |
| GraphSAGE | 0,984 ± 0,012 | 0,982 ± 0,007 | 0,932 ± 0,042 | 0,994 ± 0,003 |
| E-GraphSAGE (M1) | 0,997 ± 0,002 | 0,980 ± 0,011 | 0,875 ± 0,047 | 0,992 ± 0,002 |

**Rappel au seuil choisi sur la validation**

| Modèle | Mar. 04 | Mer. 05 | Jeu. 06 | Ven. 07 |
|---|---|---|---|---|
| XGBoost | 0,994 ± 0,001 | 0,992 ± 0,000 | 0,992 ± 0,001 | 0,985 ± 0,000 |
| RF | 0,987 ± 0,000 | 0,981 ± 0,001 | 0,975 ± 0,002 | 0,983 ± 0,000 |
| GCN | 0,877 ± 0,056 | 0,984 ± 0,010 | 0,899 ± 0,043 | 0,882 ± 0,200 |
| GAT | 0,851 ± 0,063 | 0,978 ± 0,008 | 0,887 ± 0,005 | 0,973 ± 0,027 |
| GraphSAGE | 0,889 ± 0,107 | 0,888 ± 0,081 | 0,898 ± 0,047 | 0,561 ± 0,295 |
| E-GraphSAGE (M1) | 0,998 ± 0,004 | 0,700 ± 0,217 | 0,905 ± 0,026 | 0,905 ± 0,008 |

**Taux de fausses alertes (FPR) au seuil de validation**, lundi compris (journée sans aucune attaque)

| Modèle | Lun. 03 | Mar. 04 | Mer. 05 | Jeu. 06 | Ven. 07 |
|---|---|---|---|---|---|
| XGBoost | 0,005 | 0,003 | 0,004 | 0,005 | 0,004 |
| RF | 0,013 | 0,010 | 0,012 | 0,010 | 0,011 |
| GCN | 0,000 | 0,001 | 0,002 | 0,000 | 0,000 |
| GAT | 0,000 | 0,001 | 0,002 | 0,055 ± 0,066 | 0,001 |
| GraphSAGE | 0,000 | 0,001 | 0,001 | 0,000 | 0,001 |
| E-GraphSAGE (M1) | 0,006 | 0,001 | 0,002 | 0,008 | 0,004 |

Lectures :
- **Classement versus seuil.** Le vendredi, le PR-AUC des GNN (0,994 à 0,997) égale celui des arbres, alors que leur rappel au seuil varie de 0,56 (GraphSAGE) à 0,97 (GAT) avec de grands écarts entre graines. Même constat pour E-GraphSAGE le mercredi (PR-AUC 0,980, rappel 0,70). Les GNN classent donc bien les flux ; une partie de leur retard en rappel vient du **seuil** choisi sur la validation, pas du pouvoir de classement. Les recalls par attaque de la section 4 sont à lire avec cette réserve.
- **Points de fonctionnement non comparables.** Les arbres opèrent à un FPR de 0,3 à 1,3 % avec un rappel élevé, les GNN à un FPR proche de 0 avec un rappel plus faible : les seuils ne sont pas choisis de la même façon. Pour comparer, il faut des mesures à FPR ou TPR fixé (TPR@FPR, FPR@TPR), pas le rappel et le FPR bruts de ce tableau (elles sont données plus bas).
- **Jeudi** est le jour le plus difficile pour tous (PR-AUC de 0,86 à 0,96), mais il ne compte que 335 attaques, surtout du Web Brute Force : écarts peu fiables. GAT y a une graine avec un FPR élevé (0,055 ± 0,066).
- **Lundi** mesure directement les fausses alertes sur du trafic entièrement bénin (127 538 flux) : environ 0,5 % pour XGBoost (de l'ordre de 640 flux), 1,3 % pour le Random Forest (environ 1 660), 0,6 % pour E-GraphSAGE, moins de 0,05 % pour les trois GNN (arrondi à 0,000). Ordres de grandeur calculés à partir de taux arrondis.
- **Base-rate fallacy sur nos propres données.** Jeudi, avec 0,27 % d'attaques, un FPR de 0,5 % et un rappel de 0,99 donnent environ 620 fausses alertes pour 330 vraies détections pour XGBoost, soit une alerte vraie sur trois ; pour le Random Forest, environ une sur cinq (estimation à partir de taux arrondis).


**Mesures à FPR global fixé (1 %), comparables entre familles de modèles.** Pour chaque modèle et chaque graine, le seuil est calé pour que 1 % de l'ensemble du bénin du test soit signalé, puis on lit le TPR et le FPR par jour. Le seuil est lu sur le test : c'est un **diagnostic** « à FPR égal », pas un réglage opérationnel.

TPR par jour (moyenne ± écart-type sur 5 graines)

| Modèle | Mar. 04 | Mer. 05 | Jeu. 06 | Ven. 07 |
|---|---|---|---|---|
| XGBoost | 0,997 ± 0,000 | 0,994 ± 0,001 | 0,995 ± 0,001 | 0,985 ± 0,000 |
| RF | 0,985 ± 0,002 | 0,978 ± 0,003 | 0,970 ± 0,004 | 0,983 ± 0,000 |
| GCN | 0,940 ± 0,043 | 0,987 ± 0,006 | 0,934 ± 0,040 | 0,985 ± 0,000 |
| GAT | 0,809 ± 0,173 | 0,977 ± 0,012 | 0,915 ± 0,052 | 0,973 ± 0,027 |
| GraphSAGE | 1,000 ± 0,000 | 0,979 ± 0,007 | 0,943 ± 0,045 | 0,908 ± 0,130 |
| E-GraphSAGE (M1) | 1,000 ± 0,000 | 0,925 ± 0,072 | 0,954 ± 0,038 | 0,935 ± 0,036 |

FPR par jour au même seuil global

| Modèle | Lun. 03 | Mar. 04 | Mer. 05 | Jeu. 06 | Ven. 07 |
|---|---|---|---|---|---|
| XGBoost | 0,013 ± 0,000 | 0,007 ± 0,000 | 0,010 ± 0,000 | 0,009 ± 0,000 | 0,010 ± 0,000 |
| RF | 0,011 ± 0,002 | 0,008 ± 0,001 | 0,010 ± 0,001 | 0,009 ± 0,001 | 0,009 ± 0,000 |
| GCN | 0,000 ± 0,000 | 0,004 ± 0,002 | 0,007 ± 0,003 | 0,035 ± 0,004 | 0,001 ± 0,000 |
| GAT | 0,000 ± 0,000 | 0,001 ± 0,002 | 0,004 ± 0,005 | 0,039 ± 0,008 | 0,001 ± 0,001 |
| GraphSAGE | 0,001 ± 0,001 | 0,008 ± 0,002 | 0,014 ± 0,004 | 0,020 ± 0,008 | 0,005 ± 0,002 |
| E-GraphSAGE (M1) | 0,012 ± 0,002 | 0,002 ± 0,001 | 0,005 ± 0,002 | 0,022 ± 0,004 | 0,007 ± 0,001 |

Lectures :
- **Une grande partie du retard au seuil de validation était un effet de seuil.** À FPR égal, le TPR du vendredi passe de 0,882 à 0,985 pour GCN (égal à XGBoost) et de 0,561 à 0,908 pour GraphSAGE. Les écarts par jour se resserrent nettement.
- **Les arbres restent devant mardi et jeudi** pour GCN et GAT (mardi : GCN 0,940, GAT 0,809 ± 0,173 contre 0,997 ; jeudi : 0,934 et 0,915 contre 0,995), avec beaucoup de variabilité entre graines. Jeudi ne compte que 335 attaques. GraphSAGE et E-GraphSAGE atteignent 1,000 mardi (FTP-Patator et SSH-Patator), au niveau d'XGBoost.
- **Les fausses alertes ne se répartissent pas pareil.** Au même seuil global, les arbres produisent 0,7 à 1,3 % de fausses alertes chaque jour, alors que les GNN en produisent presque aucune lundi et vendredi (0,000 à 0,001 pour GCN et GAT) mais 2 à 4 % jeudi (GCN 0,035, GAT 0,039). Leurs scores sur le bénin dépendent donc du jour : un seuil unique fonctionne de façon inégale dans le temps. La cause n'est pas établie.
- **Précautions** : seuil lu sur le test, pas d'intervalle de confiance sur ces valeurs par jour, 5 graines.

## 4 ter. E2 : classification multiclasse (GraphSAGE, GAT, GCN)

Protocole de M4 (`reports/multiclass_v3.md`) : 11 classes, décision par argmax, Macro-F1 avec et sans Bot, MCC, test complet et test strict. GraphSAGE, GAT et GCN avec les mêmes réglages que le binaire (fenêtre 60 s, pas 15 s, 15 époques au plus, patience 5, accumulation 8, clipping 1,0, exécution déterministe), 5 graines chacun. **Entraînement différent de celui des arbres** : tous les snapshots contenant une attaque sont conservés (sinon les classes rares disparaissent) avec 25 % des snapshots bénins ; poids de classes N/(K·n) calculés sur ces flux conservés, non sur le train complet ; arrêt anticipé sur le macro-F1 de validation, calculé sur les seules classes présentes en validation.

| Vue | Modèle | Macro-F1 avec Bot | Macro-F1 sans Bot | MCC |
|---|---|---|---|---|
| Test complet | XGBoost (M4) | 0,7542 ± 0,0009 | 0,8296 ± 0,0010 | 0,9631 ± 0,0011 |
| Test complet | Random Forest (M4) | 0,7343 ± 0,0028 | 0,8078 ± 0,0030 | 0,9126 ± 0,0036 |
| Test complet | GraphSAGE (M2, 5 graines) | 0,6625 ± 0,0501 | 0,7285 ± 0,0551 | 0,8899 ± 0,0388 |
| Test complet | GAT (M2, 5 graines) | 0,6090 ± 0,0556 | 0,6693 ± 0,0608 | 0,8106 ± 0,0472 |
| Test complet | GCN (M2, 5 graines) | 0,6107 ± 0,0565 | 0,6712 ± 0,0625 | 0,8120 ± 0,0816 |
| Test strict | XGBoost (M4) | 0,6914 ± 0,0023 | 0,7606 ± 0,0025 | 0,9360 ± 0,0019 |
| Test strict | Random Forest (M4) | 0,6699 ± 0,0042 | 0,7369 ± 0,0046 | 0,8888 ± 0,0037 |
| Test strict | GraphSAGE (M2, 5 graines) | 0,6818 ± 0,0442 | 0,7498 ± 0,0485 | 0,8787 ± 0,0595 |
| Test strict | GAT (M2, 5 graines) | 0,6201 ± 0,0686 | 0,6809 ± 0,0748 | 0,8517 ± 0,0596 |
| Test strict | GCN (M2, 5 graines) | 0,6186 ± 0,0403 | 0,6795 ± 0,0450 | 0,8467 ± 0,0864 |

Rappel et F1 par classe de GCN, **graine 42 seulement**, test complet :

| Classe | Support | Rappel | F1 |
|---|---|---|---|
| BENIGN | 579 357 | 0,972 | 0,985 |
| DDoS | 12 501 | 1,000 | 0,999 |
| DoS slowloris | 714 | 0,990 | 0,967 |
| FTP-Patator | 1 579 | 0,946 | 0,781 |
| SSH-Patator | 1 192 | 0,866 | 0,836 |
| PortScan | 20 046 | 0,999 | 0,836 |
| Web Attack - Brute Force | 260 | 0,904 | 0,812 |
| DoS Hulk | 14 152 | 0,595 | 0,746 |
| DoS Slowhttptest | 1 205 | 0,894 | 0,250 |
| Bot | 476 | 0,040 | 0,005 |
| Web Attack - XSS | 66 | 0,000 | 0,000 |

Lectures :
- **Sur le test complet, les trois GNN sont nettement derrière XGBoost et le Random Forest** : macro-F1 de 0,61 à 0,66 contre 0,75 et 0,73, MCC de 0,81 à 0,89 contre 0,96 et 0,91. **Sur le test strict, l'écart se resserre fortement pour GraphSAGE** (macro-F1 0,682 contre 0,691 pour XGBoost et 0,670 pour le Random Forest, MCC 0,879 contre 0,936 et 0,889), mais l'écart-type entre graines est de 0,044 : il est indiscernable des arbres à cette précision. GAT et GCN restent à 0,62 sur le strict. Les GNN sont beaucoup moins stables d'une graine à l'autre (écarts-types de 0,04 à 0,07 en macro-F1 et de 0,04 à 0,09 en MCC, contre 0,005 au plus pour les arbres).
- **L'ordre entre convolutions n'est pas celui du binaire** : en binaire, GraphSAGE était la plus faible (PR-AUC 0,967 contre 0,990 pour GCN) ; en multiclasse, c'est la meilleure des trois. Aucune convolution ne domine de façon stable : on ne tire pas de conclusion sur l'architecture.
- **L'arrêt anticipé est instable** : la meilleure époque varie fortement selon la graine (GCN 9, 12, 8, 3 et 5 ; GraphSAGE 5, 5, 11, 5 et 15 ; GAT 5, 13, 6, 6 et 4, pour les graines 42 à 46), et le macro-F1 de validation oscille beaucoup (de 0,41 à 0,68 pour GCN, graine 42). La validation ne contient pas toutes les classes (information de M1).
- **Bot est détecté à environ 0 %** (rappel 0,04, graine 42), comme chez les arbres, ce qui est cohérent avec le diagnostic de M4 (labels et découpage).
- **Profil des erreurs (graine 42)** : PortScan a un rappel de 0,999 mais un F1 de 0,836, soit une précision d'environ 0,72 (déduite) : beaucoup de faux positifs. DoS Slowhttptest a un rappel de 0,894 mais un F1 de 0,250, soit une précision d'environ 0,15 (déduite), ce qui est cohérent avec une confusion DoS Hulk vers Slowhttptest (le rappel de Hulk n'est que de 0,595) ; la matrice de confusion n'a pas été examinée. XSS (66 flux) n'est jamais reconnu.
- **Le MCC de GCN monte sur le test strict** (0,812 contre 0,847), à l'inverse des arbres (0,963 contre 0,936). Hypothèse non testée : le test strict retire 98,5 % des flux PortScan (M4), classe où GCN produit beaucoup de faux positifs.
- **Précautions** : comparaison descriptive, sans test statistique ; 5 graines ; entraînement différent de celui des arbres (voir plus haut) ; hyperparamètres non ajustés pour le multiclasse. Le tableau par classe ne porte que sur GCN, graine 42.

## 5. Interprétation

1. **Aucun modèle de graphe ne dépasse significativement les arbres sur le PR-AUC global.** GCN n'est pas distinguable de XGBoost (Δ = −0,004, IC95 [−0,024 ; +0,001]) ni du Random Forest (Δ = +0,001, IC95 [−0,015 ; +0,008]). GAT et GraphSAGE sont en retrait, sans que l'écart soit significatif après correction (p Holm = 0,143 et 0,060). Sur le test strict, l'écart se resserre (section 2 bis : GCN 0,985 contre 0,987 pour XGBoost en PR-AUC, valeurs ponctuelles sans intervalle).
2. **Entre les trois convolutions, aucune différence n'est significative après correction.** GraphSAGE est le plus instable d'une graine à l'autre.
3. **Une fenêtre de 5 minutes n'apporte pas de gain détectable pour GCN** (section 3, E4) ; une fenêtre de 15 s est en retrait en estimation ponctuelle, sans test apparié.
4. **Le PR-AUC global masque des profils différents par attaque.** GCN et GAT égalent les arbres sur les plus gros volumes (DDoS, DoS Hulk) ; une explication par le contexte de voisinage est une hypothèse, non testée ici. Les GNN sont en retrait sur SSH-Patator, DoS slowloris, DoS Slowhttptest et les attaques web, et GraphSAGE et GCN sur PortScan. Le modèle E-GraphSAGE de M1 est complémentaire (très bon sur SSH-Patator, slowloris et PortScan, faible sur DDoS et Hulk). **Réserve importante** : ces rappels sont mesurés au seuil de décision de chaque famille de modèles. À FPR égal (section 4 bis), les écarts par jour se resserrent nettement : une partie des écarts par attaque vient du seuil, pas du pouvoir de classement.
5. **La classe Bot (476 flux) a un rappel nul pour tous les modèles au seuil de décision, arbres compris, et ce n'est pas une faiblesse des modèles.** Selon M4 (diagnostic du plus proche voisin et audit des labels, non revérifiés par M2) : l'audit classe 490 des 1 956 flux Bot comme « Botnet - Attempted » (tentatives sans contrôle abouti), et 474 des 476 flux Bot du test sont dans ce cas ; leur plus proche voisin du train a toujours un label différent, à une distance médiane de 3·10⁻⁵ (quasi identique au bénin) ; avec les labels corrigés `v2`, le rappel binaire sur ces 476 flux passe de 0 à 0,9958. Le test contient en outre la fin chronologique du segment (jusqu'à 12:57, soit 113 minutes après la fenêtre officielle 10:02–11:02). La cause est donc l'étiquetage d'origine combiné au découpage temporel. Le résultat de M1 (le graphe d'hôtes détecterait 13 à 23 % de Bot à FPR 1 %) est à lire avec prudence vu ce bruit, et n'est pas recalculé par M2.
6. **En multiclasse (E2), les trois GNN sont derrière les arbres sur le test complet et instables** (section 4 ter). Sur le test strict, GraphSAGE se rapproche des arbres (0,682 contre 0,691 et 0,670, dans l'écart-type) mais pas GAT ni GCN. Le classement entre convolutions diffère de celui du binaire : il ne permet pas de conclure sur l'architecture.

## 6. Limites

- **Faible puissance** : 5 graines et 162 blocs. « Pas de différence détectable » ne signifie pas « équivalent » : les intervalles n'excluent pas un avantage de XGBoost de l'ordre de 0,02 de PR-AUC.
- **Comparaison arbres contre GNN déséquilibrée** : les GNN utilisent 25 % du train et des hyperparamètres ajustés sur un seul cas problématique (GraphSAGE, graine 44, sur la validation) ; XGBoost est tuné. L'écart observé peut en partie venir de là. Le protocole d'entraînement de M1 (100 % du train) diffère aussi.
- **Consultation du test pendant la mise au point** : un diagnostic comparant deux réglages sur le test a été consulté. Le choix final (accumulation et clipping) repose sur la courbe de validation.
- **Validation non représentative** (information de M1, à confirmer avec le tableau classe × bloc de M4) : elle ne contient ni DDoS, ni DoS Hulk, ni PortScan. Le seuil des GNN et l'arrêt anticipé ne reflètent donc pas la détection de ces classes, qui représentent l'essentiel des attaques du test.
- **Seuils de décision hétérogènes** : seuil fixe de 0,5 non calibré pour E-GraphSAGE (M1), seuil maximisant le F1 sur la validation, par graine, pour les GNN de M2, seuil calibré pour XGBoost (M4). F1, rappels, FPR bruts et McNemar ne sont pas comparables entre ces familles ; seules les mesures à FPR ou TPR fixé le sont (TPR@FPR, FPR@TPR, section 4 bis). Les valeurs de M1 et de M2 à FPR 1 % concordent (E-GraphSAGE 0,936, IP+port 0,756, sans graphe 0,411, XGBoost 0,988, Random Forest 0,982). Ces mesures lisent le seuil sur le test : ce sont des diagnostics.
- **Valeur du gain « graphe » chez M1** : le MLP sans graphe a le même code et le même entraînement que le modèle principal, sans l'embedding de graphe, mais s'arrête plus tard (patience 8, 80 époques au plus, contre 4 et 25 avec graphe). Il est très en dessous de XGBoost malgré des features comparables, et M1 ignore pourquoi. L'écart de +0,25 mesure donc l'apport du graphe dans ce montage seulement ; la comparaison pertinente pour E3 est celle avec XGBoost et le Random Forest.
- **E4 partiel** : un seul modèle (GCN) et deux autres fenêtres (15 s et 5 min), fenêtre de 60 s fixée a priori et non choisie sur la validation. Le pas change avec la fenêtre (15 s, 15 s, 75 s), donc l'effet de la fenêtre n'est pas isolé de celui du pas.
- **Fuite résiduelle bornée** : avec un pas de 15 s, un flux peut voir des flux jusqu'à 15 s plus tardifs (écart au guide, section 5.2).
- **Quasi-doublons entre train et test** (M4) : 22,7 % des flux bénins du test ont un vecteur identique dans le train (PortScan 98,5 %, SSH 45 %, FTP 31 %). Les résultats du test complet sont donc optimistes pour ces classes ; le test strict (`seen_in_train == False`) est présenté en section 2 bis (PR-AUC et TPR à FPR 1 % seulement, sans intervalle de confiance).
- **Normaliseur** : environ 35 flux corrompus du train écrasent plusieurs colonnes (M4). Sans effet pour RF et XGBoost, potentiellement gênant pour les GNN, qui n'ont pas été réentraînés avec le correctif log-z (`scaler_v3_logz`, à valider à quatre) : une partie de l'écart arbres contre GNN peut venir de là.
- **Labels d'origine** (non corrigés) : l'audit de M4 reste une analyse de sensibilité, avec des règles heuristiques non vérifiées sur PCAP.
- **E2 non comparable à armes égales** : entraînement multiclasse différent de celui des arbres (snapshots d'attaque tous conservés, 25 % des snapshots bénins, poids de classes sur ces flux), hyperparamètres du binaire repris sans réglage, pas de test statistique.
- **Représentativité du jeu de test** : environ 91,7 % des flux sont bénins, et seules 5 journées de CIC-IDS2017 sont concernées. Un score élevé ne prouve pas une bonne détection en conditions réelles.
- **Recalls par attaque sans intervalle de confiance**, au seuil de décision de chaque famille de modèles.

## 7. Ce qui n'est pas réalisé (côté M2)

- **E4** : les fenêtres de 15 s et de 5 minutes sont évaluées pour GCN seulement (section 3). Le cas « sans fenêtre » n'est pas évalué : son sens n'est pas décidé à quatre (règle R3), et un contexte illimité (plus de deux millions de flux par snapshot) dépasse les 16 Go disponibles. La performance par jour est faite (section 4 bis).
- **E5** (généralisation par groupe) pour les GNN : **non réalisé**. Les fichiers P2 de M4 (`clean.parquet`, `p2_folds.parquet`, scalers par pli) ne sont pas disponibles sur la machine de M2 et ne sont pas versionnés. La généralisation par groupe n'existe que pour XGBoost (M4, une graine). Celle des GNN n'est pas démontrée.
- **Réentraînement avec la normalisation log-z** : **non réalisé**. Cette variante n'est pas validée à quatre (décision 8 : la normalisation standard reste la référence). Les GNN n'ont pas été réentraînés avec : l'écart arbres contre GNN est donc conditionnel au normaliseur.
- **E2** (multiclasse) pour les GNN : réalisé pour GraphSAGE, GAT et GCN, 5 graines chacun (section 4 ter), sans test statistique.
- **GNNExplainer** : le prototype de M2 (testé sur un graphe aléatoire) a été repris par M1 pour la version finale (PR #22). Selon M1, retirer les features jugées importantes fait chuter la prédiction bien plus que le hasard, mais ce n'est pas validé pour les flux voisins. Résultats attribués à M1, non recalculés par M2.
- **Fiche de lecture et section validité** : brouillons rédigés (`reports/m2_fiche_el_mahdaouy.md`, `reports/m2_section_validite.md`). Il reste à confirmer la liste exacte des colonnes exclues des features (M1) et la composition de la validation (M4).
