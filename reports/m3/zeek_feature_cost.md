# Coût de la réduction de features (RF, test)

Features : 69 (complet) vs 23 (communes CIC/Zeek, niveau >= approx).

| métrique | 69 features | features communes | écart |
|---|---|---|---|
| pr_auc | 0.9862 | 0.9411 | -0.0451 |
| roc_auc | 0.9943 | 0.9872 | -0.0072 |
| fpr_at_tpr95 | 0.0007 | 0.0267 | +0.0260 |
| tpr_at_fpr1 | 0.9789 | 0.8897 | -0.0892 |
| f1 | 0.9670 | 0.8624 | -0.1046 |
| recall | 0.9453 | 0.9102 | -0.0351 |
| fpr | 0.0006 | 0.0126 | +0.0120 |

Features communes : Protocol, Flow Duration, Total Fwd Packets, Total Backward Packets, Total Length of Fwd Packets, Total Length of Bwd Packets, Flow Bytes/s, Flow Packets/s, Fwd Packets/s, Bwd Packets/s, Avg Fwd Segment Size, Avg Bwd Segment Size, Average Packet Size, Subflow Fwd Packets, Subflow Fwd Bytes, Subflow Bwd Packets, Subflow Bwd Bytes, Fwd Header Length, Bwd Header Length, FIN Flag Count, SYN Flag Count, RST Flag Count, ACK Flag Count