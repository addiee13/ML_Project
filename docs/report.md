# Supervised Spam Filtering and Unsupervised Dry Bean Clustering

**Authors:** Adam Dalwai, Mahean Araf Seam, Ayushman Baliarsingh  
**Date:** November 2026

## Abstract

This report covers two machine learning projects: supervised spam classification and unsupervised clustering of dry bean measurements. In Project 1, we combine two heterogeneous text corpora and remove 103 duplicate messages, leaving 4,193 unique examples for stratified 5-fold cross-validation. With TF-IDF features fit strictly inside each training fold, we compare nine classifiers. A Calibrated Linear SVM ($C=2.0$, Platt sigmoid scaling) achieves $0.9740 \pm 0.0060$ Accuracy, $0.9617 \pm 0.0088$ Macro-F1, and $0.9401 \pm 0.0138$ Spam F1. Paired $t$-tests against SGD ($p=0.579$) and LinearSVC ($p=0.205$) show comparable F1 scores, but probability calibration lets us tune the decision threshold for asymmetric error costs. Moving the threshold from $\tau=0.50$ to $\tau=0.70$ cuts the Ham False Positive Rate by 49.2% (from 0.0185 to 0.0094, or 31 false positives out of 3,290 legitimate messages) while keeping Spam F1 at 0.9133. We also inspect five false positives and five false negatives to identify recurring failure modes, and generate predictions for 6,447 test emails (79.17% Ham, 20.83% Spam).

In Project 2, we cluster 13,611 dry bean samples across 16 geometric features while keeping the `Class` column completely isolated. Standardizing the features and applying PCA shows that four components capture 95.02% of total variance, compared with 89.90% from the three components above the Kaiser threshold ($\lambda > 1.0$). Comparing K-Means and Gaussian Mixture Models ($k=7$) on both 16D standardized features and 4D PCA space, K-Means on 4D PCA achieves the strongest internal validation scores (Silhouette 0.3277, Calinski–Harabasz 9,134.22, Davies–Bouldin 1.0328) and high stability across 10 random seeds (mean pairwise ARI 0.9978). The resulting seven clusters correspond to distinct seed size and shape profiles.

---

## 1. Introduction

The two tasks in this report highlight different practical constraints in applied machine learning. Spam detection is a supervised problem with class imbalance, domain shift between short SMS texts and longer desktop emails, and asymmetric error costs where blocking a legitimate message is much worse than letting spam through. Dry bean clustering is an unsupervised problem where strong collinearity among physical measurements distorts Euclidean distances, requiring careful scaling, dimensionality reduction, and internal validation without touching ground-truth labels. Both pipelines are written in Python (v3.13.2) using `scikit-learn` (v1.9.0), `numpy` (v2.4.6), `pandas` (v3.0.3), and `scipy` (v1.17.1), with all stochastic steps pinned to `random_state=42`.

---

## 2. Project 1: Spam Email Detection

### 2.1 Data Preparation and Deduplication
The training data comes from two separate sources:
- **Training Dataset 1 (`spam_train1.csv`):** 2,228 mobile SMS messages (1,927 Ham, 301 Spam; 13.51% spam). Unescaped commas inside message bodies fragmented rows across columns `v2` and `Unnamed: 2`–`4`; we rejoined these fragments before mapping labels (`ham` $\to 0$, `spam` $\to 1$).
- **Training Dataset 2 (`spam_train2.csv`):** 2,068 desktop emails (1,440 Ham, 628 Spam; 30.37% spam) with integer labels.
- **Test Dataset (`spam_test.csv`):** 6,447 unlabeled messages reserved strictly for final inference.

Concatenating the two training files yields 4,296 rows. Exact string hashing found **103 duplicate messages** (64 in Dataset 1, 39 in Dataset 2, 0 cross-corpus overlaps, and 0 label conflicts). Removing duplicates before splitting is essential: if identical messages landed in both training and validation folds, cross-validation would reward memorization. After deduplication, the clean training set contains **4,193 unique messages**: 3,290 Ham (78.46%) and 903 Spam (21.54%), an imbalance ratio of 3.64:1. Notably, the two sources differ in length and prevalence: clean Dataset 1 texts (2,164 rows) average 15.2 words with 13.22% spam, whereas clean Dataset 2 emails (2,029 rows) average 184.6 words with 30.41% spam.

### 2.2 Feature Extraction, Validation, and Models
We represent text using TF-IDF with unigrams and bigrams ($n \in \{1, 2\}$), `min_df=2`, Unicode accent stripping, and sublinear term frequency scaling:

$$\text{TF-IDF}(t, d) = \left(1 + \log(\text{tf}(t, d))\right) \cdot \log\left(\frac{1 + N}{1 + \text{df}(t)}\right)$$

Sublinear scaling prevents repeated words in long desktop emails from dominating short SMS messages, yielding roughly 14,800 sparse features.

All nine models are evaluated on the exact same Stratified 5-Fold Cross-Validation splits (`random_state=42`). Inside every fold, the TF-IDF vectorizer is fit solely on the training split and applied via `transform` to the validation split, preventing vocabulary or IDF leakage.

| Model | Key Hyperparameters |
|---|---|
| MultinomialNB (Baseline) | $\alpha=1.0$, uniform prior |
| ComplementNB | $\alpha=1.0$, `norm=False` |
| Logistic Regression ($C=1.0$) | L2 penalty, `lbfgs`, `max_iter=1000` |
| Logistic Regression ($C=10.0$) | Weak L2 regularization, `lbfgs` |
| Logistic Regression (Balanced) | $C=5.0$, `class_weight='balanced'`, `lbfgs` |
| Linear SVM (`LinearSVC`) | $C=1.0$, squared hinge loss, L2 penalty |
| **Calibrated Linear SVM** | `LinearSVC` ($C=2.0$) + 3-fold Platt sigmoid scaling (`cv=3`) |
| Random Forest ($n=100$) | 100 trees, Gini impurity, `max_features='sqrt'` |
| SGD Classifier (Mod. Huber) | Modified Huber loss, $\alpha=10^{-4}$, L2 penalty |

### 2.3 Cross-Validation Results and Model Selection

| Model | Accuracy | Macro-F1 | Spam Precision | Spam Recall | Spam F1 | Ham FPR |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Calibrated Linear SVM ($C=2.0$)** | **0.9740±0.0060** | **0.9617±0.0088** | 0.9336±0.0173 | **0.9469±0.0208** | **0.9401±0.0138** | 0.0185±0.0052 |
| SGD Classifier (Modified Huber) | 0.9738±0.0074 | 0.9603±0.0115 | 0.9650±0.0128 | 0.9115±0.0339 | 0.9372±0.0184 | 0.0091±0.0036 |
| Logistic Regression (Balanced, $C=5.0$) | 0.9714±0.0071 | 0.9575±0.0108 | 0.9375±0.0148 | 0.9292±0.0262 | 0.9332±0.0170 | 0.0170±0.0042 |
| Linear SVM (`LinearSVC`, $C=1.0$) | 0.9714±0.0074 | 0.9565±0.0116 | 0.9644±0.0098 | 0.9004±0.0328 | 0.9311±0.0187 | 0.0091±0.0026 |
| Logistic Regression ($C=10.0$) | 0.9638±0.0073 | 0.9440±0.0118 | 0.9664±0.0034 | 0.8616±0.0336 | 0.9108±0.0192 | 0.0082±0.0008 |
| Random Forest ($n=100$) | 0.9344±0.0103 | 0.8919±0.0191 | 0.9714±0.0101 | 0.7165±0.0470 | 0.8241±0.0320 | 0.0058±0.0020 |
| ComplementNB | 0.9318±0.0107 | 0.8885±0.0201 | 0.9506±0.0135 | 0.7209±0.0523 | 0.8191±0.0339 | 0.0103±0.0029 |
| Logistic Regression ($C=1.0$) | 0.9222±0.0097 | 0.8672±0.0196 | 0.9836±0.0124 | 0.6500±0.0486 | 0.7818±0.0336 | 0.0030±0.0024 |
| MultinomialNB (Baseline) | 0.8781±0.0126 | 0.7657±0.0322 | **1.0000±0.0000** | 0.4341±0.0590 | 0.6035±0.0575 | **0.0000±0.0000** |

The MultinomialNB baseline achieves 1.0000 Spam Precision and 0.0000 Ham FPR, but misses over half of all spam (Recall $0.4341 \pm 0.0590$, Spam F1 $0.6035 \pm 0.0575$) because the 3.64:1 Ham prior pulls uncalibrated posteriors below the boundary. Linear margin classifiers and regularized logistic regression perform substantially better on sparse TF-IDF vectors than Random Forest (0.8241 Spam F1), which struggles with high-dimensional sparse splits.

Calibrated Linear SVM ($C=2.0$) reaches the highest Accuracy ($0.9740 \pm 0.0060$), Macro-F1 ($0.9617 \pm 0.0088$), and Spam F1 ($0.9401 \pm 0.0138$). SGD with Modified Huber loss (0.9372 Spam F1, 0.0091 Ham FPR) and uncalibrated LinearSVC (0.9311 Spam F1, 0.0091 Ham FPR) are close behind; paired two-tailed $t$-tests across the five folds show that the Spam F1 differences between Calibrated Linear SVM and SGD ($t=0.603, p=0.579$) or LinearSVC ($t=1.513, p=0.205$) are not statistically significant.

**Why Calibrated Linear SVM:** We select Calibrated Linear SVM ($C=2.0$) because `CalibratedClassifierCV` fits Platt sigmoid parameters $(A, B)$ on internal 3-fold cross-validation margins (`cv=3`):

$$P(y=1 \mid \mathbf{x}) = \frac{1}{1 + \exp\left(A \cdot f(\mathbf{x}) + B\right)}$$

Uncalibrated LinearSVC outputs raw margins $f(\mathbf{x}) \in (-\infty, \infty)$ rather than probabilities. Having calibrated probabilities lets us adjust the operating threshold $\tau$ after training to match deployment risk tolerances without retraining the model.

### 2.4 Operational Thresholds and Cost Tradeoffs
In practice, blocking a legitimate email (FP) is far more disruptive than letting a spam message reach the inbox (FN). Modeling total cost as $\text{Cost}(\tau) = c_{FP} \cdot \text{FP}(\tau) + c_{FN} \cdot \text{FN}(\tau)$ with a 20:1 penalty ratio ($c_{FP}=20, c_{FN}=1$):

| $\tau$ | Acc. | Prec. | Recall | Spam F1 | Ham FPR | FP | FN | Cost ($c_{FP}=20$) |
|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|
| 0.10 | 0.8595 | 0.6059 | **0.9945** | 0.7530 | 0.1775 | 584 | **5** | 11,685 |
| 0.20 | 0.9294 | 0.7579 | 0.9878 | 0.8577 | 0.0866 | 285 | 11 | 5,711 |
| 0.30 | 0.9556 | 0.8431 | 0.9756 | 0.9045 | 0.0498 | 164 | 22 | 3,302 |
| 0.40 | 0.9680 | 0.8984 | 0.9601 | 0.9283 | 0.0298 | 98 | 36 | 1,996 |
| **0.50** | **0.9740** | 0.9334 | 0.9468 | **0.9401** | 0.0185 | 61 | 48 | 1,268 |
| 0.60 | 0.9721 | 0.9517 | 0.9169 | 0.9340 | 0.0128 | 42 | 75 | 915 |
| **0.70** | 0.9645 | **0.9620** | 0.8693 | 0.9133 | **0.0094** | **31** | 118 | 738 |
| 0.80 | 0.9392 | 0.9751 | 0.7364 | 0.8391 | 0.0052 | 17 | 238 | **578** |
| 0.90 | 0.9046 | 0.9809 | 0.5681 | 0.7195 | 0.0030 | 10 | 390 | 590 |

Unconstrained cost minimization bottoms out at $\tau=0.80$ ($\text{Cost}=578$), but Spam Recall drops to 73.64% (238 missed spam emails). A more practical rule minimizes Ham FPR subject to keeping Spam Recall $\ge 0.85$. Under that constraint, $\tau=0.70$ cuts Ham FPR nearly in half from 0.0185 to **0.0094** (31 false positives out of 3,290 ham emails) while retaining 86.93% Recall and 0.9133 Spam F1. At the default $\tau=0.50$ operating point, out-of-fold predictions yield TN=3,229, FP=61, FN=48, TP=855, with ROC-AUC 0.9904 and PR-AUC 0.9772.

### 2.5 Qualitative Error Analysis
Three main failure patterns emerge from inspecting five False Positives ($P(\text{Spam}) \ge 0.50$) and five False Negatives ($P(\text{Spam}) < 0.50$) at $\tau=0.50$:
1. **Lexical Overlap in Legitimate Messages (FPs #179, #373, #4106):** Referral invites, personal messages with explicit words, and forwarded medical recall alerts share high-weight tokens with commercial spam.
2. **Short-Text Variance (FPs #25, #534):** Very short SMS texts and non-standard punctuation have few active features, making predictions sensitive to the intercept and rare-token weights.
3. **Camouflage and Evasion (FNs #193, #85, #404, #468, #332):** Spammers bypass word-level filters by mimicking angry carrier complaints with encoding artifacts, using phonetic slang, disguising pump-and-dump pitches as equity research, or opening with polite greetings.

| Case (ID) | Truth | $P(\text{Spam})$ | Observed Pattern & Root Cause | Proposed Remedy (Classical NLP) |
|---|---|---:|---|---|
| FP 1 (#179) | Ham | 0.7771 | Opt-in referral SMS (`"free sms"`, `"fullonsms.com"`); promotional tokens trigger high spam weight. | Downweight domain hostnames and separate URL path tokens via regex features. |
| FP 2 (#373) | Ham | 0.7613 | Intimate personal SMS (`"sex cuddling.. Only two more sleeps"`); explicit unigram co-occurs with adult spam. | Windowed co-occurrence features pairing explicit words with first-person pronouns (`"I"`, `"we"`). |
| FP 3 (#4106) | Ham | 0.8388 | Forwarded FDA recall memo listing cold medications (`"tablets"`, `"alka-seltzer"`), matching pharmacy spam. | Detect forwarded headers (`"original message"`, `"fwd:"`) and downweight quoted sections. |
| FP 4 (#25) | Ham | 0.7691 | Ultra-short SMS (`"Just normal only here :)"`); sparse vector amplifies noisy rare-token weights. | Apply length-based prior shrinkage for short texts ($<5$ words). |
| FP 5 (#534) | Ham | 0.6543 | Short query with ellipses and typo (`"No message..no responce..what happend?"`). | Normalize repeated punctuation (`".."` $\to$ `"."`) and add character $n$-grams. |
| FN 1 (#193) | Spam | 0.0451 | Carrier complaint mimicry (`"ASKED 3MOBILE IF 0870 CHATLINES... L8ER GOT MEGA BILL"`) with encoding artifacts (`"å£250"`). | Normalize encodings (`ftfy`) and add regex flags for premium-rate codes (`0870`) and currency. |
| FN 2 (#85) | Spam | 0.0755 | Phonetic chatline spam (`"4 filthyguys"`, `"slo n hard"`, `"Txt XXX"`) evading word vocabulary. | Add subword character $n$-grams ($n \in [3, 5]$) to catch obfuscated spellings. |
| FN 3 (#404) | Spam | 0.4229 | Pump-and-dump stock pitch (`"Bank of Granite issues Strong-Buy... Nasdaq Symbol CDGT"`) mimicking corporate email. | Add regex features for OTC tickers (`Symbol [A-Z]{3,5}`) and yield claims (`UP OVER [0-9]+%`). |
| FN 4 (#468) | Spam | 0.1855 | Polite opener (`"Hi this is Amy, we will be sending you a free phone number..."`) masking adult party lure. | Track positional transitions from casual greetings to call-to-action phrases. |
| FN 5 (#332) | Spam | 0.2154 | Legal/billing disclaimer style (`"0A$NETWORKS allow companies to bill for SMS..."`) lacking promotional words. | Add disclaimer-token density and uppercase-ratio features. |

### 2.6 Final Test Predictions
We refit the Calibrated Linear SVM ($C=2.0$) on all 4,193 clean training emails and predicted labels for the 6,447 test messages in `spam_test.csv` at $\tau=0.50$. The output (`Dalwai_Spam.txt`, 6,447 lines, no header) predicts **5,104 Ham (79.17%)** and **1,343 Spam (20.83%)**, matching the clean training prior (78.46% Ham / 21.54% Spam) within 0.71%.

---

## 3. Project 2: Dry Bean Morphological Clustering

### 3.1 Data Preparation and Scaling
The Dry Bean dataset contains 13,611 samples described by 16 continuous features (12 size/dimension metrics and 4 shape factors). The `Class` column was excluded from all preprocessing, PCA, clustering, and evaluation steps.

A data audit found zero missing values and 68 duplicate feature vectors; we retained all 13,611 rows with 1-based `sample_id` indexing (1 to 13,611) to preserve the required output mapping. Several size features are strongly right-skewed—`Area` ($+2.953$), `ConvexArea` ($+2.941$), `MinorAxisLength` ($+2.238$), `EquivDiameter` ($+1.949$), and `Perimeter` ($+1.626$)—while `ShapeFactor4` ($-2.759$) and `Solidity` ($-2.550$) are left-skewed. Large `Area` values ($>170{,}000\,\text{px}^2$) reflect a genuinely large bean variety rather than sensor noise. Because raw scales span five orders of magnitude (`Area` in tens of thousands vs. `ShapeFactor2` near $10^{-3}$), we applied `StandardScaler` ($z = (x - \mu)/\sigma$) rather than log transforms so linear geometric ratios remain intact.

### 3.2 PCA Analysis and Component Selection
Physical size features in the bean dataset are heavily correlated (e.g., `Area`, `Perimeter`, and `EquivDiameter` have $r > 0.98$). Leaving all 16 standardized features in Euclidean distance calculations overweights overall seed size relative to shape.

| PC | Eigenvalue | Variance (%) | Cumulative (%) | Dominant Morphology |
|---|---:|---:|---:|---|
| PC1 | 8.8753 | 55.47 | 55.47 | Overall scale (`Area`: $+0.33$) |
| PC2 | 4.2293 | 26.43 | 81.90 | Elongation vs. roundness (`AspectRation`: $+0.40$) |
| PC3 | 1.2811 | 8.01 | 89.90 | Boundary smoothness (`Solidity`: $+0.46$) |
| PC4 | 0.8183 | 5.11 | **95.02** | Bounding occupancy (`Extent`: $+0.72$) |
| PC5 | 0.4383 | 2.74 | 97.76 | Secondary boundary variation |
| PC6–16 | $<0.19$ | $<1.15$ | 100.00 | Residual collinear noise |

**Kaiser Rule vs. 95% Variance:** The Kaiser criterion ($\lambda_i > 1.0$) retains 3 components (89.90% cumulative variance). Adopting a 95\% variance threshold retains 4 components (**95.02%** cumulative variance), reducing dimensionality by 75\% (16D $\to$ 4D) while keeping PC4 ($\lambda_4=0.8183$, driven by `Extent`), which helps separate compact seeds from irregular shapes.

### 3.3 Clustering Comparison ($k=7$) and Stability
We benchmarked K-Means (`k-means++`, `n_init=10`) and Gaussian Mixture Models (full covariance, `n_init=5`, `max_iter=200`) with $k=7$ on both 16D standardized features and 4D PCA features:

| Configuration | Algorithm | Feature Space | Silhouette (Algo $\uparrow$) | Silhouette (16D $\uparrow$) | Calinski–Harabasz ($\uparrow$) | Davies–Bouldin ($\downarrow$) | Cluster Sizes ($k=7$) |
|---|---|---|---:|---:|---:|---:|---|
| Config 1 | K-Means | Standardized (16D) | 0.3094 | **0.3094** | 7,848.44 | 1.0993 | 3111, 541, 3157, 520, 2480, 2033, 1769 |
| **Config 2 (Selected)** | **K-Means** | **PCA (4D, 95.02%)** | **0.3277** | 0.3076 | **9,134.22** | **1.0328** | 519, 3262, 2476, 2021, 521, 3042, 1770 |
| Config 3 | GMM | Standardized (16D) | 0.2898 | 0.2898 | 6,426.16 | 1.6592 | 3191, 693, 2836, 520, 2514, 1984, 1873 |
| Config 4 | GMM | PCA (4D, 95.02%) | 0.3020 | 0.2836 | 7,618.59 | 1.2245 | 1875, 2699, 522, 1591, 2547, 3546, 831 |

Config 2 (K-Means on 4D PCA) achieves the best Silhouette (0.3277), Calinski–Harabasz (9,134.22), and Davies–Bouldin (1.0328) scores. Evaluating Config 2's labels back in the original 16D standardized space yields 0.3076 Silhouette, 7,817.26 Calinski–Harabasz, and 1.1061 Davies–Bouldin—essentially matching 16D K-Means while cutting feature dimensions by 75%. Across 10 random seeds ($\{0, 1, 7, 13, 21, 42, 99, 123, 777, 2024\}$), Config 2 achieved a mean pairwise Adjusted Rand Index (ARI) of **0.9978** (range $[0.9939, 1.0000]$).

### 3.4 4D Clustering Space vs. 2D Visualization
- **4D Clustering Space:** K-Means runs in $\mathbb{R}^4$ (95.02% variance), retaining boundary smoothness (PC3) and bounding-box occupancy (PC4).
- **2D Visual Projection:** The 2D cluster plots project assignments onto PC1–PC2 (81.90% variance). Regions that appear to overlap in 2D are separated along the orthogonal PC3 and PC4 axes.

### 3.5 Cluster Profiles and Final Selection

| Cluster | Count | Share | Area ($\text{px}^2$) | Major Axis ($\text{px}$) | Aspect Ratio | Compactness | Morphological Profile |
|---|---:|---:|---:|---:|---:|---:|---|
| C0 | 519 | 3.81% | 63,737 ± 14,259 | 380.65 ± 46.79 | 1.779 ± 0.168 | 0.745 ± 0.037 | Medium-Large Elongated |
| C1 | 3,262 | 23.97% | 31,927 ± 4,667 | 244.47 ± 18.23 | 1.475 ± 0.079 | 0.823 ± 0.022 | Small Compact Elliptical |
| C2 | 2,476 | 18.19% | 74,341 ± 9,213 | 395.73 ± 32.13 | 1.651 ± 0.135 | 0.778 ± 0.034 | Large Broad Oval |
| C3 | 2,021 | 14.85% | 39,389 ± 5,270 | 248.55 ± 18.85 | 1.235 ± 0.064 | 0.900 ± 0.024 | Small Spherical |
| C4 | 521 | 3.83% | 173,557 ± 23,289 | 593.25 ± 53.21 | 1.585 ± 0.119 | 0.793 ± 0.031 | Giant Macroscopic |
| C5 | 3,042 | 22.35% | 44,602 ± 5,387 | 299.11 ± 19.40 | 1.576 ± 0.088 | 0.796 ± 0.022 | Medium Compact Oval |
| C6 | 1,770 | 13.00% | 53,695 ± 7,229 | 373.64 ± 28.91 | 2.039 ± 0.122 | 0.699 ± 0.021 | Long Cylindrical Kidney |

We select Config 2 (K-Means on 4D PCA) for the final submission (`Dalwai_DryBeanClusters.csv`, 13,612 lines: `sample_id,Class_id`, rows 1 to 13,611, cluster IDs 0–6).

---

## 4. Conclusion

Both projects show how data hygiene and representation choices drive downstream performance. For spam detection, deduplicating 103 repeated messages prevented fold leakage, and Platt-calibrated Linear SVM ($C=2.0$) reached 0.9401 Spam F1 while allowing a post-hoc threshold shift to $\tau=0.70$ that halved Ham FPR to 0.0094. For dry bean clustering, isolating the target label, standardizing scales, and projecting onto 4D PCA (95.02% variance) removed size collinearity and enabled K-Means to recover seven stable, physically distinct seed clusters ($\text{mean ARI}=0.9978$).
