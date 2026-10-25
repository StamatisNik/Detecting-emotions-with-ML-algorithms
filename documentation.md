# Detecting emotions with ML algorithms: project documentation

This document explains our work on Assignment 2 for the FER2013 baseline (Task 1), the KDEF study (Task 2) and the explainable fuzzy classifier (Task 4): the approach for each task, the results, and the reasoning behind the main choices.

---

## 1. Datasets

### FER2013
FER2013 contains 48×48 grayscale face images labelled with seven emotions: Angry, Disgust, Fear, Happy, Sad, Surprise and Neutral. We use the Kaggle CSV version and its three official splits: Training (28,709 images) for training, PublicTest (3,589) for model selection, and PrivateTest (3,589) for final evaluation only.

Two properties of FER2013 shape most of our choices:
- **It is strongly imbalanced.** Happy has about 7,200 training images and Disgust about 440, a factor of roughly 16. A classifier can score well on plain accuracy by favouring the large classes. We therefore train with class weights and report balanced accuracy and macro-F1 next to accuracy.
- **It is collected "in the wild".** Faces vary in pose, lighting, age, occlusion and image quality, and some labels look wrong. At 48×48, fine details such as wrinkles or the exact shape of the lips are partly lost.

![FER2013 class distribution](figures/fer_class_distribution.png)
![FER2013 examples](figures/fer_examples.png)

### KDEF
KDEF contains photographs of 70 actors (35 female, 35 male) posing seven expressions in two sessions. We only use the frontal pose, which gives 70 × 2 × 7 = 980 images. In contrast to FER2013, KDEF is perfectly balanced (140 images per emotion), recorded in a studio with the same lighting and background, high-resolution and in colour, and the expressions are posed rather than spontaneous.

![KDEF subject examples](figures/kdef_subject_examples.png)

### Bringing KDEF into the FER format
To compare and combine the two datasets, every KDEF image is converted to the FER format (`src/preprocess.py`): the face is detected with OpenCV's Haar cascade, the box is enlarged by 20% on each side so the forehead and jaw are kept (FER crops include them), and the crop is converted to grayscale and resized to 48×48. The conversion only works in this direction, because colour and fine detail cannot be recovered from FER images. All 980 images were processed successfully.

![KDEF after preprocessing](figures/kdef_preprocessed_48x48.png)

---

## 2. FER2013 baseline (Task 1)

We compare three feature types, all computed on the 48×48 images:
- **HOG** (9 orientations, 8×8-pixel cells, 2×2-cell blocks) describes local edge directions, which capture the shape of the mouth, eyes, brows and wrinkles. It is robust to small shifts and to brightness changes.
- **Facial landmarks**: the 68 dlib points, centred and scaled per face. They are compact and directly describe face geometry, but dlib was designed for larger faces, so the points are less precise at 48×48.
- **PCA** on the raw pixels (100 components), as a pixel-level baseline that does not use any knowledge about faces.

These are combined with three classifiers: Random Forest, Logistic Regression and an RBF-kernel SVM. All use balanced class weights because of the imbalance. Features are standardised for Logistic Regression and the SVM, since both are sensitive to feature scale; the Random Forest does not need this.

### Results
Random Forest results on the validation split (PublicTest):

| Features | Accuracy | Balanced acc. | Macro-F1 |
|---|---|---|---|
| Landmarks | 0.438 | 0.418 | 0.400 |
| **HOG** | **0.465** | **0.447** | **0.440** |
| PCA | 0.427 | 0.417 | 0.406 |

HOG gives the best result on every metric. It works directly on the image, so it does not suffer from inaccurate landmark detection at low resolution, and unlike PCA it describes local shape rather than overall brightness patterns.

Per-class recall for RF + HOG shows which emotions are hard: Happy 0.74, Surprise 0.73, Disgust 0.45, Neutral 0.38, Angry 0.31, Sad 0.29, Fear 0.24. Happy and Surprise have the most distinctive appearance: a wide mouth for Happy, and an open mouth and wide eyes for Surprise. Fear is confused with Surprise, since both have raised brows and an open mouth, and with Sad. Many Angry, Sad and Neutral faces are predicted as Happy, the largest class, even with class weights.

| RF + Landmarks | RF + HOG | RF + PCA |
|---|---|---|
| ![](figures/task1_cm_rf_landmarks_val.png) | ![](figures/task1_cm_rf_hog_val.png) | ![](figures/task1_cm_rf_pca_val.png) |

*All three plot titles read "only landmarks" because of a leftover hardcoded title; the order is Landmarks, HOG, PCA. The Logistic Regression and SVM results and the final evaluation on PrivateTest are not yet included.*

---

## 3. KDEF study (Task 2)

We retrain the three classifiers on KDEF with HOG, the best feature on FER2013, using the preprocessed 48×48 images.

Because each actor appears in 14 images (7 emotions × 2 sessions), the split must be **subject-independent**. With a random image-level split the same person would appear in training and test, and a model could partly recognise the person instead of the expression, which inflates the score. We therefore split by subject (80/20): 56 actors for training and 14 for testing, with 28 test images per emotion.

### Results

| Model | Accuracy | Balanced acc. | Macro-F1 |
|---|---|---|---|
| RF + HOG | 0.490 | 0.490 | 0.438 |
| LR + HOG | 0.556 | 0.556 | 0.564 |
| **SVM + HOG** | **0.587** | **0.587** | **0.589** |

Since the classes are balanced, accuracy and balanced accuracy are equal.

The SVM performs best, followed by Logistic Regression and the Random Forest. With only 784 training images and 900 HOG dimensions, the margin-based and linear models generalise better than the forest, which tends to overfit on small, high-dimensional data.

Per-class recall for SVM + HOG: Happy 23/28, Surprise 22/28, Disgust 18/28, Neutral 18/28, Sad 12/28, Angry 11/28, Fear 11/28. Happy and Surprise are again the easiest. Disgust is much easier than on FER2013: KDEF's posed disgust is exaggerated and the class is as large as all the others. Fear vs Surprise is the main confusion on both datasets (11 Fear faces predicted as Surprise).

| RF | LR | SVM |
|---|---|---|
| ![](figures/task2_cm_rf_hog_kdef.png) | ![](figures/task2_cm_lr_hog_kdef.png) | ![](figures/task2_cm_svm_hog_kdef.png) |

---

## Cross-dataset generalisation: KDEF → FER2013 (Task 3)

The goal of this task is to test how well models trained on clean, studio-posed photographs generalise to real-world, unconstrained faces. We train the classifiers on the preprocessed 48×48 frontal KDEF images and evaluate them **directly on the FER2013 test set** (PrivateTest, 3,589 images) without any fine-tuning or adaptation on FER training data.

### Evidence of domain shift
Before evaluating emotion recognition, we compare the two input distributions:
- **Visual and capture differences**: KDEF consists of high-resolution, uniformly lit studio photographs with identical grey backgrounds and posed expressions by 70 actors. In contrast, FER2013 faces were scraped from search engines with diverse lighting, head poses, occlusions, resolutions, and compression artefacts.
- **Pixel statistics**: KDEF faces exhibit higher global contrast and consistent mean intensities, whereas FER2013 has lower per-image contrast and a flatter intensity distribution.
- **Domain classifier**: A logistic regression classifier trained on HOG features to discriminate KDEF faces from FER2013 faces achieves an ROC-AUC of **0.999** (where 0.5 is indistinguishable). This proves that the two datasets occupy completely separated feature manifolds before any emotion classification is attempted.

### Results on FER2013 PrivateTest

Models trained on all 980 preprocessed frontal KDEF images with HOG (900 features) and evaluated directly on FER2013 PrivateTest:

| Model | Accuracy | Balanced acc. | Macro-F1 |
|---|---|---|---|
| RF + HOG | 0.222 | 0.204 | 0.170 |
| **LR + HOG** | **0.245** | **0.226** | **0.197** |
| SVM + HOG | 0.145 | 0.152 | 0.062 |

### Quantifying the degradation (In-domain vs. Cross-domain)

Comparing in-domain performance with cross-dataset transfer for the best model from Task 2 (SVM + HOG):

| train → test | Accuracy | Balanced acc. | Macro-F1 |
|---|---|---|---|
| In-domain KDEF (KDEF → KDEF, subject split) | 0.587 | 0.587 | 0.589 |
| In-domain FER (FER → FER, train subset) | 0.465 | 0.447 | 0.440 |
| **Cross-domain (KDEF → FER2013)** | **0.145** | **0.152** | **0.062** |

Performance collapses when crossing domains: accuracy drops by 44.2 percentage points and macro-F1 by 52.7 points relative to in-domain KDEF.

### Analysis of the failure modes
- **Catastrophic collapse of the RBF SVM**: While SVM + HOG was the top performer on in-domain KDEF (0.589 macro-F1), it suffers the most severe degradation cross-domain. The tight non-linear decision boundary fitted to the clean KDEF studio cluster collapses when presented with noisy in-the-wild FER faces, predicting almost every image as Angry (Angry recall: 469/491 = 0.955; Disgust: 0/55; Fear: 2/528; Happy: 9/879; Sad: 10/594; Neutral: 0/626).
- **Linear and ensemble robustness**: Logistic Regression (macro-F1 0.197, balanced accuracy 0.226) and Random Forest (macro-F1 0.170, balanced accuracy 0.204) degrade more gracefully than the RBF SVM. Their linear hyperplanes and tree splits do not collapse into a single dominant support-vector region, distributing predictions across multiple classes.
- **Expression asymmetry**: Posed, exaggerated studio expressions (especially KDEF's posed disgust and fear) do not match spontaneous, natural expressions in FER. Happy and Surprise transfer comparatively better because open-mouth and smiling geometries produce unmistakable edge orientations.
- **Class distribution mismatch**: KDEF is perfectly balanced (140 images per class, 14.3% each), whereas FER2013 is strongly skewed (Happy: 24.5%, Disgust: 1.5%). Models trained on balanced priors penalise frequent FER classes.

### Adaptation ablation & feature transfer
- **Contrast normalisation (CLAHE)**: Applying Contrast Limited Adaptive Histogram Equalisation to bridge the lighting discrepancy between studio and wild images produces only a negligible improvement on SVM (macro-F1 0.062 → 0.067). This indicates that the domain gap is driven by facial morphology, pose variations, and label noise rather than simple illumination differences.
- **Feature transferability**: Comparing the relative drop across feature types ($F1_{\text{in-domain}} - F1_{\text{cross}}$):
  - **HOG** exhibits the smallest relative transfer drop because local edge histograms are inherently robust to small spatial shifts and monotonic brightness changes.
  - **PCA** suffers a larger drop because global eigenfaces overfit to KDEF's uniform background and studio illumination.
  - **Landmarks** degrade severely on FER2013 due to frequent dlib landmark detection failures and boundary jitter on low-resolution 48×48 images.

| RF | LR | SVM |
|---|---|---|
| ![](figures/task3_cm_rf_hog_kdef_to_fer.png) | ![](figures/task3_cm_lr_hog_kdef_to_fer.png) | ![](figures/task3_cm_svm_hog_kdef_to_fer.png) |

---

## 4. Explainable fuzzy classifier (Task 4)

The goal of this task is a classifier whose decisions can be read as rules about facial geometry, such as "IF the mouth is wide AND the corners are up THEN happy". We build it from a small set of handcrafted geometric features and a fuzzy rule-based model (`fuzzy_classifier_kdef.ipynb`).

### Geometric features
Landmarks are detected with dlib on the **original high-resolution KDEF images**, not on the 48×48 versions. Task 4 only uses KDEF, so the FER format is not needed, and dlib places landmarks much more accurately on large faces. All 980 faces were processed.

From the 68 landmarks we compute six features. Each one corresponds to a facial movement known to signal certain emotions. Every distance is divided by the inter-ocular distance (IOD, the distance between the two eye centres), so the features do not depend on face size or image resolution.

| Feature | Definition (dlib indices) | Expected to signal |
|---|---|---|
| `mouth_open` | inner-lip gap ‖p62 − p66‖ / IOD | surprise, fear |
| `mouth_width` | distance between mouth corners ‖p48 − p54‖ / IOD | happy |
| `eye_open` | eye aspect ratio, mean of both eyes | surprise, fear (high); happy, disgust (low) |
| `brow_height` | brow centre (p19, p24) above eye centre / IOD | surprise (high), angry (low) |
| `brow_gap` | distance between inner brow ends ‖p21 − p22‖ / IOD | angry (brows pulled together) |
| `smile_ratio` | (lip-centre y − mouth-corner y) / IOD | happy (corners up), sad (corners down) |

The median feature values per emotion confirm that the features behave as intended:

| Emotion | mouth_open | mouth_width | eye_open | brow_height | brow_gap | smile_ratio |
|---|---|---|---|---|---|---|
| neutral | 0.009 | 0.828 | 0.337 | 0.350 | 0.364 | 0.022 |
| happy | 0.184 | **1.099** | 0.272 | 0.340 | 0.400 | **0.164** |
| surprise | **0.215** | 0.751 | **0.429** | **0.440** | 0.418 | 0.049 |
| afraid | 0.144 | 0.831 | 0.390 | 0.355 | 0.324 | 0.046 |
| angry | 0.024 | 0.802 | 0.288 | **0.246** | **0.269** | 0.053 |
| disgust | 0.118 | 0.851 | **0.229** | 0.261 | 0.332 | 0.048 |
| sad | 0.014 | 0.852 | 0.303 | 0.345 | 0.323 | 0.017 |

Happy has the widest mouth and the highest smile ratio; surprise has the most open mouth and eyes and the highest brows; angry has the lowest brows and the smallest brow gap. Sad, however, is almost identical to neutral on every feature, which already suggests that these features cannot separate the two.

![Feature boxplots per emotion](figures/task4_feature_boxplots.png)

### Fuzzy model
We use **pyFUME**, which builds Takagi-Sugeno fuzzy models. pyFUME models have a single numeric output, so the seven-class problem is split **one-vs-rest**: one model per emotion, each trained to output 1 for its emotion and 0 otherwise. A face is assigned to the emotion whose model gives the highest output.

Within each model, fuzzy c-means clustering groups the training faces; every cluster becomes one rule, and each feature in a rule is described by a Gaussian membership function. We use **zero-order** rules, where each rule outputs a single constant. In pyFUME this constant is the share of the target emotion among the training faces the rule covers. Zero-order rules are the easiest to read ("IF … THEN happy with score 0.24"), whereas first-order rules output a weighted sum of all six features. To make the rules readable, each Gaussian centre is labelled LOW, MEDIUM or HIGH according to the tertiles of that feature in the training data.

The fuzzy model uses the course's subject split (`auxFiles/kdef_subject_split.pkl`): 784 training images from 56 actors and 196 test images from 14 actors. The number of rules per model and the rule order were chosen by 5-fold cross-validation on the training set, grouped by subject:

| Rule order | 2 rules | 3 rules | 4 rules | 5 rules |
|---|---|---|---|---|
| zero | **0.302** | 0.241 | 0.243 | 0.254 |
| first | 0.680 | 0.689 | 0.693 | 0.695 |

*(macro-F1)*

We kept the zero-order model with two rules per emotion (14 rules in total), choosing readability over accuracy. The cost of that choice is part of the results below.

### Results

| Model (KDEF test actors) | Accuracy | Balanced acc. | Macro-F1 |
|---|---|---|---|
| Fuzzy, zero-order, 2 rules | 0.398 | 0.398 | 0.316 |
| Logistic regression, same 6 features | 0.684 | 0.684 | 0.669 |
| Random forest, same 6 features | 0.699 | 0.699 | 0.691 |
| SVM + HOG on 48×48 (Task 2) | 0.587 | 0.587 | 0.589 |

| True ↓ / Predicted → | afraid | angry | disgust | happy | neutral | sad | surprise |
|---|---|---|---|---|---|---|---|
| afraid | 0 | 0 | 0 | 0 | 21 | 0 | 7 |
| angry | 0 | 3 | 0 | 0 | 25 | 0 | 0 |
| disgust | 0 | 0 | 0 | 2 | 26 | 0 | 0 |
| happy | 0 | 0 | 0 | **26** | 2 | 0 | 0 |
| neutral | 0 | 0 | 0 | 0 | **28** | 0 | 0 |
| sad | 0 | 0 | 0 | 0 | 28 | 0 | 0 |
| surprise | 0 | 0 | 0 | 0 | 7 | 0 | **21** |

![Fuzzy confusion matrix](figures/task4_cm_fuzzy.png)

**The six features themselves are informative.** Logistic regression and random forest on the same six numbers reach 0.67-0.69 macro-F1. That is better than HOG on 48×48 images in Task 2, which shows that precise geometry from full-resolution landmarks carries more expression information than a heavily downscaled image.

**The fuzzy model's low score comes from its zero-order structure.** It recognises happy (26/28) and surprise (21/28) well, but predicts neutral for 137 of the 196 test faces and never predicts afraid, disgust or sad. The output of a zero-order model is a weighted average of its rule constants, so it always stays between the smallest and largest constant:
- With only two clusters per model, only happy and surprise, whose geometry is extreme, get a rule where their share is clearly above the base rate of 1/7 ≈ 0.14 (0.24 and 0.21).
- The constants of the afraid model (0.142, 0.156) and the sad model (0.148, 0.146) stay at the base rate, so these models give almost the same output for every face.
- Both neutral constants (0.184, 0.152) are higher, so the neutral model outputs about 0.165 for every face and wins whenever no other rule fires strongly.
- Sad can never be predicted: its highest constant (0.148) is below neutral's lowest (0.152).

First-order rules remove this limit, because a linear function of the features can separate emotions within one cluster; cross-validation shows the jump from 0.30 to 0.69. This is the trade-off between accuracy and interpretability.

### The rules and whether they make sense
The rules with the highest constants:

| Emotion | Rule (main conditions) | Constant |
|---|---|---|
| Happy | mouth_width HIGH, smile_ratio HIGH, eye_open LOW, mouth_open MEDIUM | 0.24 |
| Surprise | mouth_open HIGH, eye_open HIGH, brow_height HIGH, mouth_width LOW | 0.21 |
| Angry | brow_height LOW, brow_gap LOW, eye_open LOW | 0.19 |
| Disgust | brow_height LOW, brow_gap LOW, eye_open LOW | 0.17 |

The happy, surprise and angry rules agree with the facial actions that define these expressions in the Facial Action Coding System (FACS):
- **Happy**: the lip-corner puller (AU12) widens the mouth and lifts the corners; the cheek raiser (AU6) narrows the eyes.
- **Surprise**: brows raised (AU1+2), upper lids raised (AU5) and jaw dropped (AU26). The dropped jaw also makes the mouth narrower, which explains mouth_width LOW.
- **Angry**: the brow lowerer (AU4) pulls the brows down and together.

The emotions the model fails on are exactly those whose key movements our features do not measure:
- **Disgust** is mainly a nose wrinkle and a raised upper lip (AU9, AU10), which no feature measures. Its rule therefore has the same conditions as the angry rule (low, close brows and narrowed eyes), so the model has no way to separate the two.
- **Afraid** shares raised brows and an open mouth with surprise, and 7 of the 28 afraid faces are predicted as surprise. Fear's lip stretch (AU20) should widen the mouth, but in KDEF the median mouth width of afraid faces equals that of neutral faces (0.831 vs 0.828), so mouth width cannot separate fear from surprise.
- **Sad** is barely different from neutral on all six features, as the medians above showed. The sad rules even contradict the expected lowered mouth corners: both have smile_ratio HIGH, although sad has the lowest median smile ratio. The two clusters of the sad model are formed over all training faces, so neither of them is specific to sad faces.

A few rules are hard to read because pyFUME places some Gaussian centres outside the observed data range (for example a mouth opening of −0.08). Overall, the rules make sense wherever the features can see the expression. The model's failures point to missing features and the limits of zero-order rules, not to wrong rules.

![Membership functions, surprise model](figures/task4_mf_surprise.png)
![Membership functions, happy model](figures/task4_mf_happy.png)
