# UNIT III: Machine Learning in Healthcare and Life Sciences (CSE4007)

## Syllabus Coverage Checklist
1. **Applications of ML in Healthcare & Life Sciences:** Decision support vs. automation (human-in-the-loop), traditional vs. ML-powered clinical workflows, healthcare data modalities (EHR, medical imaging, genomics, wearables), and data challenges (privacy/HIPAA/DPDP, PHI de-identification, missingness, interoperability).
2. **Medical Image Analysis using Deep Learning:** Imaging modalities (X-ray, CT, MRI, Ultrasound, Histopathology), Computer Vision tasks (Classification, Detection, Segmentation), CNN hierarchical feature extraction, 2D convolution & max-pooling mechanics, U-Net encoder-decoder with skip connections, Vision Transformers (ViT), end-to-end imaging pipeline (data augmentation, transfer learning, scanner bias), and clinical triage.
3. **Machine Learning in Genetics & Genomics:** DNA/variant basics, the 6-stage genomic workflow ($\text{Sample} \rightarrow \text{Sequencing} \rightarrow \text{Alignment} \rightarrow \text{Variant Calling} \rightarrow \text{Interpretation} \rightarrow \text{Clinical Use}$), DeepVariant, Polygenic Risk Scores (PRS), pharmacogenomics, AlphaFold, and precision medicine challenges ($p \gg n$ overfitting, ancestry bias).
4. **Predictive Medicine & Diagnostic Accuracy:** Reactive vs. predictive care, clinical risk models (Framingham logistic scores, 30-day readmission ensembles, early sepsis sequence models), diagnostic confusion matrix metrics (Sensitivity, Specificity, PPV, NPV, ROC-AUC), threshold trade-offs, and Bayes' Theorem under low disease prevalence.
5. **Predictive Medicine Pipeline, Bias, Explainability & Ethics:** 6-step clinical deployment lifecycle, algorithmic bias & mitigation (Assignment 3, Q4), medical XAI (Grad-CAM, SHAP, attention maps—Assignment 3, Q5), and clinical accountability/regulation.

---

## 1. Machine Learning in Healthcare and Life Sciences

### 1.1 Core Philosophy: Decision Support (Human-in-the-Loop)
In healthcare, mistakes carry irreversible life-or-death consequences. Therefore, ML is deployed as **Clinical Decision Support (CDS)** rather than autonomous decision-making:
* **What the Model Does:** Highlights suspicious regions on scans, ranks high-risk patients in triage queues, flags drug interactions, and synthesizes multi-modal patient trends.
* **What the Clinician Does:** Evaluates the model's rationale alongside clinical examination, orders confirmatory tests, and holds final diagnostic and legal accountability.

| Healthcare Function | Traditional Practice | ML-Powered Approach |
| :--- | :--- | :--- |
| **Diagnosis** | Manual clinician review of scans and lab reports | AI-assisted image segmentation, triage prioritization, and symptom risk ranking |
| **Risk & Treatment** | Population-level guidelines and static scoring charts | Individualized risk stratification and precision medicine tailored to genetics |
| **Drug Discovery** | Slow, costly manual wet-lab molecule screening | ML-accelerated protein folding (AlphaFold) and virtual molecular docking |
| **Monitoring & Operations** | Periodic clinic check-ups and manual bed scheduling | Continuous wearable remote monitoring (ECG/glucose) and ICU admission forecasting |

### 1.2 Healthcare Data Modalities & Challenges

| Data Source | Format / Shape | Contents | Primary ML Use Cases |
| :--- | :--- | :--- | :--- |
| **Electronic Health Records (EHR)** | Structured + Unstructured | Demographics, ICD diagnosis codes, lab values, prescriptions, vitals + free-text clinical notes | Readmission prediction, sepsis warning, clinical NLP |
| **Medical Imaging** | Unstructured (2D/3D/Giga-pixel) | X-ray, CT, MRI, ultrasound, retinal fundus/OCT scans, histopathology slides | Tumor segmentation, fracture/pneumonia detection, cancer grading |
| **Genomics & Multi-Omics** | High-dimensional Sequences | DNA/RNA sequences, single-nucleotide variants (SNVs), gene expression profiles | Variant calling, polygenic risk scores, targeted oncology regimens |
| **Wearables & Bedside Monitors** | High-frequency Time Series | Continuous heart rate, ECG waveforms, blood oxygen ($SpO_2$), continuous glucose | Atrial fibrillation alerts (Apple Watch), ICU deterioration |

* **Four Critical Data Challenges:**
  1. **Strict Privacy & Irreversibility:** Unlike a leaked credit card number or password, a leaked genetic profile or psychiatric diagnosis can never be revoked. Governed by **HIPAA** (US) and **DPDP Act** (India).
  2. **PHI De-identification:** Removing Protected Health Information (names, MRNs, dates) is mandatory before training—including OCR/masking to scrub patient names burned directly into X-ray/ultrasound pixels.
  3. **Messiness & Informative Missingness:** Blood pressure may appear as `"140/90"`, `"hypertensive"` in text notes, or missing entirely (often a lab test is missing *because* the doctor suspected the patient was healthy).
  4. **Lack of Interoperability:** Fragmented hospital IT systems use incompatible schemas, requiring standards like **HL7 FHIR** and **DICOM**.

---

## 2. Medical Image Analysis using Deep Learning

### 2.1 Medical Imaging Modalities

| Modality | Physics / Acquisition | Clinical Use | Primary DL Architecture |
| :--- | :--- | :--- | :--- |
| **X-Ray** | Flat 2D radiation shadow projection | Bone fractures, pneumonia, tuberculosis screening | 2D CNNs (e.g., ResNet, DenseNet) |
| **CT (Computed Tomography)** | Cross-sectional X-ray slices reconstructed into 3D volumes | Brain bleeds, lung nodules, organ trauma | 3D CNNs, volumetric segmentation |
| **MRI** | Magnetic fields imaging soft tissue without ionizing radiation | Brain tumors, spinal cord, ligament tears | **U-Net** encoder-decoder |
| **Ultrasound** | Live high-frequency sound wave echoes | Fetal monitoring, echocardiography (heart valves) | Real-time lightweight CNNs |
| **Histopathology** | Stained tissue biopsy slides scanned at gigapixel resolution | Cancer grading and cellular mitosis counting | Patch-based CNNs & **Vision Transformers (ViT)** |

### 2.2 Three Computer Vision Tasks in Medicine
1. **Image Classification:** Assigns a global diagnostic label and probability to the entire image (e.g., *"Pneumonia: 0.91, Normal: 0.09"*).
2. **Object Detection:** Localizes abnormalities using bounding boxes (`[x, y, width, height]`) answering *"Where is the nodule/fracture?"*.
3. **Semantic Segmentation:** Classifies **every single pixel** as healthy tissue vs. lesion/tumor, producing an exact anatomical outline required for surgery or radiation therapy planning.

### 2.3 Deep Learning Architectures for Medical Vision
* **Convolutional Neural Networks (CNNs):**
  * **Hierarchical Feature Learning:** Early layers detect low-level edges and textures $\rightarrow$ middle layers assemble anatomical shapes (ribs, lung borders) $\rightarrow$ deep layers recognize complex pathological patterns (cloudy lower-lobe consolidation).
  * **Pooling (Max-Pooling):** Downsamples spatial dimensions (e.g., taking the maximum value in each $2 \times 2$ window), providing translation invariance and expanding the receptive field of deeper layers.
  * **Softmax Output Layer:** Converts final logit scores into calibrated class probabilities summing to $1.0$.
* **U-Net (The Gold Standard for Medical Segmentation):**
  * **Encoder (Contracting Path):** Repeatedly applies convolutions and pooling to shrink spatial resolution while capturing high-level semantic context (*"WHAT is in the scan?"*).
  * **Bottleneck:** Compressed latent representation of the scan.
  * **Decoder (Expanding Path):** Upsamples feature maps back to original image resolution to recover exact spatial boundaries (*"WHERE is the lesion?"*).
  * **Skip Connections:** Copy fine-grained, high-resolution feature maps directly from early encoder layers across to corresponding decoder layers so sharp tumor borders are not lost during downsampling.
* **Vision Transformers (ViT):**
  * Splits a medical scan into fixed-size patches (e.g., $16 \times 16$ pixels), linearly embeds them like word tokens, and applies **self-attention**. Unlike CNNs (which only look locally via small filters), ViTs relate distant anatomical regions (e.g., comparing left lung vs. right lung symmetry) in a single layer, though they require larger datasets.

### 2.4 End-to-End Medical Imaging Workflow & Clinical Triage (Assignment 3, Q1)
1. **Acquire:** Pull DICOM images from hospital **PACS** (Picture Archiving and Communication System), obtain ethics approval, and strip all PHI.
2. **Preprocess:** Normalize pixel intensities, resize/resample voxel spacing, denoise, and apply **Data Augmentation** (rotations, flips, slight zooms, brightness shifts—since a tilted fracture or tumor is still a fracture or tumor).
3. **Annotate:** Expert radiologists provide gold-standard labels, bounding boxes, or pixel masks; split dataset **at the patient level** (never put two scans of the same patient into both train and test sets, which causes data leakage!).
4. **Train with Transfer Learning:** Initialize CNN/ViT weights pre-trained on large natural image datasets (ImageNet) and fine-tune on thousands of medical scans to prevent overfitting.
5. **Validate Across Sites:** Evaluate sensitivity, specificity, and AUC on **external hospitals**—models often overfit to scanner-specific artifacts (e.g., portable ICU X-ray machines used only on critically ill patients) rather than actual pathology.
6. **Deploy for Clinical Triage:** E.g., flagging suspected intracranial hemorrhage (brain bleed) on head CTs to move urgent cases to the top of the radiologist's reading queue (*changes the order of review, not the final clinical verdict*).

**Real-World Benchmarks:**
* **DeepMind & Moorfields Eye Hospital (2018):** Triaged 3D retinal OCT scans across $>50$ eye diseases at specialist-level accuracy.
* **Qure.ai (India):** Deployed automated chest X-ray screening for tuberculosis in rural clinics lacking radiologists.
* **Cautionary Tale (IBM Watson for Oncology):** Scaled back after issuing unsafe treatment recommendations due to training on hypothetical cases rather than real clinical outcomes, underscoring the necessity of rigorous prospective clinical trials.

---

## 3. Machine Learning in Genetics & Genomics

### 3.1 Genomics Fundamentals & 6-Stage ML Pipeline
Human DNA consists of $\approx 3\text{ billion}$ base pairs (`A, T, G, C`) encoding $\sim 20,000$ genes. A **variant** is a position where a patient's DNA differs from the reference genome (most variants are benign; a tiny fraction drive disease).

$$\text{Sample (Blood/Saliva)} \rightarrow \text{Sequencing} \rightarrow \text{Alignment} \rightarrow \text{Variant Calling} \rightarrow \text{Interpretation} \rightarrow \text{Clinical Use}$$

| Genomics Task | How Machine Learning Contributes |
| :--- | :--- |
| **Variant Calling** | **DeepVariant** converts aligned DNA read pileups into multi-channel images and uses a CNN to distinguish true genetic mutations from sequencing machine noise. |
| **Variant Interpretation** | Supervised classifiers predict whether novel missense variants are pathogenic (harmful) or benign based on evolutionary conservation and protein structure. |
| **Polygenic Risk Scores (PRS)** | Aggregates small weighted effects across thousands/millions of variants to estimate lifetime risk for complex diseases (coronary artery disease, Type 2 diabetes). |
| **Gene Expression Subtyping** | Unsupervised clustering of RNA-seq expression profiles uncovers molecular cancer subtypes that look identical under a microscope but respond to different drugs. |
| **Pharmacogenomics** | Predicts individual drug metabolism and optimal dosing (e.g., personalizing **Warfarin** blood-thinner dosage using `CYP2C9` and `VKORC1` gene variants). |
| **Protein Structure & Drug Design** | **AlphaFold** (2024 Nobel Prize in Chemistry) predicts 3D protein structures from amino acid sequences, accelerating target-based drug discovery. |

### 3.2 Precision Medicine & Multi-Omics Challenges (Assignment 3, Q3)
**Precision Medicine** tailors prevention and therapy (e.g., targeted oncology regimens) to an individual's multi-omics profile (genomics + proteomics), EHR history, and lifestyle rather than a one-size-fits-all protocol.
* **Key Challenges:**
  1. **Curse of Dimensionality ($p \gg n$):** Millions of genetic variants ($p$) measured across only thousands of patients ($n$) creates severe overfitting risk.
  2. **Ancestry Bias:** Over $80\%$ of historical genomic datasets come from European-ancestry populations, degrading Polygenic Risk Score accuracy for South Asian and African patients.
  3. **Kinship Privacy:** Publishing or leaking one person's genome inherently compromises the biological privacy of their parents, siblings, and children.
  4. **Correlation $\neq$ Causation:** Linkage disequilibrium means harmless variants sitting physically close to a causal mutation get flagged by statistical models.

---

## 4. Predictive Medicine & Diagnostic Accuracy

### 4.1 Reactive vs. Predictive Care
* **Reactive Medicine:** Patient develops symptoms $\rightarrow$ visits hospital $\rightarrow$ diagnosed $\rightarrow$ treated (often late and costly).
* **Predictive Medicine:** Continuous risk models flag subtle physiological deterioration hours or months early, enabling preventive intervention:
  * **Cardiovascular Risk:** Framingham-style logistic/survival risk scores.
  * **30-Day Hospital Readmission:** Gradient boosted ensembles identifying heart-failure patients needing post-discharge pharmacist follow-up.
  * **Early Sepsis Warning:** Sequence models (LSTM/Transformers) detecting subtle combined trends (e.g., rising heart rate + falling blood pressure + elevated lactate) hours before overt septic shock.

### 4.2 Diagnostic Accuracy Metrics & Threshold Trade-offs (Assignment 3, Q2)
Because score distributions of healthy and diseased populations overlap, no threshold eliminates all errors—shifting the decision threshold trades **False Negatives** against **False Positives**:

| Metric | Formula | Clinical Meaning |
| :--- | :--- | :--- |
| **Sensitivity (Recall / TPR)** | $\frac{TP}{TP + FN}$ | Probability that a truly sick patient tests positive. High sensitivity **avoids missing disease** (rules *out* disease when negative). |
| **Specificity (TNR)** | $\frac{TN}{TN + FP}$ | Probability that a truly healthy patient tests negative. High specificity **avoids false alarms** (rules *in* disease when positive). |
| **PPV (Precision)** | $\frac{TP}{TP + FP}$ | Probability that a patient who tested positive actually has the disease. Depends heavily on **disease prevalence**! |
| **NPV** | $\frac{TN}{TN + FN}$ | Probability that a patient who tested negative is truly disease-free. |
| **ROC-AUC** | Area under TPR vs. FPR curve | Equal to the probability that a randomly chosen sick patient receives a higher risk score than a randomly chosen healthy patient ($1.0 = \text{perfect}, 0.5 = \text{coin toss}$). |

* **Clinical Threshold Strategy (Assignment 3, Q2):**
  * **Screening for Life-Threatening, Treatable Disease (e.g., Cancer, Sepsis):** Lower the threshold to maximize **Sensitivity** (accepting more False Positives to ensure zero missed cases, followed by a confirmatory test).
  * **Confirming Before High-Risk / Toxic Treatment (e.g., Chemotherapy, Invasive Surgery):** Raise the threshold to maximize **Specificity / PPV** so healthy patients are never subjected to harmful interventions.
  * **ICU Bedside Monitors:** Balance sensitivity and specificity to prevent **alert fatigue** (where nurses ignore constant false alarms).

---

## 5. Clinical Pipeline, Equity, Explainability & Ethics

### 5.1 6-Step Predictive Medicine Deployment Pipeline
1. **Clinical Question:** Co-define target outcome, prediction window (e.g., sepsis within 6 hours), and actionable intervention with physicians.
2. **Data Extraction & De-identification:** Join EHR tables, handle missing lab values carefully, and strip PHI.
3. **Temporal Feature Engineering:** Capture dynamic trajectories (e.g., *"Heart rate $+20\text{ bpm}$ over last 2 hours"* rather than a single static reading) and address class imbalance.
4. **Train & Stratified Validation:** Optimize Sensitivity, Specificity, and AUC, auditing performance across age, sex, and demographic subgroups.
5. **Workflow Integration & Silent Pilot:** Embed alerts into EHR dashboards and run a silent shadow pilot to measure real-world alert volume before going live.
6. **Continuous Monitoring & Recalibration:** Monitor for **calibration drift** (e.g., a commercial sepsis model failed externally in 2021 when hospital protocols and patient populations differed from training sites).

### 5.2 Algorithmic Bias & Mitigation Strategies (Assignment 3, Q4)
* **How Bias Propagates:**
  * *Label Proxy Bias:* A widely cited 2019 US healthcare algorithm used **past healthcare spending** as a proxy for medical need. Because Black patients historically had lower healthcare expenditure due to systemic access barriers, the model falsely assigned them lower risk scores despite being sicker.
  * *Sampling Disparities:* Under-representation of women, elderly, rural, or non-European cohorts leads to higher false-negative rates in those groups.
* **Systematic Mitigation Strategies:**
  1. **Stratified Auditing:** Report Sensitivity, Specificity, and Calibration separately across demographic subgroups (sex, age, ethnicity, rural/urban) rather than only aggregate AUC.
  2. **Sample Re-Weighting & Balanced Sampling:** Up-weight under-represented patient groups during loss calculation.
  3. **Adversarial Debiasing:** Train a secondary adversarial network to penalize the primary model if sensitive demographic attributes can be predicted from its internal latent representations.
  4. **Target Variable Alignment:** Predict direct physiological outcomes (e.g., lab-confirmed organ failure) rather than biased administrative proxies (e.g., healthcare cost).

### 5.3 Explainability & Clinical Trust (Assignment 3, Q5)
In consumer domains (e.g., movie recommendations), a wrong prediction carries trivial cost. In clinical medicine, physicians refuse to act on opaque "black-box" alerts due to **patient safety, medical malpractice liability, and regulatory compliance** (FDA SaMD / EU AI Act).
* **Grad-CAM (Gradient-weighted Class Activation Mapping):** Produces visual heatmaps over medical images (X-rays/MRIs) highlighting the exact anatomical pixels driving a CNN's prediction—allowing a radiologist to verify whether the model looked at the lung nodule or a spurious metal clip on the corner of the scan.
* **SHAP (SHapley Additive exPlanations):** Quantifies the exact contribution of each clinical variable in EHR risk models (e.g., *"Elevated lactate $+0.24$, falling systolic BP $+0.19$"*).
* **Attention Maps (Vision Transformers):** Visualize which image patches or clinical sequence events attended to one another.

---

## 6. Unit III Complete Worked Numericals

### Numerical Type 1: 2D Convolution Output on a Medical Image Patch
**Core Formula:**
$$\text{Convolution Output} = \sum_{i=1}^{3} \sum_{j=1}^{3} \left(\text{Image}_{i,j} \times \text{Filter}_{i,j}\right)$$

**Worked Problem 1:**
A CNN processes a chest X-ray using a $3 \times 3$ vertical edge-detection filter $K$, where each row is $[-1, \; 0, \; +1]$:
$$K = \begin{bmatrix} -1 & 0 & +1 \\ -1 & 0 & +1 \\ -1 & 0 & +1 \end{bmatrix}$$
Compute the convolution activation on:
(a) **Patch A** (boundary where dark lung tissue meets bright rib bone):
$$P_A = \begin{bmatrix} 10 & 10 & 80 \\ 10 & 10 & 80 \\ 10 & 10 & 80 \end{bmatrix}$$
(b) **Patch B** (uniform tissue region):
$$P_B = \begin{bmatrix} 10 & 10 & 10 \\ 10 & 10 & 10 \\ 10 & 10 & 10 \end{bmatrix}$$

* **Part (a): Activation on Patch A (Edge Boundary):**
  $$\text{Output}_A = (-1\times 10 + 0\times 10 + 1\times 80) + (-1\times 10 + 0\times 10 + 1\times 80) + (-1\times 10 + 0\times 10 + 1\times 80)$$
  $$\text{Output}_A = (-10 + 0 + 80) \times 3 = 70 \times 3 = \mathbf{210}$$
  *(Produces a strong positive activation, highlighting the vertical anatomical boundary).*

* **Part (b): Activation on Patch B (Uniform Region):**
  $$\text{Output}_B = (-10 + 0 + 10) \times 3 = 0 \times 3 = \mathbf{0}$$
  *(Produces zero activation on flat, featureless regions).*

---

### Numerical Type 2: Diagnostic Confusion Matrix (Sensitivity, Specificity, PPV, NPV)
**Core Formulas:**
$$\text{Sensitivity} = \frac{TP}{TP + FN}, \qquad \text{Specificity} = \frac{TN}{TN + FP}$$
$$\text{PPV (Precision)} = \frac{TP}{TP + FP}, \qquad \text{NPV} = \frac{TN}{TN + FN}$$

**Worked Problem 2:**
A deep learning chest X-ray model for pneumonia has **Sensitivity = 95%** and **Specificity = 90%**. It is deployed to screen **1,000 patients**, of whom **100 actually have pneumonia** (10% prevalence) and **900 are healthy**.
(a) Construct the $2 \times 2$ diagnostic confusion matrix.
(b) Calculate the Positive Predictive Value (**PPV**) and Negative Predictive Value (**NPV**).

* **Part (a): Populate the Confusion Matrix**
  * **Sick Patients ($100$):**
    * $TP = 0.95 \times 100 = \mathbf{95}$
    * $FN = 100 - 95 = \mathbf{5}$
  * **Healthy Patients ($900$):**
    * $TN = 0.90 \times 900 = \mathbf{810}$
    * $FP = 900 - 810 = \mathbf{90}$

  | | Model Says: Positive (Yes) | Model Says: Negative (No) | Total Actual |
  | :--- | :---: | :---: | :---: |
  | **Actual: Sick** | $TP = 95$ | $FN = 5$ | $100$ |
  | **Actual: Healthy** | $FP = 90$ | $TN = 810$ | $900$ |
  | **Total Flagged** | $185$ | $815$ | $1,000$ |

* **Part (b): Compute PPV and NPV**
  * **PPV (Positive Predictive Value):** Out of $185$ patients flagged positive by the AI, how many are truly sick?
    $$\text{PPV} = \frac{95}{95 + 90} = \frac{95}{185} \approx \mathbf{0.5135 \text{ (or } 51.4\% \text{)}}$$
  * **NPV (Negative Predictive Value):** Out of $815$ patients cleared as negative, how many are truly healthy?
    $$\text{NPV} = \frac{810}{810 + 5} = \frac{810}{815} \approx \mathbf{0.9939 \text{ (or } 99.4\% \text{)}}$$

---

### Numerical Type 3: Bayes' Theorem & The Screening Prevalence Paradox
**Core Formula:**
$$\text{PPV} = P(\text{Disease} \mid \text{Positive}) = \frac{\text{Sensitivity} \times \text{Prevalence}}{(\text{Sensitivity} \times \text{Prevalence}) + (1 - \text{Specificity}) \times (1 - \text{Prevalence})}$$

**Worked Problem 3:**
Using the exact same pneumonia model (**Sensitivity = 0.95**, **Specificity = 0.90**, so False Positive Rate $1 - \text{Specificity} = 0.10$):
(a) Verify PPV using Bayes' Theorem when clinic disease prevalence is **$10\%$ ($0.10$)**.
(b) Re-calculate PPV if the model is deployed in general population mass screening where true disease prevalence is only **$1\%$ ($0.01$)**. Explain the clinical implication.

* **Part (a): Clinic Setting (Prevalence $= 0.10$):**
  $$\text{PPV} = \frac{0.95 \times 0.10}{(0.95 \times 0.10) + (0.10 \times 0.90)} = \frac{0.095}{0.095 + 0.090} = \frac{0.095}{0.185} \approx \mathbf{51.4\%}$$

* **Part (b): Mass Population Screening (Prevalence $= 0.01$):**
  $$\text{PPV} = \frac{0.95 \times 0.01}{(0.95 \times 0.01) + (0.10 \times 0.99)} = \frac{0.0095}{0.0095 + 0.0990} = \frac{0.0095}{0.1085} \approx \mathbf{8.76\% \text{ (or } 8.8\% \text{)}}$$

* **Exam Takeaway:** Even with $95\%$ sensitivity and $90\%$ specificity, when a disease is rare ($1\%$ prevalence), **over $91\%$ of positive screening flags are false alarms** because the small $10\%$ false-positive rate acts on a massive healthy population ($99\%$). This is mathematically why positive screening tests must *always* be followed by a secondary confirmatory diagnostic test before initiating treatment.