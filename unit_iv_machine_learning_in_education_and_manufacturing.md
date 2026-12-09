# UNIT IV: Machine Learning in Education and Manufacturing (CSE4007)

## Syllabus Coverage Checklist
### Part A: Machine Learning in Education
1. **ML Applications in Education:** Traditional vs. ML-powered education, real-world benchmarks (Georgia State University, Purdue Course Signals, Carnegie Learning MATHia, Khanmigo), educational data ecosystems (SIS, LMS clickstreams/xAPI, Assessment, Feedback, Content, Sensors), the 4 levels of learning analytics (Descriptive $\rightarrow$ Diagnostic $\rightarrow$ Predictive $\rightarrow$ Prescriptive), and domain challenges (minors' privacy/DPDP, demographic bias, data silos, activity vs. learning noise).
2. **Core Educational ML Tasks & Algorithms:** At-risk/dropout prediction, GPA regression, $k$-means learner segmentation (Elbow method & feature scaling), Knowledge Tracing (Bayesian KT vs. Deep KT/LSTM), automated essay scoring, and exercise sequencing (Multi-Armed Bandits / RL).
3. **Predicting At-Risk Students & Dropout (Assignment 4, Q3 & Q5):** Feature engineering, Logistic Regression logit & Sigmoid probability, survival analysis, lowering decision thresholds ($0.50 \rightarrow 0.30$) under class imbalance, stratified subgroup fairness audits, and SHAP explanations for academic advisors.
4. **Sentiment Analysis for Student Feedback (Assignment 4, Q2):** Polarity vs. Document/Sentence/Aspect-Based Sentiment Analysis (ABSA) vs. Emotion detection, VADER compound scoring formula with negation & intensifier rules, NLP pipeline for course evaluations (Hinglish/multilingual handling, topic modelling via LDA/BERTopic), and ethical safeguards against punitive evaluation bias.
5. **Recommender Systems in Education (Assignment 4, Q1 & Q4):** Educational vs. entertainment recommenders (mastery & prerequisites vs. watch time), content-based filtering, collaborative filtering, prerequisite graphs, Multi-Armed Bandits ($\epsilon$-greedy), Duolingo Half-Life Regression, and cold-start analysis at portal launch.

### Part B: Machine Learning in Manufacturing
6. **Industry 4.0 & Smart Factory Data:** IIoT sensors, PLC/SCADA, MES, ERP, and maintenance logs; core manufacturing applications (visual defect inspection, process optimization, demand planning, digital twins, PPE safety).
7. **Maintenance Strategies & Rare Defect Detection:** Reactive vs. Preventive vs. Condition-Based vs. Predictive Maintenance (PdM); supervised CNNs vs. unsupervised Autoencoders (reconstruction error) & Isolation Forests (short path lengths).
8. **Fault Assessment & Prognostics:** The 4-stage fault pipeline ($\text{Detection} \rightarrow \text{Diagnosis} \rightarrow \text{Severity} \rightarrow \text{Prognosis / RUL}$), time-domain features (Mean, RMS, Peak, Crest Factor, Kurtosis), frequency-domain (FFT) and time-frequency (Spectrograms/Wavelets), Statistical Process Control (SPC mean $\pm 3\sigma$ control charts), benchmark datasets (CWRU Bearing, NASA C-MAPSS), and industrial ethics.

---

# PART A: Machine Learning in Education

## 1. Foundations of ML in Education

### 1.1 Why ML in Education?
Modern Learning Management Systems (Moodle, Canvas), MOOCs, and digital tutoring platforms log millions of granular interactions—logins, video pauses, quiz attempts, and forum posts—at a scale no human instructor can monitor manually. ML personalizes pacing, detects struggling learners weeks before final exams, and synthesizes open-ended feedback.

| Educational Function | Traditional Approach | ML-Powered Approach |
| :--- | :--- | :--- |
| **Identifying Struggling Students** | Discovered only *after* failing mid-terms or final exams | Early-warning risk alerts generated in weeks 3–4 (e.g., Georgia State University, Purdue Course Signals) |
| **Pace & Difficulty** | Fixed, one-size-fits-all syllabus speed | Adaptive content and step-level hints tailored to demonstrated skill mastery (Carnegie Learning MATHia, Khanmigo) |
| **Grading & Feedback** | Manual grading returning results weeks later | Automated quiz/code/essay scoring with instant formative feedback |
| **Course Evaluations** | Staff manually read a small sample of surveys | Automated sentiment and Aspect-Based Sentiment Analysis (ABSA) across thousands of comments |
| **Curriculum & Next Steps** | Fixed catalogue browsing | Prerequisite-aware personalized course and exercise recommendations |

### 1.2 Educational Data Ecosystem & Levels of Learning Analytics
* **Three Data Shapes:**
  1. **Structured Data:** SIS (Student Information System) demographics, attendance %, grades, fees, and LMS quiz scores.
  2. **Semi-Structured Event Logs (xAPI / Clickstreams):** Time-stamped behavioral traces (e.g., *"Student 42 paused Video 3 at 04:31 and replayed twice"*).
  3. **Unstructured Data:** Open-ended course evaluations, essays, discussion forum threads, recorded lectures, and webcam/proctoring feeds.
* **The 4 Levels of Learning Analytics:**
  1. **Descriptive (*What happened?*):** Average exam scores, attendance rates, video completion counts.
  2. **Diagnostic (*Why did it happen?*):** Correlating low completion with specific difficult modules or missed prerequisites.
  3. **Predictive (*What will happen?*):** ML forecasting which students are at risk of failing or dropping out.
  4. **Prescriptive (*What should we do?*):** Automated advisor outreach, targeted tutoring, or recommending the optimal next practice exercise.
* **Four Core Challenges in Educational Data:**
  1. **Privacy & Minors:** Strict consent and data minimization laws (e.g., **DPDP Act** requires verifiable parental consent for minors).
  2. **Imbalance & Demographic Bias:** Dropouts are a minority class; rural, first-generation, and disabled students are often under-represented in training cohorts.
  3. **Institutional Data Silos:** SIS, LMS, and survey tools use disconnected IDs, requiring interoperability standards (**LTI**, **xAPI**).
  4. **Activity $\neq$ Learning (Noise):** Clickstream logs measure superficial clicks, not true comprehension (leaving a lecture video playing in a background tab does not mean the student understood it).

---

## 2. Core Educational ML Tasks & Learner Segmentation

| Educational Application | Underlying ML Task | Standard Algorithms |
| :--- | :--- | :--- |
| **At-Risk / Dropout Prediction** | Binary Classification / Survival Analysis | Logistic Regression, Random Forest, XGBoost, Cox Survival Models |
| **Exam Score / Final GPA** | Regression | Linear Regression, Gradient Boosting, Neural Networks |
| **Learner Segmentation** | Unsupervised Clustering | $k$-means, Hierarchical Clustering, DBSCAN |
| **Knowledge Tracing (Skill Mastery)** | Sequential Probabilistic / Deep Modelling | Bayesian Knowledge Tracing (BKT), Deep Knowledge Tracing (LSTM) |
| **Feedback Sentiment & Topics** | Text Classification & Topic Modelling | VADER, Naive Bayes, SVM, Fine-tuned BERT/mBERT, LDA, BERTopic |
| **Automated Essay Scoring** | NLP + Regression | Linguistic Feature Regression, Fine-tuned Transformers |
| **Course / Resource Recommendation** | Ranking & Filtering | Content-Based Filtering, Collaborative Filtering, Matrix Factorization |
| **Adaptive Exercise Sequencing** | Sequential Decision / Reinforcement Learning | Multi-Armed Bandits ($\epsilon$-greedy), Deep RL |

### 2.1 $k$-Means Clustering for Learner Segmentation
* **Algorithm Steps:**
  1. Choose $k$ clusters and initialize $k$ random centroids.
  2. Assign each student to the nearest centroid (Euclidean distance).
  3. Recompute each centroid as the mean feature vector of all assigned students.
  4. Repeat Steps 2–3 until cluster assignments stabilize.
* **Mandatory Preprocessing:** Features **must be standardized/scaled** first (e.g., Z-score or Min-Max scaling); otherwise, LMS login counts ($0\text{--}100$) completely dominate normalized GPA/quiz scores ($0\text{--}1$).
* **Choosing $k$:** Use the **Elbow Method**—plot Within-Cluster Sum of Squares (WCSS / inertia) against $k$ and select the inflection "bend" where adding more clusters yields diminishing returns.
* **Actionable Student Personas:**
  * *Disengaged (Low logins, low scores):* Trigger advisor outreach and motivational nudges.
  * *Busy-but-Struggling (High logins, low scores):* Provide remedial concept videos and tutoring (effort is high, strategy needs help).
  * *Engaged Achievers (High logins, high scores):* Unlock stretch challenges and advanced projects.

---

## 3. Early-Warning Dropout Prediction (Assignment 4, Q3 & Q5)

* **Key Predictive Features:** Attendance percentage, weekly LMS logins, late assignment submission counts, early quiz scores (weeks 2–4), prior GPA, credit load, financial aid status, and forum participation.
* **Survival Analysis:** Goes beyond binary classification (*"Will they drop out?"*) to model **time-to-event** (*"When are they most likely to drop out?"*) while properly handling right-censored data (students still enrolled at observation time).
* **Handling Class Imbalance & Threshold Tuning:**
  * If only $8\%$ of students drop out, a dummy classifier predicting *"nobody drops out"* gets $92\%$ accuracy while missing every struggling student.
  * Therefore, evaluate early-warning systems using **Recall on the at-risk class**, **PR-AUC**, and **lead time** (how early in the semester the warning fires).
  * **Lowering the Classification Threshold ($0.50 \rightarrow 0.30$):** Because failing to support a struggling student (False Negative) is far costlier than scheduling an extra advisor check-in (False Positive), institutions lower the probability cut-off to boost Recall.
* **Safeguards & Ethics (Assignment 4, Q5):**
  1. **Human-in-the-Loop Intervention:** Models flag students for supportive human advising—never punitive suspension or automatic grading penalties.
  2. **Preventing Self-Fulfilling Prophecies:** Do not expose raw "high dropout risk" labels directly to students or biased graders, which can discourage learners.
  3. **Subgroup Fairness Audits & SHAP:** Audit false-negative/false-positive rates across rural, female, and first-generation cohorts, and display **SHAP explanations** (*"Attendance dropped from 90% to 55% over 3 weeks"*) so advisors know *how* to help.

---

## 4. Sentiment Analysis of Student Feedback (Assignment 4, Q2)

### 4.1 Four Granularity Levels of Educational Sentiment
1. **Document-Level:** Assigns one overall polarity to an entire survey response.
2. **Sentence-Level:** Scores each individual sentence separately.
3. **Aspect-Based Sentiment Analysis (ABSA):** Extracts specific educational **aspects** (*Teaching Quality, Course Content, Assessment & Grading, Workload & Pace, Learning Resources, Infrastructure*) and classifies sentiment **per aspect**.
   * *Example:* *"The professor explains concepts clearly (`Teaching: +`), but the assignments are far too lengthy (`Workload: -`) and lab computers keep crashing (`Infrastructure: -`)."*
   * Implemented via fine-tuned Transformers using paired input `[Sentence] [SEP] [Aspect]`.
4. **Fine-Grained Emotion Detection:** Distinguishes *confusion*, *frustration*, *boredom*, and *enthusiasm* (vital because a confused student needs a clarifying example, whereas a bored student needs a harder challenge).

### 4.2 End-to-End Student Feedback Pipeline & Challenges
$$\text{1. Collect \& Anonymise} \rightarrow \text{2. Preprocess (Slang/Hinglish)} \rightarrow \text{3. Sentiment + ABSA (mBERT)} \rightarrow \text{4. Topic Modelling (LDA/BERTopic)} \rightarrow \text{5. Course Dashboard} \rightarrow \text{6. Act \& Audit Drift}$$
* **Domain Challenges:**
  * **Sarcasm:** *"Great, another 20-page assignment!"* fools lexicon scorers into predicting positive sentiment.
  * **Multilingual / Code-Mixed Text:** Students frequently write in Hinglish (*"Sir ka teaching bahut accha hai"*), requiring multilingual transformers (**mBERT**, **XLM-RoBERTa**).
  * **Domain Polarity Shifts:** Words like *"hard"* or *"challenging"* can be positive praise in an honours course.
  * **Demographic Bias in Evaluations:** Studies show student evaluations often exhibit gender and racial biases; sentiment dashboards must be used for curriculum improvement, never as the sole metric for faculty firing/promotion.

---

## 5. Recommender Systems in Education (Assignment 4, Q1 & Q4)

### 5.1 Educational vs. Entertainment Recommenders

| Dimension | Entertainment Recommender (Netflix/YouTube) | Educational Recommender (MOOC / Tutoring) |
| :--- | :--- | :--- |
| **Success Metric** | Clicks, watch time, retention | Measured **learning gain**, skill mastery, course completion |
| **Sequence / Order** | Order rarely matters | **Strict Prerequisite Graph** (must master Calculus before Differential Equations) |
| **User Preference** | Give users whatever they enjoy | Giving easy quizzes users like teaches nothing; must target the **Zone of Proximal Development** (stretch, not overwhelm) |

### 5.2 Educational Recommendation Approaches & Cold-Start Analysis (Assignment 4, Q4)
* **Key Approaches:**
  1. **Content-Based Filtering:** Matches learner skill vectors against course topic tags, filtered by prerequisite rules.
  2. **Collaborative Filtering (CF):** Recommends courses/resources taken by academically similar peers.
  3. **Knowledge-Tracing Driven:** Uses BKT/DKT mastery estimates to assign practice problems for the next unmastered concept.
  4. **Multi-Armed Bandits ($\epsilon$-Greedy) & RL:** Treats each exercise type as an "arm" and next-question correctness as reward—**exploiting** the best-known exercise $90\%$ ($1-\epsilon$) of the time while **exploring** alternatives $10\%$ ($\epsilon$) of the time.
  5. **Spaced Repetition (Duolingo Half-Life Regression):** Models memory decay to schedule vocabulary reviews right before forgetting occurs.
* **Cold-Start Analysis at Portal Launch (Assignment 4, Q4):**
  * When launching a brand-new university elective portal with very few users and minimal rating history, **Collaborative Filtering fails due to the User/Item Cold-Start Problem and matrix sparsity** (cannot compute reliable peer similarities).
  * **Content-Based Filtering** (combined with prerequisite rules and an initial onboarding diagnostic/interest quiz) is superior at launch because it requires zero historical rating matrices—only course syllabi/topic tags and learner profiles—though it must gradually incorporate diversity/exploration to avoid narrowing student exposure.

---

# PART B: Machine Learning in Manufacturing

## 6. Industry 4.0 & Maintenance Paradigms

### 6.1 Smart Factory Data Ecosystem
Industry 4.0 connects physical machinery with Industrial IoT (IIoT) sensors and enterprise software:
* **Sensor Time Series:** High-frequency vibration (accelerometers), temperature, pressure, motor current, and acoustic emissions.
* **Machine Vision Images:** High-speed assembly line cameras, X-ray weld inspections, thermal imaging, and silicon wafer scans.
* **Process Parameters:** CNC speeds, temperatures, pressures, and batch recipes from **PLC/SCADA** and **MES** (Manufacturing Execution Systems).
* **Maintenance & ERP Logs:** Historical work orders, failure codes, technician notes, inventory, and supplier lead times.

### 6.2 Four Maintenance Strategies (Ranked from Least to Most Advanced)

| Strategy | How It Works | Example | Key Limitation |
| :--- | :--- | :--- | :--- |
| **1. Reactive (Run-to-Failure)** | Operate until the component breaks, then repair | Replacing a burned-out lightbulb | Causes catastrophic **unplanned downtime** (one stopped machine halts an entire assembly line) |
| **2. Preventive (Scheduled)** | Replace parts on a fixed time or usage schedule | Changing oil every $500\text{ operating hours}$ | Wastes money replacing healthy parts early while sudden unexpected failures still occur |
| **3. Condition-Based (CBM)** | Trigger maintenance when a single sensor crosses a static threshold | Alarm when vibration $> 1.8\text{ mm/s}$ | Often triggers too late; ignores multi-sensor interactions; prone to false alarms |
| **4. Predictive Maintenance (PdM)** | ML forecasts degradation trajectory across multiple sensors to repair *just in time* | *"Bearing 3 has ~25 operating days of Remaining Useful Life left"* | Requires clean sensor pipelines, historical run-to-failure data, and careful drift management |

### 6.3 Rare Visual Defect Detection: Supervised CNNs vs. Autoencoders
* **When Labelled Defects Exist:** Train a **Supervised CNN** (with data augmentation like rotations/flips) to classify defects on assembly lines (e.g., BMW paint/part inspection, semiconductor wafer defect classification).
* **When Defects Are Ultra-Rare (Zero Defect Labels):** Train an **Unsupervised Autoencoder** *exclusively on healthy/good parts*:
  * **Encoder** compresses the normal image/sensor window into a low-dimensional bottleneck (*"what normal looks like"*).
  * **Decoder** reconstructs the original input from the bottleneck.
  * **Inference:** A good part is reconstructed accurately (**low reconstruction error**); a defective part cannot be rebuilt cleanly by a model that has only ever seen perfection, yielding a **high reconstruction error** that flags the anomaly.
* **Isolation Forest (Tabular Sensor Anomaly Detection):** Builds randomized decision trees that recursively split features at random cut-points. Because anomalies are few and statistically distinct, they get isolated near the root in **very few splits (short average path length)**—fast and label-free.

---

## 7. Fault Assessment, Signal Features & Prognostics

### 7.1 The 4-Stage Fault Assessment Hierarchy
*(Note: A **Fault** is an abnormal operating condition such as a cracked bearing; a **Failure** is when the machine can no longer perform its function).*

$$\text{1. Detection} \longrightarrow \text{2. Diagnosis} \longrightarrow \text{3. Severity} \longrightarrow \text{4. Prognosis (RUL)}$$

1. **Detection (*Is something wrong?*):** Uses only normal baseline data via **Statistical Process Control (SPC)** or unsupervised anomaly detection (Autoencoders, Isolation Forest).
2. **Diagnosis (*What component failed and where?*):** Multi-class classification using labelled fault data (e.g., inner-race vs. outer-race bearing crack).
3. **Severity (*How bad is the damage?*):** Classification or regression estimating fault size.
4. **Prognosis (*How much time is left?*):** Regression/sequence models (LSTM, 1D-CNN, Transformers) predicting **Remaining Useful Life (RUL)** from run-to-failure trajectories (e.g., NASA C-MAPSS turbofan engine dataset).

### 7.2 Vibration Signal Feature Engineering
Raw high-frequency vibration waveforms are sliced into short time windows to extract diagnostic features:
* **Time-Domain Features:**
  * **Mean & Peak Amplitude:** Maximum absolute shock spike $\max(|x_i|)$.
  * **RMS (Root Mean Square):** Measures overall vibration energy; rises steadily as wear progresses.
  * **Crest Factor:** Ratio of Peak to RMS ($\text{Peak} / \text{RMS}$). Detects early localized impacts (e.g., a tiny crack causing sharp spikes before overall RMS energy rises significantly).
  * **Kurtosis:** Measures "spikiness" / heavy tails of the signal distribution.
* **Frequency-Domain Features (FFT):** Fast Fourier Transform converts time signals into frequency spectra—each mechanical fault (imbalance, misalignment, bearing defect) rings at a distinct characteristic frequency.
* **Time-Frequency Representations (STFT Spectrograms / Wavelets):** Convert non-stationary vibration signals into 2D time-frequency images fed directly into **2D CNNs** (e.g., CWRU Bearing benchmark dataset).

### 7.3 Manufacturing Challenges & Ethics (Both Halves of Unit IV)
* **Manufacturing Challenges:** Scarcity of run-to-failure labels, **domain shift** across machines (different loads, ambient temperatures, and mounting stiffness), and **alert fatigue** (maintenance engineers ignore systems that "cry wolf").
* **Ethical Risks Across Unit IV:**
  * *Education:* Self-fulfilling negative labels on students, biased teacher evaluations, and invasive webcam exam proctoring that disproportionately flags neurodivergent or poorly lit students.
  * *Manufacturing:* Using assembly-line computer vision cameras for intrusive worker surveillance rather than safety/quality.

---

# PART C: Unit IV Complete Worked Numericals

### Numerical Type 1: Content-Based Course Recommendation with Prerequisite Filter (Assignment 4, Q1)
**Core Formula:**
$$\text{Cosine Similarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|} = \frac{\sum_{i=1}^{n} u_i v_i}{\sqrt{\sum_{i=1}^{n} u_i^2} \sqrt{\sum_{i=1}^{n} v_i^2}}$$

**Worked Problem 1A (Assignment 4, Question 1):**
A learning platform represents profiles over `[Python, Statistics, Deep Learning, Web Dev]`.
* Learner vector: $\mathbf{u} = [0.3, \; 0.9, \; 0.6, \; 0.0]$
* Candidate courses:
  * **Course A (Statistical Learning with Neural Nets):** $\mathbf{v}_A = [0.2, \; 1.0, \; 0.5, \; 0.0]$
  * **Course B (Python for Web Apps):** $\mathbf{v}_B = [0.9, \; 0.1, \; 0.0, \; 0.6]$
  * **Course C (Deep Learning for Vision):** $\mathbf{v}_C = [0.1, \; 0.4, \; 0.9, \; 0.0]$
  * **Course D (Full-Stack Tech Survey):** $\mathbf{v}_D = [0.8, \; 0.8, \; 0.8, \; 0.8]$

Compute the cosine similarity for each course and determine which course is recommended.

* **Step 1: Compute Learner Vector Magnitude $\|\mathbf{u}\|$:**
  $$\|\mathbf{u}\| = \sqrt{0.3^2 + 0.9^2 + 0.6^2 + 0.0^2} = \sqrt{0.09 + 0.81 + 0.36 + 0} = \sqrt{1.26} \approx 1.1225$$
* **Step 2: Evaluate Course A:**
  * Dot product: $\mathbf{u} \cdot \mathbf{v}_A = (0.3)(0.2) + (0.9)(1.0) + (0.6)(0.5) + (0)(0) = 0.06 + 0.90 + 0.30 = 1.26$
  * Magnitude: $\|\mathbf{v}_A\| = \sqrt{0.2^2 + 1.0^2 + 0.5^2 + 0} = \sqrt{0.04 + 1.00 + 0.25} = \sqrt{1.29} \approx 1.1358$
  * $\text{Cosine}(\mathbf{u}, \mathbf{v}_A) = \frac{1.26}{1.1225 \times 1.1358} = \frac{1.26}{1.2749} \approx \mathbf{0.988}$
* **Step 3: Evaluate Course B:**
  * Dot product: $\mathbf{u} \cdot \mathbf{v}_B = (0.3)(0.9) + (0.9)(0.1) + (0.6)(0) + (0)(0.6) = 0.27 + 0.09 = 0.36$
  * Magnitude: $\|\mathbf{v}_B\| = \sqrt{0.9^2 + 0.1^2 + 0 + 0.6^2} = \sqrt{0.81 + 0.01 + 0.36} = \sqrt{1.18} \approx 1.0863$
  * $\text{Cosine}(\mathbf{u}, \mathbf{v}_B) = \frac{0.36}{1.1225 \times 1.0863} = \frac{0.36}{1.2194} \approx \mathbf{0.295}$
* **Step 4: Evaluate Course C:**
  * Dot product: $\mathbf{u} \cdot \mathbf{v}_C = (0.3)(0.1) + (0.9)(0.4) + (0.6)(0.9) + (0)(0) = 0.03 + 0.36 + 0.54 = 0.93$
  * Magnitude: $\|\mathbf{v}_C\| = \sqrt{0.1^2 + 0.4^2 + 0.9^2 + 0} = \sqrt{0.01 + 0.16 + 0.81} = \sqrt{0.98} \approx 0.9899$
  * $\text{Cosine}(\mathbf{u}, \mathbf{v}_C) = \frac{0.93}{1.1225 \times 0.9899} = \frac{0.93}{1.1112} \approx \mathbf{0.837}$
* **Step 5: Evaluate Course D:**
  * Dot product: $\mathbf{u} \cdot \mathbf{v}_D = (0.3)(0.8) + (0.9)(0.8) + (0.6)(0.8) + (0)(0.8) = 0.24 + 0.72 + 0.48 = 1.44$
  * Magnitude: $\|\mathbf{v}_D\| = \sqrt{0.8^2 + 0.8^2 + 0.8^2 + 0.8^2} = \sqrt{4 \times 0.64} = \sqrt{2.56} = 1.6000$
  * $\text{Cosine}(\mathbf{u}, \mathbf{v}_D) = \frac{1.44}{1.1225 \times 1.6000} = \frac{1.44}{1.7960} \approx \mathbf{0.802}$
* **Final Recommendation:** **Course A (Statistical Learning with Neural Nets)** is ranked #1 with the highest cosine similarity of **$0.988$**.

**Worked Problem 1B (Prerequisite Filtering Variant):**
Suppose binary tags `[Programming, Statistics, ML, Web]` give learner vector $\mathbf{u} = [1, 1, 0, 0]$ ($\|\mathbf{u}\| = \sqrt{2} \approx 1.414$):
* **Intro to ML** $\mathbf{v} = [1, 1, 1, 0]$: $\text{Cosine} = \frac{2}{\sqrt{2}\sqrt{3}} = \mathbf{0.82}$ (Prerequisites met $\rightarrow$ **Rank 1**).
* **Deep Learning** $\mathbf{v} = [1, 1, 1, 0]$: $\text{Cosine} = \mathbf{0.82}$ (**Requires Intro to ML $\rightarrow$ Filtered Out!**).
* **Probability** $\mathbf{v} = [0, 1, 0, 0]$: $\text{Cosine} = \frac{1}{\sqrt{2}} = \mathbf{0.71}$ (Prerequisites met $\rightarrow$ **Rank 2**).
* **Web Design** $\mathbf{v} = [1, 0, 0, 1]$: $\text{Cosine} = \frac{1}{\sqrt{2}\sqrt{2}} = \mathbf{0.50}$ (Prerequisites met $\rightarrow$ **Rank 3**).

---

### Numerical Type 2: VADER Compound Lexicon Sentiment Scoring (Assignment 4, Q2)
**Core Formula & Rules:**
$$\text{compound} = \frac{x}{\sqrt{x^2 + \alpha}} \quad (\text{where } \alpha = 15)$$
* **Dictionary:** `helpful` $= +2$, `clear` $= +2$, `good` $= +1$, `boring` $= -2$, `confusing` $= -2$, `slow` $= -1$.
* **Rules:** `"not"` / `"never"` flips the sign ($\times -1$) of the next sentiment word; `"very"` multiplies the next sentiment word by $1.5$.
* **Thresholds:** $\text{compound} \ge 0.05 \rightarrow \text{Positive}$; $\text{compound} \le -0.05 \rightarrow \text{Negative}$; otherwise $\text{Neutral}$.

**Worked Problem 2A (Assignment 4, Question 2):**
* **Comment 1:** *"The labs were very good but the lectures were boring."*
  * Adjusted word scores: `"very good"` $\rightarrow 1.5 \times (+1) = +1.5$; `"boring"` $\rightarrow -2.0$.
  * Sum: $x = 1.5 + (-2.0) = \mathbf{-0.5}$.
  * Compound score:
    $$\text{compound} = \frac{-0.5}{\sqrt{(-0.5)^2 + 15}} = \frac{-0.5}{\sqrt{15.25}} = \frac{-0.5}{3.9051} \approx \mathbf{-0.128}$$
  * Label: Since $-0.128 \le -0.05$, Label = **Negative**.
* **Comment 2:** *"The pace was slow and the topics were confusing."*
  * Adjusted word scores: `"slow"` $= -1$; `"confusing"` $= -2$.
  * Sum: $x = -1 + (-2) = \mathbf{-3}$.
  * Compound score:
    $$\text{compound} = \frac{-3}{\sqrt{(-3)^2 + 15}} = \frac{-3}{\sqrt{24}} = \frac{-3}{4.8990} \approx \mathbf{-0.612}$$
  * Label: Since $-0.612 \le -0.05$, Label = **Negative**.

**Worked Problem 2B (Lecture Slide Example):**
* **Comment:** *"Lectures were very helpful and clear, but labs were not good."*
  * Adjusted word scores: `"very helpful"` $= 1.5 \times (+2) = +3$; `"clear"` $= +2$; `"not good"` $= -1 \times (+1) = -1$.
  * Sum: $x = 3 + 2 - 1 = \mathbf{4}$.
  * Compound score:
    $$\text{compound} = \frac{4}{\sqrt{4^2 + 15}} = \frac{4}{\sqrt{31}} = \frac{4}{5.5678} \approx \mathbf{+0.718} \text{ (Positive)}$$

---

### Numerical Type 3: Logistic Regression Hypothesis & Sigmoid for Dropout (Assignment 4, Q3)
**Core Formulas:**
$$z = w_0 + w_1 x_1 + w_2 x_2 + w_3 x_3, \qquad P(\text{dropout}) = \frac{1}{1 + e^{-z}}$$

**Worked Problem 3 (Assignment 4, Question 3):**
Given $z = 2.0 - 1.8 x_1 - 2.5 x_2 - 0.3 x_3$ where $x_1 = \text{attendance}$, $x_2 = \text{average score}$, $x_3 = \text{logins/week}$:
* **Student P:** $x_1 = 0.50, \; x_2 = 0.50, \; x_3 = 2$
* **Student Q:** $x_1 = 0.40, \; x_2 = 0.30, \; x_3 = 1$

* **(a) Step-by-Step Substitution for $z$:**
  * **Student P:**
    $$z_P = 2.0 - 1.8(0.50) - 2.5(0.50) - 0.3(2) = 2.0 - 0.90 - 1.25 - 0.60 = \mathbf{-0.75}$$
  * **Student Q:**
    $$z_Q = 2.0 - 1.8(0.40) - 2.5(0.30) - 0.3(1) = 2.0 - 0.72 - 0.75 - 0.30 = \mathbf{+0.23}$$
* **(b) Sigmoid Probability $P(\text{dropout})$:**
  * **Student P:**
    $$P_P = \frac{1}{1 + e^{-(-0.75)}} = \frac{1}{1 + e^{0.75}} \approx \frac{1}{1 + 2.1170} = \frac{1}{3.1170} \approx \mathbf{0.3208 \text{ (or } 32.1\% \text{)}}$$
  * **Student Q:**
    $$P_Q = \frac{1}{1 + e^{-0.23}} \approx \frac{1}{1 + 0.7945} = \frac{1}{1.7945} \approx \mathbf{0.5573 \text{ (or } 55.7\% \text{)}}$$
* **(c) Threshold Decisions:**
  * **At $0.50$ threshold:** Only **Student Q** ($0.557 > 0.50$) is flagged; Student P ($0.321 < 0.50$) is missed.
  * **At lowered $0.30$ threshold:** **Both Student P ($0.321 > 0.30$) and Student Q ($0.557 > 0.30$)** are flagged for proactive advisor outreach.

---

### Numerical Type 4: Bayesian Knowledge Tracing (BKT) Mastery Update
**Core Formulas:**
1. **Posterior Probability Student Knew the Skill ($P(L \mid \text{Correct})$):**
   $$P(L \mid \text{Correct}) = \frac{P(L_0) \cdot (1 - P(\text{slip}))}{P(L_0) \cdot (1 - P(\text{slip})) + (1 - P(L_0)) \cdot P(\text{guess})}$$
   *(Note: If the answer is **Incorrect**, replace $(1 - P(\text{slip}))$ with $P(\text{slip})$, and $P(\text{guess})$ with $(1 - P(\text{guess}))$).*
2. **Updated Mastery After Learning Transition ($T$):**
   $$P(L_1) = P(L \mid \text{Evidence}) + \big(1 - P(L \mid \text{Evidence})\big) \cdot T$$

**Worked Problem 4:**
A student has prior mastery probability $P(L_0) = 0.30$, guess probability $P(\text{guess}) = 0.20$, slip probability $P(\text{slip}) = 0.10$, and learning transition rate $T = 0.15$. The student answers the practice question **correctly**. Compute the updated mastery probability $P(L_1)$.

* **Step 1: Evidence Update (Bayes' Rule after Correct Answer):**
  $$P(L \mid \text{Correct}) = \frac{0.30 \times (1 - 0.10)}{0.30 \times (1 - 0.10) + (1 - 0.30) \times 0.20} = \frac{0.30 \times 0.90}{(0.30 \times 0.90) + (0.70 \times 0.20)}$$
  $$P(L \mid \text{Correct}) = \frac{0.27}{0.27 + 0.14} = \frac{0.27}{0.41} \approx \mathbf{0.6585 \text{ (or } 66\% \text{)}}$$
* **Step 2: Apply Learning Transition ($T = 0.15$):**
  $$P(L_1) = 0.6585 + (1 - 0.6585) \times 0.15 = 0.6585 + (0.3415 \times 0.15) = 0.6585 + 0.0512 \approx \mathbf{0.7097 \text{ (or } 71\% \text{)}}$$
* **Interpretation:** Mastery rises from $30\%$ to **$71\%$**. The tutor continues serving practice problems until $P(L_n) \ge 0.95$ before advancing to the next concept.

---

### Numerical Type 5: Manufacturing Vibration Fault Features (RMS & Crest Factor)
**Core Formulas:**
$$\text{RMS} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} x_i^2}, \qquad \text{Peak} = \max_i |x_i|, \qquad \text{Crest Factor} = \frac{\text{Peak}}{\text{RMS}}$$

**Worked Problem 5:**
An accelerometer records $N = 6$ vibration samples (in $\text{mm/s}$):
* **Healthy Bearing:** $[0.5, \; 0.6, \; 0.4, \; 0.5, \; 0.6, \; -0.4]$
* **Cracked Bearing (with one impact spike replacing $0.4 \rightarrow 2.4$):** $[0.5, \; 0.6, \; 2.4, \; 0.5, \; 0.6, \; -0.4]$

Compute $\text{RMS}$ and $\text{Crest Factor}$ for both states.

* **Part (a): Healthy Bearing:**
  * Sum of squares: $\sum x_i^2 = 0.5^2 + 0.6^2 + 0.4^2 + 0.5^2 + 0.6^2 + (-0.4)^2 = 0.25 + 0.36 + 0.16 + 0.25 + 0.36 + 0.16 = 1.54$
  * $\text{RMS}_{\text{healthy}} = \sqrt{\frac{1.54}{6}} = \sqrt{0.2567} \approx \mathbf{0.507 \text{ (or } 0.51\text{ mm/s)}}$
  * $\text{Peak}_{\text{healthy}} = 0.6\text{ mm/s}$
  * $\text{Crest Factor}_{\text{healthy}} = \frac{0.6}{0.51} \approx \mathbf{1.18}$
* **Part (b): Cracked Bearing:**
  * Sum of squares: $\sum x_i^2 = 0.25 + 0.36 + 2.4^2 + 0.25 + 0.36 + 0.16 = 1.38 + 5.76 = 7.14$
  * $\text{RMS}_{\text{cracked}} = \sqrt{\frac{7.14}{6}} = \sqrt{1.1900} \approx \mathbf{1.091 \text{ (or } 1.09\text{ mm/s)}}$
  * $\text{Peak}_{\text{cracked}} = 2.4\text{ mm/s}$
  * $\text{Crest Factor}_{\text{cracked}} = \frac{2.4}{1.09} \approx \mathbf{2.20}$
* **Conclusion:** Both RMS ($0.51 \rightarrow 1.09$) and Crest Factor ($1.18 \rightarrow 2.20$) double upon bearing impact, providing clear early warning signatures for predictive maintenance.

---

### Numerical Type 6: Statistical Process Control (SPC) Control Chart Limits
**Core Formulas:**
$$\text{UCL} = \mu + 3\sigma, \qquad \text{LCL} = \mu - 3\sigma, \qquad z = \frac{x - \mu}{\sigma}$$

**Worked Problem 6:**
A CNC spindle operates normally at mean temperature $\mu = 60^\circ\text{C}$ with standard deviation $\sigma = 2^\circ\text{C}$.
(a) Calculate the Upper Control Limit ($\text{UCL}$) and Lower Control Limit ($\text{LCL}$).
(b) A sensor reads $x = 67.5^\circ\text{C}$. Compute the $z$-score and determine whether an alarm fires.

* **Part (a): Control Limits:**
  $$\text{UCL} = 60 + 3(2) = \mathbf{66^\circ\text{C}}, \qquad \text{LCL} = 60 - 3(2) = \mathbf{54^\circ\text{C}}$$
* **Part (b): Alarm Evaluation:**
  $$z = \frac{67.5 - 60}{2} = \frac{7.5}{2} = \mathbf{3.75}$$
  Since $67.5^\circ\text{C} > \text{UCL } (66^\circ\text{C})$ and $z = 3.75 > 3$, the process is **out of statistical control** and triggers an immediate alarm. *(Limitation: Univariate SPC misses subtle multi-sensor faults where temperature is $64^\circ\text{C}$, vibration is slightly elevated, and current is slightly high—each within $3\sigma$ alone, requiring multivariate ML).*