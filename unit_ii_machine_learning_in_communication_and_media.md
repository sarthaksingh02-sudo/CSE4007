# UNIT II: Machine Learning in Communication and Media (CSE4007)

## Syllabus Coverage Checklist
1. **ML in Communication & Media Industries:** Evolution from traditional broadcast to personalized streaming, data types (structured, unstructured, multimodal, engagement logs), and industry challenges (volume/velocity, sarcasm, bots, multimodality).
2. **Sentiment Analysis & NLP Foundations:** Lexicon-based vs. Classical ML vs. Deep Learning/Transformers, text preprocessing pipeline (tokenization, stop-words, stemming, lemmatization, $n$-grams, emoji expansion), and numerical text representations (TF-IDF, Word Embeddings, Transformer Encodings).
3. **Real-Time Streaming Analytics:** Stream vs. batch processing, the 4-stage real-time ingestion pipeline ($\text{Ingest} \rightarrow \text{Process} \rightarrow \text{Analyse} \rightarrow \text{Act}$), rolling sentiment index, share of voice, crisis alerting, and model/slang drift.
4. **Deep Learning for Social Media Analytics:** CNNs (vision/moderation), RNN/LSTMs (sequences), Transformers/BERT (self-attention & context), Graph Neural Networks/GNNs (propagation graphs & bot rings), and Multimodal Fusion architectures.
5. **Recommendation Systems & Collaborative Filtering:** Popularity, Content-Based, Collaborative Filtering (User-based vs. Item-based), Matrix Factorization (Latent Factor Models), Embedding-based Neural CF, cold-start & sparsity, Two-Stage Retrieval + Ranking, and offline/online evaluation ($\text{Precision@K}, \text{Recall@K}, \text{NDCG@K}$, A/B testing).
6. **Ethics, Regulation & Platform Governance:** Algorithmic bias, privacy, filter bubbles & mitigation strategies, deepfake provenance/watermarking, human-in-the-loop moderation, and regulations (GDPR, EU DSA, India IT Rules 2021 & DPDP Act, US COPPA).

---

## 1. Machine Learning in Communication and Media

### 1.1 Why ML Transformed Media & Telecom
Modern media spans broadcast television, OTT streaming platforms (Netflix, YouTube, Spotify), social networks, news portals, telecom operators, and digital advertising. ML became indispensable due to:
* **Explosive Data Volume & Velocity:** Billions of daily posts, video uploads, clicks, and network call records cannot be curated manually.
* **Real-Time Engagement:** Users expect instant feed updates, live captions, and immediate customer support.
* **Personalization as a Competitive Edge:** Over $80\%$ of Netflix viewing and $2\text{--}3\times$ social feed engagement lifts come directly from ML-driven personalization rather than static schedules.

| Media Function | Traditional Approach | ML-Powered Approach |
| :--- | :--- | :--- |
| **Content Distribution** | Fixed broadcast schedules, identical front pages | Individualized real-time feeds and dynamic artwork thumbnails (Netflix) |
| **Audience Insights** | Periodic surveys, sample-based TRP ratings | Continuous behavioral and clickstream analytics across every user |
| **Brand & Show Sentiment** | Manual press clipping and focus groups | Real-time automated NLP scoring millions of posts per hour |
| **Recommendations & Moderation** | Human editors and manual review queues | Collaborative filtering, deep neural rankers, and automated policy classifiers |
| **Advertising** | Broad demographic buckets (age, city) | Individual-level Click-Through Rate (CTR) and conversion prediction |

### 1.2 Media Data Taxonomy & Core Challenges
* **Structured Data:** Viewership logs, star ratings, Click-Through Rates (CTR), subscription billing, and telecom recharge histories.
* **Unstructured Data:** Tweets/posts, news articles, podcasts, video streams, images, and user comments.
* **Network & Engagement Logs:** Watch-through duration, pause/skip events, share/retweet graphs, and Call Detail Records (CDRs).
* **Multimodal Telecom Churn Example:** Combining structured signals (shrinking recharge amounts + falling mobile data usage) with unstructured signals (two angry customer-care call transcripts about network coverage) allows a telecom operator to trigger a targeted retention offer before the subscriber ports out.
* **Key Domain Challenges:**
  1. **Scale & Velocity:** Processing tens of thousands of events per second with sub-100 ms latency.
  2. **Multimodality:** A meme may pair a benign photograph with benign text that together convey hate speech or misinformation.
  3. **Noise, Sarcasm & Adversarial Actors:** Slang, code-mixing (e.g., Hinglish), sarcasm, coordinated bot farms, and synthetic deepfakes.

---

## 2. Sentiment Analysis & NLP Text Representation

### 2.1 Three Approaches to Sentiment Analysis
Sentiment analysis classifies the opinion or emotion expressed in text as **Positive**, **Negative**, or **Neutral**:

| Approach | Mechanism | Representative Tools | Trade-offs & Limitations |
| :--- | :--- | :--- | :--- |
| **Lexicon-Based** | Sums predefined sentiment weights from a dictionary alongside heuristic rules for negation (`not`) and intensifiers (`very`) | VADER, TextBlob, SentiWordNet | Requires **no labelled training data**; fast, but fails on sarcasm and domain context |
| **Classical ML** | Trains statistical classifiers on engineered Bag-of-Words or TF-IDF vectors | Naive Bayes, SVM, Logistic Regression | Learns domain-specific vocabulary; needs labelled data; ignores long-range word order |
| **Deep Learning & Transformers** | Learns contextual representations directly from raw sequences using self-attention | LSTM, BERT, RoBERTa, FinBERT | Understands negation, context, and idioms; computationally heavy and less explainable |

### 2.2 NLP Text Preprocessing Pipeline
Before classical ML or neural models can process social media text, raw strings undergo standardized cleaning:
1. **Noise Removal & Normalization:** Strip URLs (`https://...`), user handles (`@streamco`), and normalize elongated characters (`sooo goood` $\rightarrow$ `so good`).
2. **Emoji & Slang Expansion:** Emojis carry dense sentiment signals and are **translated into text tokens rather than deleted** (e.g., 😍 $\rightarrow$ `[heart-eyes]`, `OMG` $\rightarrow$ `oh my god`).
3. **Tokenization:** Splits sentences into discrete units (words or sub-words).
4. **Stop-Word Removal:** Filters out high-frequency grammatical filler words (`the`, `is`, `at`) that carry minimal discriminatory signal *(caution: never strip negation words like `not` or `never`!)*.
5. **Stemming vs. Lemmatization:**
   * **Stemming:** Crudely chops word endings using heuristic rules (`studies` $\rightarrow$ `studi`). Fast, but produces non-dictionary roots.
   * **Lemmatization:** Uses morphological vocabulary analysis to map words to their valid dictionary base form (`studies` $\rightarrow$ `study`, `better` $\rightarrow$ `good`).
6. **$n$-Grams:** Captures contiguous sequences of $n$ tokens (e.g., bigrams like `"not good"`), partially preserving local negation for Bag-of-Words models.
7. **Naive Bayes Intuition:** Learns how much more frequently each word appears in positive versus negative posts and multiplies those conditional word probabilities together—called *"naive"* because it assumes word occurrences are statistically independent.

### 2.3 Evolution of Numerical Text Representations
* **TF-IDF (Term Frequency–Inverse Document Frequency):** Weights word counts by how rare the word is across the entire corpus. Common words (`the`) score near zero; distinctive words (`goal`) score high. *Limitation:* Treats `"good"` and `"excellent"` as completely unrelated orthogonal dimensions and ignores word order.
* **Word Embeddings (Word2Vec, GloVe):** Maps each word to a dense, low-dimensional vector where semantically similar words lie close together in vector space. *Limitation:* Static—assigns a single vector per word regardless of context (cannot distinguish river `"bank"` from money `"bank"`).
* **Contextual Transformer Encodings (BERT / RoBERTa):** Generates dynamic token vectors conditioned on the **entire surrounding sentence** via bidirectional self-attention.

---

## 3. Real-Time Streaming Analytics Pipeline

### 3.1 Stream vs. Batch Processing
* **Batch Processing:** Accumulates data over hours or overnight before running jobs. Cheaper and suited for periodic reporting.
* **Real-Time Streaming:** Continuously ingests and scores unbounded event streams within seconds for immediate action (live broadcast tracking, outage crisis management, priority routing of angry customer tweets).

### 3.2 The 4-Stage Streaming Architecture (Assignment 2, Q1)
$$\text{Ingest} \longrightarrow \text{Process} \longrightarrow \text{Analyse} \longrightarrow \text{Act}$$
1. **Ingest:** Distributed message brokers (e.g., Apache Kafka) and streaming APIs collect live social posts, video plays, and ad impressions at high throughput without dropping spikes.
2. **Process:** Stream processing engines (e.g., Apache Flink, Spark Streaming) deduplicate, filter spam/bots, expand emojis/slang, and enrich metadata on the fly.
3. **Analyse:** Low-latency ML models (fine-tuned BERT/distilled transformers) score sentiment, detect anomalies, and compute rolling metrics over sliding time windows (e.g., 5-minute windows).
4. **Act:** Real-time dashboards visualize trends; automated threshold alerts trigger PR responses (e.g., spotting a payment app outage within minutes when sentiment collapses below $-0.10$), content moderation, or priority customer service queues.
* **Model Drift in Media:** Social slang and memes evolve rapidly (e.g., `"sick"` shifting from negative to positive), causing model accuracy to decay unless pipelines continuously sample fresh posts for human re-labelling and retraining.

---

## 4. Deep Learning for Social Media Analytics

### 4.1 Core Neural Architectures in Media (Assignment 2, Q3 & Q5)

| Architecture | Input Modality | How It Works | Media & Social Applications |
| :--- | :--- | :--- | :--- |
| **CNN (Convolutional Neural Network)** | Images & video frames | Applies learned spatial filters to detect local patterns hierarchically: $\text{edges} \rightarrow \text{shapes} \rightarrow \text{objects}$ | Brand logo detection, NSFW/violence image moderation, thumbnail selection |
| **RNN / LSTM** | Sequential data (text, clickstreams) | Processes tokens one step at a time with gated memory; suffers from fading memory on very long sequences | Sentence sentiment, predicting next video in a user session |
| **Transformer (BERT)** | Text & multimodal tokens | Uses **self-attention** to directly connect every pair of words simultaneously regardless of distance | Hate speech detection, topic classification, translation, chatbots |
| **Graph Neural Network (GNN)** | Social & sharing graphs | Aggregates features across a node's network neighborhood (who follows, replies, or reshares whom) | Detecting coordinated bot rings, echo chambers, and fake news propagation |
| **Multimodal Fusion** | $\text{Text} + \text{Image} + \text{Audio} + \text{Graph}$ | Specialist encoders (BERT for text, CNN/ViT for video frames, audio encoders, GNN for sharing network) fuse embeddings into a shared latent space | Video moderation (Assignment 2, Q5), meme toxicity detection, cross-modal video search |

### 4.2 Detecting Coordinated Misinformation & Moderating Video (Assignment 2, Q3 & Q5)
* **Coordinated Misinformation Detection (Q3):** Combines **Transformers** (analyzing sensationalist linguistic patterns and cross-checking claims) with **Graph Neural Networks (GNNs)** that inspect *propagation graphs*—fake news spreads in unnatural, synchronized bursts from newly created bot clusters rather than organic diffusion trees.
* **Video Moderation Architecture (Q5):** A **Multimodal Deep Learning Architecture** (pairing a **3D-CNN / Vision Transformer** on sampled video frames + **Speech-to-Text + BERT** on audio transcripts/captions) outperforms single-modality models because policy violations often hide in spoken audio, on-screen text overlays, or temporal action sequences rather than a single static frame.

---

## 5. Recommendation Systems & Collaborative Filtering

### 5.1 Four Recommendation Paradigms (Assignment 2, Q2)

| Approach | Core Logic | Real-World Example | Primary Limitation |
| :--- | :--- | :--- | :--- |
| **Popularity-Based** | Recommends globally trending items | *"Top 10 Trending in India Today"* | Zero personalization; ignores niche tastes |
| **Content-Based Filtering** | Matches item metadata/attributes to a user's historical profile | Watched 3 sci-fi space films $\rightarrow$ recommends a 4th space film | **Filter bubble / over-specialization** (never surprises user with new genres) |
| **Collaborative Filtering (CF)** | Leverages wisdom of the crowd: *"Users who agreed in the past will agree in the future"* | *"Customers who watched this also watched..."* | **Cold-Start Problem** (fails for brand-new users or items with zero interactions) and **Sparsity** |
| **Hybrid / Deep Neural CF** | Combines user-item interactions, content embeddings, and real-time context (time, device) | Spotify Discover Weekly (CF + audio CNN), Netflix home feed | High engineering complexity and compute cost |

* **User-Based CF vs. Item-Based CF:**
  * *User-Based CF:* Finds peer users with similar rating vectors and predicts ratings as a similarity-weighted average.
  * *Item-Based CF:* Computes similarity between items based on co-rating patterns. Preferred at scale because item relationships change much more slowly than individual user tastes.
* **Cold-Start Analysis for a New Platform (Assignment 2, Q2):** At launch, a new streaming platform has very few users and sparse ratings, crippling Collaborative Filtering. **Content-Based Filtering** (combined with onboarding genre quizzes and popularity priors) is far more suitable initially because it relies solely on item metadata rather than historical user-item interaction matrices.

### 5.2 Matrix Factorization (Latent Factor Model)
* **Core Idea:** The massive user-item rating matrix $R$ ($m \text{ users} \times n \text{ items}$) is mostly empty (sparse). Matrix Factorization decomposes $R$ into two low-rank dense matrices of $k$ hidden (**latent**) factors (e.g., action-ness, comedy-ness, romance-ness):
  $$R \approx U \times V^T$$
  where $U$ ($m \times k$) holds **user taste vectors** and $V$ ($n \times k$) holds **item characteristic vectors**.
* **Predicting Missing Values:** The predicted rating for user $u$ on unseen item $i$ is simply the **dot product** of their latent vectors:
  $$\hat{r}_{u,i} = \mathbf{u}_u \cdot \mathbf{v}_i = \sum_{f=1}^{k} u_{u,f} \cdot v_{i,f}$$
* **Cosine Similarity vs. Dot Product:**
  * **Cosine Similarity** $\frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}$ normalizes vector lengths, measuring pure directional alignment (taste profile) independent of rating volume.
  * **Dot Product** $\mathbf{u} \cdot \mathbf{v}$ preserves vector magnitude, rewarding strong, confident affinity.
* **Two-Stage Production Architecture (YouTube / Scale):** Scoring millions of items with a heavy neural network per request is too slow. Platforms use:
  1. **Candidate Generation (Retrieval):** Fast approximate nearest-neighbor search over embeddings narrows millions of videos down to a few hundred candidates.
  2. **Ranking:** A deep neural network scores and ranks those few hundred candidates using rich contextual features.

---

## 6. Ethics, Filter Bubbles & Platform Regulation

### 6.1 Filter Bubbles & Mitigation Strategies (Assignment 2, Q4)
* **How Filter Bubbles Form:** Clicking one type of content signals to the recommender that the user prefers it $\rightarrow$ the model serves narrower, similar content $\rightarrow$ exposure to diverse viewpoints shrinks, creating ideological echo chambers.
* **Mitigation Strategies:**
  1. **Controlled Exploration ($\epsilon$-Greedy / Bandits):** Reserve a fraction of feed slots for serendipitous, out-of-bubble recommendations.
  2. **Diversity & Novelty Re-Ranking (MMR):** Penalize consecutive items from the same topic/creator during final feed ranking.
  3. **User Transparency & Controls:** Explain *"Why am I seeing this?"* and provide explicit controls to reset tastes or toggle chronological/diverse feeds.

### 6.2 Moderation, Deepfakes & Regulatory Frameworks
* **Human-in-the-Loop Content Moderation:** Automated classifiers auto-publish high-confidence safe posts, auto-remove clear policy violations, and route borderline/ambiguous cases to human moderators whose verdicts feed back into training data.
* **Deepfakes & Provenance:** Synthetic voice cloning and deepfake videos require cryptographic watermarking and content provenance standards (e.g., C2PA).
* **Bias Warning:** Moderation models trained predominantly on English fail or over-flag dialects and non-English languages; conversational bots trained unchecked on live user inputs can quickly learn toxic behavior (e.g., Microsoft Tay, 2016).

| Regulation | Region | Key Requirements for Media & AI Platforms |
| :--- | :--- | :--- |
| **GDPR** | European Union | User consent for behavioral tracking, data minimization, and explanation of automated profiling. |
| **Digital Services Act (DSA)** | European Union | Mandatory transparency for recommender algorithms, risk audits for systemic misinformation, and clear moderation appeals. |
| **IT Rules 2021 & DPDP Act** | India | Rapid takedown compliance, local grievance redressal officers, traceability mandates, and verifiable consent for personal data. |
| **COPPA** | United States | Strict parental consent and prohibition of behavioral ad profiling for children under 13. |

---

## 7. Unit II Complete Worked Numericals

### Numerical Type 1: User-Based Collaborative Filtering (User-Item Matrix)
**Core Formulas:**
$$\text{Cosine Similarity}(A, B) = \frac{\mathbf{r}_A \cdot \mathbf{r}_B}{\|\mathbf{r}_A\| \|\mathbf{r}_B\|} = \frac{\sum_{i \in I_{AB}} r_{A,i} \, r_{B,i}}{\sqrt{\sum_{i \in I_{AB}} r_{A,i}^2} \sqrt{\sum_{i \in I_{AB}} r_{B,i}^2}}$$
$$\hat{r}_{A, \text{target}} = \frac{\sum_{u} \text{sim}(A, u) \cdot r_{u, \text{target}}}{\sum_{u} |\text{sim}(A, u)|}$$
*(Note: Compute similarity using only items co-rated by both users).*

**Worked Problem 1:**
Given the user-film rating matrix below (scale 1–5), predict Asha's missing rating (`?`) for **Film 4 (F4)** using User-Based Collaborative Filtering:

| User | Film 1 (F1) | Film 2 (F2) | Film 3 (F3) | Film 4 (F4) |
| :--- | :---: | :---: | :---: | :---: |
| **Asha (A)** | 5 | 4 | 1 | **?** |
| **Bharat (B)** | 4 | 5 | 2 | 5 |
| **Chitra (C)** | 1 | 2 | 5 | 1 |

* **Step 1: Compute Cosine Similarity between Asha and Bharat on co-rated films (F1, F2, F3):**
  * Dot product: $\mathbf{r}_A \cdot \mathbf{r}_B = (5 \times 4) + (4 \times 5) + (1 \times 2) = 20 + 20 + 2 = 42$
  * Vector norms:
    $$\|\mathbf{r}_A\| = \sqrt{5^2 + 4^2 + 1^2} = \sqrt{25 + 16 + 1} = \sqrt{42} \approx 6.481$$
    $$\|\mathbf{r}_B\| = \sqrt{4^2 + 5^2 + 2^2} = \sqrt{16 + 25 + 4} = \sqrt{45} \approx 6.708$$
  * Cosine similarity:
    $$\text{Cosine}(A, B) = \frac{42}{\sqrt{42} \times \sqrt{45}} = \frac{42}{43.474} \approx 0.966 \text{ (or } 0.97 \text{)}$$

* **Step 2: Compute Cosine Similarity between Asha and Chitra on co-rated films (F1, F2, F3):**
  * Dot product: $\mathbf{r}_A \cdot \mathbf{r}_C = (5 \times 1) + (4 \times 2) + (1 \times 5) = 5 + 8 + 5 = 18$
  * Vector norm of Chitra:
    $$\|\mathbf{r}_C\| = \sqrt{1^2 + 2^2 + 5^2} = \sqrt{1 + 4 + 25} = \sqrt{30} \approx 5.477$$
  * Cosine similarity:
    $$\text{Cosine}(A, C) = \frac{18}{6.481 \times 5.477} = \frac{18}{35.496} \approx 0.507 \text{ (or } 0.51 \text{)}$$

* **Step 3: Compute Weighted Rating Prediction for Film 4:**
  $$\hat{r}_{A, F4} = \frac{(0.97 \times 5) + (0.51 \times 1)}{0.97 + 0.51} = \frac{4.85 + 0.51}{1.48} = \frac{5.36}{1.48} \approx 3.62 \text{ (or } 3.6 \text{)}$$
* **Conclusion:** Asha is predicted to rate Film 4 around **$3.6 / 5$** (strongly influenced by Bharat, whose taste closely matches hers).

---

### Numerical Type 2: Missing Value Prediction via Latent Factor Matrix Factorization
**Core Formula:**
$$\hat{R} = U \times V^T \implies \hat{r}_{u,i} = \sum_{f=1}^{k} U_{u,f} \cdot V_{i,f}$$

**Worked Problem 2:**
A streaming service decomposes its sparse rating matrix $R$ into $k = 2$ latent factors: **Factor 1 (Action)** and **Factor 2 (Romance)**.
* User taste matrix $U$ (rows = Users $U_1, U_2, U_3$):
  $$U = \begin{bmatrix} 2.0 & 0.5 \\ 0.4 & 2.2 \\ 1.5 & 1.5 \end{bmatrix}$$
* Item factor matrix $V$ (rows = Movies $M_1, M_2, M_3$):
  $$V = \begin{bmatrix} 2.2 & 0.2 \\ 0.3 & 2.0 \\ 1.8 & 1.6 \end{bmatrix}$$
Find the predicted rating for missing entry $R_{1,2}$ (User 1 on Movie 2) and $R_{2,3}$ (User 2 on Movie 3), and reconstruct the full predicted matrix $\hat{R} = U V^T$.

* **Step 1: Predict $R_{1,2}$ (Row 1 of $U$ $\cdot$ Row 2 of $V$):**
  $$\hat{r}_{1,2} = (2.0 \times 0.3) + (0.5 \times 2.0) = 0.60 + 1.00 = 1.60$$
* **Step 2: Predict $R_{2,3}$ (Row 2 of $U$ $\cdot$ Row 3 of $V$):**
  $$\hat{r}_{2,3} = (0.4 \times 1.8) + (2.2 \times 1.6) = 0.72 + 3.52 = 4.24$$
* **Step 3: Full Reconstructed Matrix $\hat{R} = U \times V^T$:**
  $$\hat{R} = \begin{bmatrix} 2.0 & 0.5 \\ 0.4 & 2.2 \\ 1.5 & 1.5 \end{bmatrix} \begin{bmatrix} 2.2 & 0.3 & 1.8 \\ 0.2 & 2.0 & 1.6 \end{bmatrix} = \begin{bmatrix} 4.50 & \mathbf{1.60} & 4.40 \\ 1.32 & 4.52 & \mathbf{4.24} \\ 3.60 & 3.45 & 5.10 \end{bmatrix}$$
  Every missing blank in $R$ is now filled via latent dot products!

---

### Numerical Type 3: Embedding-Based Affinity Scoring
**Core Formula:**
$$\text{Affinity Score} = \mathbf{u} \cdot \mathbf{v} = \sum_{d=1}^{D} u_d v_d$$

**Worked Problem 3:**
In a shared 3-dimensional latent space `[Action, Comedy, Drama]`, a user's embedding vector is $\mathbf{u} = [0.2, 0.8, 0.5]$ and a candidate show's embedding vector is $\mathbf{v} = [0.3, 0.7, 0.4]$. Compute the embedding affinity score and identify which latent dimension drives the match.

* **Step 1: Compute Dot Product:**
  $$\text{Score} = (0.2 \times 0.3) + (0.8 \times 0.7) + (0.5 \times 0.4) = 0.06 + 0.56 + 0.20 = 0.82$$
* **Step 2: Interpretation:** The high score of **$0.82$** indicates strong affinity, driven primarily by the **Comedy** dimension ($0.56$ out of $0.82$, or $68\%$ of total affinity).

---

### Numerical Type 4: Lexicon-Based Sentiment Scoring & Failure Cases
**Core Formula:**
$$\text{Raw Sentiment Score} = \sum_{w \in \text{Text}} \text{weight}(w)$$

**Worked Problem 4:**
Using the lexicon weights: `loved` $= +3$, `best` $= +2$, `great` $= +2$, `disappointed` $= -3$, `rushed` $= -2$:
1. *"Loved the finale, best episode yet."* $\rightarrow +3 + 2 = \mathbf{+5}$ (Correctly Positive).
2. *"Disappointed by the ending, felt rushed."* $\rightarrow -3 + (-2) = \mathbf{-5}$ (Correctly Negative).
3. *"The finale was not great."* $\rightarrow$ Naive bag-of-words lexicon sees `great` $= \mathbf{+2}$ (Fails due to **negation** unless a negation rule flips the sign).
4. *"Oh great, the app crashed again."* $\rightarrow$ Lexicon sees `great` $= \mathbf{+2}$ (Fails due to **sarcasm**; requires contextual Transformers like BERT).

---

### Numerical Type 5: TF-IDF Weighting
**Core Formulas:**
$$\text{TF}(t, d) = \text{count of term } t \text{ in document } d$$
$$\text{IDF}(t) = \log_{10}\left(\frac{N}{\text{df}(t)}\right), \qquad \text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$

**Worked Problem 5:**
A corpus contains $N = 1,000$ social media posts. A specific post mentions `"goal"` $3$ times and `"the"` $5$ times. Across the entire corpus, `"goal"` appears in $10$ posts, while `"the"` appears in all $1,000$ posts. Compute the TF-IDF score for both words.

* **For `"goal"`:**
  $$\text{TF-IDF}(\text{"goal"}) = 3 \times \log_{10}\left(\frac{1,000}{10}\right) = 3 \times \log_{10}(100) = 3 \times 2 = \mathbf{6.0}$$
* **For `"the"`:**
  $$\text{TF-IDF}(\text{"the"}) = 5 \times \log_{10}\left(\frac{1,000}{1,000}\right) = 5 \times \log_{10}(1) = 5 \times 0 = \mathbf{0.0}$$
* **Conclusion:** Distinctive keywords receive high weights ($6.0$), whereas ubiquitous stop-words automatically collapse to $0$.

---

### Numerical Type 6: Rolling Sentiment Index & Share of Voice
**Core Formulas:**
$$\text{Sentiment Index} = \frac{N_{\text{positive}} - N_{\text{negative}}}{N_{\text{total}}}, \qquad \text{Share of Voice (SoV)} = \frac{\text{Brand Mentions}}{\text{Total Category Mentions}} \times 100\%$$

**Worked Problem 6:**
During a 10-minute window of a live sports broadcast, $500$ tweets mention a streaming brand: $300$ are positive, $120$ are negative, and $80$ are neutral. Meanwhile, total tweets across all competing streaming platforms in that window equal $2,500$. Compute the Sentiment Index and Share of Voice.
* $\text{Sentiment Index} = \frac{300 - 120}{500} = \frac{180}{500} = \mathbf{+0.36}$
* $\text{Share of Voice} = \frac{500}{2,500} \times 100\% = \mathbf{20\%}$

---

### Numerical Type 7: Top-$K$ Ranking Metrics ($\text{Precision@K}$, $\text{Recall@K}$, $\text{DCG@K}$, $\text{NDCG@K}$)
**Core Formulas:**
$$\text{Precision@K} = \frac{\text{Relevant items in top } K}{K}, \qquad \text{Recall@K} = \frac{\text{Relevant items in top } K}{\text{Total relevant items existing}}$$
$$\text{DCG@K} = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$
where $\text{rel}_i \in \{0, 1\}$ indicates whether the item at rank $i$ is relevant, and $\text{IDCG@K}$ is the Ideal DCG when all relevant hits are placed at the very top positions ($i = 1, 2, \dots$).

**Worked Problem 7:**
A user has **6 total relevant movies** in the catalog. A recommender shows a top-$5$ list ($K = 5$), and the user clicks (relevant hits, $\text{rel}_i = 1$) on the items at **positions 1, 3, and 4** (positions 2 and 5 are misses, $\text{rel}_i = 0$). Compute $\text{Precision@5}$, $\text{Recall@5}$, $\text{DCG@5}$, and $\text{NDCG@5}$.

* **Step 1: Compute $\text{Precision@5}$ and $\text{Recall@5}$:**
  * Number of hits in top 5 $= 3$ (at ranks 1, 3, 4).
  * $\text{Precision@5} = \frac{3}{5} = \mathbf{0.60}$ ($60\%$)
  * $\text{Recall@5} = \frac{3}{6} = \mathbf{0.50}$ ($50\%$)

* **Step 2: Compute Position Discount Factors $\frac{1}{\log_2(i + 1)}$:**
  * Position $i = 1$: $\frac{1}{\log_2(2)} = \frac{1}{1.000} = \mathbf{1.00}$
  * Position $i = 2$: $\frac{1}{\log_2(3)} = \frac{1}{1.585} = \mathbf{0.63}$
  * Position $i = 3$: $\frac{1}{\log_2(4)} = \frac{1}{2.000} = \mathbf{0.50}$
  * Position $i = 4$: $\frac{1}{\log_2(5)} = \frac{1}{2.322} = \mathbf{0.43}$
  * Position $i = 5$: $\frac{1}{\log_2(6)} = \frac{1}{2.585} = \mathbf{0.39}$

* **Step 3: Compute Actual $\text{DCG@5}$ (hits at $i = 1, 3, 4$):**
  $$\text{DCG@5} = (1 \times 1.00) + (0 \times 0.63) + (1 \times 0.50) + (1 \times 0.43) + (0 \times 0.39) = 1.00 + 0.50 + 0.43 = \mathbf{1.93}$$

* **Step 4: Compute Ideal $\text{IDCG@5}$ (if the 3 hits were ranked at the top positions $i = 1, 2, 3$):**
  $$\text{IDCG@5} = 1.00 + 0.63 + 0.50 = \mathbf{2.13}$$

* **Step 5: Compute Normalized $\text{NDCG@5}$:**
  $$\text{NDCG@5} = \frac{\text{DCG@5}}{\text{IDCG@5}} = \frac{1.93}{2.13} \approx \mathbf{0.906 \text{ (or } 0.91 \text{)}}$$
* **Exam Takeaway:** Unlike Precision@K, **NDCG@K rewards placing relevant items near the top of the list** (a hit at rank 1 gets full credit $1.00$, whereas a hit at rank 4 is discounted to $0.43$).