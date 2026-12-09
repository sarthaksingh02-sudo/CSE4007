# UNIT I: Machine Learning in Financial Services (CSE4007)

## Syllabus Coverage Checklist
1. **Introduction to ML in Banking & Finance:** Traditional rule-based vs. ML paradigm, types of learning, end-to-end 7-step ML pipeline, train/validation/test splits, cross-validation, and bias-variance trade-off.
2. **Financial Data Ecosystem:** Structured vs. unstructured data, multimodal data fusion architectures, and domain-specific challenges (latency, non-stationarity, noise).
3. **Time Series & Investment Prediction:** Time series decomposition, stationarity & differencing, ARIMA, GARCH, Random Forest/XGBoost, LSTM, technical indicators (MA, RSI), and portfolio risk-adjusted return (Sharpe Ratio).
4. **Credit Scoring & Financial Inclusion:** Probability of Default ($PD$), Logistic Regression (hypothesis/sigmoid function), Decision Trees, Random Forests (Bagging), Gradient Boosting (XGBoost/LightGBM), thin-file alternative data, and proxy bias.
5. **Fraud Detection & Prevention:** Core fraud challenges, supervised vs. unsupervised vs. anomaly detection, Z-score behavioral envelopes, handling severe class imbalance (SMOTE, under-sampling, time-aware splits), and evaluation metrics (Precision, Recall, $F_1$, PR-AUC).
6. **Risk Modelling & Customer Data Management:** Credit/Market/Operational risk, portfolio optimisation, backtesting & look-ahead bias, Customer 360, RFM segmentation ($k$-means), and Next-Best-Action marketing.
7. **Ethics, Explainability (XAI) & Regulation:** SHAP vs. LIME, algorithmic bias, privacy, market manipulation, and global/Indian regulatory mandates (GDPR, FCRA, SEBI, RBI Digital Lending Guidelines, Basel III).

---

## 1. Introduction to Machine Learning in Banking & Finance

### 1.1 Why ML Replaces Traditional Rule-Based Systems
Historically, financial institutions relied on static, human-authored rules (e.g., *"reject loan if income $< X$"* or *"block card if $> 5$ transactions occur in an hour"*). While transparent, rule-based engines fail in modern finance for three reasons:
* **Brittleness & Rigidity:** Rules rely on hard cut-offs that fail to capture subtle interactions across dozens of variables.
* **Adversarial Vulnerability:** Fraudsters quickly reverse-engineer fixed thresholds and operate just below them.
* **High False Declines:** Legitimate customers with unusual but valid activity (e.g., international travel) get blocked, causing customer churn.

**The Machine Learning Shift:** Instead of programmers writing explicit rules ($\text{Data} + \text{Rules} \rightarrow \text{Answers}$), ML ingests millions of historical transactions alongside known outcomes ($\text{Data} + \text{Past Answers/Labels} \rightarrow \text{Learned Rules/Model}$).

| Financial Function | Traditional Rule-Based Approach | ML-Powered Approach |
| :--- | :--- | :--- |
| **Fraud Detection** | Fixed amount limits, country blacklists | Real-time risk scoring against each customer's normal behavior (e.g., Mastercard Decision Intelligence) |
| **Credit & Loans** | Static scorecards with 5–10 manual factors | Evaluates hundreds of behavioral and cash-flow signals in seconds |
| **Trading** | Human traders executing manual strategies | Algorithmic models scanning tick prices, order books, and live news |
| **Financial Advice** | Dedicated wealth managers restricted to high-net-worth clients | Automated robo-advisors (Betterment, Wealthfront) rebalancing portfolios for anyone |
| **Marketing** | Mass-blast identical offers to broad demographics | Personalized Next-Best-Action offers delivered at optimal times |
| **Legal / Compliance** | Lawyers manually reviewing loan contracts | NLP platforms (e.g., JPMorgan COIN) extracting clauses from commercial agreements in seconds |

### 1.2 Three Paradigms of Machine Learning in Finance
1. **Supervised Learning (Learning with an Answer Key):**
   * Trained on historical examples paired with ground-truth labels.
   * **Classification (Discrete Category):** Fraud vs. Genuine; Loan Default vs. Repaid; Market Up vs. Down.
   * **Regression (Continuous Number):** Predicting tomorrow's closing stock price, expected credit loss amount, or Customer Lifetime Value (CLV).
2. **Unsupervised Learning (Finding Hidden Structure without Labels):**
   * Explores unlabelled data to discover natural groupings or outliers.
   * **Clustering:** Segmenting customers by spending habits ($k$-means).
   * **Anomaly Detection:** Flagging zero-day fraud patterns that have never been seen before.
3. **Reinforcement Learning (Learning via Rewards & Penalties):**
   * An agent takes sequential actions in an environment to maximize cumulative reward.
   * **Finance Examples:** Dynamic portfolio rebalancing, optimal order execution (minimizing market impact/slippage), and automated market making.

### 1.3 The Generic 7-Step Industrial ML Pipeline
Every ML solution across all five units follows this closed-loop lifecycle:
1. **Problem Formulation:** Define what to predict, the prediction horizon, the target stakeholder, and the asymmetric business cost of errors (e.g., missing a ₹1,00,000 fraud vs. sending a ₹0.10 SMS alert).
2. **Data Collection & Protection:** Gather internal and external records, deduplicate, handle missing values, and enforce privacy/consent controls.
3. **Feature Engineering:** Transform raw logs into predictive signals (e.g., transaction velocity, moving averages, debt-to-income ratios).
4. **Model Training:** Fit candidate algorithms on historical training data.
5. **Evaluation:** Test on unseen, time-separated data using domain-appropriate metrics (Recall, PR-AUC, Sharpe Ratio).
6. **Deployment:** Integrate into production workflows (real-time REST APIs scoring in $<100\text{ ms}$ or batch overnight jobs).
7. **Monitoring & Retraining:** Track **data drift** (input distributions shifting) and **concept drift** (relationship between inputs and target changing), feeding confirmed outcomes back to retrain the model.

### 1.4 Data Splitting, Cross-Validation & Bias-Variance Trade-off
* **Three-Way Data Split:**
  * **Training Set (~60–70%):** Used by the algorithm to learn internal parameters (weights/splits).
  * **Validation Set (~15–20%):** Used to tune hyperparameters (e.g., tree depth, regularization strength, alert thresholds) and compare candidate models.
  * **Test Set (~15–20%):** Locked away and touched **only once** at the end to estimate true out-of-sample performance.
* **$k$-Fold Cross-Validation:** Splits training data into $k$ equal slices (folds). The model trains on $k-1$ folds and validates on the remaining fold, rotating $k$ times so every row is validated once. *(Note: Never use standard random $k$-fold on time-series financial data; use expanding/rolling time windows to prevent future leakage).*
* **Bias-Variance Trade-off:**
  * **Underfitting (High Bias):** Model is too simple (e.g., fitting a straight line to curved market data). Performs poorly on *both* training and test sets.
  * **Overfitting (High Variance):** Model is overly complex and memorizes random noise in the training set. Achieves near-100% training accuracy but fails badly on unseen test data.
  * **Remedies for Overfitting:** Gather more training data, reduce model complexity, apply **regularization** ($L_1$/Lasso or $L_2$/Ridge penalties on large weights), use **early stopping**, and enforce strict out-of-time validation.

---

## 2. Financial Data Ecosystem & Multimodal Fusion

### 2.1 Financial Data Families
1. **Market Data:** Tick-by-tick and OHLC (Open, High, Low, Close) asset prices, trading volumes, bid-ask spreads, interest rates, and foreign exchange rates.
2. **Risk Data:** Historical loan defaults, loss-given-default (LGD), credit exposures, counterparty ratings, and macroeconomic stress indicators.
3. **Customer Data:** Demographics, account balances, card swipes, UPI logs, merchant categories, and customer service call logs.

### 2.2 Structured vs. Unstructured Data Fusion (Assignment 1, Q5)
Financial firms gain a major predictive edge by combining tabular records with textual/unstructured signals:
* **Structured Data:** Organized in relational tables (prices, balances, transaction logs). Engineered into numeric features such as rolling returns, moving averages ($\text{MA}_{10}, \text{MA}_{50}$), and spending ratios.
* **Unstructured Data:** News articles, earnings call transcripts, SEC/SEBI filings, analyst reports, emails, and social media posts (Reddit/X).
* **End-to-End Fusion Pipeline:**
  1. **Structured Branch:** Raw prices/logs $\rightarrow$ Feature Engineering (returns, volatility, ratios).
  2. **Unstructured Branch:** Raw text $\rightarrow$ NLP Pipeline (Tokenization + FinBERT / VADER sentiment scoring $[-1, +1]$, topic extraction, or dense vector embeddings).
  3. **Alignment & Join:** Both streams are aligned on a common key (e.g., `Ticker + Trading_Day` or `Customer_ID + Timestamp`) into a single unified feature table.
  4. **Joint Modelling:** Fed into **XGBoost** or an **LSTM** network to forecast price direction or default risk (e.g., predicting Bitcoin movements using both price history and Reddit sentiment).

### 2.3 Core Challenges in Financial Data
* **Ultra-High Frequency & Low Latency:** Algorithmic trading and card authorization require inference within milliseconds or microseconds.
* **Non-Stationarity & Regime Shifts:** Financial markets constantly evolve due to interest rate changes, geopolitical shocks, or pandemics; a model trained in a bull market can silently fail in a crash.
* **Low Signal-to-Noise Ratio:** Asset prices contain massive random fluctuations; models easily overfit to spurious correlations.

---

## 3. Time Series Forecasting & Investment Prediction

### 3.1 Time Series Decomposition & Stationarity
A time series consists of observations recorded at equally spaced intervals where **chronological order is critical**. It decomposes into three components:
$$Y_t = T_t + S_t + \epsilon_t \quad (\text{Observed Price} = \text{Trend} + \text{Seasonality} + \text{Noise})$$
* **Trend ($T_t$):** Long-term upward or downward trajectory.
* **Seasonality ($S_t$):** Repeating calendar-bound cycles (e.g., quarter-end institutional rebalancing, festival spending spikes).
* **Noise ($\epsilon_t$):** Unpredictable random fluctuations.
* **Stationarity:** A time series is stationary if its statistical properties (**mean, variance, autocorrelation**) remain constant over time. Raw stock prices are **non-stationary** because they drift upward/downward. Applying **first-order differencing** ($\Delta Y_t = Y_t - Y_{t-1}$ or percentage returns) removes trend and achieves stationarity.

### 3.2 Time Series & Quantitative Models (Assignment 1, Q4)

| Model | Core Mechanism | Best Use Case | Key Weakness |
| :--- | :--- | :--- | :--- |
| **ARIMA($p,d,q$)** | **AR($p$):** Linear combination of $p$ past values.<br>**I($d$):** Differencing $d$ times for stationarity.<br>**MA($q$):** Linear combination of $q$ past forecast errors. | Short-term linear level forecasting on univariate series | Assumes linear relationships; ignores external variables (news, volume) |
| **GARCH** | Models time-varying variance (**heteroskedasticity**) and **volatility clustering** ("stormy market days bunch together") | Risk management, Value-at-Risk (VaR), option pricing | Forecasts the *size* of swings (volatility), not price *direction* |
| **Random Forest / XGBoost** | Ensembles of decision trees trained on engineered tabular lag features ($\text{MA}_{10}, \text{MA}_{50}, \text{RSI}$, volume, sentiment) | Capturing complex non-linear interactions across many indicators | Has no inherent memory of sequence order unless lags are explicitly crafted |
| **LSTM** | Recurrent neural network with forget, input, and output gates that preserve long-term sequential memory | Long sequences combining prices, technicals, and text embeddings | Data-hungry, computationally heavy, and low interpretability |

### 3.3 Advantages of ML Quant over Conventional Quantitative Models (Assignment 1, Q4)
1. **Non-Linear Pattern Discovery:** Conventional models assume linear factor relationships; ML captures intricate non-linear regimes.
2. **Multimodal Alternative Data:** Integrates unstructured news sentiment, satellite imagery (retail parking lots), and credit card trends alongside OHLC prices.
3. **Volatility Adaptation:** Uses GARCH outputs or rolling standard deviations as explicit input features and employs frequent rolling retraining to adapt to shifting volatility regimes.

---

## 4. Credit Scoring & Financial Inclusion

### 4.1 Credit Risk Workflow & Models
Credit scoring estimates the **Probability of Default ($PD$)** for a borrower over a fixed horizon (e.g., 12 months), mapping $PD$ to a credit score (such as India's **CIBIL score, 300–900**) to decide whether to **Approve**, **Reject**, or **Approve with a Risk-Adjusted Interest Rate**.

### 4.2 Model Hierarchy: Accuracy vs. Interpretability (Assignment 1, Q1)
* **Logistic Regression (The Regulatory Baseline):**
  * Computes a weighted linear sum of risk factors ($z$, the **log-odds** or **logit**) and passes it through the **Sigmoid function** to squash the output into a valid probability $p \in (0, 1)$:
    $$z = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_n x_n, \qquad P(\text{default}) = \sigma(z) = \frac{1}{1 + e^{-z}}$$
  * **Pros:** Highly transparent—each coefficient $b_i$ directly quantifies how much a feature increases or decreases risk.
  * **Cons:** Cannot automatically learn non-linear feature interactions without manual feature engineering.
* **Decision Trees:**
  * Partitions borrowers via greedy if-then splits (e.g., `Debt-to-Income > 0.5?`), choosing splits that maximize node purity using **Gini Impurity** or **Entropy**.
  * **Pros:** Human-readable flowchart. **Cons:** High variance (unstable—small changes in training data drastically alter the tree structure).
* **Random Forest (Bagging):**
  * Trains hundreds of independent decision trees in parallel, each on a bootstrap sample (random subset of rows and features), and averages their predictions. Averaging cancels individual tree variance.
* **Gradient Boosting (XGBoost, LightGBM):**
  * Builds trees **sequentially**, where each new tree specifically predicts and corrects the residual errors left by the ensemble of previous trees.
  * **Industry Gold Standard:** Offers the highest accuracy on structured tabular credit/fraud datasets. Paired with **SHAP** to satisfy regulatory explainability.

### 4.3 Financial Inclusion & Proxy Bias (Assignment 1, Q3)
* **Scoring "Thin-File" Customers:** Millions of gig workers, students, and small shopkeepers lack formal credit histories. ML enables **alternative data credit scoring** using consented cash-flow data (India's **Account Aggregator framework**), UPI transaction regularity, utility bill payments, and mobile recharge consistency—powering instant Buy-Now-Pay-Later (BNPL) approvals.
* **Risk of Proxy Discrimination:** Even if protected attributes (gender, caste, religion) are removed from training data, ML models can infer them through correlated **proxies** (e.g., residential pin code, smartphone brand), perpetuating historical lending disparities.

---

## 5. Fraud Detection & Prevention

### 5.1 Core Challenges & Prevention Layers
* **Three Core Challenges:**
  1. **Extreme Class Imbalance:** Fraud typically represents $< 1\%$ of volume (e.g., in the **ULB / Worldline Credit Card Fraud dataset**, only **492 out of 284,807 transactions = 0.17%** are fraudulent; 578 genuine transactions per fraud). A naive model predicting "all genuine" achieves $99.83\%$ accuracy while catching zero fraud.
  2. **Sub-Second Real-Time Inference:** Decisions (Approve / Step-up OTP / Block) must occur before the payment settles.
  3. **Evolving Adversarial Tactics:** Fraudsters continuously invent new attack vectors, requiring rapid feedback loops from confirmed alerts.
* **Prevention (Pre-Transaction) vs. Detection (In-Flight):**
  * **Prevention:** KYC identity verification at onboarding, device fingerprinting, behavioral biometrics (typing cadence, mouse dynamics), and multi-factor OTPs.
  * **Detection:** Real-time ML scoring combining **Supervised classifiers** (known patterns), **Anomaly Detection** (per-customer behavioral envelopes via Z-score, Isolation Forest, or Autoencoders), and **Graph/Unsupervised Clustering** (uncovering coordinated fraud rings).

### 5.2 Handling Class Imbalance & Preventing Data Leakage
1. **Deduplication First:** In the ULB dataset, $1,081$ duplicate rows exist. Always deduplicate *before* splitting into train/test sets; otherwise, identical rows appear in both sets (**data leakage**), artificially inflating test scores.
2. **Time-Aware Splitting:** Train on earlier days/months and test on later periods so the model never peeks into future trends.
3. **Resampling Techniques (Applied ONLY to the Training Set):**
   * **SMOTE (Synthetic Minority Over-sampling Technique):** Picks a minority (fraud) point, finds its $k$ nearest minority neighbors, and synthesizes new artificial fraud points along the straight line segments connecting them.
   * **Random Under-Sampling:** Discards a random subset of majority (genuine) records to balance class ratios. Fast, but throws away potentially useful majority patterns.
   * **Class Weighting:** Penalizes false negatives heavily in the loss function without altering dataset size.

### 5.3 Evaluation Metrics for Imbalanced Finance Problems
* **Accuracy** is misleading under class imbalance. Instead, use:
  * **Precision:** $\frac{TP}{TP + FP}$ — Out of all fraud alerts triggered, what fraction were truly fraud? *(Low precision = high customer friction/false alarms).*
  * **Recall (Sensitivity):** $\frac{TP}{TP + FN}$ — Out of all actual fraud cases, what fraction did the model catch? *(Low recall = direct financial loss).*
  * **$F_1$-Score:** Harmonic mean of Precision and Recall: $F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$.
  * **ROC-AUC vs. PR-AUC:** **ROC-AUC** plots True Positive Rate vs. False Positive Rate across all thresholds (can look overly optimistic when True Negatives are huge). **PR-AUC (Precision-Recall AUC)** focuses directly on the rare minority class and is the preferred metric for fraud and default detection.

---

## 6. Risk Modelling, Portfolio Management & Customer 360

### 6.1 Three Pillars of Financial Risk
1. **Credit Risk:** Risk that a borrower fails to repay principal or interest (solved via PD/LGD scoring).
2. **Market Risk:** Risk of losses due to adverse movements in asset prices, interest rates, or volatility (solved via GARCH volatility forecasting and Value-at-Risk).
3. **Operational Risk:** Risk of loss from internal failures, cyberattacks, or payment fraud (solved via anomaly detection and log monitoring).

### 6.2 Portfolio Optimisation & Backtesting Pitfalls
* **Mean-Variance Optimisation (Markowitz) & Black-Litterman:** Constructs diversified portfolios that maximize expected return for a given level of variance (risk). Robo-advisors automate this alongside tax-loss harvesting and RL-based dynamic rebalancing.
* **Backtesting & Look-Ahead Bias:** Simulating a trading strategy on historical data requires strict chronological discipline. **Look-ahead bias** occurs when a simulation accidentally uses information that was not yet available at the decision timestamp (e.g., using full-day closing prices to make an intraday morning trade, or using revised GDP figures).

### 6.3 Customer Data Management & Personalized Marketing (Assignment 1, Q2)
Step-by-step ML workflow for personalized financial marketing:
1. **Identity Resolution & Consent:** Merge siloed data (checking, credit card, loans, app logs) into a single **Customer 360** profile under explicit GDPR/DPDP consent.
2. **RFM Feature Engineering:** Compute **Recency** (days since last transaction), **Frequency** (transactions per month), and **Monetary** (average spend/balance).
3. **Unsupervised Segmentation ($k$-means):** Group customers into actionable personas:
   * *Young Salaried:* High app usage, low balance, dining/travel spend $\rightarrow$ Offer entry credit card or small SIP.
   * *Growing Families:* School fees, insurance, rent $\rightarrow$ Offer home-loan pre-approval or education plan.
   * *Affluent Savers:* High idle balances $\rightarrow$ Offer wealth advisory, FDs, or mutual funds.
   * *At-Risk Churners:* Dropping balance, salary credit stopped, support complaints $\rightarrow$ Trigger retention call or fee waiver.
4. **Propensity & CLV Prediction:** Supervised models predict purchase probability and Customer Lifetime Value.
5. **Next-Best-Action & A/B Testing:** Deliver the optimal offer via the right channel at the right time, validating lift via controlled A/B tests and auditing for fairness.

---

## 7. Ethics, Explainability (XAI) & Regulation

### 7.1 Explainable AI (XAI): SHAP vs. LIME
Because deep neural networks and gradient-boosted trees act as "black boxes," banks pair **XGBoost + XAI** to balance accuracy with regulatory transparency:
* **SHAP (SHapley Additive exPlanations):** Grounded in cooperative game theory; calculates each feature's exact marginal contribution to pushing an individual prediction away from the base average (e.g., *"DTI of 0.55 added +18% to default risk"*). Provides both local (single-customer) and global explanations.
* **LIME (Local Interpretable Model-agnostic Explanations):** Perturbs inputs around a single applicant and fits a simple, interpretable linear surrogate model locally to explain that specific decision.

### 7.2 Ethical Hazards & Regulatory Frameworks (Assignment 1, Q3)
* **Algorithmic Bias:** Models trained on biased historical approvals repeat discrimination (e.g., the 2019 Apple Card controversy where women allegedly received lower credit limits than husbands with shared assets).
* **Market Manipulation & Flash Crashes:** High-frequency trading feedback loops can trigger sudden liquidity evaporation (e.g., the 2010 Flash Crash) or illegal spoofing.
* **Adversarial Attacks:** Subtle, deliberate perturbations to transaction metadata designed to fool fraud classifiers.

| Regulation | Jurisdiction | Core Mandate & Action Required by ML Teams |
| :--- | :--- | :--- |
| **GDPR** | European Union | Explicit user consent, data minimization, and **Right to Explanation** for automated profiling/decisions. |
| **DPDP Act (2023)** | India | Verifiable consent, purpose limitation (data collected for one purpose cannot be repurposed without fresh consent), and data fiduciary accountability. |
| **FCRA** | United States | Fair credit reporting; lenders must provide specific **Adverse Action Notices** explaining why credit was denied. |
| **RBI Digital Lending Guidelines (2022)** | India | Mandatory Key Fact Statements (KFS), disclosure of algorithmic lending parameters, and human nodal grievance officers. |
| **SEBI Algo-Trading Rules** | India | Pre-approval of algorithmic trading strategies, unique order tagging, kill-switches, and complete audit trails. |
| **Basel III** | Global Banking | Strict capital adequacy and model risk governance; requires stress-tested, validated, and auditable risk models. |

**Human-in-the-Loop Governance:** Automate small, clear-cut approvals, while routing rejections, borderline cases, and high-value loans to human underwriters for final review.

---

## 8. Unit I Complete Worked Numericals

### Numerical Type 1: Logistic Regression Hypothesis & Sigmoid Function (Credit Default)
**Core Formulas:**
$$z = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_n x_n$$
$$h_\theta(x) = P(\text{default}) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

**Worked Problem 1A:**
A bank uses a logistic regression model to predict loan default with:
* Intercept $b_0 = -2.0$
* Debt-to-Income ratio ($\text{DTI}$) weight $b_1 = +3.0$
* Past defaults weight $b_2 = +0.8$ per default
* Clean credit history weight $b_3 = -0.2$ per year

Evaluate an applicant with $\text{DTI} = 0.40$, $0$ past defaults, and $2$ years of clean history. If the bank's rejection threshold is $0.30$ ($30\%$), should the loan be approved? Which factor contributed the most risk?

* **Step 1: Compute the linear logit ($z$) by substituting feature values:**
  $$z = -2.0 + (3.0 \times 0.40) + (0.8 \times 0) + (-0.2 \times 2)$$
  $$z = -2.0 + 1.2 + 0 - 0.4 = -1.2$$
* **Step 2: Apply the Sigmoid hypothesis function to obtain $P(\text{default})$:**
  $$P(\text{default}) = \frac{1}{1 + e^{-(-1.2)}} = \frac{1}{1 + e^{1.2}}$$
  Since $e^{1.2} \approx 3.3201$:
  $$P(\text{default}) = \frac{1}{1 + 3.3201} = \frac{1}{4.3201} \approx 0.2315 \text{ (or } 23.15\% \text{)}$$
* **Step 3: Threshold Decision & Explainability:**
  * Since $0.2315 < 0.30$, the applicant is **Approved**.
  * **Feature Attribution:** $\text{DTI}$ contributed $+1.2$ to the log-odds, making it the single largest positive risk driver.

---

### Numerical Type 2: Behavioral Anomaly Detection using Z-Score
**Core Formula:**
$$z = \frac{x - \mu}{\sigma}$$
where $x$ is the current observation, $\mu$ is the customer's historical mean, and $\sigma$ is the historical standard deviation.

**Worked Problem 2:**
A customer normally spends an average of $\mu = ₹2,000$ per card transaction with a standard deviation of $\sigma = ₹800$. Suddenly, a transaction of $x = ₹1,00,000$ is attempted from an overseas merchant. Calculate the $z$-score and determine the system action.

* **Step 1: Substitute into the Z-score formula:**
  $$z = \frac{1,00,000 - 2,000}{800} = \frac{98,000}{800} = 122.5$$
* **Step 2: Interpretation:**
  * Under a normal distribution, $99.7\%$ of legitimate behavior lies within $\mu \pm 3\sigma$ ($|z| \le 3$).
  * A $z$-score of **$122.5$** indicates an extreme anomaly ($122.5$ standard deviations above normal), causing the real-time fraud engine to immediately hold/block the transaction and trigger a step-up verification SMS.

---

### Numerical Type 3: Imbalanced Fraud Classification Metrics (Confusion Matrix)
**Core Formulas:**
$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}, \qquad \text{Precision} = \frac{TP}{TP + FP}$$
$$\text{Recall} = \frac{TP}{TP + FN}, \qquad F_1\text{-Score} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

**Worked Problem 3:**
A fraud detection model evaluates $10,000$ card transactions, of which $20$ are actual frauds and $9,980$ are genuine. The model triggers $50$ fraud alerts, and $16$ of those alerts turn out to be actual frauds.
(a) Construct the confusion matrix.
(b) Compute Accuracy, Precision, Recall, and $F_1$-score.
(c) Prove mathematically why Accuracy is a deceptive metric here.

* **Part (a): Confusion Matrix Construction**
  * **True Positives ($TP$):** Actual frauds caught by alerts $= 16$
  * **False Negatives ($FN$):** Actual frauds missed $= 20 - 16 = 4$
  * **False Positives ($FP$):** Genuine transactions wrongly flagged $= 50 - 16 = 34$
  * **True Negatives ($TN$):** Genuine transactions correctly cleared $= 9,980 - 34 = 9,946$

  | | Predicted: Fraud | Predicted: Genuine | Total Actual |
  | :--- | :---: | :---: | :---: |
  | **Actual: Fraud** | $TP = 16$ | $FN = 4$ | $20$ |
  | **Actual: Genuine** | $FP = 34$ | $TN = 9,946$ | $9,980$ |
  | **Total Predicted** | $50$ | $9,950$ | $10,000$ |

* **Part (b): Metric Calculations**
  * **Accuracy:**
    $$\text{Accuracy} = \frac{16 + 9,946}{10,000} = \frac{9,962}{10,000} = 0.9962 \text{ (or } 99.62\% \text{)}$$
  * **Precision (Alert Quality):**
    $$\text{Precision} = \frac{16}{16 + 34} = \frac{16}{50} = 0.32 \text{ (or } 32\% \text{)}$$
  * **Recall (Fraud Catch Rate):**
    $$\text{Recall} = \frac{16}{16 + 4} = \frac{16}{20} = 0.80 \text{ (or } 80\% \text{)}$$
  * **$F_1$-Score:**
    $$F_1 = \frac{2 \times 0.32 \times 0.80}{0.32 + 0.80} = \frac{0.512}{1.12} \approx 0.457 \text{ (or } 0.46 \text{)}$$

* **Part (c): Why Accuracy Misleads**
  * A useless dummy model that labels *every* transaction as genuine ($TP=0, FP=0, FN=20, TN=9,980$) achieves:
    $$\text{Dummy Accuracy} = \frac{9,980}{10,000} = 99.80\%$$
  * Even though $99.80\%$ beats our ML model's $99.62\%$ accuracy, the dummy model has **$0\%$ Recall** and misses 100% of fraud. Hence, imbalanced financial classifiers must be judged on **Recall, Precision, $F_1$, and PR-AUC**.

---

### Numerical Type 4: Technical Indicators (RSI) & Portfolio Risk-Adjusted Return (Sharpe Ratio)
**Core Formulas:**
$$RS = \frac{\text{Average Gain}}{\text{Average Loss}}, \qquad RSI = 100 - \frac{100}{1 + RS}$$
$$\text{Sharpe Ratio} = \frac{R_p - R_f}{\sigma_p}$$
where $R_p$ is expected portfolio return, $R_f$ is the risk-free rate, and $\sigma_p$ is portfolio volatility (standard deviation of returns).

**Worked Problem 4A (Relative Strength Index - RSI):**
Over a 14-day period, an equity index records an average daily gain of $1.0\%$ and an average daily loss of $0.5\%$. Calculate the RSI and interpret whether the asset is overbought or oversold.
* **Step 1:** Compute Relative Strength ($RS$):
  $$RS = \frac{1.0\%}{0.5\%} = 2.0$$
* **Step 2:** Compute $RSI$:
  $$RSI = 100 - \frac{100}{1 + 2.0} = 100 - 33.33 = 66.67$$
* **Step 3:** Interpretation: Standard thresholds classify $RSI > 70$ as **overbought** (due for a pullback) and $RSI < 30$ as **oversold** (due for a bounce). At **$66.67$**, the index exhibits strong upward momentum nearing overbought levels.

**Worked Problem 4B (Sharpe Ratio Comparison):**
Two algorithmic trading strategies are backtested against a risk-free government bond yield of $R_f = 6\%$:
* **Strategy A:** Annual return $R_A = 12\%$, annual volatility $\sigma_A = 15\%$.
* **Strategy B:** Annual return $R_B = 10\%$, annual volatility $\sigma_B = 5\%$.

Which strategy delivers superior risk-adjusted performance?
* **Strategy A Sharpe Ratio:**
  $$\text{Sharpe}_A = \frac{12\% - 6\%}{15\%} = \frac{6}{15} = 0.40$$
* **Strategy B Sharpe Ratio:**
  $$\text{Sharpe}_B = \frac{10\% - 6\%}{5\%} = \frac{4}{5} = 0.80$$
* **Conclusion:** **Strategy B is twice as efficient** ($\text{Sharpe} = 0.80$ vs. $0.40$). While predictive accuracy measures how often a model predicts direction correctly, the Sharpe Ratio measures whether acting on those predictions actually pays per unit of risk taken.