# UNIT V: Machine Learning in Government, Insurance, and Supply Chain (CSE4007)

## Syllabus Coverage Checklist
1. **Machine Learning in Government Administration:** Public-sector ML goals, traditional vs. ML-powered governance, Digital Public Infrastructure (India Stack: Aadhaar, UPI/DBT, DigiLocker, Bhashini), government data types & challenges (silos, name variants, DPDP Act 2023 purpose limitation), fuzzy record linkage, OCR + NER + grievance routing, tax audit prioritization (expected value), and landmark algorithmic governance failures (SyRI, Dutch Childcare Benefits, Robodebt).
2. **Machine Learning in the Insurance Industry:** Insurance value chain (Underwriting, Pricing, Claims, Fraud), telematics & multi-modal risk data, actuarial modelling with Generalized Linear Models (GLMs: Poisson frequency $\times$ Gamma severity), pure vs. gross loaded premiums, demand-aware renewal price optimization (price elasticity & price walking bans), automated claims triage (FNOL), network/graph fraud ring detection, satellite crop insurance (PMFBY), and fairness/proxy discrimination.
3. **Machine Learning in Retail & Supply Chain Management:** End-to-end supply chain flow, retail ML applications, Market Basket Analysis (Apriori principle, Support, Confidence, Lift), demand forecasting with prediction intervals, Safety Stock & Reorder Point ($ROP$) optimization, and the Bullwhip Effect.
4. **Machine Learning in Transportation, Logistics, Energy & Utilities:** ETA prediction (GNNs), Vehicle Routing Problem (VRP/TSP combinatorial explosion & nearest-neighbour heuristics), dynamic surge pricing, fleet predictive maintenance, smart grid load & renewable forecasting ($\text{Net Load} = \text{Demand} - \text{Solar} - \text{Wind}$), spinning reserve reduction, smart-meter electricity theft detection, and MAPE evaluation.

---

## 1. Machine Learning in Government Administration

### 1.1 Public Sector Foundations & Traditional vs. ML Governance
Governments operate at national scale (over $1\text{ billion}$ citizens in India), managing identity, taxation, welfare subsidies, land records, infrastructure, and emergency response. ML enables public agencies to deliver services faster, target welfare accurately, detect tax/subsidy leakage, and respond proactively to disasters.

| Public Sector Function | Traditional Approach | ML-Powered Approach |
| :--- | :--- | :--- |
| **Citizen Services** | Physical office visits, paper forms, long queues | 24/7 multilingual conversational chatbots, automated grievance classification & routing (e.g., CPGRAMS) |
| **Tax Enforcement** | Random selection or rigid rule-based audits | Risk scoring returns by expected tax recovery; cross-matching third-party financial data (e.g., India's **Project Insight**, UK HMRC **Connect**) |
| **Welfare & Subsidies** | Manual document verification, high ghost-beneficiary leakage | Fuzzy record linkage for de-duplication, anomaly detection, and proactive identification of eligible non-enrolled citizens |
| **Agriculture & Disasters** | Post-disaster manual field surveys | Satellite crop-yield estimation, automated flood alerts (Google + Central Water Commission), cyclone damage mapping |
| **Justice & Urban Ops** | Manual translation of court orders, fixed traffic timers | OCR + Bhashini translation of judgments, RL-adaptive traffic signals |

### 1.2 Government Data Ecosystem & Digital Public Infrastructure (DPI)
* **Four Government Data Categories:**
  1. **Structured Administrative Records:** Tax returns (ITR, GST invoices), land registries, ration cards, vehicle/birth registrations.
  2. **Unstructured Text:** Citizen grievances, RTI applications, court judgments, file notings (requires OCR and NLP).
  3. **Geospatial Imagery:** Satellite crop maps, night-time luminosity (poverty mapping), flood inundation masks.
  4. **Sensor & IoT Streams:** Traffic cameras, river water-level gauges, smart electricity meters.
* **India Stack as a Precondition for Public-Sector ML:**
  1. **Identity Layer (`Aadhaar`):** Unique verifiable digital identity.
  2. **Payments Layer (`UPI / Direct Benefit Transfer`):** Instant, auditable subsidy transfers directly to bank accounts.
  3. **Data Exchange Layer (`DigiLocker / Account Aggregator`):** Consent-based sharing of verified digital records across departments (similar to Estonia's **X-Road**).
  4. **AI & Language Layer (`Bhashini`):** Speech recognition and machine translation enabling citizens to interact with public portals in regional Indian languages.
* **Four Core Public-Sector Challenges:**
  1. **Institutional Silos & Legacy Systems:** Integrating fragmented departmental databases is often harder than training the ML model.
  2. **Data Quality & Entity Variants:** Missing fields, spelling variations (*"Mohd. Irfan Shaikh"* vs. *"Mohammed Irfan Sheikh"*), and duplicate records.
  3. **Privacy & Legal Purpose Limitation:** Under India's **DPDP Act (2023)**, data collected for one welfare scheme cannot be arbitrarily merged or reused for surveillance without lawful basis and consent.
  4. **Capacity & Procurement Gaps:** Shortage of in-house ML talent and lack of post-deployment drift monitoring.

### 1.3 Key Public-Sector ML Techniques
* **Probabilistic Record Linkage (Entity Resolution):** Exact string matching fails on minor spelling or village-name variations (*"Rampur"* vs. *"Rampur Kalan"*). A linkage model computes weighted fuzzy similarity scores across fields—assigning higher weight to high-entropy identifiers (bank account number, DOB) than common names—and routes high-probability matches to a human officer for verification before halting any welfare benefit.
* **OCR & NLP Document Pipeline:**
  1. **OCR (CNN + Sequence Models):** Converts scanned paper forms and handwritten notes into machine-readable text.
  2. **Named Entity Recognition (NER):** Extracts structured fields (`Name`, `Date`, `Amount`, `Location`).
  3. **Text Classification & Translation:** Translates regional complaints via **Bhashini** and classifies urgency/department (e.g., *"Ration not received for 3 months in Ward 12"* $\rightarrow$ `{Issue: Food Supply, Location: Ward 12, Duration: 3 months, Urgency: High}`).
* **Graph Analytics for Fake GST Invoice Rings:** Circular trading networks ($A \rightarrow B \rightarrow C \rightarrow A$ issuing fake invoices to claim fraudulent Input Tax Credit) are invisible in isolated tax returns but immediately stand out as closed cycles in transaction graphs.

### 1.4 Landmark Government AI Failures & Governance Rules
1. **SyRI (Netherlands, 2020):** Welfare-fraud risk scoring system targeting low-income neighborhoods; ruled unlawful by Dutch courts for violating privacy and lacking algorithmic transparency.
2. **Dutch Childcare Benefits Scandal (2021):** Flawed risk-profiling model falsely accused tens of thousands of families of fraud (using dual nationality as a risk factor), forcing the Dutch government to resign.
3. **Robodebt (Australia, 2016–2019):** Automated income-averaging algorithm generated false welfare debt notices without human verification, resulting in a massive legal settlement and Royal Commission rebuke.

> **Golden Rule of Government AI:** An ML model may *prioritize* cases for human review, **never** automatically penalize or strip a citizen's rights alone. Every automated system requires clear explanations, accessible human appeal channels, statutory legal backing, and stratified bias audits across region, caste, gender, and language.

---

## 2. Machine Learning in the Insurance Industry

### 2.1 Insurance Value Chain & Multi-Modal Data
Insurance revolves around pricing uncertainty across the value chain:
$$\text{Marketing} \rightarrow \mathbf{Underwriting} \rightarrow \mathbf{Pricing} \rightarrow \text{Servicing} \rightarrow \mathbf{Claims} \rightarrow \mathbf{Fraud}$$
* **Rich Domain Data:**
  * *Motor:* Driver age, city tier, vehicle cubic capacity, claim history + **Telematics** (GPS speed, harsh braking, cornering, night-driving hours, distance driven—enabled in India under IRDAI's 2022 *"Pay As You Drive / Pay How You Drive"* framework and Progressive's *Snapshot* in the US).
  * *Health & Life:* Medical history, lab tests, smoking status + consented wearable vitals.
  * *Property & Crop:* Aerial/satellite roof imagery, flood/earthquake hazard maps, and satellite vegetation indices (NDVI) + weather stations under **PMFBY** (Pradhan Mantri Fasal Bima Yojana).

### 2.2 Actuarial Risk Modelling: GLMs vs. GBMs
* **Pure Premium Equation:**
  $$\text{Pure Premium (Expected Risk Cost)} = \text{Frequency (claims/year)} \times \text{Severity (average cost/claim)}$$
* **Generalized Linear Models (GLMs — The Regulatory Standard):**
  * Uses a **Poisson distribution** for claim frequency ($\lambda$) and a **Gamma distribution** for right-skewed claim severity, connected via a **log link function**:
    $$\ln(\lambda) = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots \implies \lambda = e^{\beta_0} \cdot e^{\beta_1 x_1} \cdot e^{\beta_2 x_2} \cdots$$
  * Because addition on the log scale becomes multiplication on the original scale, each rating factor acts as a transparent **multiplicative relativity** (e.g., $\times 1.60$ for drivers aged 18–25), making GLMs easy to justify to insurance regulators (**IRDAI**).
* **Gradient Boosted Machines (XGBoost / LightGBM):** Automatically discover complex non-linear interactions (e.g., *young driver + high-horsepower car + midnight driving*). Often used alongside **SHAP** or to uncover interaction features that are then fed back into an auditable GLM.

### 2.3 Demand-Aware Pricing Optimization, Claims & Fraud
* **Price Optimization:** Insurers combine risk cost with a **price elasticity / renewal probability model** $P(\text{renew} \mid \text{price})$ to maximize expected profit:
  $$E[\text{Profit}] = P(\text{renew}) \times (\text{Price} - \text{Expected Cost})$$
  * *Ethical/Legal Guardrail:* **Price walking** (systematically hiking renewal premiums on loyal customers who are unlikely to shop around) was banned in the UK in Jan 2022, and the **EU AI Act** classifies life/health insurance risk-pricing AI as **high-risk**.
* **Automated Claims Triage (First Notice of Loss — FNOL):**
  * Customers upload accident photos and descriptions via mobile apps $\rightarrow$ **NLP** parses the incident narrative while **CNNs** estimate part-level repair costs (e.g., Ping An in China; Lemonade settling simple theft claims in 3 seconds).
  * Low-risk, low-severity claims are fast-tracked for instant payout; high-severity or suspicious claims route to human adjusters/investigators.
* **Fraud Detection (Soft vs. Hard Fraud):**
  * *Soft Fraud:* Opportunistically inflating or padding an otherwise genuine claim.
  * *Hard Fraud:* Staged car accidents, arson, or fabricated hospitalizations.
  * *Network / Graph Analytics:* Five claims may look completely unrelated in tabular rules, yet graph clustering reveals they share the same two phone numbers, auto repair garage, or lawyer—exposing an organized fraud ring.
* **Core Insurance Challenges:** Proxy discrimination (using pin code or surname as a proxy for protected traits), regulatory explainability, and the **solidarity vs. hyper-personalization dilemma** (if ML prices high-risk individuals with 100% precision, insurance becomes unaffordable for vulnerable people, undermining risk pooling).

---

## 3. Machine Learning in Retail & Supply Chain Management

### 3.1 End-to-End Supply Chain & Retail ML
$$\text{Suppliers} \rightarrow \text{Manufacturer} \rightarrow \text{Distributor / Warehouses} \rightarrow \text{Retailer} \rightarrow \text{Customer}$$
Every inventory, staffing, and logistics decision starts with an accurate **demand forecast**.

| Retail & Supply Chain Application | How ML Adds Value | Primary Techniques |
| :--- | :--- | :--- |
| **Demand Forecasting** | Predicts SKU-level sales per store/day incorporating price, promotions, holidays, and weather | Gradient Boosting (LightGBM/XGBoost), LSTM, Temporal Fusion Transformers |
| **Market Basket Analysis** | Discovers products frequently purchased together to optimize store layout, cross-selling, and product bundles | Association Rule Mining (**Apriori**, FP-Growth) |
| **Dynamic Pricing & Markdowns** | Optimizes clearance discounts for perishable/seasonal goods based on price elasticity and remaining stock | Elasticity Regression + Constrained Optimization |
| **Shopper Segmentation & Shelf Vision** | Segments shoppers via RFM; detects out-of-stock shelf gaps from store cameras | $k$-means Clustering; Object Detection CNNs |

### 3.2 Market Basket Analysis & The Apriori Principle
* **Apriori Principle:** *"If an itemset is infrequent (rare), every superset containing it must be equally or even more infrequent."* This anti-monotonicity property allows Apriori to prune billions of candidate combinations early, extending only itemsets that exceed a minimum **Support** threshold.
* **Three Association Metrics:**
  1. **Support($A \cup B$):** Fraction of all baskets containing both $A$ and $B$.
  2. **Confidence($A \rightarrow B$):** Conditional probability $P(B \mid A) = \frac{\text{Support}(A \cup B)}{\text{Support}(A)}$.
  3. **Lift($A \rightarrow B$):** Ratio of observed co-occurrence to expected co-occurrence if $A$ and $B$ were statistically independent:
     $$\text{Lift}(A \rightarrow B) = \frac{\text{Confidence}(A \rightarrow B)}{\text{Support}(B)}$$
     * $\text{Lift} > 1$: Positive association (items complement each other, e.g., Walmart discovering strawberry Pop-Tarts sell $7\times$ normal before hurricanes).
     * $\text{Lift} = 1$: Independent items.
     * $\text{Lift} < 1$: Substitute items (buying one reduces likelihood of buying the other).

### 3.3 Inventory Optimization & The Bullwhip Effect
* **Probabilistic Forecasting & Safety Stock:** Rather than a single point forecast, ML models output prediction intervals (e.g., $80\text{--}120\text{ units}$). Lowering forecast error standard deviation ($\sigma$) directly reduces the **Safety Stock** buffer required to prevent stockouts during supplier lead time ($L$):
  $$\text{Safety Stock } (SS) = z \times \sigma \times \sqrt{L}, \qquad \text{Reorder Point } (ROP) = (\text{Daily Demand} \times L) + SS$$
* **The Bullwhip Effect:** Small fluctuations in end-customer retail demand amplify progressively into huge order swings upstream across retailers, distributors, and factory production plans because each tier reacts solely to orders from the tier immediately below and adds safety margins. **Mitigation:** Sharing real-time Point-of-Sale (POS) data and a single unified ML demand forecast across all supply chain tiers damps oscillations (exemplified by Zara's rapid data-driven replenishment and Indian quick-commerce dark-store hourly forecasting).

---

## 4. Machine Learning in Transportation, Logistics, Energy & Utilities

### 4.1 Transportation & Logistics Applications
| Application | How Machine Learning Works |
| :--- | :--- |
| **ETA Prediction** | Combines live GPS traffic, time-of-day, weather, and road network topology using **Graph Neural Networks (GNNs)** |
| **Route Optimization (VRP / TSP)** | ML predicts dynamic edge travel times for each hour, feeding into combinatorial solvers (e.g., UPS **ORION**, which avoids left turns across traffic to save millions of miles annually) |
| **Ride-Hailing Demand & Surge Pricing** | Spatio-temporal forecasting predicts ride demand vs. driver supply per zone/hour to set dynamic surge multipliers |
| **Fleet Predictive Maintenance** | Applies Unit IV vibration/temperature telemetry models to truck engines, brakes, and tyres |
| **Traffic Signal Control & Autonomy** | Reinforcement Learning optimizes adaptive traffic lights; CNNs/LiDAR perception power autonomous vehicles and warehouse robots |

* **Combinatorial Explosion in Routing (TSP):** A symmetric round-trip route visiting $n$ stops has $\frac{(n - 1)!}{2}$ distinct tours:
  * $n = 10\text{ stops} \implies \frac{9!}{2} = \mathbf{181,440\text{ routes}}$
  * $n = 15\text{ stops} \implies \frac{14!}{2} \approx \mathbf{43.6\text{ billion routes}}$
  Because brute-force search is computationally impossible for real-world fleets ($150+$ stops), logistics systems rely on **heuristics (such as Nearest-Neighbour)** and metaheuristic solvers powered by ML-predicted travel times.

### 4.2 Energy & Utilities Applications
Because grid-scale electricity cannot be stored cheaply at massive scale, **supply must match demand every second**, even as rooftop solar and wind generation fluctuate with cloud cover and weather:

$$\text{Net Load} = \text{Total Electricity Demand} - \text{Solar Generation} - \text{Wind Generation}$$

| Utility Application | How Machine Learning Adds Value |
| :--- | :--- |
| **Short-Term Load Forecasting** | Forecasts hourly/day-ahead electricity demand from historical load curves, temperature/humidity, and day-of-week/holiday calendars (capturing midday solar dips and evening residential peaks) |
| **Renewable Generation Forecasting** | Uses numerical weather models and satellite cloud-motion imagery to forecast wind and solar output (DeepMind/Google increased wind energy value by $\sim 20\%$ via 36-hour-ahead ML forecasts) |
| **Grid Balancing & Spinning Reserve** | Accurate net-load forecasts minimize expensive standby fossil-fuel generators (**spinning reserve**) and optimize battery charging and industrial **demand response** |
| **Data-Centre Cooling & Asset Inspection** | DeepMind RL cut Google data-centre cooling energy by up to $40\%$; drone/thermal CNNs inspect power lines and wind turbines |
| **Smart-Meter Theft Detection** | Unsupervised anomaly detection over half-hourly smart-meter readings (India's RDSS rollout) flags meter tampering and illegal hooks (**non-technical losses**) |
| **Water Network Leak Detection** | Detects abnormal pressure drops and night-flow spikes across municipal water pipelines |

---

## 5. Unit V Complete Worked Numericals

### Numerical Type 1: Expected Audit Recovery for Tax Return Selection
**Core Formula:**
$$\text{Expected Recovery} = P(\text{under-reporting}) \times \text{Estimated Evasion Amount}$$

**Worked Problem 1:**
A tax agency has audit capacity to investigate **2 out of 4** flagged tax returns ($R_1, R_2, R_3, R_4$):
* **$R_1$:** $P(\text{evasion}) = 0.80$, Under-reported amount $= ₹50,000$
* **$R_2$:** $P(\text{evasion}) = 0.30$, Under-reported amount $= ₹4,00,000$ ($₹4\text{ Lakhs}$)
* **$R_3$:** $P(\text{evasion}) = 0.60$, Under-reported amount $= ₹2,00,000$ ($₹2\text{ Lakhs}$)
* **$R_4$:** $P(\text{evasion}) = 0.95$, Under-reported amount $= ₹20,000$

Compare selecting the top 2 returns ranked by **raw probability** versus ranking by **expected recovery**.

* **Step 1: Compute Expected Recovery for Each Return:**
  * $E(R_1) = 0.80 \times ₹50,000 = \mathbf{₹40,000}$
  * $E(R_2) = 0.30 \times ₹4,00,000 = \mathbf{₹1,20,000}$
  * $E(R_3) = 0.60 \times ₹2,00,000 = \mathbf{₹1,20,000}$
  * $E(R_4) = 0.95 \times ₹20,000 = \mathbf{₹19,000}$
* **Step 2: Compare Selection Strategies:**
  * **Ranked by Probability alone ($R_4$ and $R_1$):** Total expected recovery $= ₹19,000 + ₹40,000 = \mathbf{₹59,000}$.
  * **Ranked by Expected Value ($R_2$ and $R_3$):** Total expected recovery $= ₹1,20,000 + ₹1,20,000 = \mathbf{₹2,40,000}$ (**over $4\times$ higher revenue** for the exact same audit effort!).

---

### Numerical Type 2: Modelling Insurance Claim Counts with Poisson Distribution
**Core Formula:**
$$P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}$$
where $\lambda$ is the expected annual claim rate (frequency) and $k \in \{0, 1, 2, \dots\}$ is the number of claims in a year.

**Worked Problem 2:**
(a) A safe driver has an annual claim rate $\lambda = 0.1\text{ claims/year}$. Compute the probability of $0$, $1$, and $2$ claims in a year (given $e^{-0.1} \approx 0.9048$).
(b) A riskier driver has $\lambda = 0.4\text{ claims/year}$ (given $e^{-0.4} \approx 0.6703$). What is the probability that this driver makes **at least one claim** during the year?

* **Part (a): Safe Driver ($\lambda = 0.1$):**
  * $P(0) = \frac{0.1^0 e^{-0.1}}{0!} = 1 \times 0.9048 = \mathbf{0.905 \text{ (or } 90.5\% \text{)}}$
  * $P(1) = \frac{0.1^1 e^{-0.1}}{1!} = 0.1 \times 0.9048 = \mathbf{0.090 \text{ (or } 9.0\% \text{)}}$
  * $P(2) = \frac{0.1^2 e^{-0.1}}{2!} = \frac{0.01 \times 0.9048}{2} \approx \mathbf{0.0045 \text{ (or } 0.5\% \text{)}}$
* **Part (b): Risky Driver ($\lambda = 0.4$) — At Least One Claim:**
  $$P(X \ge 1) = 1 - P(X = 0) = 1 - e^{-0.4} = 1 - 0.6703 = \mathbf{0.3297 \text{ (or } 33.0\% \text{)}}$$

---

### Numerical Type 3: Motor Insurance Premium Build-Up & Renewal Price Optimization
**Core Formulas:**
$$\text{Pure Premium} = \text{Frequency} \times \text{Severity} \times \prod \text{Relativities}$$
$$\text{Gross Premium} = \frac{\text{Pure Premium}}{1 - (\text{Expense Ratio} + \text{Profit Margin})}$$
$$E[\text{Profit}] = P(\text{renew}) \times (\text{Price} - \text{Cost})$$

**Worked Problem 3A (Motor Premium Build-Up):**
A motor policy has base claim frequency $0.10\text{ claims/year}$ and average claim severity $₹40,000$. An applicant has multiplicative rating relativities:
* Age 18–25: $\times 1.6$
* Metro city residence: $\times 1.2$
* Safe-driving telematics score: $\times 0.8$
If insurer expenses are $25\%$ and target profit margin is $5\%$ (total loading $= 30\%$, so retention factor $= 0.70$), compute the final quoted premium with and without telematics.

* **Step 1: Base Pure Premium:**
  $$\text{Base} = 0.10 \times ₹40,000 = ₹4,000$$
* **Step 2: Adjusted Pure Premium (with Telematics):**
  $$\text{Pure Premium} = ₹4,000 \times 1.6 \times 1.2 \times 0.8 = ₹6,144$$
* **Step 3: Gross Loaded Premium:**
  $$\text{Quoted Premium} = \frac{₹6,144}{1 - (0.25 + 0.05)} = \frac{₹6,144}{0.70} \approx \mathbf{₹8,777}$$
* **Step 4: Savings from Safe Telematics:**
  * Without telematics ($\times 1.0$): $\frac{₹4,000 \times 1.6 \times 1.2}{0.70} = \frac{₹7,680}{0.70} \approx ₹10,971$.
  * Safe driving saves the customer $₹10,971 - ₹8,777 = \mathbf{₹2,194}$ ($\approx ₹2,200$).

**Worked Problem 3B (Renewal Price Optimization):**
An insurer's expected cost to cover a renewing policyholder is $₹6,000$. Using a demand model, $P(\text{renew})$ is estimated at three candidate prices:

| Candidate Price | $P(\text{renew})$ | Profit Margin ($\text{Price} - ₹6,000$) | Expected Profit $= P(\text{renew}) \times \text{Margin}$ |
| :---: | :---: | :---: | :---: |
| $₹7,000$ | $0.90$ | $₹1,000$ | $0.90 \times 1,000 = \mathbf{₹900}$ |
| **$₹7,500$** | **$0.80$** | **$₹1,500$** | $0.80 \times 1,500 = \mathbf{₹1,200}$ *(Optimal)* |
| $₹8,000$ | $0.55$ | $₹2,000$ | $0.55 \times 2,000 = \mathbf{₹1,100}$ |

* **Conclusion:** **$₹7,500$** is optimal—pricing at $₹7,000$ leaves margin on the table, while pricing at $₹8,000$ causes too many customers to churn.

---

### Numerical Type 4: Market Basket Analysis (Support, Confidence & Lift)
**Core Formulas:**
$$\text{Support}(A \cup B) = \frac{\text{Count}(A \cap B)}{N}, \qquad \text{Confidence}(A \rightarrow B) = \frac{\text{Support}(A \cup B)}{\text{Support}(A)}$$
$$\text{Lift}(A \rightarrow B) = \frac{\text{Confidence}(A \rightarrow B)}{\text{Support}(B)}$$

**Worked Problem 4:**
Out of $N = 1,000$ supermarket checkout baskets:
* $200$ baskets contain **Bread** ($140$ Bread only $+ 60$ both).
* $100$ baskets contain **Butter** ($40$ Butter only $+ 60$ both).
* $60$ baskets contain **both Bread and Butter**.

Compute $\text{Support}(\text{Bread} \cup \text{Butter})$, $\text{Confidence}(\text{Bread} \rightarrow \text{Butter})$, and $\text{Lift}(\text{Bread} \rightarrow \text{Butter})$.

* **Step 1: Support:**
  $$\text{Support}(\text{Bread} \cup \text{Butter}) = \frac{60}{1,000} = 0.06 \text{ (or } \mathbf{6\%} \text{)}$$
  *(Also note:* $\text{Support}(\text{Bread}) = \frac{200}{1,000} = 0.20$ *and* $\text{Support}(\text{Butter}) = \frac{100}{1,000} = 0.10$*).*
* **Step 2: Confidence:**
  $$\text{Confidence}(\text{Bread} \rightarrow \text{Butter}) = \frac{60}{200} = 0.30 \text{ (or } \mathbf{30\%} \text{)}$$
* **Step 3: Lift:**
  $$\text{Lift}(\text{Bread} \rightarrow \text{Butter}) = \frac{0.30}{0.10} = \mathbf{3.0}$$
* **Interpretation:** Since $\text{Lift} = 3.0 > 1$, shoppers who buy bread are **$3\times$ more likely** to buy butter than an average shopper.

---

### Numerical Type 5: Inventory Optimization (Safety Stock & Reorder Point)
**Core Formulas:**
$$\text{Safety Stock } (SS) = z \times \sigma \times \sqrt{L}, \qquad \text{Reorder Point } (ROP) = (d \times L) + SS$$
where $d$ is average daily demand, $L$ is replenishment lead time in days, $\sigma$ is daily forecast error standard deviation, and $z$ is the service-level Z-factor ($z = 1.65$ for $95\%$ service level).

**Worked Problem 5:**
A warehouse faces average demand $d = 40\text{ units/day}$ with supplier lead time $L = 4\text{ days}$ and targets a $95\%$ service level ($z = 1.65$).
(a) Under a legacy forecasting method, daily forecast error is $\sigma_{\text{old}} = 10\text{ units}$. Compute $SS$ and $ROP$.
(b) After deploying an ML demand forecaster, forecast error drops to $\sigma_{\text{ML}} = 6\text{ units}$. Compute the new $SS$, new $ROP$, and percentage reduction in safety stock.

* **Part (a): Legacy Forecast ($\sigma = 10$):**
  * $SS_{\text{old}} = 1.65 \times 10 \times \sqrt{4} = 1.65 \times 10 \times 2 = \mathbf{33\text{ units}}$
  * $ROP_{\text{old}} = (40 \times 4) + 33 = 160 + 33 = \mathbf{193\text{ units}}$
* **Part (b): Improved ML Forecast ($\sigma = 6$):**
  * $SS_{\text{ML}} = 1.65 \times 6 \times \sqrt{4} = 1.65 \times 6 \times 2 = 19.8 \approx \mathbf{20\text{ units}}$
  * $ROP_{\text{ML}} = (40 \times 4) + 20 = 160 + 20 = \mathbf{180\text{ units}}$
  * **Safety Stock Reduction:** $\frac{33 - 20}{33} = \frac{13}{33} \approx \mathbf{39.4\% \text{ (\~40\% less inventory held)}}$ while maintaining the exact same $95\%$ service level!

---

### Numerical Type 6: Combinatorial Routing & Nearest-Neighbour Heuristic (TSP)
**Core Formulas:**
$$\text{Total Symmetric Tours} = \frac{(n - 1)!}{2}$$

**Worked Problem 6:**
A delivery van starts at depot **$D$** and must visit stops **$A, B, C$** before returning to **$D$**. Given pairwise road distances (in km):
* $D\text{--}A = 4$, $D\text{--}B = 6$, $D\text{--}C = 7$
* $A\text{--}B = 3$, $A\text{--}C = 5$, $B\text{--}C = 2$

(a) Calculate how many distinct round-trip routes exist for $n = 4$ locations, and for $n = 10$ stops.
(b) Find the tour distance using the **Nearest-Neighbour heuristic** starting at $D$, and compare it to an alternative tour $D \rightarrow B \rightarrow A \rightarrow C \rightarrow D$.

* **Part (a): Number of Symmetric Routes:**
  * For $n = 4$: $\frac{(4 - 1)!}{2} = \frac{3!}{2} = \frac{6}{2} = \mathbf{3\text{ routes}}$.
  * For $n = 10$: $\frac{(10 - 1)!}{2} = \frac{9!}{2} = \frac{362,880}{2} = \mathbf{181,440\text{ routes}}$.
* **Part (b): Nearest-Neighbour Route Construction (starting at $D$):**
  1. From $D$, distances to unvisited stops are $A(4), B(6), C(7)$ $\rightarrow$ pick nearest **$A$** ($4\text{ km}$).
  2. From $A$, unvisited stops are $B(3), C(5)$ $\rightarrow$ pick nearest **$B$** ($3\text{ km}$).
  3. From $B$, only unvisited stop is **$C$** ($2\text{ km}$).
  4. Return from $C$ to depot **$D$** ($7\text{ km}$).
  * **Total Nearest-Neighbour Distance:** $4 + 3 + 2 + 7 = \mathbf{16\text{ km}}$.
  * **Alternative Tour ($D \rightarrow B \rightarrow A \rightarrow C \rightarrow D$):** $6 + 3 + 5 + 7 = \mathbf{21\text{ km}}$ ($5\text{ km}$ longer).

---

### Numerical Type 7: Smart-Grid Load Forecasting Error (MAPE)
**Core Formula:**
$$\text{MAPE} = \frac{1}{n} \sum_{t=1}^{n} \left| \frac{\text{Actual}_t - \text{Forecast}_t}{\text{Actual}_t} \right| \times 100\%$$

**Worked Problem 7:**
A utility's day-ahead load forecasting model predicts electricity demand (in MW) across 4 time blocks against actual metered demand:
* Block 1: Actual $= 500\text{ MW}$, Forecast $= 520\text{ MW}$
* Block 2: Actual $= 620\text{ MW}$, Forecast $= 600\text{ MW}$
* Block 3: Actual $= 880\text{ MW}$, Forecast $= 850\text{ MW}$
* Block 4: Actual $= 700\text{ MW}$, Forecast $= 720\text{ MW}$

Compute the Absolute Percentage Error (APE) for each block and the overall **MAPE**.

* **Step 1: Compute APE for each block:**
  * $\text{APE}_1 = \frac{|500 - 520|}{500} \times 100\% = \frac{20}{500} \times 100\% = \mathbf{4.00\%}$
  * $\text{APE}_2 = \frac{|620 - 600|}{620} \times 100\% = \frac{20}{620} \times 100\% \approx \mathbf{3.23\%}$
  * $\text{APE}_3 = \frac{|880 - 850|}{880} \times 100\% = \frac{30}{880} \times 100\% \approx \mathbf{3.41\%}$
  * $\text{APE}_4 = \frac{|700 - 720|}{700} \times 100\% = \frac{20}{700} \times 100\% \approx \mathbf{2.86\%}$
* **Step 2: Compute Mean Absolute Percentage Error (MAPE):**
  $$\text{MAPE} = \frac{4.00\% + 3.23\% + 3.41\% + 2.86\%}{4} = \frac{13.50\%}{4} \approx \mathbf{3.38\% \text{ (or } 3.4\% \text{)}}$$
* **Operational Note:** Although all four errors are around $3\text{--}4\%$, misses during the **evening peak ($880\text{ MW}$)** are financially and operationally most expensive because utilities must fire up costly standby peaking generators.