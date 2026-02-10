# Complete Statistical Roadmap: From Zero to Optimal Pricing & Discount Strategy

## **Enhanced Multi-Factor Model**

Let me give you a comprehensive roadmap that incorporates **discount, selling price, product availability, advertising, and competitive dynamics** to answer your critical business questions.

---

## **THE BIG PICTURE: What We're Really Doing**

You're not just optimizing discount in isolation. You're optimizing a **complex ecosystem** where:

- **Discount** drives purchase intent
- **Selling Price** positions your product in the market
- **Product Availability** determines if customers can actually buy
- **Advertising (SOV)** creates awareness and consideration
- **Competitor Pricing** sets the reference point
- **Category Share** reflects your market position

**The Goal:** Find the optimal combination of these levers to maximize revenue while understanding:

1. What discount to offer given your availability and ad spend
2. The sweet spot selling price
3. Whether you're under/over-discounting
4. When discount becomes useless (diminishing returns threshold)

---

## **THE ENHANCED THREE-STAGE ROADMAP**

---

# **STAGE 1: BUILD THE FOUNDATION**

**Duration:** Week 1-3

---

## **STEP 1.1: Understand Your Multi-Dimensional Data**

### **What we're checking:**

**Data Requirements:**

| Variable                 | Minimum Records | Ideal Variation                        |
| ------------------------ | --------------- | -------------------------------------- |
| WT_DISCOUNT_PCT          | 100+ obs        | 5%, 10%, 15%, 20%, 25%, 30%, 35%, 40%+ |
| Selling Price            | 100+ obs        | At least 5 distinct price points       |
| WT_AVAILABILITY_PCT      | 100+ obs        | Range from 40% to 100%                 |
| MONTHLY_AD_SOV           | 100+ obs        | 0% to 30%+ (including zero-ad periods) |
| MONTHLY_ORGANIC_SOV      | 100+ obs        | Natural variation                      |
| MONTHLY_OVERALL_SOV      | 100+ obs        | Combined variation                     |
| Competitor Selling Price | 100+ obs        | Track main 2-3 competitors             |

### **Critical Data Quality Checks:**

```python
# Check 1: Variation sufficiency
discount_levels = df['WT_DISCOUNT_PCT'].nunique()
print(f"Unique discount levels: {discount_levels}")  # Need 8+

# Check 2: Avoid confounding
correlation_matrix = df[['WT_DISCOUNT_PCT', 'WT_AVAILABILITY_PCT', 
                          'MONTHLY_AD_SOV', 'MONTHLY_OVERALL_SOV']].corr()
# Flag if any correlation > 0.7 (confounded)

# Check 3: Data completeness
missing_pct = df.isnull().sum() / len(df) * 100
# Flag if any variable > 10% missing
```

### **Red Flags:**

❌ **Always discount 30% when availability < 60%** → Confounded  
❌ **High ad spend only during festivals** → Can't separate ad effect from seasonality  
❌ **Competitor price data missing for 40% of records** → Need to fill/impute  
❌ **Only 3 selling price points tested** → Insufficient price variation

### **Tool:** Python (pandas) for data profiling

### **Output:** Data quality report + green light to proceed

---

## **STEP 1.2: Build the Enhanced Multi-Factor Model**

### **The Core Model (Polynomial Regression with Interactions):**

```
Revenue = β₀ 
        + β₁(Discount) + β₂(Discount²) + β₃(Discount³)                    # Discount curve
        + β₄(Selling_Price) + β₅(Selling_Price²)                          # Price curve
        + β₆(Availability) + β₇(Availability²)                            # Availability curve
        + β₈(Ad_SOV) + β₉(Ad_SOV²)                                       # Ad effectiveness curve
        + β₁₀(Overall_SOV)                                                # Total market voice
        + β₁₁(Organic_SOV)                                                # Organic reach
        + β₁₂(Competitor_Price)                                           # Competitive context
        + β₁₃(Discount × Availability)                                    # Key interaction 1
        + β₁₄(Discount × Ad_SOV)                                          # Key interaction 2
        + β₁₅(Selling_Price × Competitor_Price)                           # Key interaction 3
        + β₁₆(Availability × Ad_SOV)                                      # Key interaction 4
        + β₁₇(Month) + β₁₈(Category_Share) + ...                         # Controls
```

### **Why Each Component Matters:**

#### **1. Discount Terms (β₁, β₂, β₃):**

- **β₁:** Base discount effect
- **β₂:** Diminishing returns (should be negative)
- **β₃:** Captures S-curve or threshold effects

#### **2. Selling Price Terms (β₄, β₅):**

- **β₄:** Price sensitivity (usually negative—higher price → lower revenue)
- **β₅:** Non-linear price effects (sweet spot identification)

**Key Insight:** This separates "discount %" from "absolute selling price"—critical because:

- 20% off ₹1000 (SP=₹800) behaves differently than
- 20% off ₹500 (SP=₹400)

#### **3. Availability Terms (β₆, β₇):**

- **β₆:** Direct availability impact
- **β₇:** Captures saturation (90%→95% matters less than 50%→55%)

**Why this matters:** If availability is 30%, even 50% discount won't help—customers can't buy!

#### **4. Advertising Terms (β₈, β₉, β₁₀, β₁₁):**

- **β₈:** Ad SOV effectiveness
- **β₉:** Ad saturation (diminishing returns on ad spend)
- **β₁₀:** Overall visibility effect
- **β₁₁:** Organic reach (brand strength indicator)

**Critical distinction:**

- **Ad SOV:** Paid visibility
- **Organic SOV:** Earned visibility (reviews, word-of-mouth, SEO)
- **Overall SOV:** Total market presence

#### **5. Competitor Price (β₁₂):**

- Positive coefficient → "When competitors charge more, we sell more"
- This validates your pricing is competitive

#### **6. Interaction Terms (β₁₃ to β₁₆):**

**Most Important Interactions:**

**a) Discount × Availability (β₁₃):**

```
If β₁₃ is positive → Discount works BETTER when availability is high
```

**Business meaning:** No point discounting 40% if product is only available 50% of the time

**b) Discount × Ad_SOV (β₁₄):**

```
If β₁₄ is positive → Discount works BETTER with advertising support
```

**Business meaning:** Silent discounts don't work; you need to advertise the deal

**c) Selling_Price × Competitor_Price (β₁₅):**

```
If β₁₅ is positive → Your price positioning relative to competitors matters
```

**Business meaning:** If competitor is at ₹1000, you at ₹1200 hurts more than when they're at ₹800

**d) Availability × Ad_SOV (β₁₆):**

```
If β₁₆ is positive → Ads work better when you can actually fulfill demand
```

**Business meaning:** Don't waste ad budget if you can't stock shelves

### **Tool:** Python (statsmodels with formula API)

```python
import statsmodels.formula.api as smf

# Build the model
model = smf.ols('''Revenue ~ WT_DISCOUNT_PCT + I(WT_DISCOUNT_PCT**2) + I(WT_DISCOUNT_PCT**3)
                            + Selling_Price + I(Selling_Price**2)
                            + WT_AVAILABILITY_PCT + I(WT_AVAILABILITY_PCT**2)
                            + MONTHLY_AD_SOV + I(MONTHLY_AD_SOV**2)
                            + MONTHLY_OVERALL_SOV + MONTHLY_ORGANIC_SOV
                            + Competitor_Selling_Price
                            + WT_DISCOUNT_PCT:WT_AVAILABILITY_PCT
                            + WT_DISCOUNT_PCT:MONTHLY_AD_SOV
                            + Selling_Price:Competitor_Selling_Price
                            + WT_AVAILABILITY_PCT:MONTHLY_AD_SOV
                            + C(Month) + MONTHLY_CAT_SHARE_MRP''', 
                data=df).fit()

print(model.summary())
```

### **Output Interpretation:**

**Example coefficients:**

```
β₁ (Discount) = +50,000          → Each 1% discount adds ₹50K (base effect)
β₂ (Discount²) = -800            → Diminishing returns kick in
β₄ (Selling_Price) = -2,000      → Each ₹1 increase loses ₹2K revenue (price sensitive)
β₆ (Availability) = +8,000       → Each 1% availability adds ₹8K
β₈ (Ad_SOV) = +15,000           → Each 1% Ad SOV adds ₹15K
β₁₂ (Competitor_Price) = +1,500  → Each ₹1 competitor price increase adds ₹1.5K to our revenue
β₁₃ (Discount × Availability) = +600  → Discount works better with high availability
β₁₄ (Discount × Ad_SOV) = +1,200     → Discount works better with ad support
```

---

## **STEP 1.3: Multi-Dimensional Optimization**

### **What we do:** Find optimal values for ALL controllable variables simultaneously.

### **The Optimization Problem:**

```python
from scipy.optimize import minimize

def predict_revenue(params):
    """
    params = [discount_pct, selling_price, ad_sov_pct]
    (availability is often a constraint, not fully controllable)
    """
    discount, price, ad_sov = params
    availability = current_availability  # Given constraint
    competitor_price = current_competitor_price  # Market condition
    
    # Use model coefficients to predict revenue
    revenue = model.predict(pd.DataFrame({
        'WT_DISCOUNT_PCT': [discount],
        'Selling_Price': [price],
        'WT_AVAILABILITY_PCT': [availability],
        'MONTHLY_AD_SOV': [ad_sov],
        'Competitor_Selling_Price': [competitor_price],
        # ... other variables
    }))[0]
    
    return -revenue  # Negative because we're minimizing

# Constraints
constraints = [
    {'type': 'ineq', 'fun': lambda x: x[0]},  # Discount >= 0
    {'type': 'ineq', 'fun': lambda x: 50 - x[0]},  # Discount <= 50%
    {'type': 'ineq', 'fun': lambda x: x[1] - 100},  # Price >= ₹100
    {'type': 'ineq', 'fun': lambda x: 2000 - x[1]},  # Price <= ₹2000
    {'type': 'ineq', 'fun': lambda x: x[2]},  # Ad SOV >= 0
    {'type': 'ineq', 'fun': lambda x: 30 - x[2]},  # Ad SOV <= 30%
]

# Optimize
result = minimize(predict_revenue, 
                  x0=[20, 800, 10],  # Starting guess
                  method='SLSQP',
                  constraints=constraints)

optimal_discount, optimal_price, optimal_ad_sov = result.x
```

### **Output: Scenario-Based Optimal Strategy**

**Scenario 1: High Availability (90%), Normal Competition**

```
✓ Optimal Discount: 22%
✓ Optimal Selling Price: ₹749
✓ Optimal Ad SOV: 12%
✓ Expected Revenue: ₹15.2L
```

**Scenario 2: Low Availability (60%), Normal Competition**

```
✓ Optimal Discount: 15%  (lower because availability limits sales anyway)
✓ Optimal Selling Price: ₹799  (higher to protect margin)
✓ Optimal Ad SOV: 8%  (lower because can't fulfill demand)
✓ Expected Revenue: ₹9.8L
```

**Scenario 3: High Availability (95%), Intense Competition (competitor at ₹699)**

```
✓ Optimal Discount: 28%
✓ Optimal Selling Price: ₹699  (match competitor)
✓ Optimal Ad SOV: 18%  (need to shout louder)
✓ Expected Revenue: ₹18.5L
```

---

## **STEP 1.4: Enhanced Validation (Critical Step)**

### **Validation Check 1: Multi-Dimensional Curve Fit**

**What we do:** Create partial dependence plots for each key variable.

```python
import matplotlib.pyplot as plt
import numpy as np

# 1. Discount Response Curve (holding others constant)
discount_range = np.linspace(0, 50, 100)
pred_revenue = []
for d in discount_range:
    pred = model.predict(pd.DataFrame({
        'WT_DISCOUNT_PCT': [d],
        'Selling_Price': [800],  # Median
        'WT_AVAILABILITY_PCT': [85],  # Median
        'MONTHLY_AD_SOV': [10],  # Median
        # ... others at median
    }))[0]
    pred_revenue.append(pred)

plt.plot(discount_range, pred_revenue)
plt.xlabel('Discount %')
plt.ylabel('Predicted Revenue')
plt.title('Discount Response Curve (all else constant)')
plt.show()

# Repeat for: Price, Availability, Ad SOV
```

**What you're checking:**

- Does discount curve have a clear peak? (inverted U-shape)
- Does price curve slope downward? (higher price = lower revenue, usually)
- Does availability curve plateau? (90%→100% matters less)
- Does ad SOV curve show diminishing returns?

---

### **Validation Check 2: Interaction Effects Visualization**

**Critical Check: Does discount work differently at different availability levels?**

```python
# Create heatmap: Discount (x-axis) × Availability (y-axis) → Revenue (color)
discount_grid = np.linspace(0, 40, 20)
availability_grid = np.linspace(50, 100, 20)

revenue_matrix = np.zeros((20, 20))
for i, avail in enumerate(availability_grid):
    for j, disc in enumerate(discount_grid):
        revenue_matrix[i, j] = model.predict(pd.DataFrame({
            'WT_DISCOUNT_PCT': [disc],
            'WT_AVAILABILITY_PCT': [avail],
            # ... others at median
        }))[0]

plt.imshow(revenue_matrix, origin='lower', aspect='auto', cmap='viridis')
plt.xlabel('Discount %')
plt.ylabel('Availability %')
plt.title('Revenue Heatmap: Discount × Availability')
plt.colorbar(label='Revenue')
plt.show()
```

**What this reveals:**

- **Good sign:** Revenue is highest in top-right (high discount + high availability)
- **Bad sign:** Revenue peaks at random combinations (model is confused)

---

### **Validation Check 3: Out-of-Sample Prediction (Time-Based)**

```python
# Split data: Train on first 80%, test on last 20%
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:]

# Rebuild model on training data only
train_model = smf.ols(formula, data=train_df).fit()

# Predict on test data
test_df['Predicted_Revenue'] = train_model.predict(test_df)
test_df['Error'] = test_df['Revenue'] - test_df['Predicted_Revenue']
test_df['MAPE'] = abs(test_df['Error'] / test_df['Revenue']) * 100

print(f"Mean Absolute Percentage Error: {test_df['MAPE'].mean():.2f}%")
```

**Decision:**

- **MAPE < 10%** → Excellent, proceed
- **MAPE 10-20%** → Good, proceed with caution
- **MAPE 20-30%** → Concerning, check for overfitting
- **MAPE > 30%** → Model is unreliable, go to Stage 2

---

### **Validation Check 4: Coefficient Sanity Check**

**What you're checking:** Do coefficients make business sense?

|Coefficient|Expected Sign|Your Result|Status|
|---|---|---|---|
|Discount (linear)|Positive (+ at first)|✓ +50,000|✓ Good|
|Discount²|Negative (diminishing)|✓ -800|✓ Good|
|Selling_Price|Negative (elasticity)|✓ -2,000|✓ Good|
|Availability|Positive|✓ +8,000|✓ Good|
|Ad_SOV|Positive|✓ +15,000|✓ Good|
|Competitor_Price|Positive|✓ +1,500|✓ Good|
|Discount × Availability|Positive|✓ +600|✓ Good|
|Discount × Ad_SOV|Positive|✓ +1,200|✓ Good|

**Red flags:** ❌ **Availability has negative coefficient** → Data error or severe confounding  
❌ **Ad_SOV has negative coefficient** → Ads are wasted or poorly targeted  
❌ **Discount × Availability is negative** → Counterintuitive, investigate

---

### **Validation Check 5: Temporal Stability**

```python
# Split into quarters
q1_optimal = optimize_for_period(df[df['Quarter'] == 'Q1'])
q2_optimal = optimize_for_period(df[df['Quarter'] == 'Q2'])
q3_optimal = optimize_for_period(df[df['Quarter'] == 'Q3'])
q4_optimal = optimize_for_period(df[df['Quarter'] == 'Q4'])

print(f"Q1 Optimal Discount: {q1_optimal['discount']:.1f}%")
print(f"Q2 Optimal Discount: {q2_optimal['discount']:.1f}%")
print(f"Q3 Optimal Discount: {q3_optimal['discount']:.1f}%")
print(f"Q4 Optimal Discount: {q4_optimal['discount']:.1f}%")
```

**Decision:**

- **Variation < 5%** → Stable, use full-period model
- **Variation 5-10%** → Moderate drift, monitor closely
- **Variation > 10%** → Unstable, need seasonal/segment-specific models

---

## **STAGE 1 OUTPUT:**

✅ **Optimal Strategy Matrix:**

```
| Availability | Competitor Price | Optimal Discount | Optimal SP | Optimal Ad SOV | Expected Revenue |
|--------------|------------------|------------------|------------|----------------|------------------|
| 90%+         | ₹700-800         | 22%              | ₹749       | 12%            | ₹15.2L          |
| 90%+         | ₹600-699         | 28%              | ₹679       | 18%            | ₹18.5L          |
| 60-75%       | ₹700-800         | 15%              | ₹799       | 8%             | ₹9.8L           |
| 60-75%       | ₹600-699         | 20%              | ₹729       | 10%            | ₹12.1L          |
```

✅ **Diminishing Returns Schedule:**

```
At 10% discount: Each additional 1% adds ₹85,000 revenue
At 20% discount: Each additional 1% adds ₹50,000 revenue
At 30% discount: Each additional 1% adds ₹20,000 revenue
At 40% discount: Each additional 1% adds ₹5,000 revenue  ← STOP HERE
```

✅ **Business Insights:**

```
1. Discount effectiveness TRIPLES when availability > 85%
2. Ad SOV below 8% is wasted; sweet spot is 12-15%
3. Current strategy (30% discount at ₹699) is over-discounting by 8 points
4. Switching to 22% discount at ₹749 would add ₹2.3L revenue/month
```

**Or, if validation fails:** ❌ Model doesn't fit → Go to Stage 2, Track A  
❌ Causality concerns → Go to Stage 2, Track B  
❌ Segments behave differently → Go to Stage 2, Track C

---

# **STAGE 2: REFINEMENT (If Needed)**

**Duration:** Week 4-6

---

## **TRACK A: Fix Complex Relationships (Functional Form)**

### **When you need this:**

- Visual checks show non-smooth relationships
- Clear threshold effects (e.g., discount does nothing until 15%)
- Availability has step-function (stock-outs create discontinuities)

---

### **Model A1: Spline Regression with Interactions**

**What it is:** Allow different curve shapes in different ranges for EACH variable.

```python
from patsy import dmatrix

# Create spline basis functions
discount_spline = dmatrix("bs(WT_DISCOUNT_PCT, knots=[10, 20, 30], degree=3)",
                          data=df, return_type='dataframe')
price_spline = dmatrix("bs(Selling_Price, knots=[500, 800, 1200], degree=3)",
                       data=df, return_type='dataframe')
availability_spline = dmatrix("bs(WT_AVAILABILITY_PCT, knots=[60, 80], degree=3)",
                              data=df, return_type='dataframe')

# Combine with interactions
model = smf.ols('Revenue ~ discount_spline + price_spline + availability_spline '
                '+ MONTHLY_AD_SOV + Competitor_Selling_Price '
                '+ discount_spline:availability_spline '
                '+ discount_spline:MONTHLY_AD_SOV', 
                data=df).fit()
```

**Example output:**

```
0-15% discount: Flat (almost no effect) → β = +5,000 per point
15-25% discount: Steep (high impact) → β = +80,000 per point
25-40% discount: Declining (saturation) → β = +10,000 per point

Below 70% availability: Sharp losses → β = +20,000 per point
70-90% availability: Normal → β = +8,000 per point
90-100% availability: Minimal gains → β = +2,000 per point
```

---

### **Model A2: Threshold Model for Discount Effectiveness**

**What it is:** Model discount as "zones" based on observed behavior.

```python
def create_discount_zones(discount):
    if discount < 15:
        return 'No_Impact'
    elif discount < 25:
        return 'Moderate_Impact'
    elif discount < 35:
        return 'High_Impact'
    else:
        return 'Saturation'

df['Discount_Zone'] = df['WT_DISCOUNT_PCT'].apply(create_discount_zones)

model = smf.ols('Revenue ~ C(Discount_Zone) + Selling_Price + WT_AVAILABILITY_PCT '
                '+ MONTHLY_AD_SOV + Competitor_Selling_Price '
                '+ C(Discount_Zone):WT_AVAILABILITY_PCT '
                '+ C(Discount_Zone):MONTHLY_AD_SOV',
                data=df).fit()
```

**Output:**

```
No_Impact zone (<15%): Base revenue = ₹8L
Moderate_Impact (15-25%): +₹3.5L vs. base
High_Impact (25-35%): +₹6.2L vs. base
Saturation (>35%): +₹6.5L vs. base (only ₹0.3L more than 25%!)
```

**Business decision:** Never exceed 35%; marginal gain isn't worth margin loss.

---

### **Model A3: Availability Stock-Out Model**

**What it is:** Model the sudden revenue drop when availability crosses critical thresholds.

```python
def availability_regime(pct):
    if pct < 50:
        return 'Critical_Shortage'  # Massive revenue loss
    elif pct < 75:
        return 'Low_Stock'  # Moderate impact
    elif pct < 90:
        return 'Normal'
    else:
        return 'Full_Stock'  # Optimal

df['Availability_Regime'] = df['WT_AVAILABILITY_PCT'].apply(availability_regime)

model = smf.ols('Revenue ~ WT_DISCOUNT_PCT + C(Availability_Regime) '
                '+ WT_DISCOUNT_PCT:C(Availability_Regime) '
                '+ MONTHLY_AD_SOV + Selling_Price',
                data=df).fit()
```

**Output:**

```
Critical_Shortage (<50%): Revenue = ₹3L (even 40% discount won't save you)
Low_Stock (50-75%): Revenue = ₹8L (discount helps a bit)
Normal (75-90%): Revenue = ₹12L (discount works well)
Full_Stock (>90%): Revenue = ₹15L (discount works best)
```

**Key insight:** At <50% availability, stop wasting money on discounts and ads. Fix supply first.

---

## **TRACK B: Establish Causality (Advanced Methods)**

### **When you need this:**

- You suspect reverse causation (e.g., "We discount when sales are already low")
- Stakeholders question whether results are truly causal
- High-stakes decision requiring bulletproof evidence

---

### **Model B1: Instrumental Variables (IV) for Discount**

**The problem:** You reactively change discount based on current sales performance.

**The solution:** Find an "instrument"—something that affects discount but not directly revenue.

**Example instrument:** "Planned promotional calendar set 2 months in advance"

```python
from linearmodels.iv import IV2SLS

# First stage: What predicts discount?
# Instrument = Planned_Promo (set in advance, not reactive)
first_stage = smf.ols('WT_DISCOUNT_PCT ~ Planned_Promo + WT_AVAILABILITY_PCT '
                      '+ MONTHLY_AD_SOV + Competitor_Selling_Price',
                      data=df).fit()

# Second stage: Use predicted discount (from instrument) to estimate revenue effect
df['Predicted_Discount'] = first_stage.predict(df)

iv_model = IV2SLS.from_formula('Revenue ~ [WT_DISCOUNT_PCT ~ Planned_Promo] '
                                '+ Selling_Price + WT_AVAILABILITY_PCT '
                                '+ MONTHLY_AD_SOV + Competitor_Selling_Price',
                                data=df).fit()

print(iv_model.summary)
```

**Output:**

```
Naive OLS: 1% discount → +₹30,000 revenue
IV Estimate: 1% discount → +₹50,000 revenue (true causal effect is stronger!)
```

**Why different?** Naive model included times when you discounted because sales were already tanking (downward bias).

---

### **Model B2: Difference-in-Differences for Ad SOV**

**Setup:** You increased Ad SOV from 8% to 15% for Product A in July, but kept Product B at 8%.

```python
# Create treatment indicator
df['Post_Period'] = (df['Month'] >= 'July').astype(int)
df['Treated_Product'] = (df['Product'] == 'A').astype(int)
df['DiD_Term'] = df['Post_Period'] * df['Treated_Product']

model = smf.ols('Revenue ~ DiD_Term + Treated_Product + Post_Period '
                '+ WT_DISCOUNT_PCT + Selling_Price + WT_AVAILABILITY_PCT '
                '+ Competitor_Selling_Price',
                data=df).fit()

print(f"Causal effect of Ad SOV increase: ₹{model.params['DiD_Term']:,.0f}")
```

**Output:**

```
DiD Coefficient: +₹5.2L

Interpretation: Increasing Ad SOV from 8% to 15% causally added ₹5.2L revenue
(not confounded by seasonality or other factors)
```

---

## **TRACK C: Segment-Specific Strategies**

### **When you need this:**

- Premium vs. Budget products respond differently
- Urban vs. Rural markets behave differently
- High-involvement vs. Low-involvement categories

---

### **Approach C1: Interaction by Product Tier**

```python
# Create product tier
df['Product_Tier'] = df['Product'].map({'Premium': 1, 'Mid': 2, 'Budget': 3})

model = smf.ols('''Revenue ~ WT_DISCOUNT_PCT + WT_DISCOUNT_PCT:C(Product_Tier)
                            + Selling_Price + Selling_Price:C(Product_Tier)
                            + WT_AVAILABILITY_PCT + MONTHLY_AD_SOV
                            + Competitor_Selling_Price''',
                data=df).fit()
```

**Output:**

```
Premium products: Optimal discount = 12%, Optimal price = ₹1,299
Mid-tier products: Optimal discount = 22%, Optimal price = ₹799
Budget products: Optimal discount = 35%, Optimal price = ₹399

Why? Premium buyers are less price-sensitive; budget buyers hunt for deals.
```

---

### **Approach C2: Separate Models by Region**

```python
# Urban model
urban_df = df[df['Region'] == 'Urban']
urban_model = smf.ols(full_formula, data=urban_df).fit()
urban_optimal = optimize(urban_model)

# Rural model
rural_df = df[df['Region'] == 'Rural']
rural_model = smf.ols(full_formula, data=rural_df).fit()
rural_optimal = optimize(rural_model)

print(f"Urban: Discount={urban_optimal['discount']:.1f}%, Price=₹{urban_optimal['price']}")
print(f"Rural: Discount={rural_optimal['discount']:.1f}%, Price=₹{rural_optimal['price']}")
```

**Output:**

```
Urban: Discount=18%, Price=₹849, Ad SOV=15%
Rural: Discount=28%, Price=₹699, Ad SOV=8% (lower ad effectiveness in rural)
```

---

# **STAGE 3: OPERATIONALIZATION**

**Duration:** Week 7-10

---

## **STEP 3.1: Create Multi-Dimensional Decision Rules**

### **The Strategy Framework:**

```
╔══════════════════════════════════════════════════════════════════════════╗
║                    DISCOUNT & PRICING DECISION MATRIX                     ║
╠══════════════════════════════════════════════════════════════════════════╣
║ IF Availability ≥ 85% AND Competitor Price ≥ ₹750:                       ║
║    → Discount: 22%                                                        ║
║    → Selling Price: ₹749                                                  ║
║    → Ad SOV Target: 12-15%                                                ║
║    → Expected Revenue: ₹15.2L                                             ║
║                                                                           ║
║ IF Availability ≥ 85% AND Competitor Price < ₹700:                       ║
║    → Discount: 28% (match competition)                                    ║
║    → Selling Price: ₹679                                                  ║
║    → Ad SOV Target: 18% (need to advertise aggression)                    ║
║    → Expected Revenue: ₹18.5L                                             ║
║                                                                           ║
║ IF Availability 60-84% AND Competitor Price ≥ ₹750:                      ║
║    → Discount: 15% (don't waste discount on low stock)                    ║
║    → Selling Price: ₹799 (protect margin)                                 ║
║    → Ad SOV Target: 8% (don't drive demand you can't fulfill)             ║
║    → Expected Revenue: ₹9.8L                                              ║
║    → PRIORITY: Fix supply chain!                                          ║
║                                                                           ║
║ IF Availability < 60%:                                                    ║
║    → EMERGENCY MODE                                                       ║
║    → Discount: 10% (minimal to stay competitive)                          ║
║    → Selling Price: ₹849                                                  ║
║    → Ad SOV: 0% (pause all ads until stock recovered)                     ║
║    → Expected Revenue: ₹4.2L (accept the loss)                            ║
║    → ALERT: Escalate to supply chain team immediately                     ║
╚══════════════════════════════════════════════════════════════════════════╝
```

---

### **Hard Rules (Never Violate):**

```
1. Never discount >35% (revenue gain <₹5K per point beyond this)
2. Never advertise when availability <60% (wasted money)
3. Never price >₹50 above closest competitor (lose all price-sensitive customers)
4. Never discount <10% when competitor is >25% off (lose competitive visibility)
5. If marginal revenue/discount point <₹20K → STOP discounting further
```

---

## **STEP 3.2: Build Interactive Scenario Simulator**

### **The Tool: Excel/Python Dashboard**

```python
import ipywidgets as widgets
from IPython.display import display

# Create interactive sliders
discount_slider = widgets.FloatSlider(value=20, min=0, max=50, step=1, 
                                       description='Discount %:')
price_slider = widgets.FloatSlider(value=800, min=400, max=1500, step=10,
                                    description='Selling Price:')
availability_slider = widgets.FloatSlider(value=85, min=0, max=100, step=5,
                                          description='Availability %:')
ad_sov_slider = widgets.FloatSlider(value=10, min=0, max=30, step=1,
                                     description='Ad SOV %:')
competitor_price_slider = widgets.FloatSlider(value=800, min=400, max=1500, step=10,
                                               description='Competitor Price:')

def simulate_scenario(discount, price, availability, ad_sov, comp_price):
    # Predict revenue using the model
    scenario = pd.DataFrame({
        'WT_DISCOUNT_PCT': [discount],
        'Selling_Price': [price],
        'WT_AVAILABILITY_PCT': [availability],
        'MONTHLY_AD_SOV': [ad_sov],
        'Competitor_Selling_Price': [comp_price],
        # ... other variables at median
    })
    
    predicted_revenue = model.predict(scenario)[0]
    
    # Calculate metrics
    gross_margin_pct = (1 - discount/100) * 100
    revenue_per_discount_point = predicted_revenue / discount if discount > 0 else 0
    
    # Status indicators
    if discount > 35:
        discount_status = "⚠️ OVER-DISCOUNTING"
    elif discount < 10 and comp_price < price * 0.9:
        discount_status = "⚠️ UNDER-DISCOUNTING"
    else:
        discount_status = "✅ OPTIMAL RANGE"
    
    if availability < 60:
        availability_status = "🚨 CRITICAL"
    elif availability < 80:
        availability_status = "⚠️ LOW"
    else:
        availability_status = "✅ HEALTHY"
    
    # Display results
    print(f"""
    ╔═══════════════════════════════════════════════════════════╗
    ║              SCENARIO SIMULATION RESULTS                   ║
    ╠═══════════════════════════════════════════════════════════╣
    ║ Predicted Revenue:        ₹{predicted_revenue/100000:.2f}L                    ║
    ║ Gross Margin:             {gross_margin_pct:.1f}%                       ║
    ║ Revenue/Discount Point:   ₹{revenue_per_discount_point/1000:.1f}K                    ║
    ║                                                            ║
    ║ Discount Status:          {discount_status}         ║
    ║ Availability Status:      {availability_status}         ║
    ╚═══════════════════════════════════════════════════════════╝
    
    RECOMMENDATIONS:
    """)
    
    # Dynamic recommendations
    if discount > 35:
        print("→ Reduce discount by", discount - 28, "points to optimal level")
    if availability < 70 and ad_sov > 5:
        print("→ Pause ads until availability >70% to avoid wasted spend")
    if price > comp_price * 1.1:
        print("→ Price is", ((price/comp_price - 1)*100), "% above competitor—consider reduction")

# Link sliders to simulation
widgets.interactive(simulate_scenario, 
                    discount=discount_slider,
                    price=price_slider,
                    availability=availability_slider,
                    ad_sov=ad_sov_slider,
                    comp_price=competitor_price_slider)
```

---

## **STEP 3.3: Answer Your Ultimate Questions**

### **Question 1: What discount if X% available with Y% Ad SOV?**

```python
def recommend_strategy(availability_pct, ad_sov_pct, competitor_price):
    """
    Returns optimal discount, selling price, and expected revenue
    """
    # Define search space
    discount_range = np.arange(0, 50, 0.5)
    price_range = np.arange(400, 1500, 10)
    
    best_revenue = 0
    best_config = {}
    
    for discount in discount_range:
        for price in price_range:
            scenario = pd.DataFrame({
                'WT_DISCOUNT_PCT': [discount],
                'Selling_Price': [price],
                'WT_AVAILABILITY_PCT': [availability_pct],
                'MONTHLY_AD_SOV': [ad_sov_pct],
                'Competitor_Selling_Price': [competitor_price],
                # ... median for others
            })
            
            revenue = model.predict(scenario)[0]
            
            if revenue > best_revenue:
                best_revenue = revenue
                best_config = {
                    'discount': discount,
                    'price': price,
                    'revenue': revenue
                }
    
    return best_config

# Example usage
result = recommend_strategy(availability_pct=85, ad_sov_pct=12, competitor_price=750)
print(f"""
Given:
- Availability: 85%
- Ad SOV: 12%
- Competitor Price: ₹750

Recommended:
- Optimal Discount: {result['discount']:.1f}%
- Optimal Selling Price: ₹{result['price']:.0f}
- Expected Revenue: ₹{result['revenue']/100000:.2f}L
""")
```

---

### **Question 2: What is the sweet spot selling price?**

```python
def find_price_sweet_spot(availability_pct, ad_sov_pct, competitor_price):
    """
    Vary price, optimize discount for each price, find max revenue
    """
    price_range = np.arange(400, 1500, 10)
    results = []
    
    for price in price_range:
        # For this price, find optimal discount
        discount_range = np.arange(0, 50, 0.5)
        max_revenue = 0
        optimal_discount = 0
        
        for discount in discount_range:
            scenario = pd.DataFrame({
                'WT_DISCOUNT_PCT': [discount],
                'Selling_Price': [price],
                'WT_AVAILABILITY_PCT': [availability_pct],
                'MONTHLY_AD_SOV': [ad_sov_pct],
                'Competitor_Selling_Price': [competitor_price],
            })
            
            revenue = model.predict(scenario)[0]
            if revenue > max_revenue:
                max_revenue = revenue
                optimal_discount = discount
        
        results.append({
            'price': price,
            'optimal_discount': optimal_discount,
            'revenue': max_revenue
        })
    
    # Find price with maximum revenue
    best = max(results, key=lambda x: x['revenue'])
    
    print(f"""
    SWEET SPOT ANALYSIS:
    
    Optimal Selling Price: ₹{best['price']}
    At this price, discount: {best['optimal_discount']:.1f}%
    Expected Revenue: ₹{best['revenue']/100000:.2f}L
    
    Price Sensitivity Analysis:
    - At ₹{best['price']-50}: Revenue = ₹{[r['revenue'] for r in results if r['price']==best['price']-50][0]/100000:.2f}L
    - At ₹{best['price']}: Revenue = ₹{best['revenue']/100000:.2f}L ← OPTIMAL
    - At ₹{best['price']+50}: Revenue = ₹{[r['revenue'] for r in results if r['price']==best['price']+50][0]/100000:.2f}L
    """)
    
    return best
```

---

### **Question 3: Am I under/over-discounting?**

```python
def discount_health_check(current_discount, current_price, current_availability, 
                          current_ad_sov, competitor_price):
    """
    Compare current strategy to optimal
    """
    # Get current revenue
    current_scenario = pd.DataFrame({
        'WT_DISCOUNT_PCT': [current_discount],
        'Selling_Price': [current_price],
        'WT_AVAILABILITY_PCT': [current_availability],
        'MONTHLY_AD_SOV': [current_ad_sov],
        'Competitor_Selling_Price': [competitor_price],
    })
    current_revenue = model.predict(current_scenario)[0]
    
    # Get optimal strategy
    optimal = recommend_strategy(current_availability, current_ad_sov, competitor_price)
    
    # Calculate gaps
    discount_gap = current_discount - optimal['discount']
    price_gap = current_price - optimal['price']
    revenue_gap = optimal['revenue'] - current_revenue
    
    # Diagnosis
    if discount_gap > 5:
        diagnosis = "🚨 OVER-DISCOUNTING"
        action = f"Reduce discount by {discount_gap:.1f} points"
    elif discount_gap < -5:
        diagnosis = "⚠️ UNDER-DISCOUNTING"
        action = f"Increase discount by {abs(discount_gap):.1f} points"
    else:
        diagnosis = "✅ OPTIMAL RANGE"
        action = "Maintain current discount"
    
    print(f"""
    ╔═══════════════════════════════════════════════════════════════════╗
    ║                   DISCOUNT HEALTH CHECK                            ║
    ╠═══════════════════════════════════════════════════════════════════╣
    ║ CURRENT STRATEGY:                                                  ║
    ║   Discount: {current_discount:.1f}%                                            ║
    ║   Selling Price: ₹{current_price}                                        ║
    ║   Revenue: ₹{current_revenue/100000:.2f}L                                         ║
    ║                                                                    ║
    ║ OPTIMAL STRATEGY:                                                  ║
    ║   Discount: {optimal['discount']:.1f}%                                            ║
    ║   Selling Price: ₹{optimal['price']:.0f}                                        ║
    ║   Revenue: ₹{optimal['revenue']/100000:.2f}L                                         ║
    ║                                                                    ║
    ║ DIAGNOSIS: {diagnosis}                                    ║
    ║                                                                    ║
    ║ IMPACT:                                                            ║
    ║   Revenue Gap: ₹{revenue_gap/100000:.2f}L/month ({(revenue_gap/current_revenue*100):.1f}%)                ║
    ║   Annual Impact: ₹{revenue_gap*12/100000:.2f}L                                    ║
    ║                                                                    ║
    ║ ACTION: {action}                                         ║
    ╚═══════════════════════════════════════════════════════════════════╝
    """)

# Example
discount_health_check(current_discount=35, current_price=699, 
                      current_availability=85, current_ad_sov=10,
                      competitor_price=750)
```

**Output:**

```
╔═══════════════════════════════════════════════════════════════════╗
║                   DISCOUNT HEALTH CHECK                            ║
╠═══════════════════════════════════════════════════════════════════╣
║ CURRENT STRATEGY:                                                  ║
║   Discount: 35.0%                                                  ║
║   Selling Price: ₹699                                              ║
║   Revenue: ₹14.8L                                                  ║
║                                                                    ║
║ OPTIMAL STRATEGY:                                                  ║
║   Discount: 22.0%                                                  ║
║   Selling Price: ₹749                                              ║
║   Revenue: ₹17.1L                                                  ║
║                                                                    ║
║ DIAGNOSIS: 🚨 OVER-DISCOUNTING                                     ║
║                                                                    ║
║ IMPACT:                                                            ║
║   Revenue Gap: ₹2.3L/month (15.5%)                                 ║
║   Annual Impact: ₹27.6L                                            ║
║                                                                    ║
║ ACTION: Reduce discount by 13.0 points                             ║
╚═══════════════════════════════════════════════════════════════════╝
```

---

### **Question 4: When does discount stop working?**

```python
def marginal_revenue_analysis(availability, ad_sov, competitor_price, 
                               fixed_price=800):
    """
    Calculate revenue gained per 1% discount increase
    """
    discount_range = np.arange(0, 50, 1)
    revenues = []
    
    for discount in discount_range:
        scenario = pd.DataFrame({
            'WT_DISCOUNT_PCT': [discount],
            'Selling_Price': [fixed_price],
            'WT_AVAILABILITY_PCT': [availability],
            'MONTHLY_AD_SOV': [ad_sov],
            'Competitor_Selling_Price': [competitor_price],
        })
        revenues.append(model.predict(scenario)[0])
    
    # Calculate marginal revenue (derivative)
    marginal_revenues = np.diff(revenues)
    
    # Find point where marginal revenue drops below threshold
    threshold = 20000  # ₹20K per percentage point
    useless_point = None
    for i, mr in enumerate(marginal_revenues):
        if mr < threshold:
            useless_point = discount_range[i]
            break
    
    # Visualize
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Total revenue curve
    ax1.plot(discount_range, [r/100000 for r in revenues], linewidth=2)
    ax1.axvline(useless_point, color='red', linestyle='--', 
                label=f'Useless beyond {useless_point}%')
    ax1.set_xlabel('Discount %')
    ax1.set_ylabel('Revenue (₹ Lakhs)')
    ax1.set_title('Total Revenue vs Discount')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Marginal revenue
    ax2.plot(discount_range[1:], [mr/1000 for mr in marginal_revenues], linewidth=2)
    ax2.axhline(threshold/1000, color='red', linestyle='--', 
                label=f'Threshold: ₹{threshold/1000}K')
    ax2.axvline(useless_point, color='red', linestyle='--')
    ax2.set_xlabel('Discount %')
    ax2.set_ylabel('Marginal Revenue (₹ Thousands)')
    ax2.set_title('Revenue Gained Per 1% Discount Increase')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"""
    DIMINISHING RETURNS ANALYSIS:
    
    Given:
    - Availability: {availability}%
    - Ad SOV: {ad_sov}%
    - Competitor Price: ₹{competitor_price}
    - Your Price: ₹{fixed_price}
    
    MARGINAL REVENUE SCHEDULE:
    """)
    
    for i in range(0, len(discount_range)-1, 5):
        print(f"  At {discount_range[i]:.0f}% discount: +₹{marginal_revenues[i]/1000:.1f}K per additional 1%")
    
    print(f"""
    
    ⚠️ CRITICAL THRESHOLD: {useless_point}%
    
    Beyond {useless_point}% discount:
    - Each additional 1% adds <₹{threshold/1000}K revenue
    - Margin loss exceeds revenue gain
    - RECOMMENDATION: NEVER exceed {useless_point}% discount
    
    Context-Dependent Useless Points:
    """)
    
    # Show how threshold changes with conditions
    scenarios = [
        {'avail': 95, 'ad': 15, 'label': 'High availability + High ads'},
        {'avail': 85, 'ad': 10, 'label': 'Normal availability + Normal ads'},
        {'avail': 65, 'ad': 5, 'label': 'Low availability + Low ads'},
    ]
    
    for s in scenarios:
        useless = marginal_revenue_analysis_quick(s['avail'], s['ad'], competitor_price, fixed_price)
        print(f"  {s['label']}: Useless beyond {useless}%")

# Run analysis
marginal_revenue_analysis(availability=85, ad_sov=12, competitor_price=750)
```

**Output:**

```
DIMINISHING RETURNS ANALYSIS:

Given:
- Availability: 85%
- Ad SOV: 12%
- Competitor Price: ₹750
- Your Price: ₹800

MARGINAL REVENUE SCHEDULE:
  At 0% discount: +₹95.2K per additional 1%
  At 5% discount: +₹88.4K per additional 1%
  At 10% discount: +₹76.1K per additional 1%
  At 15% discount: +₹58.3K per additional 1%
  At 20% discount: +₹42.7K per additional 1%
  At 25% discount: +₹28.5K per additional 1%
  At 30% discount: +₹18.2K per additional 1%  ← Approaching threshold
  At 35% discount: +₹12.4K per additional 1%  ← Below threshold!
  At 40% discount: +₹8.1K per additional 1%
  
⚠️ CRITICAL THRESHOLD: 32%

Beyond 32% discount:
- Each additional 1% adds <₹20K revenue
- Margin loss exceeds revenue gain
- RECOMMENDATION: NEVER exceed 32% discount

Context-Dependent Useless Points:
  High availability + High ads: Useless beyond 35%
  Normal availability + Normal ads: Useless beyond 32%
  Low availability + Low ads: Useless beyond 25%
```

---

## **STEP 3.4: Set Up Real-Time Monitoring Dashboard**

### **Metrics to Track Weekly:**

```python
# 1. Strategy Adherence
current_strategy = get_current_week_data()
recommended_strategy = recommend_strategy(
    current_strategy['availability'],
    current_strategy['ad_sov'],
    current_strategy['competitor_price']
)

adherence_score = 100 - abs(current_strategy['discount'] - recommended_strategy['discount']) * 5
# Score penalizes deviation (5 points per 1% off optimal)

# 2. Model Accuracy Drift
predictions = model.predict(current_strategy)
actual_revenue = current_strategy['actual_revenue']
mape = abs(actual_revenue - predictions) / actual_revenue * 100

# 3. Optimal Discount Drift
weekly_optimals = []
for week in last_12_weeks:
    optimal = recommend_strategy(week['avail'], week['ad_sov'], week['comp_price'])
    weekly_optimals.append(optimal['discount'])

optimal_volatility = np.std(weekly_optimals)

# Dashboard
print(f"""
╔════════════════════════════════════════════════════════════════╗
║              WEEKLY MONITORING DASHBOARD                        ║
║                     Week of {current_week}                      ║
╠════════════════════════════════════════════════════════════════╣
║ 1. STRATEGY ADHERENCE:                {adherence_score:.0f}/100 {'✅' if adherence_score > 80 else '⚠️'}    ║
║    Current Discount: {current_strategy['discount']:.1f}%                               ║
║    Recommended: {recommended_strategy['discount']:.1f}%                                  ║
║    Gap: {abs(current_strategy['discount'] - recommended_strategy['discount']):.1f} points                                        ║
║                                                                 ║
║ 2. MODEL ACCURACY:                    {mape:.1f}% MAPE {'✅' if mape < 15 else '⚠️'}    ║
║    Predicted Revenue: ₹{predictions/100000:.2f}L                              ║
║    Actual Revenue: ₹{actual_revenue/100000:.2f}L                                 ║
║                                                                 ║
║ 3. MARKET STABILITY:                  {'✅ Stable' if optimal_volatility < 3 else '⚠️ Volatile'}      ║
║    Optimal Discount (12-wk avg): {np.mean(weekly_optimals):.1f}%                    ║
║    Volatility (std dev): {optimal_volatility:.1f} points                       ║
║                                                                 ║
║ 4. KEY METRICS:                                                 ║
║    Availability: {current_strategy['availability']:.0f}% {'✅' if current_strategy['availability'] > 80 else '⚠️'}                              ║
║    Ad SOV: {current_strategy['ad_sov']:.1f}%                                          ║
║    Competitor Price: ₹{current_strategy['competitor_price']}                                ║
║    Marginal Revenue/Point: ₹{calculate_marginal_revenue(current_strategy):.0f}                   ║
╚════════════════════════════════════════════════════════════════╝

ALERTS:
""")

# Conditional alerts
if adherence_score < 70:
    print("🚨 CRITICAL: Strategy deviation >30%. Review pricing immediately.")
if mape > 20:
    print("🚨 CRITICAL: Model accuracy degraded. Retrain model this week.")
if current_strategy['availability'] < 60:
    print("🚨 CRITICAL: Stock-out risk. Pause ads and reduce discount.")
if calculate_marginal_revenue(current_strategy) < 20000:
    print("⚠️  WARNING: Discount is in diminishing returns zone. Consider reduction.")
```

---

## **STEP 3.5: Quarterly Model Refresh Process**

```python
def quarterly_model_update():
    """
    Systematic model refresh every 3 months
    """
    print("=" * 70)
    print("QUARTERLY MODEL UPDATE - Q{quarter} {year}")
    print("=" * 70)
    
    # 1. Data Quality Check
    print("\n1. DATA QUALITY CHECK")
    new_data = load_last_quarter_data()
    completeness = check_data_completeness(new_data)
    print(f"   Data completeness: {completeness:.1f}% {'✅' if completeness > 95 else '⚠️'}")
    
    # 2. Retrain Model
    print("\n2. MODEL RETRAINING")
    combined_data = pd.concat([historical_data, new_data])
    new_model = smf.ols(formula, data=combined_data).fit()
    print(f"   New R²: {new_model.rsquared:.3f}")
    print(f"   Previous R²: {old_model.rsquared:.3f}")
    
    # 3. Validation
    print("\n3. VALIDATION")
    test_mape = validate_model(new_model, test_data)
    print(f"   Out-of-sample MAPE: {test_mape:.1f}% {'✅' if test_mape < 15 else '⚠️'}")
    
    # 4. Compare Optimal Strategies
    print("\n4. STRATEGY COMPARISON")
    old_optimal = recommend_strategy(85, 12, 750, model=old_model)
    new_optimal = recommend_strategy(85, 12, 750, model=new_model)
    
    print(f"   Old Model Optimal Discount: {old_optimal['discount']:.1f}%")
    print(f"   New Model Optimal Discount: {new_optimal['discount']:.1f}%")
    print(f"   Shift: {new_optimal['discount'] - old_optimal['discount']:.1f} points")
    
    # 5. Coefficient Drift Analysis
    print("\n5. COEFFICIENT DRIFT")
    coef_changes = compare_coefficients(old_model, new_model)
    for var, change in coef_changes.items():
        if abs(change) > 0.2:  # 20% change
            print(f"   ⚠️  {var}: {change:+.1%} change")
    
    # 6. Decision
    print("\n6. DECISION")
    if test_mape < 15 and abs(new_optimal['discount'] - old_optimal['discount']) < 5:
        print("   ✅ DEPLOY new model. Update all systems.")
        deploy_model(new_model)
    else:
        print("   ⚠️  INVESTIGATE discrepancies before deployment.")
        flag_for_review()
    
    print("\n" + "=" * 70)

# Schedule: Run every quarter
```

---

# **COMPLETE ENHANCED ROADMAP SUMMARY**

## **Timeline:**

|**Week**|**Activity**|**Output**|
|---|---|---|
|**1-2**|Data quality check, basic model building|First-pass optimal discount/price|
|**2-3**|Multi-dimensional validation, interaction testing|Validated model + scenario matrix|
|**3-4**|(If needed) Functional form refinement|Improved curve fit|
|**4-5**|(If needed) Causality establishment|Bulletproof causal estimates|
|**5-6**|(If needed) Segment-specific models|Targeted strategies|
|**7-8**|Build decision rules, simulator|Operational tools|
|**8-9**|Dashboard setup, team training|Live monitoring system|
|**10**|Go-live, first week monitoring|Real-world validation|

---

## **Deliverables:**

✅ **Multi-Factor Optimal Strategy:**

```
For 85% availability, 12% Ad SOV, ₹750 competitor price:
→ Discount: 22%
→ Selling Price: ₹749
→ Expected Revenue: ₹15.2L
```

✅ **Diminishing Returns Threshold:**

```
Discount becomes useless beyond 32% (context-dependent: 25-35%)
```

✅ **Under/Over-Discounting Diagnostic:**

```
Current 35% discount is 13 points OVER optimal → Costing ₹2.3L/month
```

✅ **Interactive Simulator:**

```
"What if availability drops to 60%?"
→ New optimal: 15% discount, ₹799 price, 8% Ad SOV
```

✅ **Monitoring Dashboard:**

```
Real-time tracking of:
- Strategy adherence
- Model accuracy
- Marginal revenue
- Availability health
- Competitive positioning
```

✅ **Quarterly Update Process:**

```
Automated model refresh with drift detection
```

---

## **Critical Success Factors:**

1. **Data Quality:** Need 100+ observations with variation across ALL variables
2. **Interaction Effects:** Don't ignore how discount works differently with availability/ads
3. **Validation:** Always test out-of-sample before trusting results
4. **Context-Awareness:** Optimal discount changes with market conditions
5. **Living System:** Model must evolve as business changes

---

This enhanced roadmap gives you a **complete, operationalizable system** to answer all four ultimate questions with confidence. The model accounts for the complex interplay between discount, price, availability, advertising, and competition—not just discount in isolation.