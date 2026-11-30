# Nutrify: Nutrient Uncertainty & Variance Modeling

## 1. Objective and Honest Policy

Nutrify does not present food recognition, portion size, or calorie estimation as exact numbers.
In real-world dietary analysis, every estimate carries multiple independent sources of variance:
1. **Compositional database variance ($\sigma_{\text{db}}$)**: Natural agricultural and culinary variations across soil, season, brands, and cooking oils.
2. **Portion estimation variance ($\sigma_{\text{portion}}$)**: 2D-to-3D projection ambiguity, food depth/occlusion, and density heuristics.
3. **Food identification ambiguity ($\sigma_{\text{id}}$)**: Vision-language recognition confidence and dish confusion.

To reflect reality honestly, Nutrify models and propagates these uncertainties deterministically.

---

## 2. Mathematical Formulation

### Single Food Item Variance

For an individual recognized food item $i$ with calculated nutrient amount $V_i$:

$$V_i = V_{\text{base}, 100\text{g}} \times \frac{\text{weight}_{\text{grams}}}{100.0}$$

The three variance components are computed as follows:

1. **Database variance ($\sigma_{\text{db}}$)**:
   Retrieved directly from the food composition record (`record.uncertainty_pct`, typically $0.08$ to $0.15$).

2. **Portion range variance ($\sigma_{\text{portion}}$)**:
   If a calibrated portion range $[g_{\min}, g_{\max}]$ is provided:
   $$\sigma_{\text{portion}} = \frac{g_{\max} - g_{\min}}{2 \times \text{weight}_{\text{grams}}}$$
   If no range is available, a wide default planning assumption is used:
   $$\sigma_{\text{portion}} = 0.35 \quad (\pm 35\%, \text{default assumption, not measured})$$

3. **Identification confidence variance ($\sigma_{\text{id}}$)**:
   Derived from the vision-language model identification confidence $c \in [0.0, 1.0]$:
   $$\sigma_{\text{id}} = 1.0 - c$$
   *(When the model is $100\%$ confident, $\sigma_{\text{id}} = 0.0$. When confidence drops to $0.70$, $\sigma_{\text{id}} = 0.30$, expanding the uncertainty interval).* If confidence is unavailable, $\sigma_{\text{id}} = 0.35$.

### Combined Relative Variance (Item Level)

Assuming orthogonal variance dimensions, the relative standard deviation $\sigma_{\text{rel}, i}$ combines in quadrature:

$$\sigma_{\text{rel}, i} = \sqrt{\sigma_{\text{db}, i}^2 + \sigma_{\text{portion}, i}^2 + \sigma_{\text{id}, i}^2}$$

The absolute interval half-width is:
$$\Delta V_i = V_i \times \sigma_{\text{rel}, i}$$

The nutrient confidence bounds are:
$$[V_{i, \min}, V_{i, \max}] = [\max(0, V_i - \Delta V_i), V_i + \Delta V_i]$$

---

### Meal-Level Uncertainty Propagation

When combining $N$ independent dishes into a complete meal, errors do not linearly add up (which would excessively overestimate variance); instead, independent component errors propagate by **root-sum-squares (quadrature)**:

$$\Delta V_{\text{meal}} = \sqrt{\sum_{i=1}^{N} (\Delta V_i)^2}$$

The aggregate meal nutrient interval is:
$$[V_{\text{meal}, \min}, V_{\text{meal}, \max}] = \left[\max\left(0, \sum_{i=1}^N V_i - \Delta V_{\text{meal}}\right), \sum_{i=1}^N V_i + \Delta V_{\text{meal}}\right]$$

---

## 3. Hand-Computed Verification Example

Consider a two-dish meal consisting of **Phulka / Roti** and **Dal Tadka**:

### Dish 1: Phulka / Whole Wheat Roti
- Base IFCT 2017: $264.0\text{ kcal} / 100\text{g}$, $\sigma_{\text{db}} = 0.08$
- Portion weight: $100.0\text{g} \implies C_1 = 264.0\text{ kcal}$
- Portion range: $[65.0\text{g}, 135.0\text{g}]$
  $$\sigma_{\text{portion}} = \frac{135.0 - 65.0}{2 \times 100.0} = \frac{70.0}{200.0} = 0.35$$
- Identification confidence: $c = 0.90 \implies \sigma_{\text{id}} = 1.0 - 0.90 = 0.10$
- Combined relative uncertainty:
  $$\sigma_{\text{rel}, 1} = \sqrt{0.08^2 + 0.35^2 + 0.10^2} = \sqrt{0.0064 + 0.1225 + 0.0100} = \sqrt{0.1389} \approx 0.3726929$$
- Calorie uncertainty half-width:
  $$\Delta C_1 = 264.0 \times 0.3726929 = 98.3909\text{ kcal}$$
- Calorie bounds:
  $$C_{1, \min} = 264.0 - 98.39 = 165.6\text{ kcal}, \quad C_{1, \max} = 264.0 + 98.39 = 362.4\text{ kcal}$$

### Dish 2: Dal Tadka
- Base IFCT 2017: $118.0\text{ kcal} / 100\text{g}$, $\sigma_{\text{db}} = 0.10$
- Portion weight: $200.0\text{g} \implies C_2 = 118.0 \times 2.0 = 236.0\text{ kcal}$
- Portion range: $[130.0\text{g}, 270.0\text{g}]$
  $$\sigma_{\text{portion}} = \frac{270.0 - 130.0}{2 \times 200.0} = \frac{140.0}{400.0} = 0.35$$
- Identification confidence: $c = 0.80 \implies \sigma_{\text{id}} = 1.0 - 0.80 = 0.20$
- Combined relative uncertainty:
  $$\sigma_{\text{rel}, 2} = \sqrt{0.10^2 + 0.35^2 + 0.20^2} = \sqrt{0.0100 + 0.1225 + 0.0400} = \sqrt{0.1725} \approx 0.4153312$$
- Calorie uncertainty half-width:
  $$\Delta C_2 = 236.0 \times 0.4153312 = 98.0182\text{ kcal}$$
- Calorie bounds:
  $$C_{2, \min} = 236.0 - 98.02 = 138.0\text{ kcal}, \quad C_{2, \max} = 236.0 + 98.02 = 334.0\text{ kcal}$$

### Meal Total
- Total Point Estimate:
  $$C_{\text{total}} = 264.0 + 236.0 = 500.0\text{ kcal}$$
- Meal Calorie Uncertainty (Quadrature):
  $$\Delta C_{\text{meal}} = \sqrt{(\Delta C_1)^2 + (\Delta C_2)^2} = \sqrt{98.3909^2 + 98.0182^2} = \sqrt{9680.77 + 9607.57} = \sqrt{19288.34} \approx 138.8825\text{ kcal}$$
- Meal Calorie Bounds:
  $$C_{\text{meal}, \min} = 500.0 - 138.88 \approx 361.1\text{ kcal}$$
  $$C_{\text{meal}, \max} = 500.0 + 138.88 \approx 638.9\text{ kcal}$$

This exact calculation is verified in `tests/test_uncertainty.py`.
