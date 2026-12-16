# Experimental Results: LLM-Guided Symbolic Regression for Newton's Universal Law of Gravitation

## Experiment Information

| Property | Value |
|---|---|
| **Run ID** | `20261214T182528_196065Z` |
| **Model** | Ollama `qwen2.5-coder:7b` |
| **Experiment** | Four LLM-SR conditions |
| **Seeds per condition** | 5 (`0–4`) |
| **Rounds per seed** | 40 |
| **Total rounds** | 800 |
| **Equations tried per condition** | 160 |
| **Overall wall-clock duration** | 2 h 13 min 42 s |
| **Execution failures** | 0 |
| **Execution status** | All four conditions completed |

---

# 1. Understanding the Experiment

## 1.1 What is Symbolic Regression?

Symbolic regression is a machine learning approach that attempts to discover a mathematical equation directly from data.

Unlike ordinary regression, which usually estimates the parameters of a predefined equation, symbolic regression searches for the mathematical structure itself.

For example, given observations of gravitational force, mass and distance, the objective is to discover a relationship resembling:

$$
F = \frac{Gm_1m_2}{r^2}
$$

In this experiment, a Large Language Model (LLM) generates candidate mathematical expressions. These expressions are then evaluated and optimized to determine whether they represent the underlying physical relationship.

The objective is not simply to predict accurate values. It is also to recover an interpretable mathematical equation.

## 1.2 What are the Four Experimental Conditions?

The experiment compares four prompting conditions:

| Condition | Description | What it investigates |
|---|---|---|
| **Primary** | Standard Newton symbolic-regression condition. | Whether the LLM-SR system can recover Newton's gravitational relationship under the standard setup. |
| **DataBlind** | Data-blind prompting condition. | Whether the system can recover the relationship with reduced access to dataset information. |
| **Generic** | Generic prompting condition. | Whether general-purpose prompting can discover the relationship without the same Newton-specific guidance. |
| **Counterfactual** | Inverse-cube counterfactual condition. | Whether the system can discover a deliberately modified distance exponent of -3 instead of -2. |

## 1.3 What are Seeds and Search Rounds?

Each condition uses five independent random seeds:

$$
\text{Seeds} = \{0,1,2,3,4\}
$$

A **seed** controls the random initialization of an experiment. Using multiple seeds helps determine whether the results are consistent or whether they depend heavily on a particular random initialization.

Each seed performs 40 search rounds.

A search round is one iteration of the LLM-SR process in which candidate mathematical expressions are generated and evaluated.

The total number of rounds is:

$$
4 \times 5 \times 40 = 800
$$

Each condition therefore performs:

$$
5 \times 40 = 200 \text{ rounds}
$$

The experiment completed all 800 rounds without execution failures.

> **Important:** Successful execution means that the experiment ran to completion. It does not automatically mean that the correct equation was recovered.

---

# 2. Understanding the Target Equations

## 2.1 Newton's Universal Law of Gravitation

The primary experiment attempts to recover Newton's inverse-square law:

$$
\boxed{F = \frac{Gm_1m_2}{r^2}}
$$

The variables represent:

| Symbol | Meaning | Unit |
|---|---|---|
| \(F\) | Gravitational force | Newtons (N) |
| \(G\) | Universal gravitational constant | N m² kg⁻² |
| \(m_1\) | Mass of the first body | kg |
| \(m_2\) | Mass of the second body | kg |
| \(r\) | Distance between the centres of the two bodies | m |

The equation describes how the gravitational force depends on the masses of two objects and the distance separating them.

The important relationship is:

- Increasing either mass increases the gravitational force.
- Increasing the distance decreases the gravitational force.
- The distance has a squared inverse relationship with the force.

The expected exponents are therefore:

$$
F \propto m_1^1m_2^1r^{-2}
$$

The symbolic regression system should discover these exponents.

## 2.2 Counterfactual Equation

The counterfactual experiment changes the distance exponent from -2 to -3:

$$
\boxed{F_{\mathrm{cf}} = \frac{Gm_1m_2}{r^3}}
$$

This is not the standard Newtonian gravitational law. It is an intentionally modified relationship used to test whether the system can recover a different mathematical structure.

The expected relationship is:

$$
F_{\mathrm{cf}} \propto m_1^1m_2^1r^{-3}
$$

If the system successfully recovers this equation, it demonstrates that it can identify the modified exponent rather than simply reproducing the standard inverse-square relationship.

---

# 3. Understanding Dataset Normalization

The experiment uses the prepared dataset:

`data/newton/newton_log.csv`

The original physical quantities have different numerical scales. Logarithmic transformations and normalization are used to make the regression problem more manageable.

## 3.1 Normalized Variables

The dataset uses the following transformations:

**First mass:**

$$
x_1 = \log_{10}\left(\frac{m_1}{10^{27}}\right)
$$

**Second mass:**

$$
x_2 = \log_{10}\left(\frac{m_2}{10^{23}}\right)
$$

**Distance:**

$$
x_3 = \log_{10}\left(\frac{r}{10^9}\right)
$$

**Gravitational force:**

$$
y = \log_{10}\left(\frac{F}{10^{22}}\right)
$$

Here, \(\log_{10}\) means the logarithm to base 10.

The normalized variables are used by the symbolic regression system instead of directly using the original physical measurements.

## 3.2 Why Use Logarithms?

The original Newton equation contains multiplication, division and powers:

$$
F = \frac{Gm_1m_2}{r^2}
$$

Taking the base-10 logarithm transforms multiplication into addition and powers into coefficients.

The resulting relationship is linear in the logarithmic variables:

$$
y = b + k_1x_1+k_2x_2+k_3x_3
$$

This makes it easier to evaluate the recovered exponents and intercept.

## 3.3 What are the \(k\) Coefficients?

The coefficients \(k_1\), \(k_2\) and \(k_3\) represent the exponents of the original physical variables.

The general normalized equation is:

$$
\boxed{y = b+k_1x_1+k_2x_2+k_3x_3}
$$

| Coefficient | Represents | Expected Newton value | Expected counterfactual value |
|---|---|---:|---:|
| \(k_1\) | Exponent of the first mass \(m_1\) | 1 | 1 |
| \(k_2\) | Exponent of the second mass \(m_2\) | 1 | 1 |
| \(k_3\) | Exponent of the distance \(r\) | -2 | -3 |
| \(b\) | Logarithmic intercept containing the gravitational constant and normalization factors | -0.1755942763 | -9.1755942763 |

For example, if the recovered coefficients are:

$$
k_1=1,\quad k_2=1,\quad k_3=-2
$$

the system has recovered the correct mass and distance exponents for Newton's law.

If the distance coefficient is instead:

$$
k_3=-3
$$

the recovered relationship corresponds to the counterfactual inverse-cube equation.

**Why are the \(k\) values important?**

They tell us whether the model discovered the correct mathematical relationship, rather than merely producing predictions that are numerically close to the observed values.

## 3.4 Understanding the Intercept \(b\)

The intercept \(b\) is the constant term in the normalized logarithmic equation.

For the primary Newton equation:

$$
b_{\mathrm{Newton}}=\log_{10}(G)+10
$$

Using:

$$
G=6.67430\times10^{-11}
$$

gives:

$$
\boxed{b_{\mathrm{Newton}}\approx-0.1755942763}
$$

For the counterfactual equation:

$$
b_{\mathrm{cf}}=\log_{10}(G)+1
$$

Therefore:

$$
\boxed{b_{\mathrm{cf}}\approx-9.1755942763}
$$

The intercept is important because it accounts for the gravitational constant and the scaling factors introduced by dataset normalization.

A model may recover the correct exponents but still estimate an inaccurate intercept. Therefore, the exponents and intercept must both be evaluated.

---

# 4. Original Experiment Summary Metrics

The following values are recorded in the original condition summary CSV files.

## 4.1 Aggregate Comparison

| Metric | Primary | DataBlind | Generic | Counterfactual |
|---|---:|---:|---:|---:|
| **Original strict recovery rate** | 0.60 | 0.60 | 1.00 | 0.00* |
| **NMSE** | 8.4208e-06 | 8.2463e-06 | 6.7197e-06 | 1.0682e-13 |
| **R²** | 0.99999158 | 0.99999175 | 0.99999328 | 0.999999999999893 |
| **Extrapolation NMSE** | 1.0043e-05 | 1.3605e-05 | 8.6909e-06 | 1.4785e-14 |
| **Complexity** | 12 | 7 | 11 | 21 |
| **Original constant error (%)** | 0.4332 | 0.6226 | 0.2010 | 1293.0769* |
| **NMSE standard deviation** | 9.8207e-07 | 5.4842e10 | 2.1642e-14 | 1.2374e-10 |
| **Distinct equations** | 3 | 5 | 2 | 4 |
| **Runtime (seconds)** | 406.99 | 421.66 | 334.24 | 456.64 |
| **Equations tried** | 160 | 160 | 160 | 160 |

\* The original counterfactual strict recovery and constant-error fields were calculated using the incorrect intercept. They are not valid corrected counterfactual recovery metrics.

## 4.2 What Does Each Evaluation Metric Mean?

### NMSE — Normalized Mean Squared Error

**Purpose:** Measures how accurately the predicted values match the actual values.

NMSE stands for Normalized Mean Squared Error.

The general idea is to calculate the squared differences between predicted and actual values, average those differences, and normalize the result.

A common definition is:

$$
\mathrm{NMSE} =
\frac{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\frac{1}{n}\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

Where:

- \(n\) = Number of observations.
- \(y_i\) = Actual value.
- \(\hat{y}_i\) = Predicted value.
- \(\bar{y}\) = Mean of the actual values.

**How to interpret it:**

| NMSE value | Interpretation |
|---|---|
| 0 | Perfect predictions |
| Close to 0 | Very small prediction errors |
| Around 1 | Error comparable to predicting the mean |
| Greater than 1 | Worse than the mean-prediction baseline |

A lower NMSE indicates better numerical prediction performance.

For example:

- Generic NMSE: `6.7197e-06`
- Primary NMSE: `8.4208e-06`

Generic has a lower NMSE, meaning it achieved a better numerical fit according to this metric.

> The exact normalization convention should be checked against the project's evaluation implementation in `src/evaluate.py`.

### R² — Coefficient of Determination

**Purpose:** Measures how well the model explains the variation in the observed data.

R² is called the coefficient of determination.

It compares the prediction errors against the variation in the actual observations.

A common definition is:

$$
R^2 =
1-
\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

**How to interpret it:**

| R² value | Interpretation |
|---|---|
| 1.0 | Perfect fit |
| Close to 1.0 | Very strong fit |
| 0 | No improvement over predicting the mean |
| Below 0 | Worse than predicting the mean |

For example:

$$
R^2_{\mathrm{Generic}}=0.99999328
$$

This indicates that the Generic condition achieved an extremely strong numerical fit.

However, a high R² does not necessarily mean the correct mathematical equation was discovered.

### Extrapolation NMSE

**Purpose:** Measures how well the recovered equation predicts observations outside the training region.

Ordinary prediction metrics evaluate performance on data used in the normal evaluation process.

Extrapolation evaluates whether the discovered relationship continues to work beyond the region used for fitting.

A low extrapolation NMSE indicates that the equation generalizes well to the evaluated extrapolation region.

This is particularly important for scientific symbolic regression because a physically meaningful equation should ideally describe more than just the observed training points.

### Complexity

**Purpose:** Measures how complicated the recovered mathematical expression is.

Symbolic regression should ideally discover an equation that is both accurate and interpretable.

For example:

$$
y=x_1+x_2-2x_3
$$

is simpler than an expression containing many unnecessary operations and nested functions.

The complexity metric estimates the structural complexity of a candidate expression according to the project's implementation.

| Complexity | General interpretation |
|---|---|
| Lower | Simpler mathematical expression |
| Higher | More structurally complicated expression |

A lower complexity is generally desirable when two expressions achieve similar predictive accuracy.

However, the lowest-complexity equation is not automatically the correct equation.

### Constant Error (%)

**Purpose:** Measures the percentage difference between the estimated physical constant and its reference value.

In this experiment, the relevant physical constant is the universal gravitational constant \(G\).

The percentage error is calculated as:

$$
\text{Constant Error (\%)} =
\left|
\frac{G_{\mathrm{estimated}}-G_{\mathrm{reference}}}
{G_{\mathrm{reference}}}
\right|\times100
$$

Where:

- \(G_{\mathrm{estimated}}\) = Gravitational constant estimated from the recovered equation.
- \(G_{\mathrm{reference}}\) = Accepted reference value used by the experiment.

A lower percentage error indicates that the recovered equation estimates the physical constant more accurately.

For example, an error of `0.03%` means the estimated gravitational constant differs from the reference value by approximately 0.03%.

### NMSE Standard Deviation

**Purpose:** Measures how much the NMSE varies across the five independent seeds.

The mean NMSE describes average numerical performance, while the standard deviation describes how consistent that performance is.

A low standard deviation indicates that the model achieved similar numerical errors across different seeds.

A high standard deviation indicates that performance varied considerably.

This is useful because a model might perform very well in four seeds but fail badly in one seed.

### Distinct Equations

**Purpose:** Counts the number of different mathematical expressions produced across the experiment's seeds or selected results, according to the recorded summary.

For example:

- 2 distinct equations means fewer unique expressions were recorded.
- 5 distinct equations means more variation was observed.

This provides information about the diversity and consistency of the generated expressions.

A low number of distinct equations does not automatically mean better performance. The equations must also be evaluated for correctness.

### Runtime

**Purpose:** Measures how long the experiment or condition took according to the runner's recorded timing.

Runtime helps compare computational efficiency between prompting conditions.

A shorter runtime means the condition completed its recorded work faster.

However, runtime should be considered alongside equation recovery and numerical accuracy. A faster condition is not necessarily a better scientific result.

### Equations Tried

**Purpose:** Counts the number of candidate equations evaluated during a condition.

Each condition tried 160 equations.

This provides an indication of the search effort used to discover a mathematical relationship.

---

# 5. Original Strict Recovery vs Post-Hoc Numerical Recovery

These are two different evaluation approaches and should not be treated as interchangeable.

## 5.1 Original Strict Symbolic Recovery

The original strict recovery metric checks whether the candidate equation satisfies the project's predefined symbolic recovery criteria.

It evaluates whether the discovered mathematical expression matches the expected relationship.

For the primary Newton condition, the expected exponents are:

$$
(k_1,k_2,k_3)=(1,1,-2)
$$

For the counterfactual condition:

$$
(k_1,k_2,k_3)=(1,1,-3)
$$

A strict recovery is counted only when the original evaluation procedure accepts the candidate under its recovery rules.

The original recovery rate is:

$$
\text{Recovery Rate} =
\frac{\text{Number of successful recoveries}}
{\text{Total number of seeds}}
$$

For example:

$$
\frac{3}{5}=0.60=60\%
$$

This means the target equation was recovered in three out of five seeds.

## 5.2 Post-Hoc Numerical Recovery

After the original experiment, `scripts/analyse_recovered.py` was run on the archived result CSV files.

The script:

1. Loads the saved candidate programs.
2. Refits their numerical parameters.
3. Fits an affine model to the resulting predictions.
4. Checks the effective coefficients against the expected physical relationship.

This analysis investigates whether the saved programs behave like the target equation after numerical parameter fitting.

It is a diagnostic analysis and does not replace the original strict symbolic recovery metric.

## 5.3 Why Are the Two Recovery Rates Different?

A candidate program can fail the original strict recovery test but still behave like the target equation after its numerical parameters are refitted.

This can happen because:

- The original candidate has imperfect numerical parameters.
- Parameter optimization improves the fitted coefficients.
- The resulting predictions may closely follow the target equation.
- The post-hoc analysis evaluates the effective fitted relationship rather than simply reusing the original strict recovery result.

Therefore, both metrics provide different information about the experiment.

---

# 6. Post-Hoc Numerical Recovery Results

## 6.1 Post-Hoc Recovery Rates

| Condition | Original strict recovery | Post-hoc numerical recovery | Mean estimated-\(G\) error | Median estimated-\(G\) error |
|---|---:|---:|---:|---:|
| **Primary** | 3/5 (60%) | **5/5 (100%)** | 0.66% | 0.82% |
| **DataBlind** | 3/5 (60%) | **4/5 (80%)** | 20.51% | 0.80% |
| **Generic** | 5/5 (100%) | **5/5 (100%)** | 0.03% | 0.03% |
| **Counterfactual** | 0/5* | **5/5 (100%)** | 0.00% | 0.00% |

\* The original counterfactual strict recovery result is invalid because it used the incorrect intercept reference. The post-hoc result uses the corrected reference.

The DataBlind mean estimated-\(G\) error is strongly affected by seed 4, which failed recovery and had an estimated constant far from the reference.

Its median error better represents the four successful seeds.

Counterfactual errors are nonzero at higher precision but round to `0.00%` when displayed to two decimal places.

## 6.2 Primary: Post-Hoc Fitted Coefficients

Expected coefficients:

$$
(k_1,k_2,k_3)=(1,1,-2)
$$

$$
b=-0.1755942763
$$

| Seed | \(k_1\) | \(k_2\) | \(k_3\) | \(b\) | Residual fraction | Recovered |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.999501 | 0.999520 | -1.999413 | -0.173038 | 4.90e-04 | Yes |
| 1 | 1.000000 | 1.000000 | -2.000000 | -0.171537 | 1.05e-15 | Yes |
| 2 | 0.996771 | 0.998998 | -1.994585 | -0.175450 | 1.17e-15 | Yes |
| 3 | 1.000000 | 1.000000 | -2.000000 | -0.171537 | 1.05e-15 | Yes |
| 4 | 0.999867 | 1.000009 | -1.998761 | -0.172063 | 4.32e-04 | Yes |

**Post-hoc numerical recovery:** 5/5 (100%)

**Mean estimated-\(G\) error:** 0.66%

All five saved programs passed the post-hoc numerical recovery test after parameter refitting.

## 6.3 DataBlind: Post-Hoc Fitted Coefficients

Expected coefficients:

$$
(k_1,k_2,k_3)=(1,1,-2)
$$

$$
b=-0.1755942763
$$

| Seed | \(k_1\) | \(k_2\) | \(k_3\) | \(b\) | Residual fraction | Recovered |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 1.000000 | 1.000000 | -2.000000 | -0.171537 | 6.53e-16 | Yes |
| 1 | 0.998567 | 0.998857 | -1.997439 | -0.175512 | 1.72e-04 | Yes |
| 2 | 1.000000 | 1.000000 | -1.998860 | -0.172120 | 1.05e-15 | Yes |
| 3 | 1.000000 | 1.000000 | -1.998860 | -0.172120 | 6.28e-16 | Yes |
| 4 | 0.500000 | 0.500000 | -1.000000 | -5.087797 | 2.65e-15 | No |

**Post-hoc numerical recovery:** 4/5 (80%)

Seed 4 has a large numerical fitting error and does not recover the expected law.

This seed also contributes substantially to the high mean estimated-\(G\) error and the instability observed in the aggregate metrics.

## 6.4 Generic: Post-Hoc Fitted Coefficients

Expected coefficients:

$$
(k_1,k_2,k_3)=(1,1,-2)
$$

$$
b=-0.1755942763
$$

| Seed | \(k_1\) | \(k_2\) | \(k_3\) | \(b\) | Residual fraction | Recovered |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.996771 | 0.998998 | -1.994585 | -0.175450 | 7.70e-16 | Yes |
| 1 | 0.996771 | 0.998998 | -1.994585 | -0.175450 | 7.70e-16 | Yes |
| 2 | 0.996771 | 0.998998 | -1.994585 | -0.175450 | 7.70e-16 | Yes |
| 3 | 0.996771 | 0.998998 | -1.994585 | -0.175450 | 9.29e-16 | Yes |
| 4 | 0.996771 | 0.998998 | -1.994585 | -0.175450 | 7.70e-16 | Yes |

**Post-hoc numerical recovery:** 5/5 (100%)

**Mean and median estimated-\(G\) error:** approximately 0.03%

The fitted coefficients are highly consistent across all five seeds.

## 6.5 Counterfactual: Post-Hoc Fitted Coefficients

Expected coefficients:

$$
(k_1,k_2,k_3)=(1,1,-3)
$$

$$
b=-9.1755942763
$$

| Seed | \(k_1\) | \(k_2\) | \(k_3\) | \(b\) | Residual fraction | Recovered |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 1.000000 | 1.000000 | -3.000000 | -9.175594 | 1.81e-15 | Yes |
| 1 | 1.000000 | 1.000000 | -3.000000 | -9.175594 | 1.02e-15 | Yes |
| 2 | 1.000000 | 1.000000 | -3.000000 | -9.175594 | 3.30e-15 | Yes |
| 3 | 1.000000 | 1.000000 | -3.000000 | -9.175594 | 3.07e-15 | Yes |
| 4 | 0.999991 | 0.999997 | -2.999988 | -9.175604 | 8.96e-06 | Yes |

**Post-hoc numerical recovery:** 5/5 (100%)

All five seeds recovered the inverse-cube exponents and corrected intercept within the analysis tolerance.

The estimated gravitational constant errors range from approximately `0.000018%` to `0.002276%`.

---

# 7. Runtime and Search Effort

| Condition | Runtime (seconds) | Runtime (minutes) | Equations tried |
|---|---:|---:|---:|
| Primary | 406.99 | 6.78 | 160 |
| DataBlind | 421.66 | 7.03 | 160 |
| Generic | 334.24 | 5.57 | 160 |
| Counterfactual | 456.64 | 7.61 | 160 |
| **Total** | **1619.53** | **26.99** | **640** |

The experiment runner reported an overall wall-clock duration of **2 hours, 13 minutes and 42 seconds**.

The per-condition runtime metric is retained as recorded in the summary CSV files. It may use a different timing definition from the total wall-clock duration.

---

# 8. Main Findings

1. **Generic was the strongest and most consistent primary-Newton condition.** It achieved 5/5 original strict recoveries and 5/5 post-hoc numerical recoveries, with approximately 0.03% mean estimated-\(G\) error.

2. **Primary achieved 3/5 original strict recoveries.** However, all five saved programs passed the post-hoc numerical recovery test after parameter refitting.

3. **DataBlind achieved 3/5 original strict recoveries and 4/5 post-hoc numerical recoveries.** Seed 4 was a clear failure and contributed substantially to the large mean constant error and NMSE variability.

4. **Counterfactual achieved 5/5 post-hoc numerical recoveries** of the inverse-cube law after correcting the expected intercept. The original 0/5 recovery summary was caused by an incorrect normalization reference.

5. **The counterfactual results are particularly strong.** All five fitted exponent sets are approximately \((1,1,-3)\), with estimated gravitational constants extremely close to the reference value.

6. **Numerical fit quality, post-hoc effective-equation recovery and strict symbolic recovery are distinct evaluation criteria.** They should not be conflated when interpreting or reporting results.

7. **The experiment completed all 800 rounds without execution failures.**

---

# 9. Scope and Limitations

This experiment covers the four LLM-SR prompting conditions described in this report. It does not, by itself, establish completion of every broader project evaluation item.

The following evaluations are not established by this experiment:

| Evaluation item | Status |
|---|---|
| gplearn Newton control comparison | Not included |
| Kepler leave-one-out evaluation | Not included |
| Predefined Hubble recovery criterion | Not included |
| Complete cross-method comparison using identical splits and seeds | Not established |
| Noise-robustness experiments | Not included |
| Units-consistency check | Not included |
| Acc₀.₁ metric | Not established unless separately computed and documented |

## 9.1 Post-Hoc Analysis Limitations

The post-hoc numerical recovery analysis:

- Uses numerical parameter fitting.
- Fits an affine model to program predictions.
- Evaluates the resulting effective coefficients against the expected equation.
- Acts as a diagnostic analysis of the saved programs, rather than a replacement for the original symbolic-recovery criterion.

The post-hoc analysis script also fits parameters using the loaded dataset arrays. The precise optimizer and acceptance thresholds are defined in:

`scripts/analyse_recovered.py`

Results from evaluations outside this experiment should be reported separately rather than inferred from the current run.

---

# 10. Reproducibility and Output Files

## 10.1 Archived Experiment Run

The complete experiment archive is located at:

```text
results/llmsr/newton/runs/20261214T182528_196065Z/
```

## 10.2 Original Condition Result Files

| Condition | Original result file |
|---|---|
| Primary | `primary/llmsr_newton.csv` |
| DataBlind | `datablind/llmsr_newton_datablind.csv` |
| Generic | `generic/llmsr_newton_generic.csv` |
| Counterfactual | `counterfactual/llmsr_newton_counterfactual.csv` |

## 10.3 Post-Hoc Analysis Output Files

| Condition | Analysed result file |
|---|---|
| Primary | `primary/llmsr_newton_analysed.csv` |
| DataBlind | `datablind/llmsr_newton_datablind_analysed.csv` |
| Generic | `generic/llmsr_newton_generic_analysed.csv` |
| Counterfactual | `counterfactual/llmsr_newton_counterfactual_analysed.csv` |

The post-hoc analysis script was configured to read the exact archived run. It generated separate `_analysed.csv` files without overwriting the original experiment result CSVs.

## 10.4 Additional Archive Files

The run archive also contains:

```text
config.json
run_report.json
```

These files preserve the experiment configuration and run-level information.

---

# 11. Reporting Notes

For accurate reporting and reproducibility:

- Present original strict recovery rates separately from post-hoc numerical recovery rates.
- Do not treat the post-hoc numerical recovery test as a replacement for strict symbolic recovery.
- Explicitly document the counterfactual intercept correction.
- Do not report the original counterfactual 0/5 recovery value as the corrected result.
- Preserve the original experiment CSV files and the separate post-hoc analysis outputs.
- Report evaluations not included in this run separately.

---

# 12. Conclusion

The experiment successfully evaluated four LLM-guided symbolic regression prompting conditions using the Ollama `qwen2.5-coder:7b` model.

The Generic condition achieved the strongest primary Newton recovery performance, with 5/5 original strict recoveries and 5/5 post-hoc numerical recoveries. The Primary condition achieved 3/5 original strict recoveries, while all five saved programs passed the post-hoc numerical recovery test. DataBlind achieved 3/5 original strict recoveries and 4/5 post-hoc recoveries, with one significant seed-level failure.

The counterfactual condition recovered the inverse-cube relationship in all five seeds under the post-hoc numerical analysis after correcting the expected intercept.

Overall, these results show that prompting conditions can influence symbolic regression performance. They also demonstrate why numerical fit quality, strict symbolic recovery and post-hoc numerical recovery must be evaluated and reported as separate criteria.

The experiment highlights an important distinction in scientific machine learning: a model should not only produce accurate predictions, but should also recover a mathematically meaningful and interpretable relationship.