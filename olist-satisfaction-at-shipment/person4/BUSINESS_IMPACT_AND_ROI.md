
# Business Impact and Return on Investment

**MEC E 594 | Group 3 | Fall 2026**

**Ana Luiza de Paula Pereira — Person 4**

---

## 1. Business Objective

The proposed machine learning system aims to support proactive customer service by identifying orders at increased risk of customer dissatisfaction at carrier handoff.

Traditional reactive customer service addresses problems after customers report negative experiences. Risk-based outreach provides an opportunity to investigate potential issues earlier and allocate limited customer support resources more efficiently.

The objectives of this analysis are to:

- Evaluate the effectiveness of model-guided customer outreach.
- Compare predictive targeting with random targeting.
- Assess alternative customer support capacities.
- Translate predictive performance into potential financial value.
- Evaluate financial uncertainty and break-even conditions.
- Develop recommendations for responsible operational implementation.

The analysis uses frozen model predictions supplied by the advanced modelling component. No additional model training or selection is performed.

---

## 2. Historical Outreach Performance

### 2.1 Selected Outreach Model

The unweighted CatBoost model was selected during validation for fixed-budget customer outreach.

This model is distinct from the balanced LightGBM models selected for three-class classification and general dissatisfaction risk ranking.

The primary business scenario assumes that customer support can proactively contact approximately 10% of eligible orders.

### 2.2 Historical Evaluation Results

| Metric | Result |
|---|---:|
| Historical evaluation orders | 12,917 |
| Eventually dissatisfied orders | 1,280 |
| Population dissatisfaction rate | 9.91% |
| Contact budget | Approximately 10% |
| Contact opportunities | 1,292 |
| Dissatisfied orders identified | 341 |
| Expected identification through random targeting | 128.03 |
| Additional dissatisfied orders identified | 212.97 |
| Outreach precision | 26.39% |
| Dissatisfied-class recall | 26.64% |
| Lift over random targeting | 2.66x |

The selected model identifies approximately 213 additional eventually dissatisfied orders compared with random targeting, without increasing the contact budget.

### 2.3 Outreach Strategy Comparison

All strategies are evaluated using the same historical population and contact capacity.

| Strategy | Dissatisfied Orders Identified | Precision | Lift |
|---|---:|---:|---:|
| Unweighted CatBoost — Outreach | 341 | 26.39% | 2.66x |
| Balanced LightGBM — Risk Ranking | 332 | 25.70% | 2.59x |
| Unweighted Shallow Decision Tree | 310 | 23.99% | 2.42x |
| Weighted Logistic Regression + History | 305 | 23.61% | 2.38x |
| Balanced LightGBM — Classification | 303 | 23.45% | 2.37x |
| Random Targeting (Expected) | 128.03 | 9.91% | 1.00x |

![Outreach Strategy Comparison](figures/outreach_strategy_comparison.png)

*Figure 1. Historical outreach performance under an identical contact budget.*

These results demonstrate the potential of machine learning to improve customer support prioritization.

However, identifying an eventually dissatisfied order does not establish that proactive outreach would prevent dissatisfaction or generate financial savings.

---

## 3. Contact Capacity Analysis

### 3.1 Alternative Contact Budgets

Seven contact capacities were evaluated using the frozen CatBoost risk rankings.

| Contact Budget | Contacts | Dissatisfied Identified | Precision | Recall | Lift |
|---|---:|---:|---:|---:|---:|
| 1% | 130 | 66 | 50.77% | 5.16% | 5.12x |
| 5% | 646 | 216 | 33.44% | 16.88% | 3.37x |
| **10%** | **1,292** | **341** | **26.39%** | **26.64%** | **2.66x** |
| 15% | 1,938 | 413 | 21.31% | 32.27% | 2.15x |
| 20% | 2,584 | 486 | 18.81% | 37.97% | 1.90x |
| 25% | 3,230 | 547 | 16.93% | 42.73% | 1.71x |
| 30% | 3,876 | 628 | 16.20% | 49.06% | 1.64x |

![Contact Capacity Analysis](figures/contact_capacity_analysis.png)
*Figure 2. Dissatisfied orders identified across alternative contact capacities.*

### 3.2 Efficiency and Coverage Trade-Off

Increasing contact capacity improves dissatisfied-order coverage but reduces overall outreach precision.

At a 5% contact budget, the model achieves 33.44% precision but identifies only 16.88% of all eventually dissatisfied orders.

Increasing capacity to 20% improves recall to 37.97%, while precision decreases to 18.81%.

![Precision and Recall](figures/precision_recall_capacity.png)

*Figure 3. Trade-off between outreach precision and dissatisfied-class recall.*

### 3.3 Marginal Outreach Efficiency

| Capacity Expansion | Additional Contacts | Additional Dissatisfied Identified | Marginal Precision |
|---|---:|---:|---:|
| 0% to 1% | 130 | 66 | 50.77% |
| 1% to 5% | 516 | 150 | 29.07% |
| 5% to 10% | 646 | 125 | 19.35% |
| 10% to 15% | 646 | 72 | 11.15% |
| 15% to 20% | 646 | 73 | 11.30% |
| 20% to 25% | 646 | 61 | 9.44% |
| 25% to 30% | 646 | 81 | 12.54% |

Expanding outreach from 5% to 10% identifies 125 additional dissatisfied orders, whereas expanding from 10% to 15% identifies only 72 despite requiring the same additional workload.

This illustrates the general reduction in marginal outreach efficiency as capacity expands and motivates an economic assessment of additional customer support resources.

The contact capacity results are retrospective benchmarks rather than validated prospective operating policies.

---

## 4. Financial Evaluation Methodology

### 4.1 Financial Assumptions

The Olist dataset does not contain measured intervention costs, customer outreach effectiveness, or verified financial savings.

Therefore, three illustrative financial scenarios are defined.

All monetary values are expressed in Brazilian reais (BRL).

| Financial Parameter | Conservative | Moderate | Optimistic |
|---|---:|---:|---:|
| Cost per Contact | R$5 | R$5 | R$5 |
| Intervention Effectiveness | 15% | 30% | 45% |
| Financial Value per Successful Intervention | R$75 | R$100 | R$125 |
| Allocated Fixed Costs | R$0 | R$0 | R$0 |

**Cost per contact:** Incremental staff time, communication costs, and resources required for proactive customer assistance.

**Intervention effectiveness:** Assumed proportion of identified dissatisfied orders for which proactive assistance successfully prevents an addressable negative outcome.

**Financial value per successful intervention:** Assumed incremental avoided loss, potentially including reduced complaint escalation, resolution costs, and customer retention benefits.

These benefits are represented by a single composite financial value to avoid double counting.

Fixed implementation and maintenance expenses are excluded from the primary outreach-level ROI calculation and evaluated separately.

### 4.2 Financial Equations

The financial evaluation uses the following equations:

**Variable Outreach Cost**

$$
C_{outreach} = N_c \times c
$$

**Total Incremental Cost**

$$
C_{total} = N_c \times c + F
$$

**Expected Successful Interventions**

$$
N_s = N_d \times e
$$

**Expected Financial Benefit**

$$
B = N_d \times e \times v
$$

**Expected Net Benefit**

$$
NB = B - C_{total}
$$

**Return on Investment**

$$
ROI = \frac{NB}{C_{total}} \times 100
$$

Where:

| Symbol | Definition |
|---|---|
| $N_c$ | Number of order-level contact opportunities |
| $N_d$ | Number of eventually dissatisfied orders identified |
| $c$ | Variable cost per contact |
| $e$ | Assumed intervention effectiveness |
| $v$ | Assumed financial value per successful intervention |
| $F$ | Allocated fixed implementation and operating costs |

The no-proactive-outreach baseline assumes zero incremental outreach costs and benefits while retaining existing customer support.

ROI is undefined when incremental costs are zero.

---

## 5. Return on Investment Results

### 5.1 Moderate Financial Scenario

The moderate scenario combines historical outreach performance with the following illustrative assumptions:

- R$5 per contact.
- 30% intervention effectiveness.
- R$100 per successful intervention.

| Financial Calculation | Result |
|---|---:|
| Contact Opportunities | 1,292 |
| Dissatisfied Orders Identified | 341 |
| Expected Successful Interventions | 102.3 |
| Total Outreach Cost | R$6,460 |
| Expected Financial Benefit | R$10,230 |
| Expected Net Benefit | R$3,770 |
| **Outreach-Level ROI** | **58.36%** |

The expected net benefit is calculated as:

$$
NB = (341 \times 0.30 \times 100) - (1292 \times 5)
$$

$$
NB = R\$3,770
$$

The resulting outreach-level ROI is:

$$
ROI = \frac{3770}{6460} \times 100 = 58.36\%
$$

### 5.2 Financial Scenario Comparison

| Scenario | CatBoost Net Benefit | CatBoost ROI | Random Net Benefit | Random ROI |
|---|---:|---:|---:|---:|
| Conservative | -R$2,623.75 | -40.62% | -R$5,019.67 | -77.70% |
| Moderate | R$3,770.00 | 58.36% | -R$2,619.11 | -40.54% |
| Optimistic | R$12,721.25 | 196.92% | R$741.67 | 11.48% |

![Financial Scenario Comparison](figures/roi_scenario_comparison.png)

*Figure 4. Illustrative net benefit across financial scenarios.*

Under identical moderate financial assumptions, model-guided outreach produces an estimated R$6,389.11 incremental financial advantage compared with random targeting.

However, the conservative scenario produces negative ROI even with model-guided targeting.

This demonstrates that predictive performance alone does not guarantee financial viability.

---

## 6. Financial Impact of Contact Capacity

The moderate financial assumptions are applied to each alternative contact capacity.

| Contact Budget | Outreach Cost | Expected Net Benefit | ROI |
|---|---:|---:|---:|
| 1% | R$650 | R$1,330 | 204.62% |
| 5% | R$3,230 | R$3,250 | 100.62% |
| **10%** | **R$6,460** | **R$3,770** | **58.36%** |
| 15% | R$9,690 | R$2,700 | 27.86% |
| 20% | R$12,920 | R$1,660 | 12.85% |
| 25% | R$16,150 | R$260 | 1.61% |
| 30% | R$19,380 | -R$540 | -2.79% |

![Financial Capacity Analysis](figures/financial_capacity_analysis.png)

*Figure 5. Expected net benefit across historical contact capacities under moderate assumptions.*

Among the seven evaluated budgets:

- The 1% contact budget produces the highest percentage ROI.
- The 10% contact budget produces the highest total expected net benefit.
- Expanding beyond 10% reduces expected net benefit under the moderate assumptions.
- The 30% contact budget produces a negative expected net benefit.

These results highlight the distinction between maximizing percentage ROI and maximizing absolute financial value.

### Marginal Financial Returns

| Capacity Expansion | Additional Cost | Additional Benefit | Incremental Net Benefit |
|---|---:|---:|---:|
| 0% to 1% | R$650 | R$1,980 | R$1,330 |
| 1% to 5% | R$2,580 | R$4,500 | R$1,920 |
| 5% to 10% | R$3,230 | R$3,750 | R$520 |
| 10% to 15% | R$3,230 | R$2,160 | -R$1,070 |
| 15% to 20% | R$3,230 | R$2,190 | -R$1,040 |
| 20% to 25% | R$3,230 | R$1,830 | -R$1,400 |
| 25% to 30% | R$3,230 | R$2,430 | -R$800 |

Under the moderate assumptions, expanding outreach from 5% to 10% produces positive incremental net benefit, while expanding from 10% to 15% produces an incremental loss.

The 10% budget is therefore a reasonable initial pilot scenario, but it is not a validated optimal production capacity.

---

## 7. Financial Sensitivity Analysis

### 7.1 Evaluated Assumptions

A multidimensional sensitivity analysis evaluates alternative financial parameters.

| Parameter | Tested Values |
|---|---|
| Cost per Contact | R$3, R$5, R$8 |
| Intervention Effectiveness | 10% to 50%, in 5% increments |
| Value per Successful Intervention | R$50, R$75, R$100, R$125, R$150 |

A total of 135 financial assumption combinations are evaluated for each targeting strategy, producing 270 financial calculations.

### 7.2 Sensitivity Results

| Metric | CatBoost Outreach | Random Targeting |
|---|---:|---:|
| Evaluated Combinations | 135 | 135 |
| Profitable Combinations | 87 | 24 |
| Profitable Combinations (%) | 64.44% | 17.78% |
| Minimum ROI | -83.50% | -93.81% |
| Maximum ROI | 559.83% | 147.74% |

![ROI Sensitivity Heatmap](figures/roi_sensitivity_heatmap.png)

*Figure 6. Estimated outreach ROI under alternative intervention effectiveness and financial value assumptions, holding contact cost at R$5.*

Model-guided outreach generates positive net benefits under substantially more of the tested financial assumption combinations than random targeting.

These percentages describe the evaluated assumption grid. They do not represent probabilities of financial success.

---

## 8. Break-Even and Implementation Cost Analysis

### 8.1 Break-Even Intervention Effectiveness

The minimum intervention effectiveness required to recover outreach costs is calculated as:

$$
e_{BE} = \frac{N_c \times c + F}{N_d \times v}
$$

Under the moderate financial assumptions and excluding fixed costs:

| Break-Even Requirement | CatBoost Outreach | Random Targeting |
|---|---:|---:|
| Minimum Intervention Effectiveness | 18.94% | 50.46% |
| Minimum Value per Successful Intervention | R$63.15 | R$168.19 |
| Maximum Sustainable Contact Cost | R$7.92 | R$2.97 |
| Fixed-Cost Headroom | R$3,770.00 | -R$2,619.11 |

Each threshold varies one financial parameter while holding the other reference assumptions constant.

Model-guided outreach requires substantially lower intervention effectiveness to recover the same variable contact costs.

Negative fixed-cost headroom for random targeting indicates that the strategy does not recover its variable costs under the moderate assumptions.

### 8.2 Fixed Implementation Costs

Production deployment would introduce additional expenses associated with:

- Software integration.
- Data infrastructure.
- Staff training.
- Model maintenance.
- Monitoring and governance.

| Allocated Fixed Costs | Expected Net Benefit | ROI |
|---|---:|---:|
| R$0 | R$3,770 | 58.36% |
| R$1,000 | R$2,770 | 37.13% |
| R$2,500 | R$1,270 | 14.17% |
| R$3,770 | R$0 | 0.00% |
| R$5,000 | -R$1,230 | -10.73% |
| R$10,000 | -R$6,230 | -37.85% |

![Fixed Cost Sensitivity](figures/fixed_cost_sensitivity.png)

*Figure 7. Impact of illustrative fixed-cost allocations on expected financial performance.*

Under the moderate assumptions, the outreach program can absorb an allocated fixed cost of up to R$3,770 for the evaluated period before its expected net benefit becomes negative.

These allocations are hypothetical and do not represent estimated production implementation costs.

The primary 58.36% ROI should therefore be interpreted as outreach-level ROI rather than the complete ROI of a deployed machine learning system.

---

## 9. Operational and Responsible Business Considerations

At the historical 10% contact budget, the outreach decision outcomes are:

| Outreach Decision | Dissatisfied | Neutral or Satisfied | Total |
|---|---:|---:|---:|
| Selected for Outreach | 341 | 951 | 1,292 |
| Not Selected | 939 | 10,686 | 11,625 |
| Total | 1,280 | 11,637 | 12,917 |

Approximately 73.36% of eventually dissatisfied orders are not selected, and 73.61% of selected orders are historically neutral or satisfied.

Consequently, the model should support customer service prioritization rather than replace conventional customer support.

Appropriate operational safeguards include:

- Human-reviewed customer assistance.
- Continued access to standard customer support.
- Appropriate communication and contact frequency.
- Regional fairness monitoring.
- Privacy protection.
- Monitoring of unintended intervention consequences.

Risk scores should not be used to automatically deny refunds, penalize sellers, or establish the cause of customer dissatisfaction.

Additional details are provided in the [Responsible Business Use](./RESPONSIBLE_BUSINESS_USE.md) document.

---

## 10. Business Recommendations and Next Steps

Based on the historical predictive results and illustrative financial analysis, the following recommendations are proposed:

1. Retain the frozen unweighted CatBoost model for the fixed-budget outreach application.

2. Use the 10% contact budget as an initial pilot scenario rather than a validated optimal production policy.

3. Conduct a controlled operational pilot comparing proactive outreach with standard customer support among eligible high-risk customers.

4. Measure actual intervention effectiveness, incremental financial benefits, contact costs, customer experience, and potential unintended consequences.

5. Evaluate total implementation and maintenance costs before making a production investment decision.

6. Expand customer outreach capacity only when the expected marginal benefits justify the additional operational costs.

7. Maintain human oversight and monitor performance across relevant customer groups.

The proposed pilot should prospectively score eligible orders at carrier handoff, account for repeated orders from the same customer, and preserve standard customer support in both experimental groups.

Further implementation details are provided in [Architecture and Next Steps](./ARCHITECTURE_AND_NEXT_STEPS.md).

---

## 11. Limitations

The following limitations should be considered when interpreting the analytical results:

| Limitation | Business Implication |
|---|---|
| Hypothetical financial assumptions | Estimated ROI does not represent measured financial performance. |
| Unknown intervention effectiveness | Identifying dissatisfied orders does not establish that outreach prevents negative outcomes. |
| Historical evaluation | July-August was explored during previous project development and is not an untouched independent test. |
| Reviewed-order selection | Results may not generalize to shipments without observed review outcomes. |
| Retrospective ranking | Ranking an entire historical cohort does not reproduce a prospective daily outreach queue. |
| Order-level analysis | Contact opportunities represent orders rather than unique customers. |
| Imperfect predictions | Some dissatisfied orders are missed, while some satisfied customers may receive unnecessary outreach. |
| Implementation costs | Actual integration and maintenance costs remain unknown. |
| Unmeasured intervention harms | Customer inconvenience and potential negative effects are not quantified in the financial model. |

Prospective validation and controlled operational experimentation are required before establishing production performance or realized financial benefits.

---

## 12. Conclusion

The historical outreach evaluation demonstrates the potential of machine learning to improve the allocation of limited customer support resources.

The selected CatBoost model identifies 341 eventually dissatisfied orders within a contact budget of 1,292 orders, achieving a lift of 2.66 relative to random targeting.

Under the moderate illustrative financial assumptions, model-guided outreach generates an expected net benefit of R$3,770 and an outreach-level ROI of 58.36%.

Sensitivity analysis demonstrates that financial viability depends on intervention effectiveness, contact costs, avoided losses, and implementation expenses.

The proposed business application is therefore promising as a decision-support feasibility study, but realized economic value must be established through a controlled operational pilot.

---

## 13. Supporting Files and Reproducibility

### Python Analysis

- [Outreach and ROI Analysis Notebook](./Outreach_and_ROI_Analysis.ipynb)
- [Python Requirements](./requirements.txt)
- [Execution Environment](./environment.json)

### Analytical Results

- [Key Findings](./tables/key_findings.csv)
- [Historical Outreach Results](./tables/historical_outreach.csv)
- [Outreach Strategy Comparison](./tables/strategy_comparison.csv)
- [Contact Capacity Analysis](./tables/capacity_analysis.csv)
- [Financial Assumptions](./tables/financial_assumptions.csv)
- [ROI Scenarios](./tables/roi_scenarios.csv)
- [Financial Capacity Analysis](./tables/capacity_roi.csv)
- [Financial Sensitivity Analysis](./tables/sensitivity_analysis.csv)
- [Break-Even Analysis](./tables/break_even_analysis.csv)
- [Fixed Cost Analysis](./tables/fixed_cost_analysis.csv)
- [Marginal Financial Returns](./tables/marginal_financial.csv)
- [All Aggregate Results](./tables/)
- [All Figures](./figures/)

### Related Documentation

- [Person 4 Overview](./README.md)
- [Responsible Business Use](./RESPONSIBLE_BUSINESS_USE.md)
- [Architecture and Next Steps](./ARCHITECTURE_AND_NEXT_STEPS.md)

### Reproduction Instructions

The analysis was developed and executed in Google Colab.

To reproduce the calculations, authorized reviewers must obtain the frozen `person4_Outreach_Handoff.zip` supplied by the advanced modelling component, upload it to the Colab working directory (`/content/`), and execute the notebook sequentially.

The notebook includes automated input validation, reconciliation with the official modelling handoff, financial calculation checks, and aggregate result exports.

Individual order-level prediction records are not included in the aggregate outputs.
