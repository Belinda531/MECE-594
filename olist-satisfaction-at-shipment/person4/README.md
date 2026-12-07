
# Outreach Strategy and Business Impact

**MEC E 594 | Group 3 | Fall 2026**

**Ana Luiza de Paula Pereira — Person 4**

## Overview

This component translates shipment-time customer
dissatisfaction predictions into a capacity-constrained
customer outreach strategy and evaluates its potential
operational and financial value.

## Key Findings

| Metric | Result |
|---|---:|
| Historical evaluation orders | 12,917 |
| Contact opportunities | 1,292 |
| Dissatisfied orders identified | 341 |
| Outreach precision | 26.39% |
| Outreach recall | 26.64% |
| Lift over random targeting | 2.66× |
| Illustrative moderate ROI | 58.36% |
| Illustrative net benefit | R$3,770 |
| Break-even effectiveness | 18.94% |

Financial results are illustrative scenario estimates,
not measured business outcomes.

## Documentation

- [Business Impact and ROI](./BUSINESS_IMPACT_AND_ROI.md)
- [Responsible Business Use](./RESPONSIBLE_BUSINESS_USE.md)
- [Architecture and Next Steps](./ARCHITECTURE_AND_NEXT_STEPS.md)

## Python Analysis

- [Outreach and ROI Analysis Notebook](./Outreach_and_ROI_Analysis.ipynb)
- [Python Requirements](./requirements.txt)
- [Execution Environment](./environment.json)

## Analytical Results

- [All Figures](./figures/)
- [All Aggregate Result Tables](./tables/)
- [Key Findings](./tables/key_findings.csv)
- [Financial Scenarios](./tables/roi_scenarios.csv)

## Reproducibility

The analysis was developed and executed in Google Colab.

To reproduce the analysis:

1. Obtain the original person4_Outreach_Handoff.zip.
2. Upload it to the Colab working directory (/content/).
3. Open the analysis notebook.
4. Execute all cells sequentially.

The notebook generates aggregate CSV tables,
analytical figures and a downloadable results archive.

Authorized reviewers require access to the frozen
prediction handoff supplied by the modelling component.

## Limitations

The outreach evaluation is retrospective.

Financial assumptions are hypothetical, and no live
customer intervention experiment was conducted.

Further prospective validation and a controlled
operational pilot are required before implementation.
