
# System Architecture and Next Steps

**MEC E 594 | Group 3 | Fall 2026**

[View the complete System Architecture and Roadmap (PDF)](figures/System_Architecture_and_Roadmap.pdf)

## 1. System Overview

This project develops a machine learning framework to predict customer satisfaction at carrier handoff using the Brazilian Olist E-Commerce Public Dataset.

The system integrates data preparation, feature engineering, model development, evaluation, interpretation, and business decision support.

The primary business objective is to identify orders at increased risk of dissatisfaction before customer reviews become available, enabling proactive customer support within a limited operational capacity.

The prediction target consists of three classes:

| Class | Customer Rating |
|---|---|
| Dissatisfied | 1–2 stars |
| Neutral | 3 stars |
| Satisfied | 4–5 stars |

The prediction unit is an individual order, and the prediction checkpoint is carrier handoff.

## 2. System Architecture and Data Flow

The following diagram illustrates the end-to-end analytical workflow, connecting the data preparation, machine learning, evaluation, and business analysis components of the project.

![System Architecture and Data Flow](figures/system_architecture.png)

*Figure 1. End-to-end system architecture and data flow.*

The analytical workflow consists of:

1. Data ingestion, cleaning, and integration.
2. Shipment-time and historical feature engineering.
3. Chronological dataset construction.
4. Baseline and advanced model development.
5. Validation-based model selection.
6. Historical performance evaluation and interpretation.
7. Risk-based outreach and business impact analysis.

The business analysis extends the machine learning results into a practical decision-support application.

The financial analysis is scenario-based and does not represent measured operational savings.

## 3. System Components

| Component | Main Function | Output |
|---|---|---|
| Data preparation | Clean, integrate, and validate source data | Order-level dataset |
| Feature engineering | Construct shipment-time and historical predictors | Model-ready features |
| Baseline modelling | Establish conventional performance benchmarks | Baseline evaluation metrics |
| Advanced modelling | Train, tune, and compare gradient-boosted models | Selected models and predictions |
| Model interpretation | Examine feature contributions and ablation results | Predictive insights |
| Business decision support | Rank orders and evaluate limited-capacity outreach | Outreach performance |
| Financial analysis | Evaluate potential costs, benefits, and intervention scenarios | Estimated ROI |

### 3.1 Data and Temporal Integrity

The final modelling protocol uses 56 common underlying predictors, with six additional customer-history features investigated separately.

The evaluation datasets are constructed using carrier handoff dates and explicit review-label availability cutoffs.

| Dataset | Number of Orders |
|---|---:|
| Training | 75,070 |
| Validation | 4,107 |
| Historical evaluation | 12,917 |
| Total | 92,094 |

Actual future delivery outcomes and the current order's review information are excluded from prediction inputs. Historical features use eligible prior events.

Some source attributes require assumptions about their availability at carrier handoff because historical revisions are not recorded in the Olist dataset.

### 3.2 Selected Model Roles

Different models were selected according to their intended objectives.

| Objective | Selected Model |
|---|---|
| Three-class classification | Balanced LightGBM, 500 rounds |
| General dissatisfaction risk ranking | Balanced LightGBM, 118 rounds |
| Fixed-budget customer outreach | Unweighted CatBoost |

These model roles were selected using validation evidence before final historical scoring.

Detailed data preparation, model development, and evaluation procedures are documented in the corresponding project components.

## 4. Business Decision Layer

The proposed business application converts dissatisfaction risk scores into a prioritized customer support queue.

Under the primary historical scenario, outreach capacity is limited to approximately 10% of evaluated orders.

The selected outreach model achieved the following historical results:

| Metric | Result |
|---|---:|
| Historical evaluation orders | 12,917 |
| Selected orders | 1,292 |
| Eventually dissatisfied orders identified | 341 |
| Outreach precision | 26.39% |
| Dissatisfied-class recall at the contact budget | 26.64% |
| Lift over random targeting | 2.66x |

These findings demonstrate the potential of model-guided prioritization under limited customer support capacity.

However, identifying an eventually dissatisfied order does not establish that contacting the customer would prevent dissatisfaction.

The historical outreach analysis represents a retrospective benchmark rather than an implemented customer support policy.

Detailed outreach simulations, financial assumptions, ROI calculations, and responsible business safeguards are addressed separately within the business analysis component.

## 5. Proposed Deployment Architecture

The following diagram illustrates how shipment-time predictions could be integrated into a customer support operation.

![Proposed Deployment Architecture](figures/deployment_workflow.png)

*Figure 2. Proposed operational workflow for proactive customer support.*

The proposed workflow includes:

1. Triggering prediction at carrier handoff.
2. Validating available order information.
3. Generating shipment-time features.
4. Producing a dissatisfaction risk score.
5. Prioritizing orders within available support capacity.
6. Conducting human review and appropriate proactive assistance.
7. Recording customer outcomes and intervention costs.
8. Monitoring predictive performance, fairness, and business value.

A production implementation would require an operational capacity policy that does not depend on knowledge of future incoming orders.

The model should support human decision-making rather than replace customer service personnel. Standard customer support must remain available to all customers regardless of their predicted risk.

**Implementation status:** This architecture represents a proposed future application. Live customer outreach, production integration, and operational monitoring have not been implemented.

## 6. Current Limitations

The following limitations should be considered when interpreting the project results:

- Minority-class classification performance remains limited.
- Customer-history information is available for relatively few orders.
- Model scores are not necessarily calibrated probabilities.
- Geographic features may introduce fairness concerns.
- Review participation and label availability may introduce selection bias.
- The historical evaluation period was previously explored and is not an untouched independent test.
- Historical outreach rankings do not establish causal intervention effectiveness.
- Financial benefits depend on assumptions requiring operational validation.
- Findings from the historical Brazilian dataset may not generalize directly to other markets or periods.

These limitations support a staged validation process rather than immediate production deployment.

## 7. Next Steps

| Priority | Next Step | Objective |
|---|---|---|
| High | Independent temporal validation | Evaluate generalization on genuinely unseen data |
| High | Probability calibration | Improve the reliability and interpretation of risk estimates |
| High | Operational capacity management | Develop a realistic outreach policy using available information |
| High | Controlled outreach pilot | Measure whether proactive assistance improves customer outcomes |
| High | Financial validation | Replace assumed costs and benefits with observed operational values |
| High | Fairness evaluation | Monitor regional differences in targeting and outcomes |
| Medium | Additional feature investigation | Explore useful customer, seller, product, and logistics information |
| Medium | Model monitoring | Detect changes in data distribution and predictive performance |
| Future | Production integration | Connect validated predictions to customer support systems |
| Future | Periodic model review | Maintain performance and update the system when justified |

## 8. Implementation Roadmap

A phased implementation approach is proposed to move from historical machine learning evaluation toward a validated business application.

![Implementation Roadmap](figures/implementation_roadmap.png)

*Figure 3. Proposed implementation and validation roadmap.*

### Phase 1 — Independent Validation

Evaluate the frozen models on genuinely unseen data, assess calibration, and confirm predictive performance.

### Phase 2 — Shadow Deployment

Generate risk scores without initiating customer outreach.

Evaluate data quality, technical reliability, regional selection patterns, and operational workload.

### Phase 3 — Controlled Outreach Pilot

Conduct a randomized controlled experiment comparing proactive outreach with standard customer support.

Measure customer outcomes, intervention effectiveness, complaint escalation, and operational costs.

### Phase 4 — Financial and Fairness Evaluation

Evaluate actual intervention costs, avoided financial losses, customer outcomes, and regional differences.

Determine whether the proposed intervention provides sufficient business value while maintaining responsible use.

### Phase 5 — Production Deployment

Proceed with gradual production integration only if predictive performance, financial viability, operational feasibility, fairness, and customer outcomes meet predefined acceptance criteria.

Establish continuous monitoring and periodic model review.

If the acceptance criteria are not met, revise the model or intervention policy and repeat the appropriate validation stages.

## 9. Conclusion

The proposed architecture connects shipment-time predictive analytics with practical customer support decisions.

Although three-class customer satisfaction classification remains challenging, the historical results demonstrate that risk-based prioritization can concentrate eventually dissatisfied orders within a limited outreach budget.

Future work should focus on determining whether this predictive capability can produce measurable improvements in customer satisfaction and business performance through independent validation, controlled experiments, and responsible deployment.

