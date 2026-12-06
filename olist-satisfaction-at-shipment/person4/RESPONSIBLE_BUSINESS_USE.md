
# Responsible Business Use

**MEC E 594 | Group 3 | Fall 2026**

## 1. Purpose and Scope

The proposed machine learning system aims to support proactive customer service by identifying orders at increased risk of dissatisfaction at carrier handoff.

The system is intended to assist customer support personnel in prioritizing outreach under limited operational capacity, rather than replacing human judgment or making consequential decisions about customers or sellers.

This document focuses on the responsible operational and business use of model predictions. Technical privacy, data quality, temporal integrity, and model evaluation are addressed in the corresponding project documentation.

The safeguards described below represent recommendations for future deployment. They have not been validated through live customer interventions.

## 2. Intended and Unintended Uses

| Appropriate Uses | Inappropriate Uses |
|---|---|
| Prioritizing proactive customer support | Automatically denying refunds or compensation |
| Providing timely shipment updates | Restricting access to customer support |
| Identifying orders that may require additional attention | Penalizing sellers based solely on predictions |
| Supporting human-reviewed service decisions | Discriminating against customers or geographic regions |
| Allocating limited customer support resources | Treating predicted dissatisfaction as a confirmed complaint |
| Identifying opportunities for operational improvement | Using risk scores as proof of the cause of dissatisfaction |

Predictions should be used to improve customer experience rather than impose penalties or reduce service availability.

## 3. Understanding Prediction Errors

The selected unweighted CatBoost outreach model was evaluated using an approximately 10% contact budget on 12,917 historical orders.

| Historical Outcome | Selected for Outreach | Not Selected | Total |
|---|---:|---:|---:|
| Dissatisfied | 341 | 939 | 1,280 |
| Neutral or Satisfied | 951 | 10,686 | 11,637 |
| Total | 1,292 | 11,625 | 12,917 |

The outreach strategy achieved:

- Precision: 26.39%
- Dissatisfied-class recall: 26.64%
- Lift over random targeting: 2.66x

Although the model improves prioritization compared with random targeting, prediction errors remain substantial.

### 3.1 Selected Orders Without Eventual Dissatisfaction

Of the 1,292 selected orders, 951 were not eventually dissatisfied.

This represents approximately 73.61% of the proposed outreach population.

Potential consequences include:

- Unnecessary customer communication.
- Increased operational workload.
- Additional intervention costs.
- Customer inconvenience or frustration.

To reduce these risks, outreach should be supportive, proportionate, and non-intrusive. Communication should provide useful assistance without implying that a customer is expected to complain.

### 3.2 Missed Dissatisfied Orders

The outreach strategy did not select 939 of the 1,280 eventually dissatisfied orders.

This reflects the limitations of both predictive performance and the fixed contact budget.

To reduce the consequences:

- Standard customer support must remain available to all customers.
- Existing complaint-resolution procedures must be maintained.
- Customers outside the prioritized group must not receive a lower standard of service.
- Support personnel should retain the ability to intervene when other evidence indicates a problem.

The proposed system supplements existing customer support rather than replacing it.

## 4. Human Oversight

Customer support personnel should retain responsibility for determining whether an intervention is appropriate.

The proposed decision-making process is:

1. Generate a dissatisfaction risk score at carrier handoff.
2. Prioritize eligible orders within available support capacity.
3. Review relevant order information.
4. Determine whether proactive communication is appropriate.
5. Select a suitable customer support intervention.
6. Record the intervention and subsequent outcomes.

Human reviewers should be able to override model recommendations when additional contextual information is available.

Consequential decisions involving refunds, compensation, account restrictions, or seller penalties must not be made solely from model predictions.

## 5. Fairness and Regional Differences

Geographic features may contain useful predictive information but can also act as proxies for socioeconomic conditions, infrastructure quality, and regional differences in service availability.

The use of these features requires careful monitoring.

| Potential Risk | Proposed Safeguard |
|---|---|
| Certain regions are disproportionately selected for outreach | Monitor regional selection rates |
| Lower dissatisfaction detection in some regions | Compare regional precision and recall |
| Geographic information influences unfair decisions | Restrict predictions to supportive customer service |
| Unequal intervention benefits | Evaluate customer outcomes across regions |
| Unreliable conclusions from small regional samples | Report sample sizes and interpret results cautiously |

Differences in regional model performance do not, by themselves, establish discrimination or its causes.

However, substantial or persistent disparities should trigger further investigation and a review of the outreach policy.

## 6. Privacy and Customer Communication

Operational deployment should follow data minimization and appropriate access-control practices.

Recommended safeguards include:

- Restrict access to order-level predictions to authorized personnel.
- Avoid exposing unnecessary customer or seller identifiers.
- Store prediction and intervention records securely.
- Define appropriate data retention periods.
- Share aggregated results for reporting whenever possible.
- Respect customer communication preferences.
- Limit repeated or unnecessary customer contact.

Customers should not be labelled as problematic, difficult, or likely to complain based on their predicted dissatisfaction risk.

The communication should focus on the order and the assistance available to the customer.

For example, an appropriate message could provide an order update or offer assistance without disclosing the customer's risk classification.

## 7. Transparency and Model Limitations

Risk scores should be interpreted as decision-support indicators rather than guaranteed probabilities or confirmed outcomes.

The following limitations must be communicated to relevant stakeholders:

- The selected models have limited minority-class predictive performance.
- Risk scores are not necessarily calibrated probabilities.
- The dataset does not capture every factor influencing customer satisfaction.
- Historical associations do not establish causation.
- Customer review participation may introduce selection bias.
- The historical evaluation period was previously explored.
- The historical dataset may not represent current operational conditions.
- Identifying dissatisfied orders does not establish that outreach will prevent dissatisfaction.

Feature importance and SHAP results explain aspects of model behavior but should not be interpreted as evidence that individual features cause customer dissatisfaction.

## 8. Responsible Intervention Design

The type of intervention should be proportionate to the available evidence and potential customer needs.

| Intervention | Recommended Approach |
|---|---|
| Shipment update | Provide accurate and relevant delivery information |
| Potential delay | Communicate only when supported by available order information |
| Delivery verification | Request clarification when genuinely necessary |
| Customer assistance | Offer support without assuming dissatisfaction |
| Escalation | Require additional evidence and human review |

The predicted risk score should not be used to invent problems or make unsupported claims about an order.

The operational objective is to provide helpful assistance while minimizing unnecessary contact and preserving customer trust.

## 9. Controlled Pilot and Business Validation

Historical outreach simulations demonstrate the model's ability to prioritize eventually dissatisfied orders.

However, they do not demonstrate that customer outreach reduces dissatisfaction or generates financial savings.

Before production deployment, a randomized controlled pilot is recommended.

### Proposed Experimental Design

- Identify eligible high-risk orders using the outreach model.
- Randomly assign eligible orders to an intervention group or a control group.
- Provide proactive outreach to the intervention group.
- Maintain standard customer support for the control group.
- Measure customer outcomes and operational costs in both groups.
- Evaluate overall and regional differences.

The randomization process should be designed to reduce contamination between groups, including cases where the same customer places multiple orders.

### Proposed Evaluation Metrics

| Category | Metric |
|---|---|
| Customer outcomes | Dissatisfaction rate and customer review distribution |
| Operational performance | Contact volume and support workload |
| Intervention effectiveness | Difference in dissatisfaction rates between groups |
| Customer experience | Complaints related to outreach and communication opt-outs |
| Financial performance | Intervention costs, avoided losses, and net benefit |
| Fairness | Regional differences in selection, outcomes, and intervention effectiveness |

Review participation should also be monitored because proactive outreach may influence whether customers submit a review.

Financial benefits should be calculated using measured intervention effects rather than assuming that every identified dissatisfied order can be successfully resolved.

## 10. Monitoring and Governance

If the proposed system is deployed, continuous monitoring should be established.

| Monitoring Area | Indicators | Proposed Frequency |
|---|---|---|
| Data quality | Missing values, invalid records, feature availability | Daily |
| Operational capacity | Contact volume, queue size, support workload | Daily |
| Customer experience | Outreach complaints and repeated contact | Weekly |
| Model performance | Precision, recall, average precision, score distribution | Monthly, subject to label availability |
| Fairness | Regional selection rates and predictive performance | Monthly |
| Financial impact | Intervention costs, net benefit, and ROI | Monthly |
| Model drift | Changes in features and customer satisfaction patterns | Monthly |

These monitoring frequencies are proposed starting points and should be adjusted according to operational requirements and the availability of reliable outcome data.

Responsibilities should be assigned to appropriate stakeholders:

- Customer support: intervention quality and customer experience.
- Data science: predictive performance, calibration, and model drift.
- Operations management: staffing, capacity, and workflow efficiency.
- Business management: financial performance and deployment decisions.
- Data governance: privacy, access controls, and responsible use.

## 11. Deployment Acceptance Criteria

Production deployment should proceed only if independent validation and controlled pilot results demonstrate:

- Reliable predictive performance.
- Acceptable regional fairness.
- Operationally manageable customer support workloads.
- Measurable customer experience improvements.
- Sufficient financial benefit.
- Compliance with privacy and responsible-use requirements.
- Appropriate human oversight.

Specific numerical acceptance thresholds should be established with business stakeholders before the pilot begins.

If these requirements are not satisfied, the model, outreach strategy, or intervention process should be reviewed before further deployment.

## 12. Conclusion

The proposed machine learning system demonstrates potential for improving the prioritization of customer support resources.

However, responsible business use requires recognition of prediction errors, fairness considerations, privacy requirements, and the distinction between predictive performance and intervention effectiveness.

The system should operate as a human-supervised decision-support tool that preserves standard customer service for all customers.

Controlled experiments and continuous monitoring are necessary to determine whether proactive outreach can generate sustainable improvements in customer satisfaction and business performance.
