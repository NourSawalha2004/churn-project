# Experiment Log

Log EVERY run, including failed or unhelpful ones. One row per run.

| Date | Who | Experiment | What was changed | Result (metric on validation/CV) | Kept? | Notes |
|---|---|---|---|---|---|---|
| 2026-12-05 | Setup | Smoke test | Baseline (most frequent), 5-fold CV on train | recall 0.000, F1 0.000, AUC 0.500, cost/customer 1.327 | Reference | Accuracy about 0.73 but useless |
| 2026-12-05 | Setup | Smoke test | Logistic Regression, scaled, threshold 0.5, 5-fold CV | recall 0.543, F1 0.593, AUC 0.846, cost/customer 0.683 | Placeholder model for app | Threshold not tuned yet |

## Initial Model Comparison – Tasneem

**Date:** December 9, 2026

**Objective:** Compare six machine learning classifiers against a majority-class baseline before hyperparameter optimization.

**Methodology:**
- Training dataset: 5,634 samples and 19 input features.
- Stratified 5-fold cross-validation with random seed 42.
- Preprocessing fitted within each training fold using scikit-learn pipelines.
- Default decision threshold: 0.5.
- False negative cost: 5.
- False positive cost: 1.
- The holdout test set was not accessed.

**Results:**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Cost/customer |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 1.3268 |
| KNN | 0.7620 | 0.5545 | 0.5237 | 0.5387 | 0.7812 | 0.7435 |
| Naive Bayes | 0.6967 | 0.4611 | 0.8482 | 0.5974 | 0.8202 | 0.4645 |
| Decision Tree | 0.7283 | 0.4882 | 0.4970 | 0.4925 | 0.6543 | 0.8056 |
| Random Forest | 0.7852 | 0.6207 | 0.4903 | 0.5478 | 0.8196 | 0.7558 |
| Logistic Regression | 0.8019 | 0.6522 | 0.5431 | 0.5927 | 0.8456 | 0.6830 |
| SVM | 0.8028 | 0.6951 | 0.4575 | 0.5518 | 0.7968 | 0.7730 |

**Observations:**
- Naive Bayes achieved the highest recall and lowest cost per customer.
- Logistic Regression achieved the highest ROC-AUC.
- SVM achieved the highest accuracy but missed 811 churners.
- The baseline failed to identify any churners, demonstrating why accuracy alone is insufficient.
- Decision Tree achieved relatively low ROC-AUC. Potential overfitting will be investigated in Experiment 3.

**Technical notes:**
All models executed successfully. SVM produced a deprecation warning concerning the probability parameter. A calibration-based alternative will be investigated.

**Conclusion:**
No final model has been selected. Hyperparameter optimization and cost-sensitive threshold selection are required before making the final decision.

**Output:** `results/tasneem/initial_models.csv`


## Experiment 3 – Hyperparameter Tuning and Model Complexity (Tasneem)

**Objective:** Optimize classifier hyperparameters and investigate underfitting, overfitting, and generalization performance.

### Methodology

- Development set: 4,507 samples.
- Reserved validation set: 1,127 samples.
- Stratified 5-fold cross-validation.
- Random seed: 42.
- Optimization metric: ROC-AUC.
- Hyperparameter optimization using GridSearchCV.
- All preprocessing was performed within pipelines.
- The holdout test set remained untouched.

### Final Hyperparameters

| Model | Selected hyperparameters |
|---|---|
| KNN | n_neighbors=51, p=2, weights=uniform |
| Naive Bayes | var_smoothing=1.0 |
| Decision Tree | max_depth=5, min_samples_leaf=1, min_samples_split=2 |
| Random Forest | n_estimators=200, max_depth=10, min_samples_leaf=10 |
| Logistic Regression | C=10, class_weight=None |
| SVM | C=0.1, gamma=0.01, kernel=rbf |

### Results

| Model | Training AUC | CV Validation AUC | Gap |
|---|---:|---:|---:|
| Random Forest | 0.8991 | 0.8459 | 0.0532 |
| Logistic Regression | 0.8502 | 0.8438 | 0.0064 |
| SVM | 0.8395 | 0.8358 | 0.0037 |
| KNN | 0.8480 | 0.8350 | 0.0130 |
| Naive Bayes | 0.8284 | 0.8267 | 0.0017 |
| Decision Tree | 0.8571 | 0.8209 | 0.0362 |

### Underfitting and Overfitting Analysis

**Decision Tree:** A maximum depth of 1 resulted in relatively low training and validation ROC-AUC values of approximately 0.73, indicating underfitting. A depth of 5 achieved the highest observed validation ROC-AUC. Increasing the depth to 25 produced almost perfect training performance but reduced validation ROC-AUC to approximately 0.65, demonstrating severe overfitting.

**KNN:** A single neighbor produced training ROC-AUC of approximately 0.997 and validation ROC-AUC of 0.638, indicating severe overfitting. Increasing the number of neighbors improved generalization. K=51 achieved a better balance between training and validation performance. No substantial underfitting was observed within the tested range.

### Additional Hyperparameter Search

The original KNN search selected K=31. However, the validation curve indicated that a larger number of neighbors could improve performance. Therefore, the search space was expanded to include K=51 and K=101.

The Naive Bayes search was also expanded because its initial optimum occurred at the upper search boundary.

| Model | Initial CV AUC | Updated CV AUC | Improvement |
|---|---:|---:|---:|
| KNN | 0.8316 | 0.8350 | 0.0034 |
| Naive Bayes | 0.8195 | 0.8267 | 0.0072 |

Both classifiers achieved modest improvements and smaller training-validation gaps.

### Limitations

- The selected hyperparameters are optimal only within the evaluated search spaces.
- The Naive Bayes optimum remained at the upper search boundary.
- Small differences in mean cross-validation scores do not establish statistical superiority.
- Cross-validation scores used for hyperparameter selection may be optimistic.
- SVM probability calibration is deferred to Experiment 4.

### Conclusion

Random Forest achieved the highest mean cross-validation ROC-AUC, while Logistic Regression achieved comparable performance with a substantially smaller training-validation gap.

The final classifier will be selected after cost-sensitive threshold optimization on the reserved validation set.

### Output Files

- `results/tasneem/tuning_summary.csv`
- `results/tasneem/tuning_summary_before_retuning.csv`
- `results/tasneem/best_params.json`
- `results/tasneem/decision_tree_validation_curve.png`
- `results/tasneem/knn_validation_curve.png`
- Detailed grid search results and validation curve CSV files.

**Execution status:** All tuning and additional search runs completed successfully.


## Experiment 4 – Evaluation Metrics and Cost-Sensitive Threshold Optimization (Tasneem)

### Objective

Evaluate the classifiers using multiple performance metrics, investigate the effect of hyperparameter optimization, and select a decision threshold that minimizes the assumed business cost of classification errors.

### Methodology

- Development set: 4,507 customers.
- Reserved validation set: 1,127 customers.
- Validation class distribution: 828 non-churners and 299 churners.
- All classifiers were evaluated using the same development and validation subsets.
- Preprocessing was performed within pipelines.
- SVM probability scores were obtained using sigmoid calibration with stratified 5-fold cross-validation.
- False negative cost: 5 units.
- False positive cost: 1 unit.
- Decision thresholds were evaluated from 0 to 1 in increments of 0.01, including an additional endpoint for an always-negative decision.
- Threshold optimization was performed using the shared `best_threshold()` function.
- The holdout test set was not accessed.

### Effect of Hyperparameter Tuning

| Model | ROC-AUC Before Tuning | ROC-AUC After Tuning | Improvement |
|---|---:|---:|---:|
| KNN | 0.7862 | 0.8406 | 0.0544 |
| Naive Bayes | 0.8263 | 0.8345 | 0.0082 |
| Decision Tree | 0.6845 | 0.8275 | 0.1430 |
| Random Forest | 0.8226 | 0.8488 | 0.0262 |
| Logistic Regression | 0.8481 | 0.8486 | 0.0005 |
| SVM | 0.8194 | 0.8415 | 0.0221 |

All six classifiers achieved improved validation ROC-AUC after hyperparameter optimization. Decision Tree demonstrated the largest improvement, consistent with the overfitting analysis in Experiment 3.

However, improved ROC-AUC did not necessarily reduce classification costs at the default threshold. For example, Decision Tree's cost per customer increased from 0.7285 to 0.7853 after tuning at threshold 0.5. Threshold optimization subsequently reduced this value to 0.4800.

### Optimized Classifier Comparison

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | Cost/customer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.18 | 0.6877 | 0.4547 | 0.8896 | 0.6018 | 0.8488 | 0.4295 |
| Logistic Regression | 0.17 | 0.6788 | 0.4472 | 0.8930 | 0.5960 | 0.8486 | 0.4348 |
| KNN | 0.18 | 0.6451 | 0.4222 | 0.9164 | 0.5781 | 0.8406 | 0.4437 |
| SVM | 0.12 | 0.6335 | 0.4136 | 0.9130 | 0.5693 | 0.8415 | 0.4587 |
| Naive Bayes | 0.46 | 0.7161 | 0.4795 | 0.8227 | 0.6059 | 0.8345 | 0.4720 |
| Decision Tree | 0.17 | 0.6726 | 0.4399 | 0.8562 | 0.5812 | 0.8275 | 0.4800 |
| Baseline | 0.00 | 0.2653 | 0.2653 | 1.0000 | 0.4194 | 0.5000 | 0.7347 |

### Confusion Matrix Analysis

| Model | TN | FP | FN | TP | Total Cost |
|---|---:|---:|---:|---:|---:|
| Random Forest | 509 | 319 | 33 | 266 | 484 |
| Logistic Regression | 498 | 330 | 32 | 267 | 490 |
| KNN | 453 | 375 | 25 | 274 | 500 |
| SVM | 441 | 387 | 26 | 273 | 517 |
| Naive Bayes | 561 | 267 | 53 | 246 | 532 |
| Decision Tree | 502 | 326 | 43 | 256 | 541 |
| Baseline | 0 | 828 | 0 | 299 | 828 |

KNN achieved the highest recall among the six trained classifiers. Random Forest achieved the lowest total classification cost under the assumed 5:1 cost ratio.

The optimized baseline classified every customer as a churner. Although this achieved perfect recall, its lack of discrimination resulted in substantially more unnecessary retention offers.

### Cost Sensitivity Analysis

False negative costs of 3, 5, and 10 were evaluated while maintaining a false positive cost of 1.

| Model | Threshold at 3:1 | Threshold at 5:1 | Threshold at 10:1 |
|---|---:|---:|---:|
| Random Forest | 0.28 | 0.18 | 0.10 |
| Logistic Regression | 0.25 | 0.17 | 0.07 |
| KNN | 0.38 | 0.18 | 0.06 |
| SVM | 0.24 | 0.12 | 0.07 |
| Naive Bayes | 0.65 | 0.46 | 0.12 |
| Decision Tree | 0.27 | 0.17 | 0.03 |

Increasing the relative cost of false negatives consistently reduced the selected thresholds and increased recall.

| Cost Ratio | Best Model | Threshold | Cost/customer |
|---|---|---:|---:|
| 3:1 | Random Forest | 0.28 | 0.3416 |
| 5:1 | Random Forest | 0.18 | 0.4295 |
| 10:1 | Logistic Regression | 0.07 | 0.5022 |

These findings demonstrate that the preferred classifier depends on the business cost assumptions.

### Model Selection

Random Forest was selected for final evaluation under the agreed 5:1 cost ratio.

Selected configuration:

- n_estimators = 200
- max_depth = 10
- min_samples_leaf = 10
- random_state = 42
- Decision threshold = 0.18

At the optimized threshold, Random Forest reduced its validation cost from 838 to 484 units, representing a reduction of approximately 42.24%.

Compared with the original majority-class baseline at threshold 0.5, the reduction was approximately 67.63%. Compared with the cost-optimized baseline, the reduction was approximately 41.55%.

### Limitations

- Error costs are assumed rather than derived from actual company financial records.
- The selected threshold is optimal only within the evaluated threshold grid.
- Validation results are used for model and threshold selection and therefore are not independent estimates of final generalization performance.
- Random Forest and Logistic Regression achieved very similar performance; statistical superiority has not been established.
- Probability calibration quality has not been independently evaluated for all classifiers.
- Lower thresholds increase the number of customers contacted, which may create operational capacity constraints.
- The reserved validation subset was previously included in the exploratory initial model comparison, so it was not completely unseen throughout the project.

### Conclusion

Cost-sensitive threshold optimization was essential for aligning classification decisions with the project's business objective. Random Forest and a threshold of 0.18 were selected before accessing the holdout test set.

### Output Files

- `results/tasneem/roc_curves.png`
- `results/tasneem/confusion_matrices.png`
- `results/tasneem/threshold_cost_curves.png`
- `results/tasneem/threshold_comparison.csv`
- `results/tasneem/cost_sensitivity.csv`
- `results/tasneem/optimized_models.csv`
- `results/tasneem/validation_scores.csv`
- `results/tasneem/selected_model.json`
- Individual classifier threshold curve CSV files.

**Execution status:** Experiment completed successfully.

## Experiment 5 – Robustness Testing (Tasneem)

### Objective

Evaluate the robustness of the selected Random Forest classifier under missing feature values, numerical measurement noise, and changes in customer population distribution.

### Methodology

- Selected classifier: Random Forest.
- Number of estimators: 200.
- Maximum depth: 10.
- Minimum samples per leaf: 10.
- Fixed decision threshold: 0.18.
- Random seed: 42.
- Development set: 4,507 customers.
- Holdout test set: 1,409 customers.
- False negative cost: 5 units.
- False positive cost: 1 unit.
- The selected model and threshold were fixed before accessing the holdout test set.
- Validation performance was reproduced before testing.
- Each perturbation scenario was repeated five times using reproducible random seeds.
- Means and standard deviations were calculated across repeated runs.
- No retraining or threshold adjustment was performed using test data.
- A total of 56 evaluations were performed, including the clean test reference.

### Clean Test Performance

| Metric | Validation | Holdout Test |
|---|---:|---:|
| Accuracy | 0.6877 | 0.6799 |
| Precision | 0.4547 | 0.4478 |
| Recall | 0.8896 | 0.8824 |
| F1-score | 0.6018 | 0.5941 |
| ROC-AUC | 0.8488 | 0.8422 |
| Cost/customer | 0.4295 | 0.4450 |

### Test Confusion Matrix

| Metric | Count |
|---|---:|
| True Negatives | 628 |
| False Positives | 407 |
| False Negatives | 44 |
| True Positives | 330 |
| Total classification cost | 627 |

The classifier successfully identified 330 out of 374 actual churners. The relatively small differences between validation and test performance indicate reasonable generalization to the holdout data.

### Missing Values Experiment

Feature values were randomly replaced with missing values at rates of 5%, 10%, 20%, and 30%. The existing preprocessing pipeline handled missing values without retraining.

| Missing Rate | Precision | Recall | F1 | ROC-AUC | Cost/customer |
|---|---:|---:|---:|---:|---:|
| Clean | 0.4478 | 0.8824 | 0.5941 | 0.8422 | 0.4450 |
| 5% | 0.4367 | 0.8904 | 0.5860 | 0.8383 | 0.4504 |
| 10% | 0.4255 | 0.8973 | 0.5772 | 0.8324 | 0.4579 |
| 20% | 0.4016 | 0.9171 | 0.5585 | 0.8231 | 0.4728 |
| 30% | 0.3746 | 0.9305 | 0.5342 | 0.8122 | 0.5046 |

Increasing the missing-value rate reduced precision, F1-score, and ROC-AUC while increasing recall.

At 30% missing values:

- ROC-AUC decreased by approximately 0.0300.
- Classification cost increased by approximately 13.40%.
- Mean false positives increased from 407 to 581.
- Mean false negatives decreased from 44 to 26.
- Cost per customer was 0.5046 ± 0.0168.

The increased recall was accompanied by substantially more false-positive predictions. Therefore, higher recall alone did not represent improved overall performance.

### Gaussian Noise Experiment

Gaussian noise was independently added to tenure, MonthlyCharges, and TotalCharges. Noise magnitude was calculated using the standard deviation of each numerical feature in the development dataset.

| Noise Level | Precision | Recall | F1 | ROC-AUC | Cost/customer |
|---|---:|---:|---:|---:|---:|
| Clean | 0.4478 | 0.8824 | 0.5941 | 0.8422 | 0.4450 |
| 5% | 0.4460 | 0.8840 | 0.5929 | 0.8407 | 0.4454 |
| 10% | 0.4436 | 0.8834 | 0.5906 | 0.8389 | 0.4488 |
| 20% | 0.4407 | 0.8834 | 0.5880 | 0.8364 | 0.4524 |
| 30% | 0.4382 | 0.8861 | 0.5864 | 0.8337 | 0.4528 |

At the highest tested noise level:

- ROC-AUC decreased by approximately 0.0085.
- Classification cost increased by approximately 1.75%.
- Recall remained relatively stable.
- Cost per customer was 0.4528 ± 0.0096.

Random Forest demonstrated relatively strong robustness against the tested numerical noise levels.

### Distribution Shift Experiment

Distribution shift was simulated by resampling customers with replacement to increase the proportion of month-to-month contracts. Original customer features and corresponding target labels were preserved.

The original proportion of month-to-month contracts was 54.86%.

| Monthly Contract Share | Churn Rate | Recall | F1 | ROC-AUC | Cost/customer |
|---|---:|---:|---:|---:|---:|
| 54.86% (Clean) | 0.2654 | 0.8824 | 0.5941 | 0.8422 | 0.4450 |
| 60% | 0.2853 | 0.8875 | 0.6015 | 0.8295 | 0.4636 |
| 75% | 0.3350 | 0.9182 | 0.6143 | 0.8089 | 0.4958 |
| 90% | 0.3877 | 0.9370 | 0.6240 | 0.7773 | 0.5353 |

At a month-to-month contract share of 90%:

- ROC-AUC decreased by approximately 0.0649.
- Classification cost increased by approximately 20.29%.
- Mean false positives increased to 582.2.
- Churn prevalence increased from 26.54% to 38.77%.
- Cost per customer was 0.5353 ± 0.0143.

Although recall and F1-score increased, the model demonstrated reduced discrimination performance and higher classification costs. Changes in population composition and churn prevalence must be considered when interpreting these metrics.

### Overall Robustness Comparison

| Scenario | Highest Tested Level | ROC-AUC Drop | Relative Cost Increase |
|---|---|---:|---:|
| Gaussian Noise | 30% of development standard deviation | 0.0085 | 1.75% |
| Missing Values | 30% | 0.0300 | 13.40% |
| Distribution Shift | 90% monthly contracts | 0.0649 | 20.29% |

Distribution shift produced the largest observed degradation in ROC-AUC and classification cost, followed by missing values. Gaussian noise produced the smallest observed degradation.

### Limitations

- Missing values were simulated randomly and may not represent real-world missingness mechanisms.
- Gaussian noise represents artificial numerical measurement errors and may introduce unrealistic combinations of numerical features.
- Distribution shift was simulated using resampling rather than independent data collected from a different population or time period.
- Changes in churn prevalence affect the interpretation of performance metrics and classification costs.
- Five repetitions provide a limited estimate of variability.
- Error bars represent standard deviations across repetitions, not confidence intervals.
- The severity levels of different robustness scenarios are not directly equivalent.
- Business error costs are assumed rather than derived from actual financial records.

### Practical Recommendations

- Monitor missing feature rates before generating predictions.
- Validate numerical inputs to reduce measurement and recording errors.
- Monitor changes in customer contract distributions and churn prevalence.
- Reassess model performance when substantial distribution changes occur.
- Evaluate any future retraining or threshold adjustments using new validation data.

### Conclusion

The selected Random Forest classifier achieved a holdout test ROC-AUC of 0.8422 and recall of 0.8824, with an assumed classification cost of 0.4450 per customer.

The classifier demonstrated relatively strong robustness against numerical noise but was more sensitive to missing feature values and changes in customer population composition. The results highlight the importance of data quality monitoring and periodic model evaluation in practical deployment.

### Output Files

- `results/tasneem/robustness_all_runs.csv`
- `results/tasneem/robustness_summary.csv`
- `results/tasneem/missing_values_performance.png`
- `results/tasneem/missing_values_cost.png`
- `results/tasneem/gaussian_noise_performance.png`
- `results/tasneem/gaussian_noise_cost.png`
- `results/tasneem/distribution_shift_performance.png`
- `results/tasneem/distribution_shift_cost.png`

**Execution status:** All robustness scenarios completed successfully. The selected model and decision threshold remained unchanged.

## Error Analysis – Final Random Forest Classifier (Tasneem)

### Objective

Identify customer segments associated with classification errors and investigate the limitations of the selected classifier on the holdout test set.

### Methodology

- Selected classifier: Random Forest.
- Fixed decision threshold: 0.18.
- Holdout test set: 1,409 customers.
- Model configuration remained unchanged from Experiments 4 and 5.
- Prediction outcomes were divided into true positives, true negatives, false positives, and false negatives.
- Subgroup analysis was performed using contract type, tenure, monthly charges, internet service, technical support, and payment method.
- False positive rates and false negative rates were calculated separately for each subgroup.

### Overall Classification Results

| Prediction Outcome | Count |
|---|---:|
| True Positives | 330 |
| True Negatives | 628 |
| False Positives | 407 |
| False Negatives | 44 |

The results were consistent with the clean test evaluation performed in Experiment 5.

### Error Analysis by Contract Type

| Contract | Customers | FP | FN | FPR | FNR |
|---|---:|---:|---:|---:|---:|
| Month-to-month | 773 | 346 | 18 | 0.7793 | 0.0547 |
| One year | 300 | 55 | 17 | 0.2083 | 0.4722 |
| Two year | 336 | 6 | 9 | 0.0183 | 1.0000 |

Month-to-month customers exhibited a high false positive rate but a relatively low false negative rate.

The model failed to identify all nine actual churners with two-year contracts. However, the small number of churners in this subgroup limits the reliability of general conclusions.

### Error Analysis by Tenure

| Tenure | Customers | FPR | FNR |
|---|---:|---:|---:|
| 0–12 months | 449 | 0.7009 | 0.0512 |
| 13–24 months | 206 | 0.5890 | 0.0500 |
| 25–48 months | 304 | 0.3625 | 0.2344 |
| 49–72 months | 450 | 0.1687 | 0.4286 |

False positive rates decreased as customer tenure increased, while false negative rates generally increased.

The classifier was more successful at detecting churn among relatively new customers than among long-term customers.

### Error Analysis by Monthly Charges

| Monthly Charges | Customers | FPR | FNR |
|---|---:|---:|---:|
| Low (35 or below) | 349 | 0.1336 | 0.2857 |
| Medium (above 35 to 70) | 362 | 0.4307 | 0.1591 |
| High (above 70) | 698 | 0.5463 | 0.0738 |

Customers with higher monthly charges exhibited higher false positive rates and lower false negative rates.

### Additional Subgroup Findings

| Customer Segment | FPR | FNR |
|---|---:|---:|
| Fiber optic internet | 0.7008 | 0.0516 |
| No internet service | 0.0836 | 0.4800 |
| No technical support | 0.6973 | 0.0415 |
| Technical support available | 0.2836 | 0.3333 |
| Electronic check payment | 0.7239 | 0.0583 |

Several customer segments exhibited high false positive rates. These characteristics may overlap, and their individual causal effects cannot be established through descriptive subgroup analysis.

### Numerical Feature Analysis

| Prediction Outcome | Mean Tenure | Mean Monthly Charges | Mean Churn Score |
|---|---:|---:|---:|
| TP | 13.6697 | 74.1300 | 0.5280 |
| TN | 46.4554 | 52.8633 | 0.0648 |
| FP | 23.6806 | 73.4353 | 0.3853 |
| FN | 37.4091 | 62.5455 | 0.1153 |

False-negative customers had substantially longer average tenure than correctly identified churners.

False-positive customers had average monthly charges similar to true-positive customers. This indicates that some correctly and incorrectly classified customers share similar characteristics.

### Score Distribution Analysis

The predicted churn score distributions demonstrated overlap between true-positive and false-positive customers, as well as between true-negative and false-negative customers.

The selected threshold of 0.18 prioritizes churn detection under the assumed asymmetric classification costs. However, this results in a substantial number of false-positive predictions.

The predicted scores should not be interpreted as independently validated, calibrated churn probabilities.

### Limitations

- Subgroup analysis identifies associations rather than causal relationships.
- Some customer segments contain relatively few churners.
- Customer characteristics may be correlated.
- Tenure and monthly charge intervals were selected for descriptive analysis.
- Error costs are based on assumed business values.
- Findings are specific to the evaluated holdout dataset.
- No model parameters or thresholds were modified based on test results.

### Future Improvements

- Investigate additional features related to long-term customer dissatisfaction.
- Collect more churn examples from underrepresented customer segments.
- Investigate probability calibration using appropriate validation data.
- Evaluate subgroup-specific decision strategies using new validation and test datasets.
- Monitor customer population changes after deployment.

### Conclusion

The error analysis revealed that classification performance varies considerably across customer segments. The selected Random Forest classifier demonstrated strong churn detection among customers with short tenure and month-to-month contracts but weaker detection among customers with long tenure and long-term contracts.

These findings provide practical guidance for future improvements without compromising the independence of the completed holdout evaluation.

### Output Files

- `results/tasneem/error_group_summary.csv`
- `results/tasneem/error_numeric_summary.csv`
- `results/tasneem/error_by_contract.png`
- `results/tasneem/error_by_tenure_group.png`
- `results/tasneem/error_by_charge_group.png`
- `results/tasneem/error_score_distribution.png`

Individual prediction and error records were also generated locally for detailed analysis.

**Execution status:** Error analysis completed successfully. The selected classifier and decision threshold remained unchanged.

## Final Model Export and Verification (Tasneem)

### Objective

Export the selected Random Forest classifier and its optimized decision threshold for integration into the customer churn decision support application.

### Final Configuration

- Classifier: Random Forest.
- Number of estimators: 200.
- Maximum depth: 10.
- Minimum samples per leaf: 10.
- Random seed: 42.
- Decision threshold: 0.18.
- Development samples: 4,507.
- Holdout test samples: 1,409.

The complete preprocessing and classification pipeline was saved without changing the previously selected model configuration or decision threshold.

### Verification Results

| Verification | Status |
|---|---|
| Validation reproducibility | Passed |
| Holdout test reproducibility | Passed |
| Model serialization | Passed |
| Model reloading | Passed |
| Prediction consistency | Passed |
| Threshold consistency | Passed |
| Single-customer prediction | Passed |

### Final Test Performance

| Metric | Result |
|---|---:|
| Accuracy | 0.6799 |
| Precision | 0.4478 |
| Recall | 0.8824 |
| F1-score | 0.5941 |
| ROC-AUC | 0.8422 |
| True Negatives | 628 |
| False Positives | 407 |
| False Negatives | 44 |
| True Positives | 330 |
| Total classification cost | 627 |
| Cost per customer | 0.4450 |

### Deployment Considerations

The exported pipeline includes the preprocessing transformations and trained classifier, allowing the application to process customer features directly.

The application must use the optimized threshold of 0.18 instead of the default threshold of 0.5. Predicted scores must be presented as churn risk scores rather than independently validated, calibrated probabilities.

The exported model size is approximately 1,275.75 KB.

### Output Files

- `models/model.joblib`
- `models/threshold.json`
- `results/tasneem/final_test_metrics.csv`
- `src/tasneem_final_model.py`

**Execution status:** Final model export and verification completed successfully. Application integration testing remains pending.
| 2026-12-10 | Nour | KNN from scratch | KNNScratch vs sklearn KNeighborsClassifier (brute, Euclidean), same scaled inputs, train split 80/20 into train/validation, k = 1, 5, 15 | Predictions match 100% (k=1), 99.91% (k=5), 100% (k=15). All score differences are ties at the k-th neighbour distance | Yes | Mine is about 50x slower (Python loop over samples). Ties come from duplicate rows found in EDA |

| 2026-12-10 | Nour | Exp 1: raw vs scaled | KNN scratch, KNN sklearn (k=15), SVM RBF, Decision Tree (control); 5-fold CV on train; StandardScaler on numeric features vs none | KNN: recall 0.397 -> 0.565, F1 0.490 -> 0.585, AUC 0.782 -> 0.824. SVM: recall 0.000 -> 0.502, F1 0.000 -> 0.577, AUC 0.791 -> 0.798. Tree: identical (F1 0.565, AUC 0.829) | Scaled kept | Raw: TotalCharges is 99.97% of the squared distance, so distance-based models effectively use one feature. Scaled: each numeric feature is about 9%. Tree is unaffected (splits on one feature at a time) |
| 2026-12-10 | Nour | Exp 1 (failure case) | SVM RBF on raw features | Recall 0, predicts "stay" for everyone, yet AUC 0.791 | No | Ranking still partly correct but the default threshold falls in the wrong place. Shows why recall/F1 must be reported, not AUC alone |

| 2026-12-10 | Nour | Exp 2: feature subsets | All 45 columns vs manual EDA subset (drop gender, PhoneService, MultipleLines, TotalCharges; 37 cols) vs SelectKBest mutual information k=15 vs PCA 95% variance (18 components); KNN k=15 and Logistic Regression; 5-fold CV on train; selection/PCA inside pipeline | LR AUC: all 0.846, manual 0.844, MI 0.841, PCA 0.841. LR F1: 0.593 / 0.594 / 0.584 / 0.585. KNN AUC: 0.824 / 0.820 / 0.825 / 0.820 | Manual subset proposed | All differences < 0.02, close to fold-to-fold variation. Same performance with fewer inputs. MI ranking independently confirms EDA: top = Contract month-to-month, tenure; gender and PhoneService MI = 0 |
| 2026-12-10 | Nour | Exp 2 (limitations) | SelectKBest MI and PCA | MI kept 5 redundant "No internet service" columns; PCA components mix all features | No | MI scores each column alone, so it cannot detect redundancy. PCA keeps performance but loses interpretability, which matters for a decision-support system |