<div align="center">

# Finding Donors: Income Classification on Census Data

**Supervised learning on 45,222 census records: a tuned decision tree identifies likely donors with 85.5% accuracy, optimized for precision with F0.5**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Data](https://img.shields.io/badge/data-UCI%20Census-555555)

</div>

A charity wants to send its fundraising letters to people likely to earn more than $50,000 a year, since they're the most likely to donate. Mailing someone who won't donate costs money, so a false positive is worse than a missed donor. This project builds a classifier for that decision from 1994 US Census data, compares three model families, tunes the best one for precision, and checks how much a smaller, simpler model gives up.

## At a glance
| | |
|---|---|
| **Problem** | Predict whether a person earns over $50K from census attributes, where precision matters more than recall. |
| **Approach** | Transform and scale the features, compare logistic regression, an SVM and a decision tree on accuracy, F0.5 and training time, then tune the tree with a grid search scored on F0.5. |
| **Result** | Tuned decision tree: **0.8549 accuracy, 0.7188 F0.5**, against a 0.7522 majority-class baseline. Using only the top 5 features keeps 0.8500 / 0.7140. |
| **Stack** | Python, scikit-learn, pandas, NumPy, matplotlib, Jupyter |

## How it works
1. **Prepare the data.** Log-transform the heavily skewed capital-gain and capital-loss features, min-max scale the numeric features, and one-hot encode the categorical ones, for 62 features in total.
2. **Set baselines.** A naive model that predicts everyone earns over $50K, and the majority-class baseline that predicts no one does.
3. **Compare model families.** Train logistic regression, an SVM and a decision tree on 1%, 10% and 100% of the training data, and compare accuracy, F0.5 and training and prediction time.
4. **Tune for precision.** Grid-search the decision tree over depth, leaf count and minimum split size, ranked by F0.5 (beta = 0.5 weights precision twice as heavily as recall).
5. **Simplify.** Rank feature importance and retrain on the top 5 features to measure the accuracy cost of a much simpler model.

## Results
| Model | Accuracy | F0.5 |
|---|---:|---:|
| Naive predictor (everyone earns over $50K) | 0.2478 | 0.2917 |
| Majority-class baseline (no one does) | 0.7522 | n/a |
| Decision tree, untuned | 0.8157 | 0.6219 |
| **Tuned decision tree** | **0.8549** | **0.7188** |
| Tuned decision tree, top 5 features | 0.8500 | 0.7140 |

Tuning lifts the tree's F0.5 from 0.62 to 0.72. A handful of features carry most of the signal: a model on just the top 5 loses only half a point of accuracy, which makes it easier to explain to a non-technical team and faster to retrain.

## Design decisions
- **F0.5 as the target metric.** The cost of a wasted mailing is higher than the cost of a missed donor, so precision is weighted over recall.
- **Two baselines, not one.** "Everyone is a donor" shows the floor for F-score, and "no one is" shows the floor for accuracy, since 75% of people earn $50K or less.
- **Speed as a criterion.** The SVM was competitive on accuracy but far slower to train, which matters if the model is refreshed often.
- **Simplicity checked, not assumed.** The top-5-feature model is measured before it's recommended.

## What I'd do next
- Try gradient-boosted trees and compare them on the same F0.5 target.
- Use cross-validated estimates with confidence intervals instead of a single test split.
- Tune the decision threshold directly against the cost of a mailing.

## Files
| File | What it is |
|---|---|
| `finding_donors.ipynb` | The full analysis, with outputs |
| `census.csv`, `visuals.py` | Census data and plotting helpers |

Originally a Udacity course project (Machine Learning program); Udacity provided the base notebook and helpers, and the census data comes from the UCI Machine Learning Repository. I wrote this README in collaboration with Claude.

---
<sub>Built by <b>Shane Lester</b>. <a href="https://www.linkedin.com/in/shane-l">LinkedIn</a> · <a href="https://github.com/Shane-Lester100">GitHub</a></sub>
