# Sources

## Sources of ideation

The original idea used large payment and cloud systems as broad references for real-time fraud scoring, risk controls, step-up authentication, manual review, blocking, and rate limiting. This project independently reimplements those general concepts.

### Large payment and cloud companies

- **Stripe — Stripe Radar.** Real-time AI risk scoring; allow, block, review, and 3DS controls; custom rules and lists. [Stripe Radar documentation](https://docs.stripe.com/radar).
- **Visa.** Card-transaction fraud prevention, real-time risk scoring, and authorisation-time detection as publicly described by Visa. [Visa](https://www.visa.com/).
- **Mastercard.** Payment-fraud and transaction-risk programs as publicly described by Mastercard. [Mastercard](https://www.mastercard.com/).
- **PayPal.** Merchant/customer fraud protection as publicly described by PayPal. [PayPal](https://www.paypal.com/).
- **Google.** Cloud fraud-detection services and machine-learning risk patterns. [Google Cloud](https://cloud.google.com/).
- **Amazon Web Services.** Managed fraud detection and risk-scoring patterns. [AWS Fraud Detector](https://aws.amazon.com/fraud-detector/).

The links above identify the companies' public offerings. They are sources of ideation, not evidence that this implementation matches those systems or that any proprietary details were used.

## Technical references

### Models and learning

1. William L. Hamilton, Zhitao Ying, and Jure Leskovec. _Inductive Representation Learning on Large Graphs_ (GraphSAGE), NeurIPS 2017. [arXiv:1706.02216](https://arxiv.org/abs/1706.02216).
2. Michael Schlichtkrull, Thomas N. Kipf, Peter Bloem, Rianne van den Berg, Ivan Titov, and Max Welling. _Modeling Relational Data with Graph Convolutional Networks_ (R-GCN), ESWC 2018. [arXiv:1703.06103](https://arxiv.org/abs/1703.06103).
3. _Time2Vec: Learning a Vector Representation of Time_, Seyed Mehran Kazemi, Rishab Goel, Sepehr Eghbali, Jarrett Devin, Mohaz Chaplot, Hassan Pandya, David Strobelt, Carson Keerthihari. [arXiv:1907.05321](https://arxiv.org/abs/1907.05321).
4. PyTorch contributors. _PyTorch documentation_. [pytorch.org](https://pytorch.org/docs/stable/).
5. scikit-learn contributors. _scikit-learn user guide_. [scikit-learn.org](https://scikit-learn.org/stable/user_guide.html).
6. LightGBM, XGBoost, and CatBoost project documentation for optional classical baselines. [LightGBM](https://lightgbm.readthedocs.io/en/latest/), [XGBoost](https://xgboost.readthedocs.io/en/stable/), [CatBoost](https://catboost.ai/docs/en/).
7. Bradley Efron and Robert J. Tibshirani. _An Introduction to the Bootstrap_, Chapman & Hall/CRC, 1993. Basis for the percentile intervals in `ensemble_bootstrap.py`.
8. Leo Breiman. _Bagging Predictors_, Machine Learning 24, 123–140, 1996. [DOI 10.1007/BF00542178](https://doi.org/10.1007/BF00542178). Background for simple probability/rank averaging.
9. Jesse Davis and Mark Goadrich. _The Relationship Between Precision-Recall and ROC Curves_, ICML 2006, pp. 233–240. [DOI 10.1145/1143844.1143874](https://doi.org/10.1145/1143844.1143874). Rationale for AP/PR-AUC as the primary imbalanced-classification metric.

### Network and runtime

1. **ISO 8583**, _Financial transaction card originated messages — Interchange message specifications_. This implementation covers a documented practical subset, not the complete standard. [ISO](https://www.iso.org/).
2. Python contributors. _asyncio_. [Python documentation](https://docs.python.org/3/library/asyncio.html).
3. MagicStack. _uvloop_. [GitHub](https://github.com/MagicStack/uvloop).

### Datasets

1. **IEEE-CIS Fraud Detection**, Kaggle competition. Public anonymised tabular fraud benchmark; competition rules apply; no network telemetry is supplied. [Kaggle dataset page](https://www.kaggle.com/c/ieee-fraud-detection/data). Dataset creators are identified by Kaggle/IEEE-CIS on that page; no CSVs are redistributed here.
2. **PaySim**. Edgar Alonso Lopez-Rojas, Stefan Axelsson, and Dejan Baca. _Analysis of fraud controls using the PaySim financial simulator_, International Journal of Simulation and Process Modelling, 2018. [DOI 10.1504/ijspm.2018.093756](https://doi.org/10.1504/ijspm.2018.093756). Original dataset page: [ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1). PaySim is synthetic mobile-money data, not real payment telemetry.
3. **ULB credit-card fraud**, Kaggle `mlg-ulb/creditcardfraud`. PCA-transformed transaction data with `Time`, `Amount`, `V1`–`V28`, and `Class`; no real card/device/merchant/IP fields. [Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). A public `creditcard.csv` copy was downloaded from [David-Egea/Creditcard-fraud-detection](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection), whose metadata says it was downloaded from the Kaggle original. The downloaded file has 284,807 data rows and SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. Review dataset terms; no CSVs are redistributed in this repository.
4. **Project synthetic stream**, `src/finnet/data/synthetic.py`. Original deterministic generator for this project; no external source or real payment data. Current performance is in `docs/PERFORMANCE.md`.
5. **FinNet adapters**, `src/finnet/data/`. Local dataset adapters are original code; derived pseudo-entities are not recovered real-world identities.

The recorded PaySim/ULB external results in `docs/PERFORMANCE.md` cite the project's recorded sampling protocol; they are not reproductions of claims in the cited papers.

## Copyright and plagiarism

Project code and project prose are original reimplementations and explanations, not copied source from the referenced companies, papers, or datasets. No third-party source files are vendored in the markdown documentation. Referenced datasets and third-party libraries retain their own licences; see `LICENSE` for project code and the linked dataset/library terms. Academic citation does not by itself establish code or dataset licensing.

No automated plagiarism result is asserted. Before submission, run the institution-approved plagiarism checker, verify citation style, remove generated artifacts, and confirm that no personal data or secrets are included.
