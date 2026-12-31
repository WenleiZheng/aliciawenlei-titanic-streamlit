# Titanic survival: a small Streamlit app

A logistic regression on the Titanic passenger list, served with Streamlit and packaged with tests,
Docker and CI. It is a small practice project; the point is the packaging, not the model.

[![CI](https://github.com/WenleiZheng/aliciawenlei-titanic-streamlit/actions/workflows/ci.yml/badge.svg)](https://github.com/WenleiZheng/aliciawenlei-titanic-streamlit/actions/workflows/ci.yml)

![Cross-validated accuracy and ROC AUC of the model and two baselines](docs/evaluation.png)

## In 30 seconds

| | |
|---|---|
| **Problem** | Serve a small model so that preprocessing is the same in evaluation and in the app. |
| **Approach** | Logistic regression in one scikit-learn Pipeline, compared with two baselines and served with Streamlit. |
| **Finding** | Accuracy is 0.794 against 0.787 for sex alone, while ROC AUC rises from 0.767 to 0.850. |
| **Limit** | A practice project on 891 passengers, with no hyperparameter search or held-out test set. |

## Result

10 x 5-fold cross-validation on 891 passengers ([results/evaluation.json](results/evaluation.json)):

| | Accuracy | ROC AUC |
|---|---:|---:|
| Always predict "did not survive" | 0.616 | 0.500 |
| Sex only | 0.787 | 0.767 |
| Class, sex, age, family aboard, fare | 0.794 | 0.850 |

The extra features hardly change accuracy over sex alone (0.787 to 0.794). What they add is better
ranking of passengers by risk, which shows in the AUC.

## Run

Python 3.11.

```bash
pip install -r requirements.txt
ruff check .
pytest -q
python evaluate.py
streamlit run app/main.py       # http://localhost:8501
```

Or with Docker:

```bash
docker build -t titanic-app .
docker run --rm -p 8501:8501 titanic-app
```

## Design

- Imputation, scaling and encoding are steps of one scikit-learn `Pipeline`, so cross-validation fits them on training folds only and the app applies the same steps at prediction time.
- The app trains on start-up and caches the model. With 891 rows that is quick and avoids shipping a pickled model.

## Limitations

- No hyperparameter search, feature engineering (titles, cabin, ticket groups) or held-out test set beyond cross-validation.
- The probabilities have not been checked for calibration.
- Data: the public 891-row Titanic training set as used in Kaggle's introductory competition.
