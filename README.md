# Support-Vector-Machine-SVM-
# Home Loan Approval Prediction with SVM

This project uses a **Support Vector Machine (SVM)** classifier to predict whether a home loan application is likely to be approved. It covers data cleaning, model training in a Jupyter notebook, and a small Flask web app, **Loan Prism**, for trying predictions interactively.

## Dataset

The data comes from the [Home Loan Approval](https://www.kaggle.com/datasets/rishikeshkonapure/home-loan-approval) dataset on Kaggle. The training file has 614 applications and 13 columns:

| Group | Columns |
|---|---|
| Applicant | `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed` |
| Financial | `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History` |
| Other | `Loan_ID`, `Property_Area` |
| Target | `Loan_Status` |

## Workflow

1. Load the data with `kagglehub`.
2. Fill in missing values.
3. Label-encode the categorical columns.
4. Split the data into 80% training and 20% testing (`random_state=42`).
5. Train scikit-learn's `SVC` with default settings (RBF kernel).
6. Evaluate with a classification report and save the model as `SVMmodel.pkl`.

## Project Structure

| File | Purpose |
|---|---|
| `SVMclassifier.ipynb` | Data preparation, training and evaluation |
| `SVMmodel.pkl` | Saved model |
| `app.py` | Flask app with the web interface and `/predict` endpoint |
| `requirements.txt` | Dependencies for the web app |

## Getting Started

```bash
git clone https://github.com/ATHARVA9777/Support-Vector-Machine-SVM-.git
cd Support-Vector-Machine-SVM-
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

To run the notebook, install the extra packages as well:

```bash
pip install jupyter matplotlib seaborn kagglehub
```

## Current Results and Limitations

The model scores **65% accuracy** on the 123 test applications, but it predicts "approved" for every one of them. This equals the share of approved loans in the test set (80 of 123), so the model has not yet learned to identify rejections. It is a learning project and should not be used for real lending decisions.

## Future Improvements

- Scale the numeric features, since SVMs are sensitive to differences in scale.
- Remove `Loan_ID`, which is only an identifier.
- Tune `C`, `gamma` and the kernel, and try `class_weight="balanced"`.
- Use a scikit-learn `Pipeline` so training and the app share the same preprocessing.
- Pin the scikit-learn version so the saved model loads reliably.
