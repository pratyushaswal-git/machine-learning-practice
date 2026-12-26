# Machine learning practice

Classical machine learning exercises I wrote in 2019 while learning the subject: seven algorithms, mostly
with scikit-learn, and five small data projects. In December 2026 I reorganised the files and got everything
except the web scraper running on current library versions. The original commits are still in the history.

## Algorithms

Each file in [`algorithms/`](algorithms/) is a short script you can run on its own.

| Script | Data | Result |
|---|---|---|
| [`linear_regression.py`](algorithms/linear_regression.py) | House prices, lot size only | R² 0.21, mean error about 18,000 |
| [`logistic_regression.py`](algorithms/logistic_regression.py) | Breast cancer (scikit-learn) | 95.3% accuracy |
| [`svm.py`](algorithms/svm.py) | Breast cancer | 95.3% |
| [`naive_bayes.py`](algorithms/naive_bayes.py) | Breast cancer | 94.7% |
| [`knn.py`](algorithms/knn.py) (k = 1) | Breast cancer | 92.4% |
| [`decision_tree.py`](algorithms/decision_tree.py) | Breast cancer | 84.8% |
| [`kmeans.py`](algorithms/kmeans.py) | 30 points | Scatter plot of 3 clusters |
| [`apriori.py`](algorithms/apriori.py) | 22 shopping baskets | 18 association rules, written without a library |

## Projects

- **[Breast cancer comparison](projects/breast_cancer/):** five classifiers on the same split. SVM and logistic
  regression tie at 95.3%. The test set has only 171 samples, so naive Bayes at 94.7% is one sample behind.
- **[Titanic survival](projects/titanic/):** charts, missing values, one-hot encoding and logistic regression.
  78.5% accuracy on 214 test passengers.
- **[Uber data wrangling](projects/uber_data_wrangling/):** three messy files of Melbourne trips. Fixes wrong
  signs, dates and travel times; drops 30 of 119 rows as location outliers; fills 19 missing fares with a linear
  regression on distance and ride type. Cleaned files are in `output/`.
- **[Sales analysis](projects/sales_analysis/sales_analysis.ipynb):** a notebook of monthly sales by region, with
  charts. The products and prices are randomly assigned, so its product rankings aren't real findings.
- **[Flipkart scraper](projects/flipkart_scraper/):** collected 40 watch listings with BeautifulSoup. Flipkart's
  pages have changed since, so the script is kept for reference with its 2019 output.

[`extras/disappearing_man.py`](extras/disappearing_man.py) is a terminal word-guessing game from the same period.

## Run it

Needs Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python algorithms/apriori.py
python projects/titanic/survival_prediction.py
jupyter notebook projects/sales_analysis/sales_analysis.ipynb
```

Scripts that draw charts open them one at a time; close a chart to continue.

## What I'd do differently now

- Use cross-validation. Every score here comes from a single 70/30 split.
- Scale the features before KNN, SVM and logistic regression.
- Report recall as well as accuracy for the cancer data, where a missed malignant case matters most.
- Use more than lot size to predict house prices.

## Author

Built by [Pratyush](https://pratyushbuilds.com/engineering), a software engineer in Hyderabad, India.
