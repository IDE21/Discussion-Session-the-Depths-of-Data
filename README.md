# Discussion Session: The Depths of Data (Workshop)

Material from a hands-on workshop I gave on **exploratory data analysis** and **machine learning basics** in Python.

![Workshop](assets/workshop.jpg)

## Contents

| Item | What it covers |
|---|---|
| [`slides/Discussion-Session-the-Depths-of-Data.pdf`](slides/Discussion-Session-the-Depths-of-Data.pdf) | Workshop slides |
| [`Data Analysis/Data_exploratory_analysis_with_pandas.ipynb`](Data%20Analysis/Data_exploratory_analysis_with_pandas.ipynb) | EDA with pandas on a telecom customer-churn dataset (`telecom_churn.csv`): filtering, grouping, pivot tables, crosstabs and churn patterns |
| [`Machine_learning_tutoria.ipynb`](Machine_learning_tutoria.ipynb) | A beginner tour of ML on the biomechanical (orthopedic) dataset `column_2C_weka.csv`: KNN, linear/Ridge/Lasso regression, logistic regression, SVM, random forest, cross-validation, GridSearchCV, pipelines, ROC curves, then K-Means, hierarchical clustering, PCA and t-SNE |

## Run it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy jupyter
jupyter notebook
```

- The EDA notebook reads `../input/telecom_churn.csv`. Point it to `Data Analysis/telecom_churn.csv`.
- The ML notebook reads `../input/column_2C_weka.csv`, which is not included. Download it from the [UCI Vertebral Column dataset](https://archive.ics.uci.edu/dataset/212/vertebral+column), or open the notebook in Colab using the badge inside it.

## License

[MIT](LICENSE)
