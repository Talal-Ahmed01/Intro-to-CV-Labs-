<div align="center">

# Comparative Implementation of Machine Learning Regression Algorithms

**Name:** Talal Ahmed Tarar
**Registration No:** FA23-BAI-031
**Program:** BS Artificial Intelligence, COMSATS University Islamabad, Wah Campus

</div>

---

## 1. Objective

The goal of this assignment is to solve one prediction problem with six different regression algorithms and compare them fairly. The problem is predicting the median house value of a California district. Every model uses the same dataset, the same input features, the same target variable, and the same 80:20 train/test split. Each model is scored with MAE, MSE, RMSE and R².

The notebook with all code and outputs is `Assignment04_Lab10.ipynb` in this repository.

## 2. Dataset

| Item | Detail |
|---|---|
| Name | California Housing Prices (Kaggle, `housing.csv`) |
| Rows | 20,640 districts |
| Target | `median_house_value` (in US dollars) |
| Numeric features | longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households, median_income |
| Categorical feature | ocean_proximity (one-hot encoded into 4 columns) |
| Total input features after encoding | 12 |

## 3. Preprocessing

The same steps were applied once and shared by all six models, so that no model gets an advantage from different data handling.

1. **Missing values:** `total_bedrooms` had missing entries, which were filled with the column median. The median was chosen because it is not pulled around by extreme districts.
2. **Categorical encoding:** `ocean_proximity` was one-hot encoded with `drop_first=True` to avoid a redundant column.
3. **Train/test split:** 80% training (16,512 rows) and 20% testing (4,128 rows) using `random_state=42`.
4. **Feature scaling:** `StandardScaler` was fitted on the training set only and then applied to the test set, which prevents information from the test data leaking into training. Scaling is essential for Linear Regression, KNN and the Neural Network, and it does no harm to the tree-based models.

## 4. Models and Settings

| # | Algorithm | Library class | Main settings |
|---|---|---|---|
| 1 | Linear Regression | `LinearRegression` | Default |
| 2 | Decision Tree | `DecisionTreeRegressor` | `max_depth=10` |
| 3 | Random Forest | `RandomForestRegressor` | `n_estimators=100` |
| 4 | Neural Network | `MLPRegressor` | Hidden layers (64, 32), early stopping, target scaled internally |
| 5 | XGBoost | `XGBRegressor` | `n_estimators=300`, `learning_rate=0.1`, `max_depth=6` |
| 6 | KNN | `KNeighborsRegressor` | `n_neighbors=5` |

All models use `random_state=42` where the algorithm has a random component. The tree depth of the single Decision Tree was capped at 10 so it does not simply memorize the training data. The Neural Network scales the target value internally because house prices in the hundreds of thousands make gradient-based training unstable otherwise. Predictions are converted back to dollars before scoring, so its metrics are directly comparable to the others.

## 5. Evaluation Metrics

For n test samples, actual values y and predicted values ŷ:

- **MAE** = (1/n) Σ |y − ŷ|, the average absolute error in dollars.
- **MSE** = (1/n) Σ (y − ŷ)², the average squared error, which punishes large mistakes heavily.
- **RMSE** = √MSE, the typical error size in dollars.
- **R²** = 1 − Σ(y − ŷ)² / Σ(y − ȳ)², the share of the variation in house prices that the model explains. A value of 1 is perfect.

## 6. Comparative Performance Table

Results on the 20% test set, sorted from best to worst by R².

| Rank | Model | MAE | MSE (×10⁹) | RMSE | R² Score |
|:---:|:---|---:|---:|---:|---:|
| 1 | **XGBoost** | **30,582.49** | **2.1087** | **45,920.28** | **0.8391** |
| 2 | Random Forest | 31,631.02 | 2.4019 | 49,008.79 | 0.8167 |
| 3 | Neural Network | 36,395.75 | 2.9364 | 54,188.36 | 0.7759 |
| 4 | KNN | 40,854.40 | 3.7659 | 61,367.04 | 0.7126 |
| 5 | Decision Tree | 40,766.51 | 3.7819 | 61,497.16 | 0.7114 |
| 6 | Linear Regression | 50,670.74 | 4.9085 | 70,060.52 | 0.6254 |

MAE and RMSE are in US dollars. KNN and the Decision Tree are nearly tied on R² and RMSE, while the Decision Tree is slightly ahead on MAE.

## 7. Actual vs Predicted Values

![Actual vs Predicted](actual_vs_predicted.png)

In each plot the red dashed line is a perfect prediction. The closer the points sit to that line, the better the model.

**What the plots show:**

- **Linear Regression** has the widest spread and even predicts negative prices for a few districts, which is impossible in reality. A straight line cannot capture the curved relationship between location, income and price.
- **Decision Tree** shows horizontal stripes. A tree predicts one fixed value per leaf, so many different houses receive exactly the same prediction.
- **Random Forest** and **XGBoost** cluster tightly around the red line, with XGBoost showing the narrowest band across the full price range.
- **Neural Network** follows the line well for low and mid prices but spreads out for expensive districts.
- **KNN** is noisier than the ensembles because each prediction depends only on five neighbours.
- In every plot there is a vertical column of points at an actual value of 500,000. The dataset caps house values at this limit, so all the most expensive districts share one recorded price. Every model underestimates these districts to some degree, and this cap is part of what limits the achievable R².

## 8. Strengths and Limitations

| Algorithm | Strengths | Limitations |
|---|---|---|
| **Linear Regression** | Very fast, simple, and easy to interpret through its coefficients. Good baseline. | Assumes a straight-line relationship, so it misses non-linear patterns. Can output impossible values such as negative prices. Sensitive to outliers. |
| **Decision Tree** | Easy to visualize and explain. Handles non-linear patterns and needs no scaling. | Single trees overfit easily and are unstable. Predictions come in coarse steps, as seen in the stripes on the plot. |
| **Random Forest** | Averages many trees, which cuts overfitting and gives stable accuracy. Handles non-linear data well with little tuning. | Slower and heavier than one tree. Harder to interpret. Cannot predict beyond the range of the training targets. |
| **Neural Network** | Can learn complex non-linear relationships. Flexible architecture. | Needs scaled inputs and careful setup. Sensitive to hyperparameters and random initialization. Behaves like a black box. |
| **XGBoost** | Builds trees one after another, each fixing the previous errors. Very high accuracy on tabular data. Includes built-in regularization. | Has many hyperparameters to tune. Can overfit if settings are careless. Less transparent than a single tree. |
| **KNN** | Simple idea with no training phase. Captures local patterns naturally. | Slow at prediction time on large data. Depends heavily on feature scaling and on the choice of k. Struggles with noisy features. |

## 9. Conclusion

**XGBoost is the best-performing algorithm in this experiment.** It achieved the highest R² of 0.8391, meaning it explains about 84% of the variation in house prices. It also produced the lowest MAE (about \$30,582), the lowest MSE and the lowest RMSE (about \$45,920) of all six models.

Compared with the weakest model, Linear Regression, XGBoost reduced the RMSE from about \$70,061 to \$45,920, an improvement of roughly 34%. Random Forest came a close second, only about \$1,000 behind on MAE, which confirms that tree ensembles suit this dataset.

The ranking makes sense given the data. House prices depend on location, income and neighbourhood in a non-linear way, with strong interactions between latitude, longitude and median income. Models that can represent such interactions (XGBoost, Random Forest, Neural Network) clearly beat the straight-line model. XGBoost edges out Random Forest because boosting corrects the remaining errors step by step instead of averaging independent trees.

**Limitations of this study.** The hyperparameters were set to reasonable defaults rather than fully tuned, and results come from a single train/test split. Tuning with cross-validation could change the gaps between models, particularly for the Neural Network and KNN. The price cap at 500,000 also limits all models equally.

## 10. Files in this Repository

| File | Description |
|---|---|
| `Assignment04_Lab10.ipynb` | Google Colab notebook with all code and outputs |
| `actual_vs_predicted.png` | Actual vs predicted plots for all six models |
| `Results.md` | This report |
