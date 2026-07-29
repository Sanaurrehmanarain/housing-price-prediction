# 🏡 Ames Housing Price Prediction using XGBoost

<p align="center">
  <img src="banner.png" alt="Project Banner" width="100%">
</p>

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Latest-EC4E20?style=for-the-badge)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-6A1B9A?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Latest-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![GitHub Repo stars](https://img.shields.io/github/stars/sanaurrehmanarain/housing-price-prediction?style=for-the-badge)
![GitHub forks](https://img.shields.io/github/forks/sanaurrehmanarain/housing-price-prediction?style=for-the-badge)
![GitHub last commit](https://img.shields.io/github/last-commit/sanaurrehmanarain/housing-price-prediction?style=for-the-badge)
![GitHub repo size](https://img.shields.io/github/repo-size/sanaurrehmanarain/housing-price-prediction?style=for-the-badge)

An end-to-end **Machine Learning Regression** project that predicts residential property prices using the **Ames Housing Dataset**.

Built with **Python**, **Scikit-learn**, **XGBoost**, **SHAP**, and **Streamlit**, this project demonstrates the complete machine learning lifecycle, from exploratory data analysis and feature engineering to hyperparameter tuning, model explainability, and deployment.

The final tuned **XGBoost** model achieved an **R² score of 0.9137**, explaining over **91% of the variance** in house prices.

---

# 📌 Overview

Estimating house prices accurately is a complex regression problem influenced by numerous factors such as property size, construction quality, neighborhood, age, and amenities.

This project implements a complete end-to-end machine learning pipeline, including:

- 📊 Exploratory Data Analysis (EDA)
- 🧹 Data Cleaning & Missing Value Handling
- ⚙️ Feature Engineering
- 🤖 Model Training & Hyperparameter Tuning
- 📈 Model Evaluation
- 🧠 SHAP Explainability
- 🌐 Streamlit Web Application

---

# 🖥️ Application Preview

The project includes an interactive Streamlit application where users can enter house features and instantly receive an estimated sale price.

<p align="center">
    <img src="assets/app_screenshot.png" alt="Streamlit App" width="900">
</p>

---

# 📂 Dataset

This project uses the **Ames Housing Dataset**, one of the most widely used regression datasets for machine learning.

### Dataset Statistics

| Property | Value |
|-----------|-------|
| Observations | 1,460 |
| Features | 81 |
| Target Variable | SalePrice |
| Task | Regression |

The dataset contains detailed information about residential properties, including:

- Neighborhood
- Overall Quality
- Living Area
- Basement Features
- Garage Details
- Exterior Materials
- Lot Dimensions
- Sale Information

---

# 📊 Exploratory Data Analysis (EDA)

Extensive exploratory data analysis was performed before modeling to understand feature distributions, detect missing values, identify outliers, and uncover relationships with the target variable.

<table>
<tr>
<td align="center">
<b>Sale Price Distribution</b><br>
<img src="assets/DistributionOfSalePrice.png" width="420">
</td>

<td align="center">
<b>Missing Values Heatmap</b><br>
<img src="assets/missing_values_heatmap.png" width="420">
</td>
</tr>

<tr>
<td align="center">
<b>Sale Price vs Above Ground Living Area</b><br>
<img src="assets/SalePriceVsAboveGroundLivingArea.png" width="420">
</td>

<td align="center">
<b>Sale Price by Overall Quality</b><br>
<img src="assets/SalePriceByOverallQuality.png" width="420">
</td>
</tr>

<tr>
<td colspan="2" align="center">
<b>Top 10 Feature Correlations with Sale Price</b><br>
<img src="assets/Top10FeatureCorrelationsWithSalePrice.png" width="700">
</td>
</tr>
</table>

### Key Findings

- House prices are positively skewed.
- Overall Quality is the strongest predictor of house price.
- Above Ground Living Area has a strong positive relationship with Sale Price.
- Several features contain missing values that require appropriate imputation before training.

---

# ⚙️ Feature Engineering

Several domain-specific features were engineered to improve predictive performance and reduce redundancy.

### Engineered Features

- 🏠 House Age = YrSold − YearBuilt
- 🛁 Total Bathrooms
- 📐 Total Square Footage
- 🧹 Missing Value Imputation
- 🔤 One-Hot Encoding for Categorical Features
- ✂️ Removal of Low-Correlation Features
- 📉 Removal of Zero-Variance Features

Feature engineering expanded the feature space to approximately **230 variables**, followed by feature selection to retain **142 informative predictors**.

---

# 🤖 Model Development

Multiple regression algorithms were trained and evaluated using an **80/20 train-test split**.

The final model was selected based on predictive performance and generalization ability.

The best-performing model was:

✅ **XGBoost Regressor**

Hyperparameters were optimized using **RandomizedSearchCV**.

---

# 📈 Model Performance

### Final Model Metrics

| Metric | Score |
|---------|-------:|
| Mean Absolute Error (MAE) | 16,106.21 |
| Root Mean Squared Error (RMSE) | 25,722.54 |
| R² Score | **0.9137** |

### Model Evaluation

<p align="center">
<img src="assets/ModelEvaluationVisualizations.png" width="900">
</p>

The evaluation plots demonstrate:

- Strong agreement between predicted and actual prices.
- Residuals are approximately normally distributed.
- Minimal systematic prediction bias.

---

# 🧠 Model Explainability (SHAP)

To improve transparency, **SHAP (SHapley Additive exPlanations)** was used to explain both global feature importance and individual predictions.

<table>

<tr>
<td align="center">
<b>Top 20 Feature Importances</b><br>
<img src="assets/Top20FeatureImportances.png" width="420">
</td>

<td align="center">
<b>SHAP Summary Plot</b><br>
<img src="assets/SHAPsummaryPlot.png" width="420">
</td>
</tr>

<tr>
<td align="center">
<b>SHAP Dependence Plot</b><br>
<img src="assets/SHAPdependencePlot.png" width="420">
</td>

<td align="center">
<b>SHAP Waterfall Plot</b><br>
<img src="assets/SHAPwaterfallPlot.png" width="420">
</td>
</tr>

</table>

These visualizations reveal both **global model behavior** and **local explanations**, making the model more interpretable and trustworthy.

---

# 💼 Business Insights

The explainability analysis revealed several practical insights:

### 🏠 Overall Quality Matters Most

Construction quality contributes more to house value than nearly any other variable.

### 📐 Bigger Doesn't Always Mean More Expensive

Larger homes only command premium prices when paired with high construction quality.

### 💎 Luxury Homes Are Harder to Predict

Most large prediction errors occurred among homes priced above **$550,000**, indicating limited representation of luxury properties in the training data.

### 🔍 Explainable AI Builds Trust

SHAP explains exactly how each feature contributes to an individual prediction, transforming the model from a "black box" into an interpretable decision-support tool.

---

# 🛠️ Tech Stack

| Category | Technologies |
|-----------|--------------|
| Language | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost |
| Explainability | SHAP |
| Hyperparameter Tuning | RandomizedSearchCV |
| Web Application | Streamlit |

---

# 📁 Project Structure

```text
.
├── assets/
│   ├── app_screenshot.png
│   ├── DistributionOfSalePrice.png
│   ├── missing_values_heatmap.png
│   ├── ModelEvaluationVisualizations.png
│   ├── SalePriceByOverallQuality.png
│   ├── SalePriceVsAboveGroundLivingArea.png
│   ├── SHAPdependencePlot.png
│   ├── SHAPsummaryPlot.png
│   ├── SHAPwaterfallPlot.png
│   └── Top10FeatureCorrelationsWithSalePrice.png
│
├── app.py
├── HousingPricePrediction.ipynb
├── model.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

> Update the filenames above if they differ in your repository.

---

# 🚀 Getting Started

## 1. Clone the repository

```bash
git clone https://github.com/sanaurrehmanarain/housing-price-prediction.git

cd ames-housing-price-prediction
```

Replace the repository URL with your actual GitHub repository.

---

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Train the model (Optional)

A trained model is already included.

To retrain from scratch, open:

```text
run all notebooks 01-05
```

---

## 4. Launch the Streamlit application

```bash
streamlit run app.py
```

The application will open locally (typically at **http://localhost:8501**) where you can enter property details and receive an estimated house price.

---

# 🔮 Future Improvements

- 🗺️ Incorporate geospatial features such as latitude and longitude.
- 🏘️ Build neighborhood price embeddings.
- 🤖 Ensemble XGBoost with CatBoost and LightGBM.
- ☁️ Deploy the application on Streamlit Community Cloud or AWS.
- 🐳 Containerize the project using Docker.
- 📈 Build an automated retraining pipeline for new housing data.

---

# 🙏 Acknowledgements

This project makes use of the following open-source tools and libraries:

- Scikit-learn
- XGBoost
- SHAP
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Streamlit

---

# ⭐ Support

If you found this project useful, consider giving it a **⭐ Star** on GitHub. It helps others discover the project and supports future improvements.

## Citation

If you use this project in academic research, publications, educational
materials, or derivative works, please cite it and provide appropriate
credit to the original author.

This repository includes a `CITATION.cff` file, so GitHub provides a
**"Cite this repository"** button in the repository sidebar. You can use it
to obtain citations in BibTeX, APA, and other supported formats.

**Suggested citation:**

Arain, S. U. R. (2026). housing-price-prediction (Version 1.0) [Software].
<https://github.com/sanaurrehmanarain/housing-price-prediction>

**Author:** Sana Ur Rehman Arain

**Profession:** Data Scientist

**GitHub:** <https://github.com/sanaurrehmanarain>

**Contact:** <sana.arain.work@gmail.com>

If you build upon this work, attribution is appreciated and helps others
discover the original project.

> **Note:** The MIT License requires that the original copyright
> notice be retained in copies of the Software.

---

### 📜 License

© 2026 Sana Ur Rehman Arain. 

This project is licensed under the MIT License. See the
[LICENSE](LICENSE) file for details.

---