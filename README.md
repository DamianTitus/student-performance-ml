# Student Performance Prediction

An end-to-end machine learning project that predicts students' **math scores** from demographic attributes and reading/writing scores, packaged with a modular training/inference pipeline and a Flask web app.

## Highlights
- **Exploratory Data Analysis** on 1,000 student records (`StudentsPerformance.csv`) across 7 input features (`gender`, `race_ethnicity`, `parental_level_of_education`, `lunch`, `test_preparation_course`, `reading_score`, `writing_score`).
- **Modular ML Pipeline** split into data ingestion, transformation (`ColumnTransformer` with imputation, one-hot encoding, and scaling), and model training with 3-fold `GridSearchCV`.
- **Model Selection** comparing Linear Regression, KNN, Decision Tree, Random Forest, XGBoost, CatBoost, AdaBoost, and Gradient Boosting regressors.
- **Web Application & Deployment** served with Flask (`/predictdata`) and configured for AWS Elastic Beanstalk (`.ebextensions/python.config`).
- **Logging & Error Handling** via custom exception tracing and timestamped log files.

## Notebook Benchmark Results
Results recorded in [`notebook/Model_Training.ipynb`](notebook/Model_Training.ipynb) (test set `R²` score):

| Model | R² Score |
| --- | ---: |
| Ridge | 0.8806 |
| Linear Regression | 0.8797 |
| CatBoost Regressor | 0.8516 |
| Random Forest Regressor | 0.8501 |
| AdaBoost Regressor | 0.8473 |
| Lasso | 0.8253 |
| XGBRegressor | 0.8216 |
| K-Neighbors Regressor | 0.7839 |
| Decision Tree | 0.7411 |

## Tech Stack
Python · scikit-learn · CatBoost · XGBoost · pandas · NumPy · seaborn · dill · Flask

## Project Structure
```text
├── application.py            # Flask web app entry point
├── artifacts/                # Saved dataset splits, preprocessor.pkl, model.pkl
├── notebook/                 # EDA and model experimentation notebooks + dataset
├── src/
│   ├── components/           # data_ingestion.py, data_transformation.py, model_trainer.py
│   ├── pipeline/             # predict_pipeline.py
│   ├── exception.py          # Custom exception handler
│   ├── logger.py             # Logging configuration
│   └── utils.py              # Serialization and model evaluation helpers
├── templates/                # HTML views for the Flask app
├── .ebextensions/            # AWS Elastic Beanstalk WSGI config
├── requirements.txt
└── setup.py
```

## Quick Start
```bash
git clone https://github.com/DamianTitus/student-performance-ml.git
cd student-performance-ml

python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt

# Train pipeline and regenerate artifacts
python -m src.components.data_ingestion

# Run the Flask app
python application.py
```
Open `http://127.0.0.1:5000/predictdata` to make predictions.

## Author
**DamianTitus** — [damiantitus0@gmail.com](mailto:damiantitus0@gmail.com)
