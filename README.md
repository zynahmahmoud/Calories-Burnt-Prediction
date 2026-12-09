# ⚡ FITPULSE AI
## Calories Burned Prediction Using Machine Learning

An educational regression project that estimates workout calories from seven inputs. The Gradio app runs all six trained models on each new input and ranks them by recorded test RMSE. It was successfully run in Google Colab and on Windows (Python 3.12.10).

## Quick start (Windows)

Clone the private repository using GitHub Desktop (authorized access required). Open the project folder in a terminal and install dependencies once:

```cmd
python -m pip install -r requirements.txt
```

Double-click `Run_FITPULSE.bat`, or run `python App/app.py` and open the local URL printed in the terminal. Keep the terminal open during the demo. No training or Colab connection is needed. Use only trusted project model files. The app needs both `Models/fitpulse_models_portable.pkl` and `Models/xgboost_model.json`.

## Dataset and workflow

15,000 records, nine original columns; shared 80/20 split (12,000 training / 3,000 test), random_state=42. Inputs: Gender, Age (years), Height (cm), Weight (kg), Duration (minutes), Heart_Rate (bpm), Body_Temp (°C). Target: Calories. User_ID and derived BMI are excluded from model inputs. The encoder and scaler are fitted on training data; simple linear regression uses scaled Duration only, multiple linear regression uses scaled features, and tree-based models use encoded features. EDA, preprocessing, basic training, bonus training, GridSearchCV (five-fold CV for four tree models), evaluation and integration are documented in the notebooks.

## Recorded test performance

| Model | Category | RMSE before | RMSE final | MSE final | R² final |
|---|---|---:|---:|---:|---:|
| Simple Linear Regression | Basic | 18.57528 | 18.57528 | 345.04099 | 0.91450 |
| Multiple Linear Regression | Basic | 11.48894 | 11.48894 | 131.99575 | 0.96729 |
| Decision Tree | Basic | 5.33682 | 5.07508 | 25.75644 | 0.99362 |
| Random Forest | Basic | 2.67877 | 2.64684 | 7.00575 | 0.99826 |
| XGBoost | Bonus | 1.75141 | 1.53722 | 2.36306 | 0.99941 |
| Extra Trees | Bonus | 2.23345 | 2.22009 | 4.92879 | 0.99878 |

- **Best original basic model:** Random Forest (RMSE 2.67877, R² 0.99822).
- **Best tuned basic model:** Random Forest (RMSE 2.64684).
- **Best bonus and overall model:** XGBoost (RMSE 1.53722, R² 0.99941).

Lower MSE/RMSE and higher R² indicate better recorded performance. R² is not accuracy. These are reported shared-test results, not an independent external validation after model selection. The application uses recorded evaluation metrics for ranking and computes new calorie estimates for each input. Educational estimates, not medical advice.

![Final RMSE comparison](Results/final_rmse_comparison.png)

## Application preview

![FITPULSE AI interface](Results/gui_main_interface.png)

![Six-model comparison](Results/gui_model_comparison.png)

## Repository structure

```text
App/app.py
Models/
  best_random_forest_model.pkl
  best_xgboost_model.pkl
  fitpulse_models_portable.pkl
  xgboost_model.json
Notebooks/
  01_EDA.ipynb
  02_Preprocessing.ipynb
  03_Linear_Models.ipynb
  04_Tree_Models.ipynb
  05_Bonus_Models.ipynb
  06_Model_Evaluation.ipynb
  07_Final_Integration.ipynb
Results/                 # evaluation tables, plots and screenshots
requirements.txt
Run_FITPULSE.bat
.gitignore
README.md
```

The portable bundle holds five models and preprocessing objects; XGBoost is loaded separately using its native JSON format to avoid the observed Windows pickle-loading error. The two individual best-model artifacts document the category winners; they are not required by the app. Intermediate artifacts and source datasets are kept outside Git. The private repository should only contain approved deployment artifacts. Notebook training requires the original dataset and shared intermediate artifacts, which are not included in this deployment.

## Team Responsibilities

| Team member | Responsibility | Notebook / Deliverable |
|---|---|---|
| zeina / Team Leader | Bonus models, hyperparameter tuning, Gradio GUI, and final integration | `05_Bonus_Models.ipynb`, `App/app.py`, project files |
| Maryam | Exploratory Data Analysis | `01_EDA.ipynb` |
| Joseph | Data Preprocessing | `02_Preprocessing.ipynb` |
| Gad | Simple and Multiple Linear Regression | `03_Linear_Models.ipynb` |
| Habiba | Decision Tree and Random Forest | `04_Tree_Models.ipynb` |
| Basmala | Final model evaluation | `06_Model_Evaluation.ipynb` |

## Acknowledgment

Developed collaboratively by the FITPULSE AI project team.
