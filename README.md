An end-to-end Machine Learning project that predicts the market selling price of used cars based on various vehicle parameters.  
The main goals of this project are: 
1. Data Ingestion from MySQL: Stored the raw automobile dataset in a local MySQL database and created a connection script using Python and SQLAlchemy to read data safely into the analytical workspace.  
2. Data Cleaning & Fixes:  
  ● Removed extra index columns and repetitive text fields.  
  ● Cleared out duplicate rows so the model wouldn't evaluate on repeated data.  
  ● Standardized brand names, removed unwanted spaces, and fixed inconsistent casing.  
  ● Fixed illogical data errors (for example, correcting a car entry listed with 0 seats by filling in the most common seat count for that segment).  
3. Exploratory Data Analysis (EDA): Studied patterns, distributions, and correlations to see how factors like vehicle age, engine power, driven distance, and brand tier impact final selling prices.  
4. Algorithm-Specific Data Transformation: Rather than applying a generic, one-size-fits-all transformation pipeline, custom data preprocessing pipelines were engineered to align with the specific mathematical assumptions of each model family.  
  ● For Linear & Distance-Based Models (Linear Regression, SVR): Features were categorically encoded and standardized using StandardScaler to ensure features with larger numerical ranges did not dominate distance calculations.   
  ● For Native Categorical Models (CatBoost): Passed unscaled, raw categorical features directly into the model to use its native categorical handling mechanisms.  
  ● For Tree-Based Ensemble Models (XGBoost, Random Forest, Gradient Boosting): Applied ordinal/label encoding while maintaining unscaled continuous variables, allowing tree splits to operate directly on native feature boundaries and target scales.  
5. Model Building & Testing: Trained and compared multiple machine learning models—including Linear Regression, Support Vector Regression (SVR), Random Forest, Gradient Boosting, XGBoost, and CatBoost—using metrics like R2and RMSE to pick the best performer Score 
6. Pipeline Creation: Created an xgboost_pipeline combining DataCleaner, FeatureEngineer, OutlierCapper, ColumnTransformer, and XGBRegressor.
7. The Final Web App Building: Built an interactive web app using Streamlit (Smart CarValuer) so users can enter vehicle details and get an instant price estimate.  
