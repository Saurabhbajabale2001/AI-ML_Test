# Scenario 5: Hyperparameter Tuning
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.metrics import classification_report, accuracy_score
import pandas as pd
import numpy as np

# Create sample dataset
print("Creating sample dataset...")
X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, 
                          n_redundant=10, n_classes=2, random_state=42)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                    random_state=42, stratify=y)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")
print(f"Number of features: {X_train.shape[1]}")

# Define parameter grid as specified in the task
param_grid = {
    'max_depth': [3, 5, 7],
    'n_estimators': [50, 100]
}

print(f"\nParameter grid: {param_grid}")
print(f"Total combinations to test: {len(param_grid['max_depth']) * len(param_grid['n_estimators'])}")

# Initialize Random Forest classifier
rf = RandomForestClassifier(random_state=42)

# Perform GridSearchCV
print("\nPerforming GridSearchCV with 5-fold cross-validation...")
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,                    # 5-fold cross-validation
    scoring='accuracy',      # Optimization metric
    n_jobs=-1,              # Use all available processors
    verbose=1               # Show progress
)

# Fit the grid search
grid_search.fit(X_train, y_train)

# Display results
print("\n" + "="*50)
print("GRID SEARCH RESULTS:")
print("="*50)

print(f"Best parameters found: {grid_search.best_params_}")
print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

# Get the best model
best_model = grid_search.best_estimator_

# Evaluate on test set
y_pred = best_model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)

print(f"Test set accuracy: {test_accuracy:.4f}")

# Display all parameter combinations and their scores
print("\n" + "="*50)
print("ALL PARAMETER COMBINATIONS:")
print("="*50)

results_df = pd.DataFrame(grid_search.cv_results_)

# Create a readable summary of all combinations
for i in range(len(results_df)):
    max_depth = results_df.iloc[i]['param_max_depth']
    n_estimators = results_df.iloc[i]['param_n_estimators']
    mean_score = results_df.iloc[i]['mean_test_score']
    std_score = results_df.iloc[i]['std_test_score']
    
    print(f"max_depth={max_depth}, n_estimators={n_estimators}: "
          f"{mean_score:.4f} (+/- {std_score*2:.4f})")

# Detailed classification report
print("\n" + "="*50)
print("CLASSIFICATION REPORT ON TEST SET:")
print("="*50)
print(classification_report(y_test, y_pred))

# Parameter analysis
print("\n" + "="*50)
print("PARAMETER ANALYSIS:")
print("="*50)

# Analyze max_depth impact
print("max_depth impact:")
depth_analysis = results_df.groupby('param_max_depth')['mean_test_score'].agg(['mean', 'std'])
for depth, row in depth_analysis.iterrows():
    print(f"  max_depth={depth}: {row['mean']:.4f} (+/- {row['std']:.4f})")

print("\nn_estimators impact:")
# Analyze n_estimators impact
estimators_analysis = results_df.groupby('param_n_estimators')['mean_test_score'].agg(['mean', 'std'])
for n_est, row in estimators_analysis.iterrows():
    print(f"  n_estimators={n_est}: {row['mean']:.4f} (+/- {row['std']:.4f})")

# Feature importance from best model
print("\n" + "="*50)
print("TOP 10 FEATURE IMPORTANCES:")
print("="*50)

feature_importance = best_model.feature_importances_
top_features_idx = np.argsort(feature_importance)[-10:][::-1]

for i, idx in enumerate(top_features_idx):
    print(f"Feature {idx:2d}: {feature_importance[idx]:.4f}")

print("\n" + "="*50)
print("SUMMARY:")
print("="*50)
print(f"✓ Tested {len(param_grid['max_depth']) * len(param_grid['n_estimators'])} parameter combinations")
print(f"✓ Best parameters: max_depth={grid_search.best_params_['max_depth']}, "
      f"n_estimators={grid_search.best_params_['n_estimators']}")
print(f"✓ Cross-validation accuracy: {grid_search.best_score_:.4f}")
print(f"✓ Test set accuracy: {test_accuracy:.4f}")
print(f"✓ Model is ready for deployment")