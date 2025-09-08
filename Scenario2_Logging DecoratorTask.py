# Scenario 2: Logging Decorator
import time
import functools

def log_execution_time(func):
    """
    Decorator that logs the time taken to execute a function.
    
    Args:
        func: The function to be decorated
        
    Returns:
        Wrapper function that logs execution time
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        
        # Execute the original function
        result = func(*args, **kwargs)
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        print(f"Function '{func.__name__}' executed in {execution_time:.6f} seconds")
        
        return result
    
    return wrapper

# Sample function to test the decorator
@log_execution_time
def calculate_sum(n):
    """
    Calculate the sum of numbers from 1 to n.
    
    Args:
        n: Upper limit for sum calculation
        
    Returns:
        Sum of numbers from 1 to n
    """
    return sum(range(1, n + 1))

# Alternative implementation using mathematical formula
@log_execution_time
def calculate_sum_formula(n):
    """
    Calculate sum using mathematical formula: n * (n + 1) / 2
    """
    return n * (n + 1) // 2

# Test the decorated functions
print("Scenario 2 - Logging Decorator:")
result1 = calculate_sum(1000000)
print(f"Sum of 1 to 1,000,000: {result1}")

result2 = calculate_sum_formula(1000000)
print(f"Sum using formula: {result2}")

# Test with smaller number to see difference
print("\nTesting with smaller number:")
result3 = calculate_sum(100)
print(f"Sum of 1 to 100: {result3}")

result4 = calculate_sum_formula(100)
print(f"Sum using formula: {result4}")


# Scenario 3: Missing Value Handling
import pandas as pd
import numpy as np
from scipy import stats

def handle_missing_income(df, column_name='income', skewness_threshold=0.5):
    """
    Handle missing values in income column based on data distribution.
    
    Args:
        df: pandas DataFrame containing the data
        column_name: name of the column to handle missing values for
        skewness_threshold: threshold for determining if data is skewed
        
    Returns:
        pandas DataFrame with missing values handled
    """
    # Create a copy to avoid modifying original data
    df_processed = df.copy()
    
    # Check if column exists
    if column_name not in df_processed.columns:
        raise ValueError(f"Column '{column_name}' not found in DataFrame")
    
    # Get non-missing values for analysis
    non_missing_values = df_processed[column_name].dropna()
    
    if len(non_missing_values) == 0:
        raise ValueError(f"No valid values found in column '{column_name}'")
    
    # Calculate skewness
    skewness = stats.skew(non_missing_values)
    
    print(f"Column: {column_name}")
    print(f"Missing values: {df_processed[column_name].isnull().sum()}")
    print(f"Skewness: {skewness:.4f}")
    print(f"Skewness threshold: {skewness_threshold}")
    
    # Decide replacement strategy based on skewness
    if abs(skewness) <= skewness_threshold:
        # Data is approximately normally distributed - use median
        replacement_value = non_missing_values.median()
        strategy = "median (normally distributed)"
        print(f"Strategy: Replace with {strategy}")
        print(f"Replacement value: {replacement_value}")
    else:
        # Data is skewed - use mode
        mode_result = non_missing_values.mode()
        if len(mode_result) > 0:
            replacement_value = mode_result.iloc[0]
            strategy = "mode (skewed distribution)"
        else:
            # Fallback to median if mode calculation fails
            replacement_value = non_missing_values.median()
            strategy = "median (fallback - mode calculation failed)"
        
        print(f"Strategy: Replace with {strategy}")
        print(f"Replacement value: {replacement_value}")
    
    # Replace missing values
    df_processed[column_name].fillna(replacement_value, inplace=True)
    
    return df_processed

# Create sample datasets for testing
print("Scenario 3 - Missing Value Handling:")
print("="*50)

# Test Case 1: Normally distributed data
np.random.seed(42)
normal_data = np.random.normal(50000, 15000, 1000)
normal_data = np.where(normal_data < 0, 0, normal_data)  # Ensure no negative incomes

# Introduce missing values
missing_indices = np.random.choice(len(normal_data), 100, replace=False)
normal_data_with_missing = normal_data.copy()
normal_data_with_missing[missing_indices] = np.nan

df_normal = pd.DataFrame({'income': normal_data_with_missing})

print("Test Case 1: Normally Distributed Data")
print("-" * 40)
df_normal_processed = handle_missing_income(df_normal)
print(f"Missing values after processing: {df_normal_processed['income'].isnull().sum()}")
print()

# Test Case 2: Skewed data (right-skewed)
np.random.seed(42)
# Create right-skewed data using exponential distribution
skewed_data = np.random.exponential(30000, 1000)

# Introduce missing values
missing_indices = np.random.choice(len(skewed_data), 100, replace=False)
skewed_data_with_missing = skewed_data.copy()
skewed_data_with_missing[missing_indices] = np.nan

df_skewed = pd.DataFrame({'income': skewed_data_with_missing})

print("Test Case 2: Skewed Data")
print("-" * 40)
df_skewed_processed = handle_missing_income(df_skewed)
print(f"Missing values after processing: {df_skewed_processed['income'].isnull().sum()}")
print()

# Test Case 3: Custom skewness threshold
print("Test Case 3: Custom Threshold (0.3)")
print("-" * 40)
df_custom_processed = handle_missing_income(df_skewed, skewness_threshold=0.3)
print(f"Missing values after processing: {df_custom_processed['income'].isnull().sum()}")
print()

# Additional utility function for comprehensive analysis
def analyze_distribution(df, column_name='income'):
    """
    Analyze the distribution of a column and provide recommendations.
    
    Args:
        df: pandas DataFrame
        column_name: column to analyze
    """
    data = df[column_name].dropna()
    
    print(f"Distribution Analysis for '{column_name}':")
    print(f"Count: {len(data)}")
    print(f"Mean: {data.mean():.2f}")
    print(f"Median: {data.median():.2f}")
    print(f"Mode: {data.mode().iloc[0] if len(data.mode()) > 0 else 'N/A'}")
    print(f"Standard Deviation: {data.std():.2f}")
    print(f"Skewness: {stats.skew(data):.4f}")
    
    if abs(stats.skew(data)) <= 0.5:
        print("Recommendation: Use median (approximately normal distribution)")
    else:
        print("Recommendation: Use mode (skewed distribution)")
    print()

# Analyze both datasets
print("Distribution Analysis:")
print("="*50)
analyze_distribution(df_normal, 'income')
analyze_distribution(df_skewed, 'income')