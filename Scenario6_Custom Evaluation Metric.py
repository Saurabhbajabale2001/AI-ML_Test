# Scenario 6: Custom Evaluation Metric - Weighted Accuracy
import numpy as np
from sklearn.metrics import confusion_matrix

def weighted_accuracy(y_true, y_pred, weights=None):
    """
    Calculate weighted accuracy where different classes have different weights.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels  
        weights: Dictionary of weights for each class {class: weight}
                Default: {0: 1, 1: 2}
    
    Returns:
        Weighted accuracy score
    """
    if weights is None:
        weights = {0: 1, 1: 2}
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    weighted_correct = 0
    total_weight = 0
    
    for true_label, pred_label in zip(y_true, y_pred):
        class_weight = weights.get(true_label, 1)
        total_weight += class_weight
        if true_label == pred_label:
            weighted_correct += class_weight
    
    return weighted_correct / total_weight if total_weight > 0 else 0

# Example usage
y_true = [0, 0, 1, 1, 0, 1]
y_pred = [0, 1, 1, 1, 0, 0]
print(f"Weighted Accuracy: {weighted_accuracy(y_true, y_pred):.3f}")
