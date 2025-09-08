# Scenario 8: Model Callbacks - EarlyStopping with Best Weights
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import tempfile
import os

def create_early_stopping_callback(patience=3, monitor='val_loss', mode='min'):
    """
    Create EarlyStopping callback that restores best weights.
    
    Args:
        patience: Number of epochs to wait for improvement
        monitor: Metric to monitor
        mode: 'min' for loss, 'max' for accuracy
    
    Returns:
        EarlyStopping callback
    """
    early_stopping = EarlyStopping(
        monitor=monitor,
        patience=patience,
        restore_best_weights=True,
        verbose=1,
        mode=mode
    )
    return early_stopping

# Alternative implementation using ModelCheckpoint for more control
def create_checkpoint_callbacks(patience=3, monitor='val_loss'):
    """
    Create both EarlyStopping and ModelCheckpoint callbacks.
    
    Returns:
        List of callbacks [EarlyStopping, ModelCheckpoint]
    """
    # Create temporary file for saving best weights
    checkpoint_path = tempfile.mktemp(suffix='.h5')
    
    early_stopping = EarlyStopping(
        monitor=monitor,
        patience=patience,
        verbose=1,
        restore_best_weights=True
    )
    
    model_checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor=monitor,
        save_best_only=True,
        save_weights_only=True,
        verbose=1
    )
    
    return [early_stopping, model_checkpoint]

# Example usage
callbacks = create_early_stopping_callback()
# model.fit(X_train, y_train, validation_data=(X_val, y_val), callbacks=[callbacks])