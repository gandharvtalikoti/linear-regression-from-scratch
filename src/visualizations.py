"""
Visualization Functions for Linear Regression

This file contains plotting functions to help understand:
1. How well our model fits the data
2. How training progresses over time
3. Where our model makes errors
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving figures


# ============================================================================
# BASIC PLOTS
# ============================================================================

def plot_data_and_fit(X: np.ndarray, y: np.ndarray, 
                      model, 
                      title: str = "Linear Regression Fit",
                      save_path: Optional[str] = None) -> None:
    """
    Plot the data points and the fitted regression line.
    
    SIMPLE EXPLANATION:
    This creates a scatter plot showing:
    - Blue dots = actual data points
    - Red line = our model's predictions
    
    This lets you visually see "does our line fit the data well?"
    
    Works best for 1D data (single feature).
    
    Args:
        X: Input features (should be 1D for visualization)
        y: Target values
        model: Fitted regression model
        title: Plot title
        save_path: If provided, save figure to this path
    """
    plt.figure(figsize=(10, 6))
    
    # Handle multi-dimensional X by using only first feature
    if X.ndim > 1 and X.shape[1] > 1:
        X_plot = X[:, 0]
        print("Warning: Using only first feature for visualization")
    else:
        X_plot = X.reshape(-1)
    
    # Plot actual data points
    plt.scatter(X_plot, y, alpha=0.6, label='Actual Data', s=50)
    
    # Create line for predictions
    X_line = np.linspace(X_plot.min(), X_plot.max(), 100).reshape(-1, 1)
    
    # Handle multi-dimensional input for predictions
    if X.ndim > 1 and X.shape[1] > 1:
        X_line_full = np.zeros((100, X.shape[1]))
        X_line_full[:, 0] = X_line.squeeze()
        X_line_full[:, 1:] = np.median(X[:, 1:], axis=0)
        y_line = model.predict(X_line_full)
    else:
        y_line = model.predict(X_line)
    
    plt.plot(X_line, y_line, 'r-', linewidth=2, label='Model Prediction')
    
    plt.xlabel('X', fontsize=12)
    plt.ylabel('y', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.tight_layout()
    
    plt.close()


def plot_loss_curve(training_history: dict, 
                    title: str = "Training Loss Over Time",
                    save_path: Optional[str] = None) -> None:
    """
    Plot how the loss decreases during training.
    
    SIMPLE EXPLANATION:
    For Gradient Descent, this shows how the error gets smaller as the model learns.
    - X-axis: Training iteration (time step)
    - Y-axis: Loss (error)
    - Good training: Loss should decrease smoothly and plateau
    - Bad training: Loss jumps around or increases (learning rate too high)
    
    Args:
        training_history: Dictionary with 'loss' key
        title: Plot title
        save_path: If provided, save figure to this path
    """
    loss_history = training_history['loss']
    
    if len(loss_history) <= 1:
        print("Not enough iterations to plot loss curve (Normal Equation converges in 1 step)")
        return
    
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, linewidth=2, color='#2E86AB')
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Add annotation for final loss
    final_loss = loss_history[-1]
    plt.annotate(f'Final Loss: {final_loss:.4f}',
                xy=(len(loss_history)-1, final_loss),
                xytext=(len(loss_history)*0.6, final_loss*1.5),
                arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                fontsize=10,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.tight_layout()
    
    plt.close()


def plot_predictions_vs_actual(y_true: np.ndarray, y_pred: np.ndarray,
                               title: str = "Predictions vs Actual Values",
                               save_path: Optional[str] = None) -> None:
    """
    Plot predicted values against true values.
    
    SIMPLE EXPLANATION:
    This plot shows how accurate our predictions are:
    - X-axis: True values (what actually happened)
    - Y-axis: Predicted values (what our model guessed)
    - Perfect model: All points on the diagonal line (y = x)
    - Points above line: Model over-predicted
    - Points below line: Model under-predicted
    
    If points are scattered randomly around the line, our model is unbiased.
    If points form a pattern, we might be missing something.
    
    Args:
        y_true: True target values
        y_pred: Model predictions
        title: Plot title
        save_path: If provided, save figure to this path
    """
    plt.figure(figsize=(8, 8))
    
    # Plot predictions vs actual
    plt.scatter(y_true, y_pred, alpha=0.6, s=50)
    
    # Plot perfect prediction line (y = x)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 
             'r--', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel('True Values', fontsize=12)
    plt.ylabel('Predicted Values', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.tight_layout()
    
    plt.close()


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray,
                   title: str = "Residual Plot",
                   save_path: Optional[str] = None) -> None:
    """
    Plot residuals (errors) to diagnose model problems.
    
    SIMPLE EXPLANATION:
    Residuals = Actual - Predicted (how far off we were)
    
    This plot helps identify patterns in our errors:
    - X-axis: Predicted values
    - Y-axis: Residuals (errors)
    
    GOOD pattern: Points randomly scattered around zero
    - Means errors are random (no systematic bias)
    
    BAD patterns:
    - Funnel shape: Error increases with prediction (heteroscedasticity)
    - Curve pattern: Relationship isn't linear (need polynomial features)
    - Outliers: Specific data points the model can't handle
    
    Args:
        y_true: True target values
        y_pred: Model predictions
        title: Plot title
        save_path: If provided, save figure to this path
    """
    residuals = y_true - y_pred
    
    plt.figure(figsize=(10, 6))
    
    # Plot residuals
    plt.scatter(y_pred, residuals, alpha=0.6, s=50)
    
    # Add horizontal line at y=0
    plt.axhline(y=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
    
    plt.xlabel('Predicted Values', fontsize=12)
    plt.ylabel('Residuals (Actual - Predicted)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.tight_layout()
    
    plt.close()


# ============================================================================
# COMPARISON PLOTS
# ============================================================================

def plot_model_comparison(models_dict: dict, X_test: np.ndarray, y_test: np.ndarray,
                         save_path: Optional[str] = None) -> None:
    """
    Compare multiple models side by side.
    
    SIMPLE EXPLANATION:
    When we train different models (Normal Equation vs Gradient Descent),
    this creates comparison visualizations showing which performs better.
    
    Args:
        models_dict: Dictionary like {'Normal Equation': model1, 'GD': model2}
        X_test: Test features
        y_test: Test targets
        save_path: If provided, save figure to this path
    """
    n_models = len(models_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
    
    if n_models == 1:
        axes = [axes]
    
    for idx, (name, model) in enumerate(models_dict.items()):
        y_pred = model.predict(X_test)
        r2 = model.score(X_test, y_test)
        
        axes[idx].scatter(y_test, y_pred, alpha=0.6)
        
        # Perfect prediction line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        axes[idx].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        
        axes[idx].set_xlabel('True Values', fontsize=11)
        axes[idx].set_ylabel('Predictions', fontsize=11)
        axes[idx].set_title(f'{name}\nR² = {r2:.4f}', fontsize=12, fontweight='bold')
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
    
    plt.close()


def plot_training_comparison(models_history: dict,
                            save_path: Optional[str] = None) -> None:
    """
    Compare training progress of different models.
    
    SIMPLE EXPLANATION:
    Overlays loss curves from different models to see which learns faster.
    
    Args:
        models_history: Dictionary like {'Model1': history1, 'Model2': history2}
        save_path: If provided, save figure to this path
    """
    plt.figure(figsize=(10, 6))
    
    for name, history in models_history.items():
        loss = history['loss']
        if len(loss) > 1:
            plt.plot(loss, linewidth=2, label=f'{name} ({len(loss)} iterations)')
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('Training Loss Comparison', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale to see convergence better
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training comparison saved to {save_path}")
    else:
        plt.tight_layout()
    
    plt.close()


# ============================================================================
# COMPREHENSIVE VISUALIZATION
# ============================================================================

def create_comprehensive_report(model, X_train, y_train, X_test, y_test,
                               model_name: str = "Linear Regression",
                               save_path: Optional[str] = None) -> None:
    """
    Create a comprehensive 4-panel visualization report.
    
    SIMPLE EXPLANATION:
    This creates a single figure with 4 subplots showing everything about your model:
    1. Training data + fitted line
    2. Loss curve (if applicable)
    3. Predictions vs Actual
    4. Residual plot
    
    It's like a "report card" for your model in one image.
    
    Args:
        model: Trained model
        X_train, y_train: Training data
        X_test, y_test: Test data
        model_name: Name for the title
        save_path: If provided, save figure to this path
    """
    fig = plt.figure(figsize=(16, 10))
    
    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # 1. Training data and fit (top left)
    ax1 = plt.subplot(2, 2, 1)
    if X_train.ndim > 1 and X_train.shape[1] > 1:
        X_plot = X_train[:, 0]
    else:
        X_plot = X_train.reshape(-1)
    ax1.scatter(X_plot, y_train, alpha=0.6, label='Training Data')
    
    # Create prediction line
    X_line = np.linspace(X_plot.min(), X_plot.max(), 100).reshape(-1, 1)
    if X_train.ndim > 1 and X_train.shape[1] > 1:
        X_line_full = np.zeros((100, X_train.shape[1]))
        X_line_full[:, 0] = X_line.squeeze()
        X_line_full[:, 1:] = np.median(X_train[:, 1:], axis=0)
        y_line = model.predict(X_line_full)
    else:
        y_line = model.predict(X_line)
    
    ax1.plot(X_line, y_line, 'r-', linewidth=2, label='Model Fit')
    ax1.set_xlabel('X')
    ax1.set_ylabel('y')
    ax1.set_title('Training Data and Model Fit')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Loss curve (top right)
    ax2 = plt.subplot(2, 2, 2)
    loss_history = model.training_history['loss']
    if len(loss_history) > 1:
        ax2.plot(loss_history, linewidth=2, color='#2E86AB')
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Loss (MSE)')
        ax2.set_title('Training Loss Curve')
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'Normal Equation\n(One-step solution)', 
                ha='center', va='center', fontsize=14)
        ax2.set_title('Training Progress')
        ax2.axis('off')
    
    # 3. Predictions vs Actual (bottom left)
    ax3 = plt.subplot(2, 2, 3)
    ax3.scatter(y_test, y_pred_test, alpha=0.6)
    min_val = min(y_test.min(), y_pred_test.min())
    max_val = max(y_test.max(), y_pred_test.max())
    ax3.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    ax3.set_xlabel('True Values')
    ax3.set_ylabel('Predicted Values')
    r2_test = model.score(X_test, y_test)
    ax3.set_title(f'Predictions vs Actual (Test R² = {r2_test:.4f})')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Residual plot (bottom right)
    ax4 = plt.subplot(2, 2, 4)
    residuals_test = y_test - y_pred_test
    ax4.scatter(y_pred_test, residuals_test, alpha=0.6)
    ax4.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax4.set_xlabel('Predicted Values')
    ax4.set_ylabel('Residuals')
    ax4.set_title('Residual Plot')
    ax4.grid(True, alpha=0.3)
    
    # Overall title
    fig.suptitle(f'{model_name} - Comprehensive Report', 
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comprehensive report saved to {save_path}")
    
    plt.close()


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("=== Testing Visualization Functions ===\n")
    
    # Generate test data
    np.random.seed(42)
    X = np.random.randn(100, 1)
    y = 3 * X.squeeze() + 2 + np.random.randn(100) * 0.5
    
    # Create a mock model for testing
    class MockModel:
        def __init__(self):
            self.weights = np.array([3.0])
            self.bias = 2.0
            self.training_history = {
                'loss': [1.5, 1.2, 0.8, 0.5, 0.3, 0.25],
                'time': 0.05,
                'iterations': 6
            }
        
        def predict(self, X):
            return X @ self.weights + self.bias
        
        def score(self, X, y):
            y_pred = self.predict(X)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            return 1 - (ss_res / ss_tot)
    
    model = MockModel()
    
    print("Creating test visualizations...")
    plot_data_and_fit(X, y, model, save_path="/home/claude/test_fit.png")
    plot_loss_curve(model.training_history, save_path="/home/claude/test_loss.png")
    
    y_pred = model.predict(X)
    plot_predictions_vs_actual(y, y_pred, save_path="/home/claude/test_pred.png")
    plot_residuals(y, y_pred, save_path="/home/claude/test_residuals.png")
    
    print("\n✅ All visualization functions working correctly!")
    print("Test plots saved to /home/claude/")