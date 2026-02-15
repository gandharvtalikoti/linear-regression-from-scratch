"""
Linear Regression Models - Implemented from Scratch

This file contains two core implementations:
1. Normal Equation: Direct mathematical solution (fast but can be numerically unstable)
2. Gradient Descent: Iterative optimization (slower but more stable and scalable)
"""

import numpy as np
import time
from typing import Tuple, Dict, Optional


class LinearRegressionBase:
    """
    Base class for linear regression models.
    
    Simple explanation: This is the parent class that holds common functionality
    like making predictions and calculating accuracy (R² score).
    """
    
    def __init__(self):
        self.weights = None  # The slope(s) of our line/hyperplane
        self.bias = None     # The y-intercept
        self.training_history = {
            'loss': [],       # Track how error decreases over time
            'time': 0,        # How long training took
            'iterations': 0   # Number of training steps
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the learned weights.
        
        Simple explanation: Given new data, use our line equation (y = mx + b)
        to predict outcomes.
        
        Args:
            X: Input features, shape (n_samples, n_features)
            
        Returns:
            Predictions, shape (n_samples,)
        """
        if self.weights is None or self.bias is None:
            raise ValueError("Model not trained yet! Call fit() first.")
        
        return X @ self.weights + self.bias
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate R² score (coefficient of determination).
        
        Simple explanation: R² tells us "how well does our line fit the data?"
        - R² = 1.0 means perfect fit
        - R² = 0.0 means our model is no better than just predicting the average
        - R² < 0.0 means our model is worse than predicting the average
        
        Args:
            X: Input features
            y: True target values
            
        Returns:
            R² score between -inf and 1.0
        """
        y_pred = self.predict(X)
        
        # Sum of squared residuals (how far off our predictions are)
        ss_residual = np.sum((y - y_pred) ** 2)
        
        # Total sum of squares (variance in the data)
        ss_total = np.sum((y - np.mean(y)) ** 2)
        
        # R² = 1 - (residual error / total variance)
        r2 = 1 - (ss_residual / ss_total)
        
        return r2
    
    def get_params(self) -> Dict:
        """Return the learned parameters."""
        return {
            'weights': self.weights,
            'bias': self.bias,
            'training_history': self.training_history
        }


class NormalEquation(LinearRegressionBase):
    """
    Linear Regression using the Normal Equation (Closed-form solution).
    
    SIMPLE EXPLANATION:
    Instead of slowly adjusting our line to fit the data (like gradient descent),
    we directly calculate the PERFECT weights using matrix algebra.
    
    The formula: weights = (X^T X)^(-1) X^T y
    
    PROS:
    - No hyperparameters (no learning rate to tune)
    - Gives exact solution in one calculation
    - Fast for small-to-medium datasets
    
    CONS:
    - Requires matrix inversion (can fail if data is problematic)
    - Very slow for large datasets (millions of features)
    - Can be numerically unstable
    """
    
    def __init__(self):
        super().__init__()
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'NormalEquation':
        """
        Fit the model using the Normal Equation.
        
        Args:
            X: Training features, shape (n_samples, n_features)
            y: Training targets, shape (n_samples,)
            
        Returns:
            self: The fitted model
        """
        start_time = time.time()
        
        # Add bias term (column of 1s) to X
        # This allows us to learn both weights AND bias in one step
        X_with_bias = np.column_stack([np.ones(len(X)), X])
        
        # Normal Equation: theta = (X^T X)^(-1) X^T y
        # Step 1: X^T @ X (dot product of transpose with itself)
        XtX = X_with_bias.T @ X_with_bias
        
        # Step 2: (X^T X)^(-1) (inverse of the matrix)
        # This is the computationally expensive part!
        try:
            XtX_inv = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            # If matrix is singular (not invertible), use pseudo-inverse
            print("Warning: Matrix is singular. Using pseudo-inverse instead.")
            XtX_inv = np.linalg.pinv(XtX)
        
        # Step 3: (X^T X)^(-1) X^T y
        Xty = X_with_bias.T @ y
        theta = XtX_inv @ Xty
        
        # Extract bias (first element) and weights (rest)
        self.bias = theta[0]
        self.weights = theta[1:]
        
        # Calculate final loss for record-keeping
        y_pred = self.predict(X)
        final_loss = np.mean((y - y_pred) ** 2)
        
        # Store training information
        self.training_history['loss'] = [final_loss]
        self.training_history['time'] = time.time() - start_time
        self.training_history['iterations'] = 1  # One-shot solution
        
        return self


class GradientDescent(LinearRegressionBase):
    """
    Linear Regression using Batch Gradient Descent.
    
    SIMPLE EXPLANATION:
    Imagine you're on a hill in the fog and want to reach the bottom (minimum error).
    You can't see the whole landscape, but you can feel which direction is downward.
    Gradient descent repeatedly takes small steps downhill until you reach the bottom.
    
    HOW IT WORKS:
    1. Start with random weights (random line)
    2. Calculate how wrong we are (loss/error)
    3. Figure out which direction to adjust weights (gradient)
    4. Take a small step in that direction (learning_rate controls step size)
    5. Repeat until error stops decreasing
    
    PROS:
    - Works even with huge datasets (millions of samples/features)
    - More numerically stable than Normal Equation
    - Can be stopped early if needed
    
    CONS:
    - Requires tuning learning_rate (too small = slow, too large = unstable)
    - Takes many iterations to converge
    - Slower than Normal Equation for small datasets
    """
    
    def __init__(self, 
                 learning_rate: float = 0.01, 
                 max_iterations: int = 1000,
                 tolerance: float = 1e-6,
                 verbose: bool = False):
        """
        Initialize Gradient Descent optimizer.
        
        Args:
            learning_rate: How big of a step to take each iteration (typically 0.001 to 0.1)
            max_iterations: Maximum number of training steps
            tolerance: Stop if improvement is smaller than this (convergence threshold)
            verbose: Print training progress
        """
        super().__init__()
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.verbose = verbose
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'GradientDescent':
        """
        Fit the model using Batch Gradient Descent.
        
        Args:
            X: Training features, shape (n_samples, n_features)
            y: Training targets, shape (n_samples,)
            
        Returns:
            self: The fitted model
        """
        start_time = time.time()
        
        n_samples, n_features = X.shape
        
        # Initialize weights randomly (small values near zero)
        self.weights = np.random.randn(n_features) * 0.01
        self.bias = 0.0
        
        # Track loss over time
        loss_history = []
        
        for iteration in range(self.max_iterations):
            # === FORWARD PASS ===
            # Make predictions with current weights
            y_pred = self.predict(X)
            
            # Calculate loss (Mean Squared Error)
            loss = np.mean((y - y_pred) ** 2)
            loss_history.append(loss)
            
            # === BACKWARD PASS (Gradient Calculation) ===
            # Calculate how much to adjust weights
            # Gradient = (2/n) * X^T * (y_pred - y)
            error = y_pred - y
            
            # Gradient for weights: average of (error * input)
            weight_gradient = (2 / n_samples) * (X.T @ error)
            
            # Gradient for bias: average of error
            bias_gradient = (2 / n_samples) * np.sum(error)
            
            # === UPDATE PARAMETERS ===
            # Take a step in the opposite direction of gradient (downhill)
            self.weights -= self.learning_rate * weight_gradient
            self.bias -= self.learning_rate * bias_gradient
            
            # === CHECK CONVERGENCE ===
            # If improvement is tiny, we've converged
            if iteration > 0:
                improvement = abs(loss_history[-2] - loss_history[-1])
                if improvement < self.tolerance:
                    if self.verbose:
                        print(f"Converged at iteration {iteration}")
                    break
            
            # Print progress
            if self.verbose and (iteration % 100 == 0 or iteration == self.max_iterations - 1):
                print(f"Iteration {iteration}: Loss = {loss:.6f}")
        
        # Store training information
        self.training_history['loss'] = loss_history
        self.training_history['time'] = time.time() - start_time
        self.training_history['iterations'] = len(loss_history)
        
        return self


def compare_models(X_train: np.ndarray, y_train: np.ndarray,
                   X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """
    Train both models and compare their performance.
    
    SIMPLE EXPLANATION:
    This function trains both Normal Equation and Gradient Descent on the same data
    and compares their accuracy and speed.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        
    Returns:
        Dictionary with comparison results
    """
    results = {}
    
    # Train Normal Equation
    print("Training Normal Equation...")
    ne_model = NormalEquation()
    ne_model.fit(X_train, y_train)
    
    results['normal_equation'] = {
        'train_r2': ne_model.score(X_train, y_train),
        'test_r2': ne_model.score(X_test, y_test),
        'training_time': ne_model.training_history['time'],
        'iterations': 1
    }
    
    # Train Gradient Descent
    print("Training Gradient Descent...")
    gd_model = GradientDescent(learning_rate=0.01, max_iterations=1000, verbose=False)
    gd_model.fit(X_train, y_train)
    
    results['gradient_descent'] = {
        'train_r2': gd_model.score(X_train, y_train),
        'test_r2': gd_model.score(X_test, y_test),
        'training_time': gd_model.training_history['time'],
        'iterations': gd_model.training_history['iterations'],
        'final_loss': gd_model.training_history['loss'][-1]
    }
    
    return results, ne_model, gd_model


if __name__ == "__main__":
    # Quick test with synthetic data
    print("=== Testing Linear Regression Implementations ===\n")
    
    # Generate synthetic data: y = 3x + 2 + noise
    np.random.seed(42)
    X = np.random.randn(100, 1)
    y = 3 * X.squeeze() + 2 + np.random.randn(100) * 0.5
    
    # Split data
    split_idx = 80
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Compare models
    results, ne_model, gd_model = compare_models(X_train, y_train, X_test, y_test)
    
    print("\n=== Results ===")
    print(f"Normal Equation - Test R²: {results['normal_equation']['test_r2']:.4f}, Time: {results['normal_equation']['training_time']:.4f}s")
    print(f"Gradient Descent - Test R²: {results['gradient_descent']['test_r2']:.4f}, Time: {results['gradient_descent']['training_time']:.4f}s")
    print(f"\nTrue weights: [3.0], True bias: 2.0")
    print(f"NE learned: weights={ne_model.weights}, bias={ne_model.bias:.4f}")
    print(f"GD learned: weights={gd_model.weights}, bias={gd_model.bias:.4f}")