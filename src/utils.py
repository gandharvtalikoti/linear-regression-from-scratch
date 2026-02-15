"""
Utility Functions for Linear Regression Project

This file contains helper functions for:
1. Data preprocessing (scaling, splitting)
2. Evaluation metrics (MSE, RMSE, MAE, R²)
3. Data generation for testing
"""

import numpy as np
from typing import Tuple


# ============================================================================
# DATA PREPROCESSING
# ============================================================================

def train_test_split(X: np.ndarray, y: np.ndarray, 
                     test_size: float = 0.2, 
                     random_state: int = None) -> Tuple:
    """
    Split data into training and testing sets.
    
    SIMPLE EXPLANATION:
    We need to test our model on data it hasn't seen during training.
    This function randomly splits our data into two parts:
    - Training set (e.g., 80% of data) - used to learn the pattern
    - Test set (e.g., 20% of data) - used to check if we learned correctly
    
    Args:
        X: Features array
        y: Target array
        test_size: Fraction of data to use for testing (0.0 to 1.0)
        random_state: Seed for reproducibility
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples = len(X)
    n_test = int(n_samples * test_size)
    
    # Randomly shuffle indices
    indices = np.random.permutation(n_samples)
    
    # Split indices
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


class StandardScaler:
    """
    Standardize features by removing mean and scaling to unit variance.
    
    SIMPLE EXPLANATION:
    Different features might have very different ranges:
    - Feature 1: House size (500 to 5000 sq ft)
    - Feature 2: Number of bedrooms (1 to 5)
    
    Gradient descent struggles when features have different scales.
    StandardScaler transforms each feature to have:
    - Mean = 0
    - Standard deviation = 1
    
    This is like converting all features to "how many standard deviations 
    from average" instead of their original units.
    
    Formula: X_scaled = (X - mean) / std
    """
    
    def __init__(self):
        self.mean_ = None
        self.std_ = None
        self.fitted = False
    
    def fit(self, X: np.ndarray) -> 'StandardScaler':
        """
        Learn the mean and standard deviation from training data.
        
        Args:
            X: Training features
            
        Returns:
            self
        """
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        
        # Avoid division by zero for constant features
        self.std_[self.std_ == 0] = 1.0
        
        self.fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply standardization using learned mean and std.
        
        Args:
            X: Features to transform
            
        Returns:
            Standardized features
        """
        if not self.fitted:
            raise ValueError("Scaler not fitted yet! Call fit() first.")
        
        return (X - self.mean_) / self.std_
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit and transform in one step.
        
        Args:
            X: Features to fit and transform
            
        Returns:
            Standardized features
        """
        return self.fit(X).transform(X)
    
    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Convert scaled features back to original scale.
        
        SIMPLE EXPLANATION:
        Sometimes we want to convert predictions back to original units
        (e.g., from "standardized units" back to "dollars").
        
        Args:
            X_scaled: Standardized features
            
        Returns:
            Features in original scale
        """
        if not self.fitted:
            raise ValueError("Scaler not fitted yet!")
        
        return X_scaled * self.std_ + self.mean_


# ============================================================================
# EVALUATION METRICS
# ============================================================================

def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Squared Error (MSE).
    
    SIMPLE EXPLANATION:
    MSE measures the average squared difference between predictions and reality.
    - Lower is better (0 = perfect predictions)
    - Squaring makes large errors count more (penalizes big mistakes heavily)
    
    Formula: MSE = (1/n) * Σ(y_true - y_pred)²
    
    Example:
    - True values: [3, 5, 7]
    - Predictions: [2.5, 5.5, 6.8]
    - Errors: [0.5, -0.5, 0.2]
    - Squared errors: [0.25, 0.25, 0.04]
    - MSE = (0.25 + 0.25 + 0.04) / 3 = 0.18
    """
    return np.mean((y_true - y_pred) ** 2)


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error (RMSE).
    
    SIMPLE EXPLANATION:
    RMSE is just the square root of MSE.
    - Gives error in the same units as the target variable
    - Easier to interpret than MSE
    
    Example: If predicting house prices in dollars and RMSE = 50,000,
    it means predictions are off by about $50k on average.
    
    Formula: RMSE = √MSE
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error (MAE).
    
    SIMPLE EXPLANATION:
    MAE measures the average absolute difference (ignoring sign).
    - Unlike MSE, doesn't heavily penalize large errors
    - More robust to outliers
    - Same units as target variable
    
    Formula: MAE = (1/n) * Σ|y_true - y_pred|
    
    Example:
    - True values: [3, 5, 7]
    - Predictions: [2.5, 5.5, 6.8]
    - Absolute errors: [0.5, 0.5, 0.2]
    - MAE = (0.5 + 0.5 + 0.2) / 3 = 0.4
    """
    return np.mean(np.abs(y_true - y_pred))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate R² (coefficient of determination).
    
    SIMPLE EXPLANATION:
    R² tells you "what percentage of variation in y is explained by X?"
    
    - R² = 1.0: Perfect predictions (100% of variation explained)
    - R² = 0.0: Model is no better than predicting the average
    - R² < 0.0: Model is worse than just predicting the average
    
    Example interpretation:
    - R² = 0.85 means "our model explains 85% of the variation in house prices"
    - The remaining 15% is due to factors not in our features
    
    Formula: R² = 1 - (SS_residual / SS_total)
    where:
    - SS_residual = Σ(y_true - y_pred)²  (error our model makes)
    - SS_total = Σ(y_true - mean(y_true))²  (total variation in data)
    """
    ss_residual = np.sum((y_true - y_pred) ** 2)
    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
    
    # Avoid division by zero
    if ss_total == 0:
        return 1.0 if ss_residual == 0 else 0.0
    
    return 1 - (ss_residual / ss_total)


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calculate all metrics at once.
    
    SIMPLE EXPLANATION:
    Convenience function that computes multiple metrics so you can
    see model performance from different angles.
    
    Returns:
        Dictionary with MSE, RMSE, MAE, and R² scores
    """
    metrics = {
        'MSE': mean_squared_error(y_true, y_pred),
        'RMSE': root_mean_squared_error(y_true, y_pred),
        'MAE': mean_absolute_error(y_true, y_pred),
        'R2': r2_score(y_true, y_pred)
    }
    return metrics


# ============================================================================
# DATA GENERATION (for testing)
# ============================================================================

def generate_linear_data(n_samples: int = 100, 
                         n_features: int = 1,
                         noise: float = 0.1,
                         random_state: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic linear regression data.
    
    SIMPLE EXPLANATION:
    Creates fake data where we know the TRUE relationship between X and y.
    This is useful for testing because we can check if our model learns
    the correct weights.
    
    The data follows: y = X @ true_weights + noise
    
    Args:
        n_samples: Number of data points
        n_features: Number of input features
        noise: How much random noise to add (higher = more realistic but harder)
        random_state: Seed for reproducibility
        
    Returns:
        X: Features, shape (n_samples, n_features)
        y: Targets, shape (n_samples,)
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Generate random features
    X = np.random.randn(n_samples, n_features)
    
    # Generate random true weights
    true_weights = np.random.randn(n_features) * 2
    true_bias = np.random.randn() * 5
    
    # Generate targets with noise
    y = X @ true_weights + true_bias + np.random.randn(n_samples) * noise
    
    return X, y


def add_polynomial_features(X: np.ndarray, degree: int = 2) -> np.ndarray:
    """
    Add polynomial features to capture non-linear relationships.
    
    SIMPLE EXPLANATION:
    Sometimes the relationship between X and y isn't a straight line.
    For example: y = x² (a parabola).
    
    Linear regression can still handle this if we create new features:
    - Original: X = [x]
    - Degree 2: X = [x, x²]
    - Degree 3: X = [x, x², x³]
    
    Now linear regression can fit curves by combining these features!
    
    Example:
    Input: X = [[2], [3]]
    Output (degree=2): [[2, 4], [3, 9]]
    
    Args:
        X: Original features, shape (n_samples, n_features)
        degree: Maximum polynomial degree
        
    Returns:
        Polynomial features, shape (n_samples, n_features * degree)
    """
    n_samples, n_features = X.shape
    
    if n_features != 1:
        raise ValueError("Polynomial features only implemented for 1D input")
    
    # Create powers: x, x², x³, ...
    poly_features = np.column_stack([X ** d for d in range(1, degree + 1)])
    
    return poly_features


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("=== Testing Utility Functions ===\n")
    
    # Test data generation
    print("1. Generating synthetic data...")
    X, y = generate_linear_data(n_samples=100, n_features=2, noise=0.5, random_state=42)
    print(f"   Generated X: {X.shape}, y: {y.shape}")
    
    # Test train/test split
    print("\n2. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"   Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Test StandardScaler
    print("\n3. Testing StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"   Original mean: {X_train.mean(axis=0)}")
    print(f"   Scaled mean: {X_train_scaled.mean(axis=0)}")
    print(f"   Original std: {X_train.std(axis=0)}")
    print(f"   Scaled std: {X_train_scaled.std(axis=0)}")
    
    # Test metrics
    print("\n4. Testing metrics...")
    y_true = np.array([3, 5, 7, 9])
    y_pred = np.array([2.8, 5.2, 6.9, 9.1])
    metrics = evaluate_model(y_true, y_pred)
    print(f"   Metrics: {metrics}")
    
    # Test polynomial features
    print("\n5. Testing polynomial features...")
    X_simple = np.array([[1], [2], [3]])
    X_poly = add_polynomial_features(X_simple, degree=3)
    print(f"   Original: {X_simple.squeeze()}")
    print(f"   Polynomial (degree 3):\n{X_poly}")
    
    print("\n✅ All utility functions working correctly!")