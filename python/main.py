import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import r2_score, mean_squared_error

from earth import MARS
from make_dataset import make_data_separated, make_mars_data

def plot(model, X_train, y_train, X_test, y_test, feature_idx=0):
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    axes[0,0].scatter(y_test, y_pred_test, alpha=0.6, edgecolors='k')
    axes[0,0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0,0].set_xlabel('Actual')
    axes[0,0].set_ylabel('Predicted')
    axes[0,0].set_title(f'Test: Actual vs Predicted (R² = {model.score(X_test, y_test):.3f})')

    residuals = y_test - y_pred_test
    axes[0,1].hist(residuals, bins=30, edgecolor='k', alpha=0.7)
    axes[0,1].axvline(x=0, color='r', linestyle='--')
    axes[0,1].set_xlabel('Residual')
    axes[0,1].set_ylabel('Frequency')
    axes[0,1].set_title('Histogram of Residuals')

    axes[1,0].scatter(y_pred_test, residuals, alpha=0.6, edgecolors='k')
    axes[1,0].axhline(y=0, color='r', linestyle='--')
    axes[1,0].set_xlabel('Fitted values')
    axes[1,0].set_ylabel('Residuals')
    axes[1,0].set_title('Residuals vs Fitted')

    feature_values = np.linspace(X_train[:, feature_idx].min(),
                                 X_train[:, feature_idx].max(), 50)
    X_grid = np.tile(X_train.mean(axis=0), (len(feature_values), 1))
    X_grid[:, feature_idx] = feature_values
    y_grid = model.predict(X_grid)

    axes[1,1].plot(feature_values, y_grid, 'b-', linewidth=2)
    axes[1,1].set_xlabel(f'Feature {feature_idx}')
    axes[1,1].set_ylabel('Partial dependence')
    axes[1,1].set_title(f'Partial dependence on feature {feature_idx}')
    axes[1,1].grid(True)

    plt.tight_layout()
    plt.show()

def first_test():
    X_train, y_train, X_test, y_test = make_data_separated(n_train=400, n_test=120, n_features=1, seed=0)

    fig = plt.figure(figsize=(7, 5))
    plt.scatter(X_train[:,0], y_train, s=12, alpha=0.5, label='train')
    plt.scatter(X_test[:,0], y_test, s=12, alpha=0.5, label='test')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Data')
    plt.legend()
    plt.show()

    model = MARS(max_terms=21, max_degree=1, trace=0)
    model.fit(X_train, y_train)
    x_line = np.linspace(X_train.min(), X_train.max(), 300).reshape(-1, 1)
    y_pred = model.predict(X_test)

    print(f"R² = {r2_score(y_test, y_pred):.4f}")

    y_pred_line = model.predict(x_line)

    fig = plt.figure(figsize=(7, 5))
    plt.scatter(X_train[:, 0], y_train, s=12, alpha=0.5, label='train')
    plt.scatter(X_test[:, 0], y_test, s=12, alpha=0.5, label='test')
    plt.plot(x_line[:, 0], y_pred_line, lw=2, color='r', label='Earth fit')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Earth (MARS) model fit')
    plt.legend()
    plt.show()

def second_test():
    X_train, y_train, X_test, y_test = make_mars_data(
        n_samples=1000,
        n_features=10,
        n_relevant=7,
        noise=0.2,
        seed=42,
        test_size=0.2
    )
   
    model = MARS(max_terms=100, max_degree=2, trace=0)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    print(f"Test R² = {r2:.4f}, MSE = {mse:.4f}")
    plot(model, X_train, y_train, X_test, y_test, feature_idx=0)

if __name__ == '__main__':
    #first_test()
    second_test()

