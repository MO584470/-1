import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

FILE_PATH = r"C:\Users\25944\Desktop\机器学习数据1.xlsx"

#多项式回归类
class PolynomialRegression:
    def __init__(self, degree):
        self.degree = degree
        self.coefficients = None

    def _create_polynomial_features(self, X):
        X = X.flatten()
        n_samples = len(X)
        X_poly = np.zeros((n_samples, self.degree + 1))
        for i in range(self.degree + 1):
            X_poly[:, i] = X ** i
        return X_poly

    def fit(self, X, y):
        X_poly = self._create_polynomial_features(X)
        self.coefficients = np.linalg.inv(X_poly.T @ X_poly) @ X_poly.T @ y
        return self

    def predict(self, X):
        X_poly = self._create_polynomial_features(X)
        return X_poly @ self.coefficients

#三角函数回归
class TrigonometricRegression:
    def __init__(self, terms=['sin', 'cos']):
        self.terms = terms
        self.coefficients = None

    def _create_trigonometric_features(self, X):
        X = X.flatten()
        n_samples = len(X)
        features = [np.ones(n_samples)]

        for term in self.terms:
            if term == 'sin':
                features.append(np.sin(X))
            elif term == 'cos':
                features.append(np.cos(X))
            elif term == 'sin2':
                features.append(np.sin(2 * X))
            elif term == 'cos2':
                features.append(np.cos(2 * X))
        return np.column_stack(features)

    def fit(self, X, y):
        X_features = self._create_trigonometric_features(X)
        self.coefficients = np.linalg.inv(X_features.T @ X_features) @ X_features.T @ y
        return self

    def predict(self, X):
        X_features = self._create_trigonometric_features(X)
        return X_features @ self.coefficients

#原始数据读取
def load_data_from_excel(file_path):
    if not os.path.exists(file_path):
        print(f"错误 {file_path}")
        return None, None, None, None

    df_train = pd.read_excel(file_path, sheet_name='Training data')
    df_test = pd.read_excel(file_path, sheet_name='Test data')

    X_train = df_train['x'].values.reshape(-1, 1)
    y_train = df_train['y_complex'].values
    X_test = df_test['x_new'].values.reshape(-1, 1)
    y_test = df_test['y_new_complex'].values

    return X_train, y_train, X_test, y_test

#最小二乘法
def least_squares(X, y):
    return np.linalg.inv(X.T @ X) @ X.T @ y

#梯度下降法
def gradient_descent(X, y, learning_rate=0.01, iterations=1000):
    m = len(y)
    theta = np.random.randn(X.shape[1])  #随机初始化参数
    for i in range(iterations):  #循环迭代
        y_pred = X @ theta  #计算当前预测值
        gradient = (2 / m) * X.T @ (y_pred - y)  #计算梯度
        theta = theta - learning_rate * gradient  #更新参数
    return theta

#牛顿法
def newton_method(X, y, iterations=10):
    m = len(y)
    theta = np.random.randn(X.shape[1])  #初始化参数
    H = (2 / m) * X.T @ X  #计算海森矩阵（二阶导数）及其逆
    H_inv = np.linalg.inv(H)
    for i in range(iterations):
        y_pred = X @ theta
        gradient = (2 / m) * X.T @ (y_pred - y)
        theta = theta - H_inv @ gradient  #更新
    return theta

#主程序
if __name__ == "__main__":
    #读取数据
    X_train, y_train, X_test, y_test = load_data_from_excel(FILE_PATH)
    if X_train is None:
        exit()

    #添加偏置项
    X_train_b = np.c_[np.ones((X_train.shape[0], 1)), X_train]
    X_test_b = np.c_[np.ones((X_test.shape[0], 1)), X_test]

    #3个线性模型拟合训练
    theta_ls = least_squares(X_train_b, y_train)
    theta_gd = gradient_descent(X_train_b, y_train)
    theta_nt = newton_method(X_train_b, y_train)

    #多项式模型拟合训练
    model_poly1 = PolynomialRegression(degree=1)
    model_poly3 = PolynomialRegression(degree=3)
    model_poly5 = PolynomialRegression(degree=5)
    model_poly7 = PolynomialRegression(degree=7)

    model_poly1.fit(X_train, y_train)
    model_poly3.fit(X_train, y_train)
    model_poly5.fit(X_train, y_train)
    model_poly7.fit(X_train, y_train)

    #三角函数模型拟合训练
    model_trig = TrigonometricRegression(terms=['sin', 'cos', 'sin2', 'cos2'])
    model_trig.fit(X_train, y_train)

    #计算训练误差和测试误差
    #最小二乘法
    y_train_pred_ls = X_train_b @ theta_ls
    y_test_pred_ls = X_test_b @ theta_ls
    train_mse_ls = mean_squared_error(y_train, y_train_pred_ls)
    test_mse_ls = mean_squared_error(y_test, y_test_pred_ls)
    train_r2_ls = r2_score(y_train, y_train_pred_ls)
    test_r2_ls = r2_score(y_test, y_test_pred_ls)

    #梯度下降法
    y_train_pred_gd = X_train_b @ theta_gd
    y_test_pred_gd = X_test_b @ theta_gd
    train_mse_gd = mean_squared_error(y_train, y_train_pred_gd)
    test_mse_gd = mean_squared_error(y_test, y_test_pred_gd)
    train_r2_gd = r2_score(y_train, y_train_pred_gd)
    test_r2_gd = r2_score(y_test, y_test_pred_gd)

    #牛顿法
    y_train_pred_nt = X_train_b @ theta_nt
    y_test_pred_nt = X_test_b @ theta_nt
    train_mse_nt = mean_squared_error(y_train, y_train_pred_nt)
    test_mse_nt = mean_squared_error(y_test, y_test_pred_nt)
    train_r2_nt = r2_score(y_train, y_train_pred_nt)
    test_r2_nt = r2_score(y_test, y_test_pred_nt)

    #多项式 依次为1357阶
    y_train_pred_p1 = model_poly1.predict(X_train)
    y_test_pred_p1 = model_poly1.predict(X_test)
    train_mse_p1 = mean_squared_error(y_train, y_train_pred_p1)
    test_mse_p1 = mean_squared_error(y_test, y_test_pred_p1)
    train_r2_p1 = r2_score(y_train, y_train_pred_p1)
    test_r2_p1 = r2_score(y_test, y_test_pred_p1)

    y_train_pred_p3 = model_poly3.predict(X_train)
    y_test_pred_p3 = model_poly3.predict(X_test)
    train_mse_p3 = mean_squared_error(y_train, y_train_pred_p3)
    test_mse_p3 = mean_squared_error(y_test, y_test_pred_p3)
    train_r2_p3 = r2_score(y_train, y_train_pred_p3)
    test_r2_p3 = r2_score(y_test, y_test_pred_p3)

    y_train_pred_p5 = model_poly5.predict(X_train)
    y_test_pred_p5 = model_poly5.predict(X_test)
    train_mse_p5 = mean_squared_error(y_train, y_train_pred_p5)
    test_mse_p5 = mean_squared_error(y_test, y_test_pred_p5)
    train_r2_p5 = r2_score(y_train, y_train_pred_p5)
    test_r2_p5 = r2_score(y_test, y_test_pred_p5)

    y_train_pred_p7 = model_poly7.predict(X_train)
    y_test_pred_p7 = model_poly7.predict(X_test)
    train_mse_p7 = mean_squared_error(y_train, y_train_pred_p7)
    test_mse_p7 = mean_squared_error(y_test, y_test_pred_p7)
    train_r2_p7 = r2_score(y_train, y_train_pred_p7)
    test_r2_p7 = r2_score(y_test, y_test_pred_p7)

    #三角函数
    y_train_pred_trig = model_trig.predict(X_train)
    y_test_pred_trig = model_trig.predict(X_test)
    train_mse_trig = mean_squared_error(y_train, y_train_pred_trig)
    test_mse_trig = mean_squared_error(y_test, y_test_pred_trig)
    train_r2_trig = r2_score(y_train, y_train_pred_trig)
    test_r2_trig = r2_score(y_test, y_test_pred_trig)

    #生成拟合图示
    x_min = min(X_train.min(), X_test.min()) - 0.5
    x_max = max(X_train.max(), X_test.max()) + 0.5
    X_plot = np.linspace(x_min, x_max, 500).reshape(-1, 1)
    X_plot_b = np.c_[np.ones((X_plot.shape[0], 1)), X_plot]

    #计算预测值
    y_plot_ls = X_plot_b @ theta_ls
    y_plot_gd = X_plot_b @ theta_gd
    y_plot_nt = X_plot_b @ theta_nt
    y_plot_p1 = model_poly1.predict(X_plot)
    y_plot_p3 = model_poly3.predict(X_plot)
    y_plot_p5 = model_poly5.predict(X_plot)
    y_plot_p7 = model_poly7.predict(X_plot)
    y_plot_trig = model_trig.predict(X_plot)

    #绘图
    fig, axes = plt.subplots(2, 3, figsize=(24, 12))

    #原始数据分布
    ax = axes[0, 0]
    ax.scatter(X_train, y_train, alpha=0.6, label='训练数据', color='blue', s=20)
    ax.scatter(X_test, y_test, alpha=0.6, label='测试数据', color='green', s=20)
    ax.set_title('数据分布', fontsize=14, fontweight='bold')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend()
    ax.grid(True, alpha=0.3)

    #最小二乘法
    ax = axes[0, 1]
    ax.scatter(X_train, y_train, alpha=0.5, color='blue', s=15)
    ax.scatter(X_test, y_test, alpha=0.5, color='green', s=15)
    ax.plot(X_plot, y_plot_ls, 'r-', linewidth=2)
    ax.set_title(
        f'最小二乘法\n训练MSE={train_mse_ls:.4f}  测试MSE={test_mse_ls:.4f}\n训练R²={train_r2_ls:.4f}  测试R²={test_r2_ls:.4f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True, alpha=0.3)

    #梯度下降法
    ax = axes[0, 2]
    ax.scatter(X_train, y_train, alpha=0.5, color='blue', s=15)
    ax.scatter(X_test, y_test, alpha=0.5, color='green', s=15)
    ax.plot(X_plot, y_plot_gd, 'r-', linewidth=2)
    ax.set_title(
        f'梯度下降法\n训练MSE={train_mse_gd:.4f}  测试MSE={test_mse_gd:.4f}\n训练R²={train_r2_gd:.4f}  测试R²={test_r2_gd:.4f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True, alpha=0.3)

    #牛顿法
    ax = axes[1, 0]
    ax.scatter(X_train, y_train, alpha=0.5, color='blue', s=15)
    ax.scatter(X_test, y_test, alpha=0.5, color='green', s=15)
    ax.plot(X_plot, y_plot_nt, 'r-', linewidth=2)
    ax.set_title(
        f'牛顿法\n训练MSE={train_mse_nt:.4f}  测试MSE={test_mse_nt:.4f}\n训练R²={train_r2_nt:.4f}  测试R²={test_r2_nt:.4f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True, alpha=0.3)

    #多项式回归对比图
    ax = axes[1, 1]
    ax.scatter(X_train, y_train, alpha=0.4, color='blue', s=15, label='训练数据')
    ax.scatter(X_test, y_test, alpha=0.4, color='green', s=15, label='测试数据')

    #不同颜色的多项式拟合曲线
    ax.plot(X_plot, y_plot_p1, 'b-', linewidth=2, label=f'1次 (MSE={test_mse_p1:.3f}, R²={test_r2_p1:.3f})')
    ax.plot(X_plot, y_plot_p3, 'r-', linewidth=2, label=f'3次 (MSE={test_mse_p3:.3f}, R²={test_r2_p3:.3f})')
    ax.plot(X_plot, y_plot_p5, 'g-', linewidth=2, label=f'5次 (MSE={test_mse_p5:.3f}, R²={test_r2_p5:.3f})')
    ax.plot(X_plot, y_plot_p7, 'orange', linewidth=2, label=f'7次 (MSE={test_mse_p7:.3f}, R²={test_r2_p7:.3f})')

    ax.set_title('多项式回归对比 (1次, 3次, 5次, 7次)', fontsize=14, fontweight='bold')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    #三角函数回归
    ax = axes[1, 2]
    ax.scatter(X_train, y_train, alpha=0.5, color='blue', s=15)
    ax.scatter(X_test, y_test, alpha=0.5, color='green', s=15)
    ax.plot(X_plot, y_plot_trig, 'r-', linewidth=2)
    ax.set_title(
        f'三角函数回归 (sin+cos+sin2+cos2)\n训练MSE={train_mse_trig:.4f}  测试MSE={test_mse_trig:.4f}\n训练R²={train_r2_trig:.4f}  测试R²={test_r2_trig:.4f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    #输出表格
    print("\n" + "=" * 90)
    print("模型性能对比表")
    print("=" * 90)
    print(f"{'模型':<20} | {'训练MSE':<12} | {'测试MSE':<12} | {'训练R²':<10} | {'测试R²':<10}")
    print("-" * 90)
    print(f"{'最小二乘法':<20} | {train_mse_ls:<12.6f} | {test_mse_ls:<12.6f} | {train_r2_ls:<10.4f} | {test_r2_ls:<10.4f}")
    print(f"{'梯度下降法':<20} | {train_mse_gd:<12.6f} | {test_mse_gd:<12.6f} | {train_r2_gd:<10.4f} | {test_r2_gd:<10.4f}")
    print(f"{'牛顿法':<20} | {train_mse_nt:<12.6f} | {test_mse_nt:<12.6f} | {train_r2_nt:<10.4f} | {test_r2_nt:<10.4f}")
    print(f"{'多项式(1次)':<20} | {train_mse_p1:<12.6f} | {test_mse_p1:<12.6f} | {train_r2_p1:<10.4f} | {test_r2_p1:<10.4f}")
    print(f"{'多项式(3次)':<20} | {train_mse_p3:<12.6f} | {test_mse_p3:<12.6f} | {train_r2_p3:<10.4f} | {test_r2_p3:<10.4f}")
    print(f"{'多项式(5次)':<20} | {train_mse_p5:<12.6f} | {test_mse_p5:<12.6f} | {train_r2_p5:<10.4f} | {test_r2_p5:<10.4f}")
    print(f"{'多项式(7次)':<20} | {train_mse_p7:<12.6f} | {test_mse_p7:<12.6f} | {train_r2_p7:<10.4f} | {test_r2_p7:<10.4f}")
    print(f"{'三角函数':<20} | {train_mse_trig:<12.6f} | {test_mse_trig:<12.6f} | {train_r2_trig:<10.4f} | {test_r2_trig:<10.4f}")
    print("=" * 90)
