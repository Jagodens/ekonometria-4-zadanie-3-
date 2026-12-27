import numpy as np

# Dane (w tys. USD)
y = np.array([96, 90, 95, 92, 95, 94, 94, 94], dtype=float)
x1 = np.array([5.0, 2.0, 4.0, 2.5, 3.0, 3.5, 2.5, 3.0], dtype=float)  # TV
x2 = np.array([1.5, 2.0, 1.5, 2.5, 3.3, 2.3, 4.2, 2.5], dtype=float)  # Prasa

# a) Regresja prosta: y ~ x1
X_a = np.column_stack([np.ones_like(x1), x1])
b0_a, b1_a = np.linalg.lstsq(X_a, y, rcond=None)[0]
y_hat_a = X_a @ np.array([b0_a, b1_a])
print(f"a) y_hat = {b0_a:.4f} + {b1_a:.4f} * x1")

# b) Regresja wielu zmiennych: y ~ x1 + x2
X_b = np.column_stack([np.ones_like(x1), x1, x2])
b0_b, b1_b, b2_b = np.linalg.lstsq(X_b, y, rcond=None)[0]
y_hat_b = X_b @ np.array([b0_b, b1_b, b2_b])
print(f"b) y_hat = {b0_b:.4f} + {b1_b:.4f} * x1 + {b2_b:.4f} * x2")

# c) Porównanie współczynnika przy TV (x1)
diff_b1 = b1_b - b1_a
print(f"c) b1 (prosta) = {b1_a:.4f}, b1 (wieloraka) = {b1_b:.4f}, różnica = {diff_b1:+.4f}")
print("   Czy taki sam? NIE — w modelu wielorakiej regresji b1 mierzy efekt TV przy stałym wydatku na prasę.")

# d) Prognoza dla 3500 USD na TV (x1=3.5) i 2300 USD na prasę (x2=2.3)
y_pred = b0_b + b1_b * 3.5 + b2_b * 2.3
print(f"d) Prognozowany przychód: {y_pred:.4f} tys. USD (${y_pred*1000:,.2f})")

# Diagnostyka: R^2, R^2 skorygowane oraz reszty (w tym dla 6. tygodnia: x1=3.5, x2=2.3)
n = len(y)
ss_tot = np.sum((y - np.mean(y)) ** 2)

ss_res_a = np.sum((y - y_hat_a) ** 2)
r2_a = 1 - ss_res_a / ss_tot

ss_res_b = np.sum((y - y_hat_b) ** 2)
r2_b = 1 - ss_res_b / ss_tot
k_b = 2  # liczba predyktorów bez wyrazu wolnego
adj_r2_b = 1 - (ss_res_b / (n - k_b - 1)) / (ss_tot / (n - 1))

print(f"\nDiagnostyka: n={n}")
print(f"  Model (a): R^2 = {r2_a:.4f}")
print(f"  Model (b): R^2 = {r2_b:.4f}, adj_R^2 = {adj_r2_b:.4f}")

residuals_b = y - y_hat_b
print("\nTydzień | y     | y_hat_b | reszta (y - y_hat_b)")
for i in range(n):
    print(f"{i+1:7d} | {y[i]:5.1f} | {y_hat_b[i]:7.4f} | {residuals_b[i]:+8.4f}")