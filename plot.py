from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt



def symmetry_lr(image, tol=1e-6):
    diff = np.sum(np.abs(image - np.fliplr(image)) > tol)
    return diff

def avg_intensity(image):
    intensity = np.sum(image)
    return intensity





BASE = Path(__file__).parent

# for question 1
ein_path = BASE / "ein_vs_iter.txt"
ein_data = np.loadtxt(ein_path, dtype=float)

iters = ein_data[:, 0]
eins  = ein_data[:, 1]

plt.figure()
plt.plot(iters, eins)
plt.xlabel("Iteration")
plt.ylabel(r"$E_{\mathrm{in}}(w)$")
plt.title(r"$E_{\mathrm{in}}$ vs iteration (variable learning rate)")
plt.grid(True)
plt.tight_layout()
plt.savefig(BASE / "ein_vs_iter.png", dpi=150)


# for question 2
ein_path = BASE / "ein_vs_iter_sgd.txt"
ein_data = np.loadtxt(ein_path, dtype=float)

epochs = ein_data[:, 0]
eins   = ein_data[:, 1]

plt.figure()
plt.plot(epochs, eins)
plt.xlabel("iteration / N  (approx. epochs)")
plt.ylabel(r"$E_{\mathrm{in}}(\mathbf{w})$")
plt.title(r"$E_{\mathrm{in}}$ vs iteration$/N$ (SGD)")
plt.grid(True)
plt.tight_layout()
plt.savefig(BASE / "ein_vs_iter_sgd.png", dpi=150)


path = BASE / "D_train.txt"
if not path.exists():
    print(f"file not found: {path}")
    exit(1)

try:
    data = np.loadtxt(path, dtype=float)
except Exception as e:
    print("failed to load file:", e)
    exit(1)

labels = data[:, 0].astype(int)
features = data[:, 1:]

mask = np.isin(labels, [1, 5])
labels_15 = labels[mask]
features_15 = features[mask]

features_15 = np.asarray(features_15)
n_samples, n_features = features_15.shape

images = features_15.reshape(n_samples, 16, 16)

tol = 0.02
symmetries = np.array([symmetry_lr(img, tol=tol) for img in images])
intensities = np.array([avg_intensity(img) for img in images])
symmetries_min = symmetries.min()
symmetries_max = symmetries.max()
intensities_min = intensities.min()
intensities_max = intensities.max()
norm_symmetries = 2*((symmetries - symmetries_min) / (symmetries_max - symmetries_min)) - 1.0
norm_intensities = 2*((intensities - intensities_min) / (intensities_max - intensities_min)) - 1.0

features = np.vstack((norm_intensities, norm_symmetries)).T #features as (intensity, symmetry)
y_signed_train = np.where(labels_15 == 1, 1, -1) #labels as +1/-1


grid_path = BASE / "decision_grid.txt"
grid = np.loadtxt(grid_path, dtype=float)

sym_grid = grid[:, 0]
inten_grid = grid[:, 1]
z_grid = grid[:, 2]

N = int(np.sqrt(len(z_grid)))
sym_grid = sym_grid.reshape(N, N)
inten_grid = inten_grid.reshape(N, N)
z_grid = z_grid.reshape(N, N)

plt.figure()

plt.contourf(sym_grid, inten_grid, np.sign(z_grid), levels=[-1, 0, 1], alpha=0.3, cmap="bwr")

plt.contour(sym_grid, inten_grid, z_grid, levels=[0], colors="k", linewidths=2)

sym_train = norm_symmetries
inten_train = norm_intensities

pos = y_signed_train == 1
neg = y_signed_train == -1

plt.scatter(sym_train[pos], inten_train[pos], c="red", s=20, label="y = +1")
plt.scatter(sym_train[neg], inten_train[neg], c="blue", s=20, label="y = -1")

plt.xlabel("normalized symmetry")
plt.ylabel("normalized intensity")
plt.title("NN decision boundary in (symmetry, intensity) space")
plt.legend()
plt.tight_layout()
plt.savefig(BASE / "nn_decision_boundary.png", dpi=150)