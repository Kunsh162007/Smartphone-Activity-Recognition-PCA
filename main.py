"""
main.py — HAR PCA Showcase Pipeline
====================================
Loads the UCI Human Activity Recognition dataset, applies a custom
SVD-based PCA, generates publication-quality visualisations, and
prints a full technical summary.
"""

import os
import numpy as np
from har_pca.data_loader import HARDataLoader
from har_pca.module import PCAModule
from har_pca.visualizer import HARVisualizer


def _print_section(title):
    w = 60
    print(f"\n{'═' * w}")
    print(f"  {title}")
    print(f"{'═' * w}")


def run_showcase():
    _print_section("HAR · PCA SHOWCASE")

    # 1. Paths
    base = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base, "UCI HAR Dataset")
    plot_dir  = os.path.join(base, "plots")

    loader     = HARDataLoader(data_path)
    visualizer = HARVisualizer(plot_dir)

    # 2. Load
    X, y_num = loader.load_train_data()
    y_names  = loader.get_activity_names(y_num)

    # ── Dataset summary ──────────────────────────────────────────
    _print_section("DATASET SUMMARY")
    print(f"  Samples   : {X.shape[0]:,}")
    print(f"  Features  : {X.shape[1]}")
    print(f"  Classes   : {len(loader.activity_labels)}")
    print()
    # class distribution
    labels, counts = np.unique(y_num, return_counts=True)
    for lab, cnt in zip(labels, counts):
        name = loader.activity_labels[lab]
        pct  = cnt / len(y_num) * 100
        bar  = "█" * int(pct / 2)
        print(f"    {name:<25s}  {cnt:>5d}  ({pct:5.1f}%)  {bar}")

    # 3. PCA
    _print_section("PCA ANALYSIS  (n_components = 50)")
    pca = PCAModule(n_components=50)
    X_pca = pca.fit_transform(X)

    var_2  = pca.cumulative_variance()[1] * 100
    var_10 = pca.cumulative_variance()[9] * 100
    var_50 = pca.cumulative_variance()[-1] * 100
    print(f"  Variance captured (k= 2) : {var_2:6.2f} %")
    print(f"  Variance captured (k=10) : {var_10:6.2f} %")
    print(f"  Variance captured (k=50) : {var_50:6.2f} %")
    print(f"  Compression ratio        : {X.shape[1]}→50  "
          f"({(1 - 50/X.shape[1])*100:.0f}% reduction)")

    # ── Reconstruction error at multiple k ────────────────────────
    _print_section("RECONSTRUCTION ERROR")
    ks = [2, 5, 10, 20, 30, 50]
    errors = []
    for k in ks:
        tmp = PCAModule(n_components=k).fit(X)
        err = tmp.reconstruction_error(X)
        errors.append(err)
        print(f"  k={k:>3d}  →  RMSE = {err:.6f}")

    # 4. Sklearn comparison (if available)
    try:
        from sklearn.decomposition import PCA as SkPCA
        _print_section("SKLEARN CROSS-CHECK")
        sk = SkPCA(n_components=50).fit(X)
        maxdiff = np.max(np.abs(pca.explained_variance_ratio_ - sk.explained_variance_ratio_))
        match = "✓ MATCH" if maxdiff < 1e-10 else f"✗ diff = {maxdiff:.2e}"
        print(f"  Max variance-ratio difference : {maxdiff:.2e}  {match}")
    except ImportError:
        print("\n  (sklearn not installed — skipping cross-check)")

    # 5. Generate all visual assets
    _print_section("GENERATING VISUAL ASSETS")
    visualizer.plot_pca_2d(X_pca, y_names)
    visualizer.plot_pca_3d(X_pca, y_names)
    visualizer.plot_explained_variance(pca.explained_variance_ratio_)
    visualizer.plot_biplot(X_pca, pca.components_, loader.feature_names, y_names)
    visualizer.plot_component_heatmap(pca.components_, loader.feature_names)
    visualizer.plot_feature_importance(pca.components_, loader.feature_names)
    visualizer.plot_reconstruction_error(ks, errors)

    _print_section("SHOWCASE COMPLETE")
    print(f"  7 plots saved to  {plot_dir}/")
    print(f"  Ready for GitHub & LinkedIn!\n")


if __name__ == "__main__":
    run_showcase()
