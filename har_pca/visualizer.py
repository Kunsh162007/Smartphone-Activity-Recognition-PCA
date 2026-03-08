import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import os


class HARVisualizer:
    """Premium visualization suite for the HAR PCA showcase."""

    # ── Colour system ────────────────────────────────────────────────
    #  Cool blues  → stationary activities
    #  Warm oranges → dynamic / walking activities
    ACTIVITY_STYLE = {
        "LAYING":             {"color": "#1A5276", "marker": "o", "group": "Stationary"},
        "SITTING":            {"color": "#2E86C1", "marker": "s", "group": "Stationary"},
        "STANDING":           {"color": "#85C1E9", "marker": "D", "group": "Stationary"},
        "WALKING":            {"color": "#E67E22", "marker": "^", "group": "Dynamic"},
        "WALKING_UPSTAIRS":   {"color": "#CB4335", "marker": "v", "group": "Dynamic"},
        "WALKING_DOWNSTAIRS": {"color": "#F39C12", "marker": ">", "group": "Dynamic"},
    }

    def __init__(self, output_dir="plots"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        plt.rcParams.update({
            "font.family": "sans-serif",
            "axes.titlesize": 20,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "figure.facecolor": "white",
        })

    # ── helpers ──────────────────────────────────────────────────────

    def _style(self, activity):
        return self.ACTIVITY_STYLE.get(activity, {"color": "grey", "marker": "o", "group": "?"})

    @staticmethod
    def _insight_box(ax, text, x=0.97, y=0.97):
        ax.text(x, y, text, transform=ax.transAxes, fontsize=10, va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#BDC3C7", alpha=0.92),
                wrap=True)

    def _save(self, name):
        path = os.path.join(self.output_dir, name)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  ✓ Saved {name}")
        return path

    # ── 1. 2-D cluster plot ──────────────────────────────────────────

    def plot_pca_2d(self, X_pca, y_names,
                    title="PCA Projection — Human Activity Clusters (2D)"):
        fig, ax = plt.subplots(figsize=(14, 9))
        unique = sorted(set(y_names))

        for act in unique:
            s = self._style(act)
            mask = np.array([n == act for n in y_names])
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       label=act.replace("_", " "),
                       color=s["color"], marker=s["marker"],
                       alpha=0.65, s=40, edgecolor="white", linewidth=0.3)

        # dynamic zone labels — compute group centroids
        static_mask = np.array([self._style(n)["group"] == "Stationary" for n in y_names])
        dynamic_mask = ~static_mask
        if np.any(static_mask):
            cx, cy = X_pca[static_mask, 0].mean(), X_pca[static_mask, 1].mean()
            ax.annotate("STATIONARY\nZONE", (cx, cy), fontsize=14, fontweight="bold",
                        color="#1A5276", ha="center", va="center",
                        bbox=dict(fc="white", alpha=0.6, ec="none", pad=4))
        if np.any(dynamic_mask):
            cx, cy = X_pca[dynamic_mask, 0].mean(), X_pca[dynamic_mask, 1].mean()
            ax.annotate("DYNAMIC\nZONE", (cx, cy), fontsize=14, fontweight="bold",
                        color="#CB4335", ha="center", va="center",
                        bbox=dict(fc="white", alpha=0.6, ec="none", pad=4))

        self._insight_box(ax,
            "💡 WHAT THIS SHOWS\n"
            "Each dot is a 2.56-second sensor window from a smartphone.\n"
            "PC1 (x-axis) captures the biggest signal difference — motion\n"
            "intensity — while PC2 separates motion types within each zone.")

        ax.set_title(title, pad=20)
        ax.set_xlabel("Principal Component 1  (motion intensity →)")
        ax.set_ylabel("Principal Component 2  (motion type →)")
        ax.legend(title="Activity", loc="upper left", frameon=True, shadow=True)
        ax.grid(True, ls=":", alpha=0.3)
        fig.tight_layout()
        self._save("har_pca_2d.png")

    # ── 2. 3-D cluster plot ──────────────────────────────────────────

    def plot_pca_3d(self, X_pca, y_names,
                    title="3-D PCA Projection — Deeper Cluster Separation"):
        fig = plt.figure(figsize=(15, 10))
        ax = fig.add_subplot(111, projection="3d")
        unique = sorted(set(y_names))

        for act in unique:
            s = self._style(act)
            mask = np.array([n == act for n in y_names])
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
                       label=act.replace("_", " "),
                       color=s["color"], marker=s["marker"], alpha=0.55, s=35)

        ax.set_title(title, pad=25)
        ax.set_xlabel("PC1  (intensity)")
        ax.set_ylabel("PC2  (type)")
        ax.set_zlabel("PC3  (nuance)")

        ax.text2D(0.02, 0.95,
            "💡 WHAT THIS SHOWS\n"
            "The 3rd component adds depth, helping separate\n"
            "WALKING UPSTAIRS from DOWNSTAIRS — differences\n"
            "invisible in the 2-D view above.",
            transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle="round", fc="white", alpha=0.85))

        ax.legend(title="Activity", bbox_to_anchor=(1.08, 0.95))
        ax.view_init(elev=22, azim=42)
        fig.tight_layout()
        self._save("har_pca_3d.png")

    # ── 3. Scree / variance plot  ────────────────────────────────────

    def plot_explained_variance(self, explained_variance_ratio,
                                title="Scree Plot — How Many Components Do We Need?"):
        fig, ax1 = plt.subplots(figsize=(13, 7))
        k = len(explained_variance_ratio)
        xs = np.arange(1, k + 1)
        cumvar = np.cumsum(explained_variance_ratio)

        # bars — individual variance
        ax1.bar(xs, explained_variance_ratio, color="#2ECC71", alpha=0.55,
                label="Individual variance", width=0.8)
        ax1.set_xlabel("Principal Component Index")
        ax1.set_ylabel("Individual Explained Variance", color="#27AE60")
        ax1.tick_params(axis="y", labelcolor="#27AE60")

        # line — cumulative variance (secondary axis)
        ax2 = ax1.twinx()
        ax2.plot(xs, cumvar, "o-", color="#2C3E50", lw=2.5, ms=4,
                 label="Cumulative variance")
        ax2.set_ylabel("Cumulative Explained Variance", color="#2C3E50")
        ax2.tick_params(axis="y", labelcolor="#2C3E50")
        ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))

        # 90 % threshold
        ax2.axhline(0.90, ls="--", color="#E74C3C", alpha=0.7, lw=1.5)
        # find crossing index
        cross_idx = int(np.searchsorted(cumvar, 0.90))
        if cross_idx < k:
            ax2.annotate(f"90 % at k = {cross_idx + 1}",
                         xy=(cross_idx + 1, cumvar[cross_idx]),
                         xytext=(cross_idx + 8, 0.82),
                         fontsize=12, fontweight="bold", color="#E74C3C",
                         arrowprops=dict(arrowstyle="->", color="#E74C3C", lw=1.5))

        self._insight_box(ax2,
            "💡 WHAT THIS SHOWS\n"
            "Each bar is the variance a single component adds.\n"
            "The line shows the running total.  We need only ~30–50\n"
            "components (out of 561) to capture ≥ 90 % of the signal.",
            x=0.55, y=0.45)

        ax1.set_title(title, pad=20)
        fig.legend(loc="lower right", bbox_to_anchor=(0.88, 0.15), frameon=True)
        fig.tight_layout()
        self._save("har_variance.png")

    # ── 4. Biplot  ───────────────────────────────────────────────────

    def plot_biplot(self, X_pca, components, feature_names, y_names,
                    title="Biplot — Which Sensor Signals Drive the Separation?"):
        fig, ax = plt.subplots(figsize=(15, 10))
        unique = sorted(set(y_names))

        for act in unique:
            s = self._style(act)
            mask = np.array([n == act for n in y_names])
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       color=s["color"], alpha=0.10, s=12)

        # arrows for top-7 features
        coeff = components.T
        mags = np.sqrt(coeff[:, 0] ** 2 + coeff[:, 1] ** 2)
        top = np.argsort(mags)[-7:]
        scale = np.max(np.abs(X_pca[:, :2])) * 0.85

        for i in top:
            ax.annotate("",
                xy=(coeff[i, 0] * scale, coeff[i, 1] * scale),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#C0392B", lw=2))
            ax.text(coeff[i, 0] * scale * 1.12, coeff[i, 1] * scale * 1.12,
                    feature_names[i], fontsize=10, fontweight="bold",
                    color="#922B21", ha="center", va="center",
                    bbox=dict(fc="white", alpha=0.85, ec="none"))

        self._insight_box(ax,
            "💡 WHAT THIS SHOWS\n"
            "Red arrows are the original sensor features projected onto PC space.\n"
            "Longer arrows = more influence.  Features like tGravityAcc and\n"
            "tBodyAccJerk point toward the clusters they help define.")

        ax.set_title(title, pad=20)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(True, alpha=0.15)
        fig.tight_layout()
        self._save("har_biplot.png")

    # ── 5. Heatmap  ──────────────────────────────────────────────────

    def plot_component_heatmap(self, components, feature_names,
                               title="Loading Matrix — Feature Weights for Top 5 PCs"):
        fig, ax = plt.subplots(figsize=(16, 7))
        n_pcs = min(5, components.shape[0])
        sub = components[:n_pcs]

        # pick 15 most variable features
        var = np.var(sub, axis=0)
        idx = np.argsort(var)[-15:]

        data = sub[:, idx]
        yl = [f"PC {i+1}" for i in range(n_pcs)]
        xl = [feature_names[i] for i in idx]

        sns.heatmap(data, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                    xticklabels=xl, yticklabels=yl, linewidths=0.4,
                    cbar_kws={"label": "Loading weight"}, ax=ax)

        self._insight_box(ax,
            "💡 WHAT THIS SHOWS\n"
            "Each cell shows how strongly a sensor signal loads onto\n"
            "a principal component.  Red / blue extremes indicate the\n"
            "features that most define that component's direction.")

        ax.set_title(title, pad=20)
        plt.xticks(rotation=40, ha="right")
        fig.tight_layout()
        self._save("har_heatmap.png")

    # ── 6. Feature importance bar  ───────────────────────────────────

    def plot_feature_importance(self, components, feature_names,
                                title="Top 15 Features Driving Principal Component 1"):
        fig, ax = plt.subplots(figsize=(12, 7))
        loads = components[0]
        idx = np.argsort(np.abs(loads))[-15:]
        vals = loads[idx]
        names = [feature_names[i] for i in idx]

        colors = ["#2ECC71" if v > 0 else "#E74C3C" for v in vals]
        bars = ax.barh(range(len(idx)), vals, color=colors, edgecolor="white", height=0.7)

        ax.set_yticks(range(len(idx)))
        ax.set_yticklabels(names)
        ax.axvline(0, color="black", lw=0.8)

        self._insight_box(ax,
            "💡 WHAT THIS SHOWS\n"
            "Green bars push the score right (toward stationary),\n"
            "red bars push it left (toward dynamic motion).\n"
            "The strongest contributors are gravity and body-jerk signals.",
            x=0.97, y=0.20)

        ax.set_title(title, pad=20)
        ax.set_xlabel("Loading weight on PC1")
        ax.grid(True, axis="x", alpha=0.25)
        fig.tight_layout()
        self._save("har_feature_importance.png")

    # ── 7. Reconstruction error  ─────────────────────────────────────

    def plot_reconstruction_error(self, ks, errors,
                                  title="Reconstruction Error vs. Number of Components"):
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(ks, errors, "o-", color="#8E44AD", lw=2.5, ms=7,
                markerfacecolor="white", markeredgewidth=2)

        # annotate first & last
        ax.annotate(f"k={ks[0]}  RMSE={errors[0]:.4f}",
                    xy=(ks[0], errors[0]), xytext=(ks[0]+5, errors[0]+0.002),
                    fontsize=11, arrowprops=dict(arrowstyle="->", color="#8E44AD"))
        ax.annotate(f"k={ks[-1]}  RMSE={errors[-1]:.4f}",
                    xy=(ks[-1], errors[-1]), xytext=(ks[-1]-15, errors[-1]+0.01),
                    fontsize=11, arrowprops=dict(arrowstyle="->", color="#8E44AD"))

        self._insight_box(ax,
            "💡 WHAT THIS SHOWS\n"
            "As we add more components, reconstruction improves (error drops).\n"
            "The steep initial drop proves that the first few PCs carry\n"
            "the vast majority of information in the sensor data.")

        ax.set_title(title, pad=20)
        ax.set_xlabel("Number of Components (k)")
        ax.set_ylabel("Root-Mean-Square Error (RMSE)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._save("har_reconstruction.png")
