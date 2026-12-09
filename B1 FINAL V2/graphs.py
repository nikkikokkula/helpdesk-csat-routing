# ===============================
# Standard & Data Libraries
# ===============================
import os
import pandas as pd

# ===============================
# Visualization Libraries
# ===============================
import matplotlib.pyplot as plt
import seaborn as sns


THICK_COLORS = ["#FF9F1C", "#2EC4B6", "#C77DFF", "#06D6A0", "#FFD166", "#FF6B6B"]


class GraphPlotter:
    """Builds and saves high-contrast comparison charts for classification and regression."""

    def __init__(self, metrics_df=None, class_performance_dfs=None, regression_df=None):
        self.metrics_df = metrics_df if metrics_df is not None else pd.DataFrame()
        self.class_performance_dfs = class_performance_dfs or {}
        self.regression_df = regression_df if regression_df is not None else pd.DataFrame()
        os.makedirs("results", exist_ok=True)

    def create_overall_classification_figure(self, target_name="Classification", figsize=(10.2, 5.4)):
        if self.metrics_df.empty:
            return None

        melted_df = pd.melt(
            self.metrics_df,
            id_vars=["Algorithm"],
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
            var_name="Metric",
            value_name="Score",
        )
        melted_df["Algorithm"] = melted_df["Algorithm"].str.replace(r"\s*\[.*?\]", "", regex=True)
        n_algos = max(1, melted_df["Algorithm"].nunique())

        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        sns.barplot(
            x="Metric",
            y="Score",
            hue="Algorithm",
            data=melted_df,
            palette=THICK_COLORS[:n_algos],
            edgecolor="#000000",
            linewidth=1.2,
            ax=ax,
        )
        ax.set_title(
            f"Classifier Performance Comparison ({target_name})",
            fontsize=13,
            fontweight="bold",
            color="#000000",
            pad=14,
        )
        ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold", color="#000000")
        ax.set_xlabel("Evaluation Metrics", fontsize=11, fontweight="bold", color="#000000")
        ax.set_ylim(0, 118)
        ax.tick_params(colors="#000000", labelsize=10)
        ax.grid(axis="y", alpha=0.3)

        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f", padding=3, fontsize=8.5, color="#000000", fontweight="bold")

        ax.legend(
            title="Algorithms",
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=min(2, n_algos) if n_algos <= 2 else 2,
            frameon=True,
            edgecolor="#000000",
            labelcolor="#000000",
            fontsize=9,
        )

        fig.tight_layout()
        save_path = os.path.join("results", f"{target_name}_classifier_performance.png")
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
        return fig

    def create_regression_comparison_figure(self, target_name="response_time_hours", figsize=(10.6, 5.2)):
        if self.regression_df.empty:
            return None

        df_plot = self.regression_df.copy()
        df_plot["Algorithm"] = df_plot["Algorithm"].str.replace(r"\s*\[.*?\]", "", regex=True)
        n_algos = max(1, df_plot["Algorithm"].nunique())

        fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=100)
        melted_err = pd.melt(
            df_plot,
            id_vars=["Algorithm"],
            value_vars=["MAE", "RMSE"],
            var_name="Error Metric",
            value_name="Hours",
        )
        sns.barplot(
            x="Error Metric",
            y="Hours",
            hue="Algorithm",
            data=melted_err,
            palette=THICK_COLORS[:n_algos],
            edgecolor="#000000",
            linewidth=1.2,
            ax=axes[0],
        )
        axes[0].set_title(f"{target_name} - Error Comparison", fontsize=12, fontweight="bold", color="#000000", pad=12)
        axes[0].set_ylabel("Error (Hours)", fontsize=10, fontweight="bold", color="#000000")
        axes[0].set_xlabel("Metric", fontsize=10, fontweight="bold", color="#000000")
        max_err = max(1.0, float(melted_err["Hours"].max()))
        axes[0].set_ylim(0, max_err * 1.22)
        axes[0].tick_params(colors="#000000", labelsize=9)
        axes[0].grid(axis="y", alpha=0.3)
        axes[0].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=2,
            frameon=True,
            edgecolor="#000000",
            labelcolor="#000000",
            fontsize=8,
        )
        for container in axes[0].containers:
            axes[0].bar_label(container, fmt="%.2f", padding=3, fontsize=8, color="#000000", fontweight="bold")

        sns.barplot(
            x="Algorithm",
            y="R2-Score",
            hue="Algorithm",
            data=df_plot,
            palette=THICK_COLORS[:n_algos],
            edgecolor="#000000",
            linewidth=1.2,
            legend=False,
            ax=axes[1],
        )
        axes[1].set_title(f"{target_name} - R2 Score Comparison", fontsize=12, fontweight="bold", color="#000000", pad=12)
        axes[1].set_ylabel("R2 Score", fontsize=10, fontweight="bold", color="#000000")
        axes[1].set_xlabel("Algorithm", fontsize=10, fontweight="bold", color="#000000")
        axes[1].set_ylim(min(0.0, float(df_plot["R2-Score"].min()) - 0.1), 1.12)
        axes[1].tick_params(axis="x", rotation=16, colors="#000000", labelsize=8.5)
        axes[1].tick_params(axis="y", colors="#000000", labelsize=9)
        axes[1].grid(axis="y", alpha=0.3)
        for container in axes[1].containers:
            axes[1].bar_label(container, fmt="%.3f", padding=3, fontsize=8.5, color="#000000", fontweight="bold")

        fig.tight_layout()
        save_path = os.path.join("results", f"{target_name}_regression_performance.png")
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
        return fig

    def create_class_breakdown_figure(self, target_name="Classification", figsize=(10.6, 5.8)):
        if not self.class_performance_dfs:
            return None

        items = [(k, v) for k, v in self.class_performance_dfs.items() if not v.empty]
        if not items:
            return None

        cols = 2 if len(items) > 1 else 1
        rows = (len(items) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(figsize[0], max(4.8, rows * 3.1)), dpi=100)
        axes_list = [axes] if rows * cols == 1 else list(axes.ravel())

        for idx, (class_name, class_df) in enumerate(items):
            ax = axes_list[idx]
            melted_class_df = pd.melt(
                class_df,
                id_vars=["Algorithm"],
                value_vars=["Precision", "Recall", "F1-Score"],
                var_name="Metric",
                value_name="Score",
            )
            melted_class_df["Algorithm"] = melted_class_df["Algorithm"].str.replace(r"\s*\[.*?\]", "", regex=True)
            n_algos = max(1, melted_class_df["Algorithm"].nunique())
            sns.barplot(
                x="Metric",
                y="Score",
                hue="Algorithm",
                data=melted_class_df,
                palette=THICK_COLORS[:n_algos],
                edgecolor="#000000",
                linewidth=1.0,
                ax=ax,
            )
            ax.set_title(f"Class '{class_name}' Metrics", fontsize=10.5, fontweight="bold", color="#000000")
            ax.set_ylabel("Score (%)", fontsize=9, fontweight="bold", color="#000000")
            ax.set_xlabel("")
            ax.set_ylim(0, 118)
            ax.tick_params(colors="#000000", labelsize=8.5)
            ax.grid(axis="y", alpha=0.3)
            for container in ax.containers:
                ax.bar_label(container, fmt="%.0f", padding=2, fontsize=7.5, color="#000000", fontweight="bold")
            if idx == 0:
                ax.legend(loc="lower right", frameon=True, edgecolor="#000000", labelcolor="#000000", fontsize=7.5)
            elif ax.get_legend() is not None:
                ax.get_legend().remove()

        for j in range(len(items), len(axes_list)):
            axes_list[j].axis("off")

        fig.suptitle(f"{target_name} - Per-Class Algorithm Breakdown", fontsize=13, fontweight="bold", color="#000000")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        return fig

    def save_class_specific_plots(self, target_name="Classification"):
        saved = []
        for class_name, class_df in self.class_performance_dfs.items():
            if class_df.empty:
                continue
            melted_class_df = pd.melt(
                class_df,
                id_vars=["Algorithm"],
                value_vars=["Precision", "Recall", "F1-Score"],
                var_name="Metric",
                value_name="Score",
            )
            melted_class_df["Algorithm"] = melted_class_df["Algorithm"].str.replace(r"\s*\[.*?\]", "", regex=True)
            n_algos = max(1, melted_class_df["Algorithm"].nunique())
            fig, ax = plt.subplots(figsize=(8.6, 4.8))
            sns.barplot(
                x="Metric",
                y="Score",
                hue="Algorithm",
                data=melted_class_df,
                palette=THICK_COLORS[:n_algos],
                edgecolor="#000000",
                linewidth=1.2,
                ax=ax,
            )
            ax.set_title(
                f"{target_name} - Class '{class_name}' Comparison",
                fontsize=12,
                fontweight="bold",
                color="#000000",
                pad=12,
            )
            ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold", color="#000000")
            ax.set_xlabel("Metrics", fontsize=10, fontweight="bold", color="#000000")
            ax.set_ylim(0, 118)
            ax.tick_params(colors="#000000")
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=2,
                frameon=True,
                edgecolor="#000000",
                labelcolor="#000000",
            )
            for container in ax.containers:
                ax.bar_label(container, fmt="%.1f", padding=2, fontsize=8, color="#000000", fontweight="bold")
            fig.tight_layout()
            out_path = os.path.join("results", f"{target_name}_class_{class_name}_performance.png")
            fig.savefig(out_path, dpi=220, bbox_inches="tight")
            plt.close(fig)
            saved.append(out_path)
        return saved
