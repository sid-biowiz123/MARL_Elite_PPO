import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RUN_DIR = "RESULTS/runs"
OUT_TABLES = "RESULTS/tables"
OUT_PLOTS = "RESULTS/plots"

os.makedirs(OUT_TABLES, exist_ok=True)
os.makedirs(OUT_PLOTS, exist_ok=True)


def load_runs():
    rows = []
    for fn in os.listdir(RUN_DIR):
        if not fn.endswith(".json"):
            continue

        with open(os.path.join(RUN_DIR, fn), "r") as f:
            data = json.load(f)

        for r in data["results"]:
            rows.append({
                "mode": data["mode"],
                "density": data["density"],
                "num_crowd": data["num_crowd"],
                "seed": r["seed"],
                "elite_disp": r["elite_disp"],
                "steps": r["steps"],
                "reached_goal": r["reached_goal"],
                "time_to_goal": r["time_to_goal"] if r["time_to_goal"] is not None else np.nan,
            })

    return pd.DataFrame(rows)


def main():
    df = load_runs()
    if len(df) == 0:
        print("No run JSON files found in RESULTS/runs/")
        return

    # ---- Summary table ----
    summary = df.groupby(["mode", "density", "num_crowd"]).agg(
        success_rate=("reached_goal", "mean"),
        disp_mean=("elite_disp", "mean"),
        disp_std=("elite_disp", "std"),
        t_goal_mean=("time_to_goal", "mean"),
    ).reset_index()

    summary["success_rate"] = (100 * summary["success_rate"]).round(1)
    summary["disp_mean"] = summary["disp_mean"].round(3)
    summary["disp_std"] = summary["disp_std"].round(3)
    summary["t_goal_mean"] = summary["t_goal_mean"].round(2)

    summary_path = os.path.join(OUT_TABLES, "summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Saved table -> {summary_path}")

    # ---- Plot 1: success rate vs density ----
    for dens in summary["density"].unique():
        sub = summary[summary["density"] == dens].set_index("mode")
        modes = ["A", "B", "C"]
        vals = [sub.loc[m, "success_rate"] if m in sub.index else 0 for m in modes]

        plt.figure()
        plt.bar(modes, vals)
        plt.ylim(0, 100)
        plt.title(f"Success Rate (%) — density={dens}")
        plt.ylabel("Success Rate (%)")
        plt.xlabel("System (A/B/C)")
        plt.savefig(os.path.join(OUT_PLOTS, f"success_{dens}.png"), dpi=200)
        plt.close()

    # ---- Plot 2: displacement distribution ----
    for dens in df["density"].unique():
        sub = df[df["density"] == dens]
        data = [sub[sub["mode"] == m]["elite_disp"].values for m in ["A", "B", "C"]]

        plt.figure()
        plt.boxplot(data, labels=["A", "B", "C"])
        plt.title(f"Elite displacement distribution — density={dens}")
        plt.ylabel("Elite displacement")
        plt.savefig(os.path.join(OUT_PLOTS, f"disp_box_{dens}.png"), dpi=200)
        plt.close()

    print(f"Saved plots -> {OUT_PLOTS}")


if __name__ == "__main__":
    main()
