
import matplotlib.pyplot as plt
import pandas as pd

# Średnia liczba features
features = pd.DataFrame([
    ["RT-s", "uni", 10, 5121.5],
    ["RT-s", "uni", 30, 10353.8],
    ["RT-s", "uni", 100, 20260.5],
    ["RT-s", "bi", 10, 19743.9],
    ["RT-s", "bi", 30, 48465.9],
    ["RT-s", "bi", 100, 122817.5],

    ["RT-2k", "uni", 10, 14685.6],
    ["RT-2k", "uni", 30, 26591.4],
    ["RT-2k", "uni", 100, 48403.9],
    ["RT-2k", "bi", 10, 88212.8],
    ["RT-2k", "bi", 30, 200855.8],
    ["RT-2k", "bi", 100, 481300.4]
], columns=["Dataset", "Type", "Size", "Features"])


# Accuracy dla NBSVM
accuracy = pd.DataFrame([
    ["RT-s", "uni", 10, 0.650625],
    ["RT-s", "uni", 30, 0.718760],
    ["RT-s", "uni", 100, 0.761061],
    ["RT-s", "bi", 10, 0.659985],
    ["RT-s", "bi", 30, 0.728776],
    ["RT-s", "bi", 100, 0.778283],

    ["RT-2k", "uni", 10, 0.7650],
    ["RT-2k", "uni", 30, 0.8290],
    ["RT-2k", "uni", 100, 0.8735],
    ["RT-2k", "bi", 10, 0.7710],
    ["RT-2k", "bi", 30, 0.8415],
    ["RT-2k", "bi", 100, 0.8980]
], columns=["Dataset", "Type", "Size", "Accuracy"])


# Połączenie danych
df = pd.merge(
    features,
    accuracy,
    on=["Dataset", "Type", "Size"]
)


# Dwa osobne wykresy
for dataset in ["RT-s", "RT-2k"]:

    plt.figure(figsize=(9, 6))

    data = df[df["Dataset"] == dataset]

    for feature_type in ["uni", "bi"]:

        subset = data[
            data["Type"] == feature_type
        ].sort_values("Features")

        plt.plot(
            subset["Features"],
            subset["Accuracy"],
            marker="o",
            markersize=8,
            linewidth=2.5,
            label=feature_type.upper()
        )

        # Oznaczenie wielkości zbioru treningowego
        for _, row in subset.iterrows():
            plt.annotate(
                f'{row["Size"]}%',
                (row["Features"], row["Accuracy"]),
                xytext=(5, 9),
                textcoords="offset points",
                fontsize=9
            )

    plt.xscale("log")

    plt.xlabel("Average number of features", fontsize=12)
    plt.ylabel("Mean Accuracy", fontsize=12)

    plt.title(
        f"NBSVM: Features vs Accuracy ({dataset})",
        fontsize=14
    )

    plt.legend(title="Feature type")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"NBSVM_features_accuracy_{dataset}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
