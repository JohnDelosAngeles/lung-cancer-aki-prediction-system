import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("visualizations", exist_ok=True)
# -----------------------------
# 1. LOAD DATA
# -----------------------------
df = pd.read_csv("output/daily_predictions.csv")

# Convert predicted risk to numeric
df["predicted_risk"] = (
    df["predicted_risk"]
    .str.replace("%", "", regex=False)
    .astype(float)
)

# -----------------------------
# 2. RISK OVER TIME (PER PATIENT)
# -----------------------------
for patient_id in df["patient_id"].unique():

    patient_df = df[df["patient_id"] == patient_id]

    plt.figure()

    plt.plot(
        patient_df["icu_day"],
        patient_df["predicted_risk"],
        marker="o"
    )

    plt.title(f"AKI Risk Over Time (Patient {patient_id})")
    plt.xlabel("ICU Day")
    plt.ylabel("Predicted AKI Risk (%)")
    plt.grid(True)

    plt.savefig(f"visualizations/risk_over_time_{patient_id}.png")
    plt.close()

print("Saved: Risk over time plots")

# -----------------------------
# 3. GLOBAL SHAP FEATURE IMPORTANCE
# -----------------------------
shap_cols = [c for c in df.columns if c.startswith("shap_")]

importance = (
    df[shap_cols]
    .abs()
    .mean()
    .sort_values(ascending=False)
)

plt.figure()

importance.plot(kind="bar")

plt.title("Global Feature Importance (SHAP)")
plt.xlabel("Feature")
plt.ylabel("Mean |SHAP Value|")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("visualizations/feature_importance_shap.png")
plt.close()

print("Saved: SHAP feature importance")

# -----------------------------
# 4. TOP FEATURE FREQUENCY
# -----------------------------
feature_counts = {}

for row in df["top_features"]:

    features = [x.split(":")[0].strip() for x in row.split("|")]

    for feature in features:
        feature_counts[feature] = feature_counts.get(feature, 0) + 1

feature_counts = pd.Series(feature_counts).sort_values(ascending=False)

plt.figure()

feature_counts.plot(kind="bar")

plt.title("Most Frequently Important Features")
plt.xlabel("Feature")
plt.ylabel("Count")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("visualizations/top_feature_frequency.png")
plt.close()

print("Saved: Top feature frequency")

# -----------------------------
# 5. RISK vs OLIGURIA
# -----------------------------
plt.figure()

df.boxplot(
    column="predicted_risk",
    by="flag_oliguria_24h"
)

plt.title("Predicted AKI Risk vs Oliguria")
plt.suptitle("")
plt.xlabel("Oliguria (0 = No, 1 = Yes)")
plt.ylabel("Predicted Risk (%)")

plt.savefig("visualizations/risk_vs_oliguria.png")
plt.close()

print("Saved: Risk vs oliguria")

# -----------------------------
# 6. RISK vs VASOPRESSOR
# -----------------------------
plt.figure()

df.boxplot(
    column="predicted_risk",
    by="is_on_vasopressor"
)

plt.title("Predicted AKI Risk vs Vasopressor Use")
plt.suptitle("")
plt.xlabel("Receiving Vasopressor")
plt.ylabel("Predicted Risk (%)")

plt.savefig("visualizations/risk_vs_vasopressor.png")
plt.close()

print("Saved: Risk vs vasopressor")

# -----------------------------
# 7. RISK vs NEPHROTOXIC MEDICATION
# -----------------------------
plt.figure()

df.boxplot(
    column="predicted_risk",
    by="is_on_nephrotoxic"
)

plt.title("Predicted AKI Risk vs Nephrotoxic Medication")
plt.suptitle("")
plt.xlabel("Receiving Nephrotoxic Medication")
plt.ylabel("Predicted Risk (%)")

plt.savefig("visualizations/risk_vs_nephrotoxic.png")
plt.close()

print("Saved: Risk vs nephrotoxic medication")

# -----------------------------
# 8. RISK vs LACTATE
# -----------------------------
plt.figure()

plt.scatter(
    df["lactate"],
    df["predicted_risk"]
)

plt.title("Predicted AKI Risk vs Lactate")
plt.xlabel("Lactate")
plt.ylabel("Predicted Risk (%)")

plt.grid(True)

plt.savefig("visualizations/risk_vs_lactate.png")
plt.close()

print("Saved: Risk vs lactate")

# -----------------------------
# 9. RISK vs MEAN ARTERIAL PRESSURE
# -----------------------------
plt.figure()

plt.scatter(
    df["mean arterial pressure"],
    df["predicted_risk"]
)

plt.title("Predicted AKI Risk vs Mean Arterial Pressure")
plt.xlabel("Mean Arterial Pressure")
plt.ylabel("Predicted Risk (%)")

plt.grid(True)

plt.savefig("visualizations/risk_vs_map.png")
plt.close()

print("Saved: Risk vs MAP")

# -----------------------------
# 10. RISK vs URINE OUTPUT
# -----------------------------
plt.figure()

plt.scatter(
    df["uo_rate_ml_kg_hr"],
    df["predicted_risk"]
)

plt.title("Predicted AKI Risk vs Urine Output")
plt.xlabel("Urine Output (mL/kg/hr)")
plt.ylabel("Predicted Risk (%)")

plt.grid(True)

plt.savefig("visualizations/risk_vs_urine_output.png")
plt.close()

print("Saved: Risk vs urine output")

# -----------------------------
# 11. AVERAGE RISK BY ICU DAY
# -----------------------------
daily = (
    df.groupby("icu_day")["predicted_risk"]
    .mean()
)

plt.figure()

daily.plot(marker="o")

plt.title("Average AKI Risk by ICU Day")
plt.xlabel("ICU Day")
plt.ylabel("Average Predicted Risk (%)")

plt.grid(True)

plt.savefig("visualizations/average_risk_by_day.png")
plt.close()

print("Saved: Average risk by ICU day")

# -----------------------------
# 12. RISK DISTRIBUTION
# -----------------------------
plt.figure()

plt.hist(
    df["predicted_risk"],
    bins=20
)

plt.title("Distribution of Predicted AKI Risk")
plt.xlabel("Predicted Risk (%)")
plt.ylabel("Frequency")

plt.savefig("visualizations/risk_distribution.png")
plt.close()

print("Saved: Risk distribution")

print("\nAll visualizations saved successfully.")