import pandas as pd
import numpy as np

# 1. Load file
file_path = "peer_2.csv"
df = pd.read_csv(file_path)

# Clean potential spaces in column names
df.columns = df.columns.str.strip()

# --- CALCULATIONS ---

# 1. Predicted Y0
# Formula: Plateau + (1 - Plateau) * e^K
df["Y0_pred"] = df["plateau"] + (1 - df["plateau"]) * np.exp(df["K"])
df["Y0_abs_error"] = (df["Y0"] - df["Y0_pred"]).abs()
df["Y0_pct_error"] = df["Y0_abs_error"] / df["Y0"] * 100

# 2. Predicted Half-life
# Formula: ln(2) / K
df["HL_pred"] = np.log(2) / df["K"]
df["HL_abs_error"] = (df["Half-life"] - df["HL_pred"]).abs()
df["HL_pct_error"] = df["HL_abs_error"] / df["Half-life"] * 100

# 3. Predicted AUC
# Formula: Y0 / K
df["AUC_pred"] = df["Y0"] / df["K"]
df["AUC_abs_error"] = (df["AUC"] - df["AUC_pred"]).abs()
df["AUC_pct_error"] = df["AUC_abs_error"] / df["AUC"] * 100

# --- SUMMARY STATISTICS (ALL RATS) ---

print("-" * 60)
print("MEAN ABSOLUTE ERROR (ALL RATS)")
print("-" * 60)
print(f"Y0        : {df['Y0_abs_error'].mean():.4f}  "
      f"(mean % error = {df['Y0_pct_error'].mean():.2f}%)")
print(f"Half-life : {df['HL_abs_error'].mean():.6f}  "
      f"(mean % error = {df['HL_pct_error'].mean():.2f}%)")
print(f"AUC       : {df['AUC_abs_error'].mean():.10f}  "
      f"(mean % error = {df['AUC_pct_error'].mean():.2f}%)")
print("-" * 60)

# --- FULL RESULTS TABLE ---

cols_for_table = [
    "ratID", "K", "plateau",
    "Y0", "Y0_pred", "Y0_abs_error", "Y0_pct_error",
    "Half-life", "HL_pred", "HL_abs_error", "HL_pct_error",
    "AUC", "AUC_pred", "AUC_abs_error", "AUC_pct_error"
]

results_table = df[cols_for_table]

print("\nFull results table (first 10 rows):")
print(results_table.head(10).to_string(index=False))

# Optional: save full table to a CSV file
results_table.to_csv("peer_2_model_fit_results.csv", index=False)
# Or to Excel:
# results_table.to_excel("peer_2_model_fit_results.xlsx", index=False)
