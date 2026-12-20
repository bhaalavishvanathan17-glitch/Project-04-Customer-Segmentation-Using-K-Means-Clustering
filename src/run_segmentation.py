"""
Customer Segmentation with K-Means
Run from the project root: python src/run_segmentation.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Mall_Customers.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42

def main():
    customers = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(customers)} customers.")
    print("Missing values:", int(customers.isna().sum().sum()))

    features = ["Annual Income (k$)", "Spending Score (1-100)"]
    X = customers[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow curve: lower inertia is better, but very large K creates tiny groups.
    k_values = range(1, 11)
    inertias = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        model.fit(X_scaled)
        inertias.append(model.inertia_)

    plt.figure(figsize=(9, 5))
    plt.plot(list(k_values), inertias, marker="o")
    plt.title("Elbow Method for Choosing K")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia")
    plt.xticks(list(k_values))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "elbow_curve.png", dpi=160)
    plt.close()

    # Five clusters are used for this included teaching dataset.
    kmeans = KMeans(n_clusters=5, random_state=RANDOM_STATE, n_init=10)
    customers["Cluster"] = kmeans.fit_predict(X_scaled)

    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=customers, x=features[0], y=features[1],
                    hue="Cluster", palette="Set2", s=75)
    plt.title("Customer Segments – K-Means Clustering")
    plt.xlabel("Annual Income (thousands of dollars)")
    plt.ylabel("Spending Score (1–100)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "customer_clusters.png", dpi=160)
    plt.close()

    summary = customers.groupby("Cluster").agg(
        Customer_Count=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income_k=(features[0], "mean"),
        Average_Spending_Score=(features[1], "mean")
    ).reset_index()

    income_mid = customers[features[0]].median()
    spending_mid = customers[features[1]].median()

    def persona(row):
        income = row["Average_Income_k"]
        spending = row["Average_Spending_Score"]
        # A cluster close to both medians represents the middle/regular segment.
        if abs(income - income_mid) < 18 and abs(spending - spending_mid) < 12:
            return "Regular Shoppers"
        if income >= income_mid and spending >= spending_mid:
            return "VIP Big Spenders"
        if income >= income_mid and spending < spending_mid:
            return "Careful / Potential Customers"
        if income < income_mid and spending >= spending_mid:
            return "Impulse Shoppers"
        return "Budget Shoppers"

    summary["Persona"] = summary.apply(persona, axis=1)
    actions = {
        "VIP Big Spenders": "Premium membership, early access, and exclusive experiences.",
        "Careful / Potential Customers": "Product education, quality comparisons, and personalized offers.",
        "Impulse Shoppers": "Limited-time deals, bundles, and checkout offers.",
        "Budget Shoppers": "Value packs, discounts, and affordable essentials.",
        "Regular Shoppers": "Loyalty points, relevant recommendations, and seasonal campaigns."
    }
    summary["Marketing Recommendation"] = summary["Persona"].map(actions)

    summary.to_csv(OUTPUT_DIR / "customer_personas.csv", index=False)
    customers.to_csv(OUTPUT_DIR / "customers_with_clusters.csv", index=False)

    print("\\nCUSTOMER PERSONAS")
    print(summary.round(1).to_string(index=False))
    print(f"\\nDone! Charts and CSV files saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
