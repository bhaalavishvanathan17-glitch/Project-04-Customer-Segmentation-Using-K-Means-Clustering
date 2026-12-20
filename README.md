# Project 04: Customer Segmentation Using K-Means Clustering

**InternJourneys | Data Science Track**

## Objective
Use K-Means clustering to group mall shoppers using annual income and spending score. Summarize the groups as customer personas and suggest marketing actions.

## Dataset
`data/Mall_Customers.csv` contains 175 **synthetic sample records** generated with a fixed random seed. It is included so this project runs offline and reproducibly. Do not describe it as real customer data.

Columns:
- `CustomerID`: unique sample customer number
- `Gender`: sample gender category
- `Age`: age in years
- `Annual Income (k$)`: annual income in thousands of dollars
- `Spending Score (1-100)`: shopping-spending score

## Folder structure
```text
customer_segmentation_project/
├── data/
│   └── Mall_Customers.csv
├── outputs/                  # generated after running
├── screenshots/              # place notebook screenshots here
├── src/
│   └── run_segmentation.py
├── customer_segmentation.ipynb
├── requirements.txt
└── README.md
```

## Setup (macOS / Linux)
```bash
cd customer_segmentation_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Python pipeline
```bash
python src/run_segmentation.py
```

## Run the notebook
```bash
jupyter notebook customer_segmentation.ipynb
```
Run cells from top to bottom. Run the notebook from the project root so the relative path `data/Mall_Customers.csv` works.

## Expected output
After running, the `outputs/` folder contains:
- `elbow_curve.png` – Elbow Method plot
- `customer_clusters.png` – colour-coded customer cluster scatter plot
- `customer_personas.csv` – persona summary and marketing actions
- `customers_with_clusters.csv` – each customer with its cluster number

## Screenshots for submission
After running the notebook:
1. Capture the Elbow Method chart.
2. Capture the customer cluster scatter plot.
3. Capture the persona table output.
4. Save the images in `screenshots/` with clear names, for example `01_elbow_curve.png`, `02_customer_clusters.png`, and `03_persona_table.png`.
5. Add them below in this README before pushing to GitHub.

### Elbow curve
![Elbow curve](outputs/elbow_curve.png)

### Customer clusters
![Customer clusters](outputs/customer_clusters.png)

## How it works (simple explanation)
1. **Feature selection:** use annual income and spending score.
2. **Scaling:** standardize the two columns so their ranges are comparable.
3. **Elbow Method:** fit K-Means for K values 1–10 and compare inertia.
4. **K-Means:** train the final model with five clusters for this sample dataset.
5. **Interpretation:** compare average income and spending in each cluster.
6. **Marketing:** recommend an action that matches each customer persona.

The choice `K=5` is used as a teaching example for this included dataset. For another dataset, inspect the elbow curve and validate the choice rather than automatically assuming five clusters.

## GitHub checklist
- [ ] Notebook runs from the first cell to the last without errors.
- [ ] Dataset is included and its synthetic nature is clearly disclosed.
- [ ] Elbow curve screenshot is saved.
- [ ] Cluster scatter plot screenshot is saved.
- [ ] Persona table screenshot is saved.
- [ ] README explains the objective, dataset, method, and findings.
- [ ] `requirements.txt` is included.
- [ ] No virtual environment, secrets, or unnecessary temporary files are committed.

## Push to GitHub
Create an empty GitHub repository, then run:
```bash
git init
git add .
git commit -m "Add customer segmentation K-Means project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```
Replace the remote URL with your own repository URL.

### Generated persona summary

Open `outputs/customer_personas.csv` for the complete persona table and recommendations.
