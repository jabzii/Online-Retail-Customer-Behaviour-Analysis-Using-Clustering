# Online Retail Customer Behaviour Analysis Using Clustering

This project analyses online retail transactions and groups customers according to their purchasing behaviour.

## Project contents

- `app.py` — Streamlit dashboard for interactive customer segmentation.
- `Online_Retail_Customer_Behaviour_Clustering.ipynb` — your updated Jupyter notebook, with Streamlit run instructions added at the end.
- `Online Retail.xlsx` — the uploaded UCI Online Retail dataset.
- `requirements.txt` — Python packages required to run the notebook and dashboard.

## Features in the Streamlit dashboard

- Loads and cleans the Online Retail Excel dataset.
- Calculates customer-level Recency, Frequency, Monetary value and Average Transaction Value.
- Applies log transformation and StandardScaler, following the notebook workflow.
- Runs K-Means and DBSCAN.
- Allows the user to adjust the number of K-Means clusters and DBSCAN parameters.
- Displays customer KPIs, feature distributions, cluster sizes, cluster profiles and scatter plots.
- Allows filtering/searching customers and downloading the selected customer segments as CSV.

## Run locally on Windows

1. Extract the ZIP file.
2. Open the extracted project folder.
3. Open Command Prompt or the VS Code terminal in this folder.
4. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

5. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

6. Start the Streamlit dashboard:

   ```bash
   streamlit run app.py
   ```

   Do not run the app with `python app.py`. Running it that way starts Streamlit
   widgets outside a Streamlit server session and produces `missing
   ScriptRunContext` and `Session state does not function` warnings.

7. Streamlit will open the dashboard in your browser. If it does not, open the local URL printed in the terminal (usually `http://localhost:8501`).

## Run the Jupyter notebook

Open `Online_Retail_Customer_Behaviour_Clustering.ipynb` in Jupyter Notebook or VS Code and run the cells from top to bottom. The Excel dataset is in the same folder as the notebook.

## Deploy online using Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `Online Retail.xlsx` to the repository. You may also upload the notebook and README.
3. Open Streamlit Community Cloud and connect your GitHub account.
4. Select the repository, branch and `app.py` as the main file.
5. Deploy the app.

**Dataset note:** The Excel file is included in this ZIP for local use. If you prefer not to store the dataset in GitHub, remove it from the repository and use the dashboard's sidebar uploader after deployment. For a public deployment, confirm that the dataset's size is within the hosting platform's current limits.

## Methodology

The application follows the notebook's main workflow:

1. Remove rows without CustomerID.
2. Remove cancelled invoices (InvoiceNo beginning with `C`).
3. Keep only positive quantities and unit prices.
4. Calculate `TotalAmount = Quantity * UnitPrice`.
5. Aggregate transactions by CustomerID.
6. Calculate Recency, Frequency, Monetary and Average Transaction Value.
7. Apply `log1p` to Monetary, Frequency and Average Transaction Value.
8. Standardize the four model features using StandardScaler.
9. Fit K-Means and DBSCAN.

The silhouette score is a clustering evaluation metric, not classification accuracy. DBSCAN may produce one cluster or noise points depending on its `eps` and `min_samples` settings.
