📘 Customer Segmentation Using K‑Means Clustering
This project applies unsupervised machine learning to segment customers based on their purchasing behavior. Using K‑Means clustering, the model groups customers into meaningful segments that can support marketing strategies, personalization, and business insights. A Streamlit web app is included to allow interactive prediction of a customer’s segment based on input features.

🚀 Features
- Customer segmentation using K‑Means clustering
- Data preprocessing with StandardScaler
- Interactive Streamlit app for real‑time predictions
- Easy‑to‑use UI for entering customer attributes
- Saved model (customer_segmentation_kmeans.pkl) and scaler (scaler.pkl) for deployment

🧠 Technologies Used
- Python 3.x
- Pandas — data manipulation
- NumPy — numerical operations
- Scikit‑learn — K‑Means clustering, preprocessing
- Joblib — saving/loading trained models
- Streamlit — interactive web interface

📊 Input Features
The model uses the following customer attributes:
- Age
- Income
- Recency (days since last purchase)
- Total Spending
- Number of Web Purchases
- Number of Store Purchases
- Number of Web Visits per Month
These features are scaled using StandardScaler before clustering.

🏗️ Project Structure
CustomerSegmentationClustering/
│
├── app.py                          # Streamlit app
├── customer_segmentation_kmeans.pkl # Trained K-Means model
├── scaler.pkl                       # Fitted StandardScaler
├── data/                            # (Optional) Raw or processed data
├── notebooks/                       # (Optional) EDA and training notebooks
└── README.md


Running the Streamlit App
1. Install dependencies
pip install streamlit pandas numpy scikit-learn joblib
2. Run the app
streamlit run app.py

🧩 How the Model Works
- Data Preprocessing
- Missing values handled
- Numerical features scaled using StandardScaler
- Clustering
- K‑Means algorithm groups customers into clusters
- Optimal number of clusters chosen using the elbow method (optional)
- Prediction
- User inputs are scaled
- Model predicts the cluster (segment) the customer belongs to



