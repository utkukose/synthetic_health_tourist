import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import plotly.express as px

def generate_similarity_map(df, n_clusters=4, hover_fields=None):
    """
    Create PCA + KMeans similarity map for synthetic profiles.
    """
    if df.empty:
        return None

    # --- Prepare features ---
    features = [
        "age", "gender_num", "budget", "origin_country", "treatment_type",
        "preferred_climate", "travel_companion",
        "tourism_interest", "health_priority", "previous_experience"
    ]

    df_features = df.copy()
    for col in features:
        if col not in df_features.columns:
            df_features[col] = "unknown"

    # Encode categorical features
    le_dict = {}
    for col in df_features.columns:
        if df_features[col].dtype == "object":
            le = LabelEncoder()
            df_features[col] = le.fit_transform(df_features[col].astype(str))
            le_dict[col] = le

    # Standardize
    X = StandardScaler().fit_transform(df_features[features])

    # --- PCA for 2D projection ---
    pca = PCA(n_components=2)
    pca_coords = pca.fit_transform(X)
    df["pca_x"] = pca_coords[:, 0]
    df["pca_y"] = pca_coords[:, 1]

    # --- KMeans clustering ---
    kmeans = KMeans(n_clusters=min(n_clusters, len(df)), random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X)

    # --- Plotly visualization ---
    fig = px.scatter(
        df,
        x="pca_x",
        y="pca_y",
        color=df["cluster"].astype(str),
        size="recommendation_score",
        hover_data=hover_fields if hover_fields else [
            "origin_country", "treatment_type", "age", "budget"
        ],
        title="🧭 Synthetic Patient Similarity Map (PCA + KMeans)",
        color_discrete_sequence=px.colors.qualitative.Plotly
    )

    fig.update_traces(marker=dict(opacity=0.8, line=dict(width=0.5, color="DarkSlateGrey")))
    fig.update_layout(height=600, width=900, margin=dict(l=20, r=20, t=60, b=20))
    return fig
