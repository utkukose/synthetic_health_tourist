import streamlit as st
import pandas as pd
from fewshot_autoencoder import FewShotAutoencoder
from vae_generator import VAESyntheticGenerator
from llm_module import LLMAnalyzer
from visualizer import radar_chart
import json
import plotly.express as px
from similarity_map import generate_similarity_map

st.set_page_config(page_title="Synthetic Patient (Health Tourist) Generator / Analyzer", page_icon="🧭", layout="wide")
st.title("🧭 Synthetic Patient (Health Tourist) Generator / Analyzer (Gamze KÖSE, Utku KÖSE)")
st.markdown("Prototype covering **few-shot learning (AE-VAE)**, **LLM reasoning**, and **user-controlled profile generation.**")

# --- Sidebar Controls ---
st.sidebar.header("🧩 Patient Profile Controls")

# --- Number of Patients ---
n_samples = st.sidebar.slider("Number of Synthetic Patients", 1, 50, 5)

age_min, age_max = st.sidebar.slider("Age Range", 18, 80, (30, 50))
fix_age = st.sidebar.checkbox("Fix Age", False)

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
fix_gender = st.sidebar.checkbox("Fix Gender", True)

budget_min, budget_max = st.sidebar.slider("Budget Range", 1000, 10000, (2000, 5000))
fix_budget = st.sidebar.checkbox("Fix Budget", False)

country = st.sidebar.selectbox("Country", ["USA", "Germany", "UK", "France", "Italy", "Spain", "Netherlands", "Russia", "China"])
fix_country = st.sidebar.checkbox("Fix Country", True)

treatment = st.sidebar.selectbox("Treatment Type", ["Dental", "Rhinoplasty", "Hair Transplant", "General Aesthetic and Cosmetic Surgery", "Orthopedic", "Oncology", "Physical Rehabilitation", "Cardiology", "Wellness", "Dermatology"])
fix_treatment = st.sidebar.checkbox("Fix Treatment", True)

climate = st.sidebar.selectbox("Preferred Climate", ["hot", "warm", "moderate", "cold"])
fix_climate = st.sidebar.checkbox("Fix Climate", False)

companion = st.sidebar.selectbox("Travel Companion", ["alone", "family", "friend"])
fix_companion = st.sidebar.checkbox("Fix Companion", False)

tourism_interest = st.sidebar.selectbox("Tourism Interest", ["low", "moderate", "high"])
fix_tourism_interest = st.sidebar.checkbox("Fix Tourism Interest", False)

health_priority = st.sidebar.selectbox("Health Priority", ["treatment", "wellness", "both"])
fix_health_priority = st.sidebar.checkbox("Fix Health Priority", False)

previous_experience = st.sidebar.selectbox("Previous Tourism Experience", ["none", "regional", "international"])
fix_previous_experience = st.sidebar.checkbox("Fix Previous Experience", False)


# --- Base Profile ---
base_profile = {
    "age": (age_min + age_max) // 2,
    "gender": gender,
    "origin_country": country,
    "treatment_type": treatment,
    "budget": (budget_min + budget_max) // 2,
    "preferred_climate": climate,
    "travel_companion": companion,
    "tourism_interest": tourism_interest,
    "health_priority": health_priority,
    "previous_experience": previous_experience
}

# --- Dynamic Constraints ---
constraints = {"fixed": {}, "ranges": {}, "randomize": []}

if fix_country: constraints["fixed"]["origin_country"] = country
if fix_treatment: constraints["fixed"]["treatment_type"] = treatment
if fix_climate: constraints["fixed"]["preferred_climate"] = climate
if fix_companion: constraints["fixed"]["travel_companion"] = companion
if fix_gender: constraints["fixed"]["gender"] = gender
if fix_age: constraints["fixed"]["age"] = (age_min + age_max) // 2
else: constraints["ranges"]["age"] = (age_min, age_max)
if fix_budget: constraints["fixed"]["budget"] = (budget_min + budget_max) // 2
else: constraints["ranges"]["budget"] = (budget_min, budget_max)
if fix_tourism_interest:
    constraints["fixed"]["tourism_interest"] = tourism_interest
if fix_health_priority:
    constraints["fixed"]["health_priority"] = health_priority
if fix_previous_experience:
    constraints["fixed"]["previous_experience"] = previous_experience

# --- Initialize Modules ---
fewshot_model = FewShotAutoencoder()
vae_model = VAESyntheticGenerator()
llm = LLMAnalyzer(provider="ollama", model_name="mistral")  # or simulate/openai

# --- Main Logic ---
if st.button("🔄 Generate & Analyze Synthetic Patients"):
    synthetic_fewshot = fewshot_model.generate(base_profile, n=5)
    vae_model.fit(synthetic_fewshot, epochs=10)

    synthetic_profiles = vae_model.generate_constrained(base_profile, n=n_samples, constraints=constraints)
    analyses = []

    for i, sp in enumerate(synthetic_profiles, 1):
        analysis = llm.analyze(sp)
        analysis.setdefault("opportunities", [])
        analysis.setdefault("risks", [])
        analyses.append({**sp, **analysis})
        name_display = analysis.get("name", f"Profile #{i}")
        persona_desc = analysis.get("persona_description", "")

        with st.container():
            st.markdown(f"## 👤 {name_display}")
            if persona_desc:
                st.info(persona_desc)
                
            st.json(sp)
                
            # Parametre skor tablosu veya bar chart
            if "parameter_scores" in analysis:
                st.markdown("**Parameter Scores (0–1):**")
                import plotly.express as px
                scores = analysis["parameter_scores"]
                fig_scores = px.bar(
                    x=list(scores.keys()),
                    y=list(scores.values()),
                    range_y=[0, 1],
                    color=list(scores.values()),
                    color_continuous_scale="Viridis",
                    title=f"Parameter Scores for {name_display}"
                )
                fig_scores.update_traces(
                    text=[f"{v:.2f}" for v in scores.values()],
                    textposition="outside"
                )

                st.plotly_chart(fig_scores, use_container_width=True)

            # Radar grafiği
            radar_img = radar_chart(sp, analysis)
            if radar_img:
                st.image(radar_img)

            # Fırsatlar & Riskler
            st.write("**Opportunities:**", analysis.get("opportunities", []))
            st.write("**Risks:**", analysis.get("risks", []))

            # Skor metriği
            st.metric("Decision Score", analysis.get("recommendation_score", 0.0))
            st.divider()


    df = pd.DataFrame(analyses)
    for col in ["opportunities", "risks"]:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: ", ".join(x) if isinstance(x, list) else x)
    st.subheader("📊 Summary of Synthetic Profiles")
    st.dataframe(df)

    # 🧮 Filter strictly numeric columns and convert safely
    df_numeric = df.copy()

    # Try to convert any convertible columns to numeric
    for col in df_numeric.columns:
        df_numeric[col] = pd.to_numeric(df_numeric[col], errors="coerce")

    # Drop non-numeric columns
    df_numeric = df_numeric.select_dtypes(include=["number"])

    if not df_numeric.empty:
        st.markdown("### 📈 Numeric Summary (Means of numeric features)")
        summary = df_numeric.mean(numeric_only=True).to_frame("Mean Value").round(2)
        st.dataframe(summary)
    else:
        st.info("No numeric data available for summary statistics.")
    
    # --- New: Similarity Map ---
    st.subheader("🌍 Similarity Map of Synthetic Patients")
    hover_data=["name", "persona_description", "origin_country", "treatment_type", "age", "gender", "budget", "recommendation_score"]
    fig = generate_similarity_map(df, n_clusters=4, hover_fields=[
    "name", "persona_description", "origin_country",
    "treatment_type", "age", "gender", "budget", "recommendation_score"
    ])
    if fig:
        st.plotly_chart(fig, use_container_width=True)
    
    # ---- 🌍 Overall LLM-based system summary ----
    if "cluster" in df.columns:
        numeric_cols = [c for c in ["age", "budget", "recommendation_score", "gender_num"] if c in df.columns]
        cluster_summary = (
            df.groupby("cluster")[numeric_cols]
            .mean(numeric_only=True)
            .reset_index()
            .to_dict(orient="records")
        )
        overall_insight = llm.summarize_population(df, cluster_summary)
        st.markdown("### 🧭 Overall System Insight")
        st.success(overall_insight)

    # --- Export buttons ---
    st.download_button("💾 Download CSV", data=df.to_csv(index=False), file_name="synthetic_profiles.csv", key="download_csv")
    st.download_button("📄 Download JSON", data=json.dumps(analyses, indent=2), file_name="synthetic_profiles.json", key="download_json")
    
