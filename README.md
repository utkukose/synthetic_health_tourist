# 🧭 Synthetic Health Tourist Generator and Analyzer

> **AI-supported synthetic patient profiling and decision support for health tourism — combining few-shot learning (AE + VAE) with Large Language Model (LLM) reasoning.**

A research prototype accompanying the conference paper *"Synthetic Health Tourist Profiling with Small Data and a Decision Support Approach Using Large Language Models"* by **Gamze KÖSE** (MSc, Health Tourism — Independent Researcher) and **Prof. Dr. Utku KÖSE** (Süleyman Demirel University, Department of Computer Engineering), presented at the **1st International Health, Sports and Tourism Congress (HST Congress 2025)**, Kırşehir, Turkey.

📄 **Paper:** [ResearchGate](https://www.researchgate.net/publication/399119440_SYNTHETIC_HEALTH_TOURIST_PROFILING_WITH_SMALL_DATA_AND_A_DECISION_SUPPORT_APPROACH_USING_LARGE_LANGUAGE_MODELS)

---

## 🧩 Why this project?

Health tourism sits at the intersection of healthcare, travel, and cross-border service delivery. Modern health tourism operations depend heavily on data-driven tools — for marketing, demand forecasting, personalization, and decision support. But the field faces a persistent bottleneck: **access to real patient / tourist data is limited** due to privacy regulations, fragmented data ownership across countries, and the small scale of many operators.

This project answers a simple question:

> *Can we generate realistic synthetic health-tourist profiles from just a handful of inputs, and then use a Large Language Model to reason about each profile's opportunities, risks, and recommendation score?*

The answer we demonstrate here is **yes** — by combining **few-shot learning** (an autoencoder + variational autoencoder pipeline) with **local LLM reasoning** (Mistral via Ollama, with an optional OpenAI fallback), and layering **PCA + KMeans** similarity mapping on top for population-level insight.

The result is a platform that health tourism agencies, policymakers, and researchers can use for *what-if* analyses, persona discovery, and marketing / strategy exploration — **without needing access to real patient data**.

---

## ✨ Key features

- 🎛️ **User-controlled profile generation** — interactively define ranges or fixed values for 10 health-tourist parameters (age, gender, origin country, treatment type, budget, climate preference, companion, tourism interest, health priority, previous experience).
- 🧬 **Few-shot AE + VAE pipeline** — a lightweight rule-based autoencoder seeds a PyTorch Variational Autoencoder that learns the latent structure of the provided profiles and samples new, constrained synthetic profiles.
- 🧠 **LLM-driven reasoning** — each synthetic profile is scored and analyzed by a Large Language Model (Mistral 7B via Ollama by default; OpenAI supported). The LLM returns a JSON-structured assessment: per-parameter scores, opportunities, risks, a persona name, a natural-language description, and a final recommendation score.
- 🌍 **Population-level similarity map** — PCA projects the encoded profile space into 2D and KMeans clusters the resulting points, so you can see groups of similar health tourists at a glance.
- 📝 **Automated population narrative** — a second LLM pass consumes the cluster statistics and aggregated opportunities / risks / personas to produce a high-level strategic summary.
- 📊 **Rich visualizations** — Plotly bar charts of parameter scores, matplotlib radar charts per profile, an interactive PCA similarity map, and a sortable summary table.
- 💾 **Exportable results** — download the full analyzed dataset as CSV or JSON.

---

## 🖼️ Screenshots

### Application overview — sidebar controls and a generated patient
![App overview](assets/screenshots/01_app_overview.png)

### Synthetic patient profile — structured JSON with inferred currency
![Patient profile](assets/screenshots/02_patient_profile.png)

### LLM analysis — radar chart, recommendation score, opportunities and risks
![LLM analysis](assets/screenshots/03_llm_analysis.png)

### PCA + KMeans similarity map across the generated population
![Similarity map](assets/screenshots/04_similarity_map.png)

### LLM-generated overall system insight and export options
![Overall system insight](assets/screenshots/05_overall_insight.png)

---

## 🏗️ Architecture

```
    User-defined profile parameters (10 features)
                    │
                    ▼
    ┌───────────────────────────────┐
    │  Few-Shot Autoencoder (AE)    │  8D latent seeds via tanh
    │  (rule-based, no training)    │
    └──────────────┬────────────────┘
                   │  small seed set
                   ▼
    ┌───────────────────────────────┐
    │  Variational Autoencoder (VAE)│  7D → 16 → 4D latent → 16 → 7D
    │  PyTorch, MSE + KL loss       │  Adam lr=1e-3
    └──────────────┬────────────────┘
                   │  N constrained synthetic profiles
                   ▼
    ┌───────────────────────────────┐
    │  LLM Analyzer                 │  Mistral 7B (Ollama) / OpenAI
    │  per-profile JSON reasoning   │  → scores, opps, risks, persona
    └──────────────┬────────────────┘
                   │
        ┌──────────┴──────────┐
        ▼                     ▼
    ┌────────────┐     ┌─────────────────┐
    │  PCA (2D)  │     │  Per-profile    │
    │  + KMeans  │     │  radar charts,  │
    │  clusters  │     │  bar plots      │
    └─────┬──────┘     └─────────────────┘
          │
          ▼
    ┌───────────────────────────────┐
    │  LLM Population Summarizer    │  cluster stats + aggregated
    │  → strategic narrative        │  opps / risks / personas
    └───────────────────────────────┘
```

A more detailed methodological description is available in [`docs/methodology.md`](docs/methodology.md).

---

## 🚀 Getting started

### Prerequisites

- **Python** 3.10 or newer
- **[Ollama](https://ollama.com/)** installed locally, with the Mistral model pulled:
  ```bash
  ollama pull mistral
  ```
- *(Optional)* An **OpenAI API key** if you prefer the cloud provider instead of local Ollama.

### Installation

```bash
git clone https://github.com/<your-username>/synthetic-health-tourist.git
cd synthetic-health-tourist
python -m venv .venv
source .venv/bin/activate     # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Running the app

```bash
streamlit run app.py
```

Streamlit will open the application at `http://localhost:8501`.

### Switching LLM provider

By default `app.py` initializes the analyzer with local Ollama:

```python
llm = LLMAnalyzer(provider="ollama", model_name="mistral")
```

To use OpenAI instead, export your API key and change the provider:

```bash
export OPENAI_API_KEY="sk-..."
```

```python
llm = LLMAnalyzer(provider="openai", model_name="gpt-4o-mini")
```

> ⚠️ **Note on local LLM speed:** Mistral running on CPU can take a minute or more per profile. The pipeline uses a generous 480-second timeout per LLM call. For larger batches, a GPU-enabled Ollama setup or the OpenAI provider is recommended.

---

## 📖 How to use

1. In the sidebar, set the desired ranges or fixed values for each tourist parameter.
2. Choose the **Number of Synthetic Patients** to generate (1–50).
3. Click **🔄 Generate & Analyze Synthetic Patients**.
4. For each generated profile the app will show:
   - The raw profile JSON
   - A Plotly bar chart of parameter scores
   - A radar chart (green / orange / red depending on the final score)
   - Lists of opportunities and risks
   - The final **Decision Score** (mean of the per-parameter scores)
5. Below the individual analyses you will find:
   - A summary table of all profiles
   - A numeric mean summary
   - The PCA + KMeans similarity map
   - An LLM-generated strategic narrative of the whole population
6. Export everything as **CSV** or **JSON**.

---

## 🗂️ Repository layout

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit UI and orchestration pipeline |
| `fewshot_autoencoder.py` | Rule-based few-shot seed generator |
| `vae_generator.py` | PyTorch Variational Autoencoder + constraint engine |
| `llm_module.py` | Ollama / OpenAI analyzer and population summarizer |
| `similarity_map.py` | PCA + KMeans clustering and Plotly visualization |
| `visualizer.py` | Per-profile matplotlib radar chart |
| `requirements.txt` | Python dependencies |
| `docs/` | Extended documentation and paper abstract |
| `assets/screenshots/` | Screenshots of the running application |

---

## 🧪 Profile parameters

| Parameter | Values |
| --- | --- |
| `age` | 18 – 80 |
| `gender` | male, female |
| `origin_country` | USA, Germany, UK, France, Italy, Spain, Netherlands, Russia, China |
| `treatment_type` | Dental, Rhinoplasty, Hair Transplant, General Aesthetic and Cosmetic Surgery, Orthopedic, Oncology, Physical Rehabilitation, Cardiology, Wellness, Dermatology |
| `budget` | 1,000 – 10,000 (currency inferred from country) |
| `preferred_climate` | hot, warm, moderate, cold |
| `travel_companion` | alone, family, friend |
| `tourism_interest` | low, moderate, high |
| `health_priority` | treatment, wellness, both |
| `previous_experience` | none, regional, international |

---

## 📚 Citation

If you use this work or its ideas in your research, please cite the accompanying conference paper:

> Köse, G., & Köse, U. (2025). *Synthetic Health Tourist Profiling with Small Data and a Decision Support Approach Using Large Language Models.* 1st International Health, Sports and Tourism Congress (HST Congress 2025), Kırşehir, Turkey.

Available on [ResearchGate](https://www.researchgate.net/publication/399119440_SYNTHETIC_HEALTH_TOURIST_PROFILING_WITH_SMALL_DATA_AND_A_DECISION_SUPPORT_APPROACH_USING_LARGE_LANGUAGE_MODELS).

A `CITATION.cff` file is included for GitHub's one-click citation export.

---

## 🔭 Future work

- Additional health-tourist parameters (medical history flags, visa constraints, travel window, preferred language).
- Swappable LLM backends with a registry-style provider interface.
- User-editable prompts directly from the UI.
- Real-vs-synthetic profile comparison benchmarks.
- Exporting interactive reports (HTML / PDF) per generated batch.
- Deployment recipes for Docker and Streamlit Cloud.

---

## 🙏 Acknowledgements

This work was developed by combining domain expertise in **health tourism** (Gamze KÖSE) with research and engineering in **artificial intelligence** (Prof. Dr. Utku KÖSE). We thank the organizing committee of the **1st International Health, Sports and Tourism Congress 2025** (Kırşehir, Turkey) for the opportunity to present and discuss this work with the community.

---

## 📝 License

This project is released under the **MIT License** — see [`LICENSE`](LICENSE) for the full text.

---

## 👥 Authors

**Gamze KÖSE**, MSc Health Tourism — Independent Researcher, Turkey
📧 gamze.g.kose@gmail.com

**Prof. Dr. Utku KÖSE** — Süleyman Demirel University, Department of Computer Engineering, Turkey
🌐 [utkukose.com](http://www.utkukose.com) · 📧 utkukose@sdu.edu.tr · utkukose@gmail.com
