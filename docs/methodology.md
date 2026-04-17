# Methodology

## Pipeline overview

1. **User-defined parameters.** The user specifies 10 features that describe a health tourist: age, gender, origin country, treatment type, budget, preferred climate, travel companion, tourism interest, health priority, and previous tourism experience. Each feature can be fixed or given a range.

2. **Few-shot autoencoding (seed generation).** A lightweight rule-based autoencoder (`fewshot_autoencoder.py`) encodes the base profile into an 8-dimensional latent vector via `tanh` normalization of continuous features, and decodes small perturbations of that latent vector into a handful of seed profiles. This step intentionally avoids any learned weights — it exists to bootstrap the VAE with a small, consistent dataset.

3. **Variational autoencoder (generation).** A PyTorch VAE (`vae_generator.py`) is trained on the seed profiles:
   - Encoder: 7D input → 16-unit ReLU hidden layer → two linear heads (mean and log-variance) → 4D latent.
   - Reparameterization: `z = μ + σ·ε`.
   - Decoder: 4D latent → 16-unit ReLU → 7D output with sigmoid activation.
   - Loss: reconstruction MSE + KL divergence. Optimizer: Adam, lr = 1e-3, up to 100 epochs.
   The trained decoder is then sampled to produce N synthetic profiles, with user-defined constraints (fixed values, numeric ranges, randomized categorical fields) applied on top.

4. **LLM analysis (per profile).** Each profile is sent to a Large Language Model via `llm_module.py`. The default provider is **Mistral 7B served by Ollama** locally; **OpenAI** (`gpt-4o-mini`) is also supported. The LLM is prompted to return a strict JSON object containing per-parameter scores in [0, 1], 3–5 opportunities, 3–5 risks, a realistic persona name, a one-sentence persona description, and a final recommendation score.

5. **PCA + KMeans (population similarity).** `similarity_map.py` encodes categorical features, standardizes the resulting matrix, projects it to 2D with PCA, and clusters the projection with KMeans (default k = 4). The result is an interactive Plotly scatter plot where marker size encodes the LLM's recommendation score and color encodes cluster membership.

6. **LLM summarization (population level).** `LLMAnalyzer.summarize_population` aggregates cluster-level numeric summaries with the concatenated opportunities / risks / persona descriptions and asks the LLM for a coherent 180–250-word strategic narrative aimed at health tourism agencies and policymakers.

## Design notes

- **Provider-agnostic LLM layer.** The analyzer exposes the same `analyze()` and `summarize_population()` methods regardless of whether Ollama or OpenAI is being used, making it easy to swap backends.
- **Constraint engine.** Fixed values always override VAE output; ranges are sampled uniformly; unconstrained categorical fields are randomized from the allowed value sets. This keeps the user in control while still benefiting from VAE-driven variation.
- **Currency mapping.** Budget currency is inferred from the origin country (USA → USD, UK → GBP, France / Germany / Italy → EUR, others default to USD).

## References (from the paper)

- Ahmed, M., Seraj, R., & Islam, S. M. S. (2020). *The k-means algorithm: A comprehensive survey and performance evaluation.* Electronics, 9(8), 1295.
- Bathla, G., Raina, A., & Rana, V. S. (2024). *Artificial intelligence-driven enhancements in medical tourism: Opportunities, challenges, and future prospects.* Impact of AI and Robotics on the Medical Tourism Industry, 139–162.
- Greenacre, M., Groenen, P. J., Hastie, T., d'Enza, A. I., Markos, A., & Tuzhilina, E. (2022). *Principal component analysis.* Nature Reviews Methods Primers, 2(1), 100.
- Kose, G., & Colakoglu, O. E. (2023). *Health tourism with data mining: Present state and future potentials.* International Journal of Information Communication Technology and Digital Convergence, 8(1), 23–33.
- Ren, Z. (2022). *The advance of generative model and variational autoencoder.* In 2022 IEEE Conf. on Telecommunications, Optics and Computer Science (TOCS) (pp. 268–271). IEEE.
- Shafik, W. (2024). *Artificial intelligence and the medical tourism.* In Examining Tourist Behaviors and Community Involvement in Destination Rejuvenation (pp. 207–233). IGI Global.
- Smith, M. K., & Puczkó, L. (Eds.). (2016). *The Routledge Handbook of Health Tourism.* Taylor & Francis.
- Thakkar, H., & Manimaran, A. (2023). *Comprehensive examination of instruction-based language models: A comparative analysis of Mistral-7b and Llama-2-7b.* In 2023 International Conference on Emerging Research in Computational Science (ICERCS) (pp. 1–6). IEEE.
- Zhai, J., Zhang, S., Chen, J., & He, Q. (2018). *Autoencoder and its various variants.* In 2018 IEEE International Conference on Systems, Man, and Cybernetics (SMC) (pp. 415–419). IEEE.
