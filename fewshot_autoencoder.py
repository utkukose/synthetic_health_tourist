import numpy as np
import random

class FewShotAutoencoder:
    """Rule-based few-shot synthetic tourist generator (non-trained)."""

    def __init__(self, latent_dim=8):
        self.latent_dim = latent_dim

    def encode(self, profile):
        numeric = np.array([
            profile["age"] / 100,
            len(profile["treatment_type"]) / 10,
            profile["budget"] / 10000,
            len(profile["origin_country"]) / 10,
            1 if profile["gender"].lower() == "female" else 0,
        ])
        latent = np.tanh(numeric[:self.latent_dim])
        return latent

    def decode(self, latent):
        return {
            "age": int(abs(latent[0] * 20 + 30)),
            "gender": random.choice(["male", "female"]),
            "origin_country": random.choice(["USA", "Germany", "UK", "France", "Italy", "Spain", "Netherlands", "Russia", "China"]),
            "treatment_type": random.choice(["Dental", "Rhinoplasty", "Hair Transplant", "General Aesthetic and Cosmetic Surgery", "Orthopedic", "Oncology", "Physical Rehabilitation", "Cardiology", "Wellness", "Dermatology"]),
            "budget": int(abs(latent[2] * 6000 + 2000)),
            "preferred_climate": random.choice(["warm", "moderate", "cold"]),
            "travel_companion": random.choice(["alone", "family", "friend"]),
        }

    def generate(self, base_profile, n=10):
        gender_str = base_profile.get("gender", "female").lower()
        base_profile["gender_num"] = 1 if gender_str == "female" else 0
        latent = self.encode(base_profile)
        profiles = []
        for _ in range(n):
            noise = np.random.normal(0, 0.05, len(latent))
            synthetic_latent = latent + noise
            profiles.append(self.decode(synthetic_latent))
        return profiles
