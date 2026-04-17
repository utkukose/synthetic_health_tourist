import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import random

class VAETourist(nn.Module):
    def __init__(self, input_dim=7, latent_dim=4):
        super(VAETourist, self).__init__()
        self.fc1 = nn.Linear(input_dim, 16)
        self.fc21 = nn.Linear(16, latent_dim)
        self.fc22 = nn.Linear(16, latent_dim)
        self.fc3 = nn.Linear(latent_dim, 16)
        self.fc4 = nn.Linear(16, input_dim)

    def encode(self, x):
        h1 = F.relu(self.fc1(x))
        return self.fc21(h1), self.fc22(h1)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h3 = F.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h3))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

def loss_function(recon_x, x, mu, logvar):
    BCE = F.mse_loss(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

class VAESyntheticGenerator:
    def __init__(self, input_dim=7, latent_dim=4):
        self.model = VAETourist(input_dim, latent_dim)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    def profile_to_tensor(self, profile):
        return torch.tensor([
            profile["age"]/100,
            1 if profile["gender"] == "female" else 0,
            profile["budget"]/10000,
            len(profile["treatment_type"])/10,
            len(profile["origin_country"])/10,
            ["warm", "moderate", "cold"].index(profile["preferred_climate"])/2,
            ["alone", "family", "friend"].index(profile["travel_companion"])/2,
        ], dtype=torch.float32)

    def fit(self, profiles, epochs=100):
        X = torch.stack([self.profile_to_tensor(p) for p in profiles])
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            recon, mu, logvar = self.model(X)
            loss = loss_function(recon, X, mu, logvar)
            loss.backward()
            self.optimizer.step()
        return self

    def generate(self, base_profile, n=10):
        self.model.eval()
        with torch.no_grad():
            z = torch.randn(n, 4)
            decoded = self.model.decode(z).numpy()
        synthetic_profiles = []
        for d in decoded:
            synthetic_profiles.append({
                "age": int(d[0]*100),
                "gender": random.choice(["male", "female"]),
                "gender_num": 1 if d[1] > 0.5 else 0,
                "budget": int(d[2]*10000),
                "treatment_type": random.choice(["Dental", "Aesthetic", "Orthopedic", "Oncology", "Cardiology"]),
                "origin_country": random.choice(["Germany", "UK", "Turkey", "France", "Italy"]),
                "preferred_climate": random.choice(["warm", "moderate", "cold"]),
                "travel_companion": random.choice(["alone", "family", "friend"])
            })
        return synthetic_profiles
    
    def generate_constrained(self, base_profile, n=10, constraints=None):
        if "gender" in base_profile:
            g = base_profile["gender"].lower()
            base_profile["gender_num"] = 1 if g == "female" else 0
        self.model.eval()
        with torch.no_grad():
            z = torch.randn(n, 4)
            decoded = self.model.decode(z).numpy()
    
        synthetic_profiles = []
        for i in range(n):
            p = base_profile.copy()
            if constraints:
                # --- apply range constraints ---
                if "ranges" in constraints:
                    for key, (minv, maxv) in constraints["ranges"].items():
                        p[key] = int(np.random.uniform(minv, maxv))
    
                # --- apply fixed values ---
                if "fixed" in constraints:
                    for key, val in constraints["fixed"].items():
                        p[key] = val
    
                # --- randomize other (unfixed & unranged) fields if needed ---
                for key in base_profile.keys():
                    if key not in constraints["fixed"] and key not in constraints.get("ranges", {}):
                        if key == "preferred_climate":
                            p[key] = np.random.choice(["warm", "moderate", "cold"])
                        elif key == "travel_companion":
                            p[key] = np.random.choice(["alone", "family", "friend"])
                        elif key == "origin_country":
                            p[key] = np.random.choice(["USA", "Germany", "UK", "France", "Italy", "Spain", "Netherlands", "Russia", "China"])
                        elif key == "treatment_type":
                            p[key] = np.random.choice(["Dental", "Rhinoplasty", "Hair Transplant", "General Aesthetic and Cosmetic Surgery", "Orthopedic", "Oncology", "Physical Rehabilitation", "Cardiology", "Wellness", "Dermatology"])
                        elif key == "gender":
                            g = np.random.choice(["male", "female"])
                            p["gender"] = g
                            p["gender_num"] = 1 if g == "female" else 0
            synthetic_profiles.append(p)
        return synthetic_profiles
    
