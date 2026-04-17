import os, json, subprocess, random

class LLMAnalyzer:
    """Full LLM-driven analysis: all reasoning and scoring done by model itself."""

    def __init__(self, provider="ollama", model_name="mistral"):
        self.provider = provider.lower()
        self.model_name = model_name
        self.openai_enabled = False
        if self.provider == "openai":
            try:
                from openai import OpenAI
                if os.getenv("OPENAI_API_KEY"):
                    self.client = OpenAI()
                    self.openai_enabled = True
            except ImportError:
                pass

    def analyze(self, profile):
        # Currency mapping
        currency_map = {"Germany": "EUR", "UK": "GBP", "USA": "USD", "France": "EUR", "Italy": "EUR"}
        profile["currency"] = currency_map.get(profile["origin_country"], "USD")

        if self.provider == "ollama":
            return self._analyze_ollama(profile)
        elif self.provider == "openai" and self.openai_enabled:
            return self._analyze_openai(profile)

    # ----------------------
    # 💬 Prompt tasarımı
    # ----------------------
    def _prompt_text(self, profile):
        return (
            "You are an expert analyst specialized in global health tourism.\n"
            "Evaluate the following tourist profile in detail and rate each key parameter from 0.0 to 1.0, "
            "comparing it to realistic global averages for successful health tourists. "
            "For example: higher budgets, previous experience, and high tourism interest should score closer to 1.0, "
            "while low values, no experience, or low interest should score lower.\n"
            "Also consider how the parameter interacts with other values in this profile.\n"
            "Parameters: age, gender, budget, treatment_type, preferred_climate, travel_companion, "
            "tourism_interest, health_priority, previous_experience.\n"
            "Provide your output ONLY in JSON format with exactly these keys:\n"
            "  parameter_scores: object with numeric scores (0.0–1.0)\n"
            "  opportunities: list of 3–5 full-sentence insights (15–30 words each)\n"
            "  risks: list of 3–5 full-sentence insights (15–30 words each)\n"
            "  recommendation_score: float — average of parameter_scores rounded to 2 decimals\n"
            "  name: realistic first name suitable for this profile\n"
            "  persona_description: one full-sentence description (20–40 words)\n"
            "Be realistic and consistent: more risks mean lower parameter scores.\n\n"
            f"Profile:\n{json.dumps(profile, indent=2)}"
        )

    # ----------------------
    # 🧠 Ollama (lokal LLM)
    # ----------------------
    def _analyze_ollama(self, profile):
        prompt = self._prompt_text(profile)
        try:
            result = subprocess.run(
                ["ollama", "run", self.model_name],
                input=prompt.encode("utf-8"),
                capture_output=True,
                timeout=480 # cpu nedeniyle llm yanıtı için süreyi uzun tuttuk (:
            )
            output = result.stdout.decode("utf-8").strip()

            # LLM'den gelen JSON'u yakala
            json_start, json_end = output.find("{"), output.rfind("}")
            if json_start != -1 and json_end != -1:
                data = json.loads(output[json_start:json_end+1])

                if "parameter_scores" in data:
                    vals = list(data["parameter_scores"].values())
                    if len(vals) > 0:
                        avg = sum(vals) / len(vals)
                        data["recommendation_score"] = round(float(avg), 2)

                # Ek temizlik: float dönüşümü
                data["recommendation_score"] = float(data.get("recommendation_score", 0.7))
                return data
            else:
                print("⚠️ LLM output parse error.")
        except Exception as e:
            print("Ollama error:", e)

    # ----------------------
    # 🧠 OpenAI (bulut LLM)
    # ----------------------
    def _analyze_openai(self, profile):
        from openai import OpenAI
        client = OpenAI()
        prompt = self._prompt_text(profile)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6
        )
        try:
            data = json.loads(response.choices[0].message.content)

            if "parameter_scores" in data:
                vals = list(data["parameter_scores"].values())
                if len(vals) > 0:
                    avg = sum(vals) / len(vals)
                    data["recommendation_score"] = round(float(avg), 2)

            data["recommendation_score"] = float(data.get("recommendation_score", 0.7))
            return data
        except Exception as e:
            print("OpenAI error:", e)
    
    # ----------------------
    # 🌍 Dataset-level summarization (integrated with LLM feedback)
    # ----------------------
    def summarize_population(self, df, cluster_summary):
        """
        Generate an overall narrative interpretation of the synthetic patient dataset.
        Integrates cluster statistics with earlier LLM-generated insights (risks, opportunities, personas).
        """
        try:
            # 1️⃣ Aggregate text data (risks, opportunities, personas)
            opportunities_text, risks_text, personas_text = "", "", ""

            if "opportunities" in df.columns:
                all_opps = df["opportunities"].dropna().apply(lambda x: x if isinstance(x, list) else [x]).sum()
                opportunities_text = " | ".join(map(str, all_opps[:1000]))

            if "risks" in df.columns:
                all_risks = df["risks"].dropna().apply(lambda x: x if isinstance(x, list) else [x]).sum()
                risks_text = " | ".join(map(str, all_risks[:1000]))

            if "persona_description" in df.columns:
                personas_text = " | ".join(df["persona_description"].dropna().astype(str).tolist()[:1000])

            # 2️⃣ Build enhanced prompt (triple-quoted version but without leading indentation)
            prompt = (
                "You are an expert data analyst specialized in health tourism.\n\n"
                "You are provided with:\n"
                "- Cluster-level numerical summaries (demographics, budgets, scores)\n"
                "- Aggregated qualitative insights from individual synthetic patients:\n"
                "   • Opportunities and advantages in their profiles\n"
                "   • Risks and recurring challenges\n"
                "   • Persona descriptions\n\n"
                "Please generate a coherent, high-level analysis (180–250 words) that:\n"
                "- Synthesizes both numeric and textual insights\n"
                "- Highlights main population patterns (age, country, treatment, budget)\n"
                "- Explains common opportunities and risks\n"
                "- Mentions typical personas observed across clusters\n"
                "- Ends with one strategic recommendation for health tourism agencies or policymakers\n\n"
                "🧩 Cluster Summary:\n"
                f"{json.dumps(cluster_summary, indent=2)}\n\n"
                "💡 Common Opportunities:\n"
                f"{opportunities_text}\n\n"
                "⚠️ Common Risks:\n"
                f"{risks_text}\n\n"
                "👤 Persona Insights:\n"
                f"{personas_text}\n\n"
                "Return your answer ONLY in JSON format:\n"
                '{"overall_insight": "your summary text"}'
            )

            # 3️⃣ Run with selected provider
            if self.provider == "ollama":
                result = subprocess.run(
                    ["ollama", "run", self.model_name],
                    input=prompt.encode("utf-8"),
                    capture_output=True,
                    timeout=480
                )
                output = result.stdout.decode("utf-8").strip()
                json_start, json_end = output.find("{"), output.rfind("}")
                if json_start != -1 and json_end != -1:
                    data = json.loads(output[json_start:json_end+1])
                    return data.get("overall_insight", "").strip()
                else:
                    print("⚠️ LLM summarization output not parsed:", output[:200])
                    return "⚠️ No valid summary generated by LLM."

            elif self.provider == "openai" and self.openai_enabled:
                from openai import OpenAI
                client = OpenAI()
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.6,
                )
                msg = response.choices[0].message.content.strip()
                json_start, json_end = msg.find("{"), msg.rfind("}")
                if json_start != -1 and json_end != -1:
                    data = json.loads(msg[json_start:json_end+1])
                    return data.get("overall_insight", "").strip()
                return "⚠️ No valid summary generated by OpenAI."

            else:
                return "⚠️ No provider available for summarization."

        except Exception as e:
            print("Summarization error:", e)
            return f"⚠️ Error during summarization: {str(e)}"