import matplotlib.pyplot as plt
import io, base64
import numpy as np

def radar_chart(profile, analysis):
    param_scores = analysis.get("parameter_scores", {})
    if not param_scores:
        return None

    labels = list(param_scores.keys())
    values = list(param_scores.values())
    values += values[:1]
    angles = np.linspace(0, 2 * np.pi, len(values))

    color = "green" if analysis.get("recommendation_score", 0.5) >= 0.75 else \
             "orange" if analysis.get("recommendation_score", 0.5) >= 0.6 else "red"

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    ax.plot(angles, values, linewidth=2, color=color)
    ax.fill(angles, values, alpha=0.25, color=color)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticklabels([])
    ax.set_title(f"Recommendation Score: {analysis.get('recommendation_score', 0.0)}", color=color)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return f"data:image/png;base64,{encoded}"

