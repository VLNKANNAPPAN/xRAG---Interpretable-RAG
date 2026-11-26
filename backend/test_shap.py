"""Manual real-provider example using exact source-level SHAP."""

from backend.explainability.shap_attribution import shap_attribution

if __name__ == "__main__":
    chunks = [
        "PCA reduces dimensionality by projecting data.",
        "PCA maximizes variance of projected data.",
    ]
    answer, scores = shap_attribution("What is PCA used for?", chunks, [0.8, 0.7])
    print(answer, scores)
