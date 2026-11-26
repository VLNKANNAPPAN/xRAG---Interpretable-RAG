"""Manual live-provider example. Not part of the deterministic test suite."""
from backend.generation.generator import generate_answer
if __name__ == "__main__":
    print(generate_answer("What is PCA used for?",["PCA reduces dimensionality by projecting data onto principal components."]))
