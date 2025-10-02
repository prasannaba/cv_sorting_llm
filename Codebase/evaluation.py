"""
This file contains functions for evaluating the performance of the CV ranking model.
It includes metrics such as precision, recall, and MAP.

Author: Prasanna Badami
Date: 25/09/2024

MIT License

Copyright (c) 2025 Prasanna Badami

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

# ------------------------------
# Evaluation Function
# ------------------------------
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Define thresholds for performance analysis
EXCELLENT_MAP_THRESHOLD = 0.75
GOOD_MAP_THRESHOLD = 0.5


def evaluate_ranking(ranked_results, true_labels, threshold=0.5):
    """
    Calculates ranking and classification metrics.

    Args:
        ranked_results (list): A list of tuples, where each tuple contains
            (name, _, score, _).
        true_labels (list): A list of ground truth labels (1 for fit, 0 for not fit).
        threshold (float): The threshold for classifying a CV as a fit.

    Returns:
        dict: A dictionary containing the following metrics:
            - accuracy: The accuracy of the classification.
            - precision: The precision of the classification.
            - recall: The recall of the classification.
            - MAP: The Mean Average Precision of the ranking.
    """
    # Extract scores and make predictions based on the threshold
    scores = [score for _, _, score, _ in ranked_results]
    preds = [1 if s > threshold else 0 for s in scores]

    # Calculate classification metrics
    accuracy = accuracy_score(true_labels, preds)
    precision = precision_score(true_labels, preds, zero_division=0)
    recall = recall_score(true_labels, preds, zero_division=0)

    # Sort labels by score to calculate MAP
    sorted_labels = [
        label for _, label in sorted(zip(scores, true_labels), reverse=True)
    ]
    # Calculate precision at each relevant item
    precisions = []
    correct = 0
    for i, label in enumerate(sorted_labels, start=1):
        if label == 1:
            correct += 1
            precisions.append(correct / i)
    # Calculate Mean Average Precision
    map_score = np.mean(precisions) if precisions else 0.0

    # Return the calculated metrics
    return {
        "accuracy": round(accuracy, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "MAP": round(map_score, 3),
    }


def analyze_performance(metrics):
    """
    Provides a qualitative analysis of the performance metrics.

    Args:
        metrics (dict): A dictionary of performance metrics.

    Returns:
        str: A string containing the analysis.
    """
    analysis = "### Performance Analysis\n\n"

    # Analyze overall performance based on MAP score
    if metrics["MAP"] >= EXCELLENT_MAP_THRESHOLD:
        analysis += (
            "- **Overall Performance:** Excellent. The model shows a strong "
            "ability to rank relevant CVs highly.\n"
        )
    elif metrics["MAP"] >= GOOD_MAP_THRESHOLD:
        analysis += (
            "- **Overall Performance:** Good. The model is effective at ranking, "
            "but there is room for improvement.\n"
        )
    else:
        analysis += (
            "- **Overall Performance:** Needs Improvement. The model struggles to "
            "rank relevant CVs at the top.\n"
        )

    # Provide explanations for each classification metric
    analysis += (
        "- **Accuracy:** Indicates the overall correctness of the fit/not-fit "
        "classification.\n"
    )
    analysis += (
        "- **Precision:** Measures the proportion of identified fits that are "
        "actually relevant. A high precision suggests the model is good at not "
        "misclassifying irrelevant CVs.\n"
    )
    analysis += (
        "- **Recall:** Measures the proportion of actual fits that were correctly "
        "identified. A high recall suggests the model is good at finding all "
        "relevant CVs.\n"
    )
    analysis += (
        "- **MAP (Mean Average Precision):**  Evaluates the quality of the ranking, "
        "rewarding models that place relevant CVs at the top of the list.\n"
    )

    # Provide guidance on model comparison
    analysis += "\n### Evaluation Thresholds\n\n"
    analysis += f"- **Excellent MAP:** > {EXCELLENT_MAP_THRESHOLD}\n"
    analysis += f"- **Good MAP:** > {GOOD_MAP_THRESHOLD}\n"
    analysis += "\n### Model Comparison\n\n"
    analysis += (
        "- **Scoring Models (Similarity Score vs. LLM Score vs. Hybrid):** Compare the "
        "MAP scores across these different scoring approaches. A higher MAP score "
        "indicates a better ranking performance. The Hybrid model is generally "
        "expected to perform best as it leverages both semantic similarity and "
        "LLM-based analysis.\n"
    )
    analysis += (
        "- **LLM Models:** If evaluations were performed with different underlying "
        "LLMs (e.g., 'mistral:7b' vs 'llama3:8b'), analyze how each LLM performs "
        "within the 'LLM Score' and 'Hybrid' scoring modes. Consider factors "
        "like response quality, consistency, and computational cost.\n"
    )
    # Provide guidance on other qualitative factors
    analysis += "\n### Other Qualitative Factors\n\n"
    analysis += (
        "- **Template Quality:** Assess the quality and consistency of the "
        "LLM-generated explanations and extracted information. (Requires manual "
        "review).\n"
    )
    analysis += (
        "- **Information Extraction Robustness:** Evaluate how consistently and "
        "accurately key information is extracted from diverse CV formats. "
        "(Requires manual review and comparison with ground truth).\n"
    )

    return analysis
