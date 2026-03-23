# AI-Based Drug Toxicity Prediction System (Tox21)

## Overview

Drug discovery is a costly and time-intensive process, where **early detection of toxic compounds** is critical to avoid failure in later stages.
This project presents an **end-to-end AI system** that predicts molecular toxicity using chemical structure representations.

Given a molecule in **SMILES format**, the system predicts toxicity across **12 biological endpoints** using machine learning models trained on the **Tox21 dataset**.

---

## Motivation

Traditional toxicity testing relies on laboratory experiments, which are:

* Expensive 
* Time-consuming 
* Not scalable 

This project leverages **machine learning to automate toxicity prediction**, enabling faster and more efficient drug discovery workflows.

---

## Key Contributions

* Built an **end-to-end ML pipeline** for molecular toxicity prediction
* Implemented **multi-task learning** across 12 toxicity endpoints
* Performed **Deep Learning vs Traditional ML comparison**
* Improved model performance from **~0.69 → ~0.72 ROC-AUC** using imbalance handling
* Designed a **deployable Streamlit interface** for real-time predictions
* Ensured **scientifically correct output** by avoiding misleading aggregated predictions

---

## System Architecture

```
SMILES Input
     ↓
Molecular Featurization (Circular Fingerprints)
     ↓
Machine Learning Model (MultiOutput Random Forest)
     ↓
Multi-Task Toxicity Predictions (12 endpoints)
     ↓
Streamlit UI (Visualization & Interaction)
```

---

## Dataset

* **Tox21 Dataset (DeepChem MolNet)**
* Contains thousands of compounds annotated across **12 toxicity assays**
* Standard benchmark for computational toxicology

---

## Methodology

### 1️. Data Processing

* Extracted molecular features using **Circular Fingerprints (1024-bit)**
* Handled missing labels using **NaN-aware preprocessing**
* Addressed dataset imbalance using:

  * `class_weight="balanced"`

---

### 2️. Model Development

#### 🔹 Deep Learning Model

* `MultitaskClassifier` (DeepChem)
* Used as baseline for comparison

#### 🔹 Final Model (Deployed)

* **MultiOutput Random Forest**
* Chosen due to:

  * Comparable performance to deep learning
  * Better stability and interpretability
  * Lower dependency complexity

---

### 3️. Model Evaluation

* Metric: **ROC-AUC (macro averaged)**

| Model                      | ROC-AUC      |
| -------------------------- | ------------ |
| Deep Learning              | ~0.68        |
| Random Forest (baseline)   | ~0.68        |
| **Final Model (improved)** | **~0.72**    |

---

## Key Insights

* Traditional ML models can **match deep learning performance** on structured chemical data
* **Class imbalance significantly affects toxicity prediction**
* Proper handling of imbalance improved performance by **~3% ROC-AUC**
* Multi-task predictions provide **fine-grained interpretability**

---

## Application (Streamlit UI)

The project includes a user-friendly web interface where:

* Users input a molecule (SMILES)
* The system outputs:

  * Toxicity probability for each endpoint
  * Summary of toxic alerts

---

## How to Run

### 1️. Install dependencies

```
pip install -r requirements.txt
```

### 2️. Train the model

```
python train_model.py
```

### 3️. Launch the application

```
python -m streamlit run app.py
```

---

## Example

**Input:**

```
CCO
```

**Output:**

* Endpoint-wise toxicity predictions
* Number of toxic alerts detected

---

## Project Structure

```
project/
 ├── train_model.py        # Final model training
 ├── compare_models.py     # DL vs ML comparison
 ├── evaluate_model.py     # Model evaluation
 ├── app.py                # Streamlit deployment
 ├── tox21_model.pkl       # Saved model
 ├── requirements.txt
 └── README.md
```

---

## Challenges & Solutions

### Challenge: Dataset Imbalance

* Most compounds labeled as non-toxic

### Solution:

* Used **class-weighted training**
* Avoided dropping valuable data
* Improved model generalization

---

## Future Work

* Implement **Graph Neural Networks (GNNs)**
* Apply advanced imbalance techniques (SMOTE)
* Add explainability using **SHAP**
* Extend to multi-dataset training

---

## Conclusion

This project demonstrates a **complete AI pipeline for molecular toxicity prediction**, combining:

* Data preprocessing
* Model development
* Evaluation
* Deployment

It highlights how **machine learning can accelerate drug discovery** by providing early toxicity insights.

---
