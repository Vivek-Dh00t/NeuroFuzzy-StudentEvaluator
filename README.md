# 🎓 Q2: NeuroFuzzy — Hybrid Student Performance Evaluator

A hybrid intelligent system that combines **Fuzzy Logic** and a **Neural Network** to predict student performance as Poor, Average, or Good — merging rule-based reasoning with data-driven learning.

---

## 📌 Overview

| Item | Details |
|------|---------|
| **Type** | Neuro-Fuzzy Hybrid System |
| **Inputs** | Attendance (%), Assignment Marks, Test Marks |
| **Output** | Performance Level (Poor / Average / Good) |
| **MF Type** | Trapezoidal |
| **Libraries** | `scikit-fuzzy`, `TensorFlow/Keras`, `scikit-learn` |
| **Dataset** | Synthetic — 150 students (auto-generated) |

---

## 🧠 System Architecture

```
[Attendance]  ──┐
[Assignment]  ──┼──► [ FUZZY LAYER ] ──► Fuzzy Score ──┐
[Test Marks]  ──┘                                        │
                                                          ▼
[Attendance]  ────────────────────────────────► [ NEURAL NETWORK ] ──► Poor / Average / Good
[Assignment]  ────────────────────────────────►
[Test Marks]  ────────────────────────────────►
```

The neural network receives **4 features**: 3 raw inputs + 1 fuzzy score (hybrid feature).

---

## 📐 Membership Functions

### Attendance (0–100%)
| Label | Trapezoid Points |
|-------|-----------------|
| Low | [0, 0, 40, 60] |
| Medium | [50, 65, 75, 85] |
| High | [75, 85, 100, 100] |

### Assignment Marks (0–100)
| Label | Trapezoid Points |
|-------|-----------------|
| Low | [0, 0, 35, 55] |
| Medium | [45, 60, 70, 85] |
| High | [75, 85, 100, 100] |

### Test Marks (0–100)
| Label | Trapezoid Points |
|-------|-----------------|
| Low | [0, 0, 35, 55] |
| Medium | [45, 60, 70, 85] |
| High | [75, 85, 100, 100] |

### Performance Output (0–100)
| Label | Trapezoid Points |
|-------|-----------------|
| Poor | [0, 0, 30, 45] |
| Average | [40, 55, 65, 80] |
| Good | [70, 85, 100, 100] |

---

## 📋 Fuzzy Rules

| Rule | Condition | Output |
|------|-----------|--------|
| R1 | Att = High AND Assign = High AND Test = High | Good |
| R2 | Att = High AND Assign = Medium AND Test = High | Good |
| R3 | Att = Medium AND Assign = Medium AND Test = Medium | Average |
| R4 | Att = Medium AND Assign = High AND Test = Low | Average |
| R5 | Att = Low AND Assign = Low AND Test = Low | Poor |
| R6 | Att = Low AND Assign = Medium AND Test = Medium | Average |

---

## 🤖 Neural Network Architecture

| Layer | Type | Units | Activation |
|-------|------|-------|-----------|
| Input | Dense | 12 | — |
| Hidden 1 | LeakyReLU | — | α = 0.1 |
| Hidden 2 | Dense | 6 | — |
| Hidden 2 | LeakyReLU | — | α = 0.1 |
| Dropout | Regularization | — | p = 0.2 |
| Output | Dense | 3 | Softmax |

- **Optimizer:** Adam (lr = 0.001)
- **Loss:** Categorical Crossentropy
- **Epochs:** 60 | **Batch Size:** 8

---

## 📊 Dataset Details

- **150 synthetic student records** are generated with:
  - Attendance: 35–100%
  - Assignment Marks: 25–100
  - Test Marks: 30–100
- Labels are computed using a weighted formula:

```
Score = 0.25 × Attendance + 0.35 × Assignment + 0.40 × Test
```

| Score Range | Label |
|-------------|-------|
| ≥ 75 | Good |
| 55 – 74 | Average |
| < 55 | Poor |

- **Train/Test Split:** 75% / 25%

---

## 🔍 Why Hybrid?

| Feature | Fuzzy Logic | Neural Network |
|---------|-------------|----------------|
| Interpretability | ✅ Human-readable rules | ❌ Black box |
| Handles vague input | ✅ Yes | ❌ Struggles |
| Learns from data | ❌ No | ✅ Yes |
| Non-linear patterns | ❌ Limited | ✅ Strong |
| Needs training data | ❌ No | ✅ Yes |

The hybrid system gets **interpretability from fuzzy logic** and **pattern-learning power from the neural network**.

---

## 🛠️ Setup & Usage

### Install Dependencies
```bash
pip install scikit-fuzzy tensorflow scikit-learn seaborn
```

### Run in Google Colab / Jupyter
Open `Q2_NeuroFuzzy_StudentEvaluator.ipynb` and run all cells in order.

### Predict a Custom Student
Call `predict_student()` with your own values:
```python
predict_student(
    attendance_val=85,
    assignment_val=78,
    test_val=82
)
```

**Sample Output:**
```
--- Student Input ---
Attendance       : 85%
Assignment Marks : 78
Test Marks       : 82
Fuzzy Score      : 81.34

Prediction Probabilities:
Average  → 4.21%
Good     → 93.57%
Poor     → 2.22%

Final Prediction: GOOD
```

---

## 📁 File Structure

```
Q2_NeuroFuzzy_StudentEvaluator.ipynb   ← Main notebook
q2_trapezoidal_mf.png                  ← Generated MF plots (after run)
```

---

## 📚 Concepts Covered

- Neuro-fuzzy hybrid architecture
- Trapezoidal membership functions for multi-input systems
- Fuzzy inference as a feature engineering step
- Neural network classification with Keras
- LeakyReLU activation and Dropout regularization
- Softmax output for multi-class probability
- Label encoding and one-hot encoding
- Train/test evaluation with classification report
