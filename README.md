# Introduction to Intelligent Systems - Assignment



## Q2 — Hybrid Intelligent System: Student Performance Prediction



### Problem Statement

Develop a **hybrid intelligent system** combining fuzzy logic and a neural network to predict student performance level as **Poor**, **Average**, or **Good**.



### Inputs \& Output

|Variable|Type|Range|
|-|-|-|
|Attendance|Input|0 – 100%|
|Assignment Marks|Input|0 – 100|
|Test Marks|Input|0 – 100|
|Performance Level|Output|Poor / Average / Good|

### System Architecture


\[Attendance]        ┐
\[Assignment Marks]  ├──► FUZZY LAYER ──► \[Fuzzy Score (0–100)]
\[Test Marks]        ┘                             │
                                                  ▼
                              ┌─────────────────────────────────┐
                              │         NEURAL NETWORK          │
                              │  Input(4) → Dense(12) →         │
                              │  Dense(6) → Softmax(3)          │
                              └─────────────────────────────────┘
                                                  │
                                                  ▼
                                    \[Poor / Average / Good]


### How Fuzzy Logic and Neural Network are Integrated

**Fuzzy Layer — Handles Linguistic Uncertainty**

* Converts numeric inputs into fuzzy membership degrees

  * e.g., Attendance = 80% → partially *medium*, partially *high*
* Applies IF-THEN rules to compute a fuzzy performance score (0–100)
* Mimics how a teacher would intuitively evaluate a student

**Neural Network Layer — Learns from Data**

* Takes all 3 original inputs **plus** the fuzzy score as 4 features
* Learns non-linear patterns that fuzzy rules may miss
* Uses backpropagation to automatically tune its weights

||Fuzzy Logic|Neural Network|
|-|-|-|
|Strength|Interpretable rules, handles vagueness|Learns complex patterns from data|
|Weakness|Rules must be defined manually|Needs labeled training data|
|Role in Hybrid|Pre-processes inputs linguistically|Final classification decision|

### 

### Fuzzy Rules Used (6 Rules)

|Attendance|Assignment Marks|Test Marks|Performance|
|-|-|-|-|
|High|High|High|Good|
|High|Medium|High|Good|
|Medium|Medium|Medium|Average|
|Medium|High|Low|Average|
|Low|Low|Low|Poor|
|Low|Medium|Medium|Average|

### 

### Membership Functions

**Attendance (Trapezoidal)**

|Label|Trapezoid Points|
|-|-|
|Low|\[0, 0, 40, 60]|
|Medium|\[50, 65, 75, 85]|
|High|\[75, 85, 100, 100]|



**Assignment Marks (Trapezoidal)**

|Label|Trapezoid Points|
|-|-|
|Low|\[0, 0, 35, 55]|
|Medium|\[45, 60, 70, 85]|
|High|\[75, 85, 100, 100]|



**Test Marks (Trapezoidal)**

|Label|Trapezoid Points|
|-|-|
|Low|\[0, 0, 35, 55]|
|Medium|\[45, 60, 70, 85]|
|High|\[75, 85, 100, 100]|



**Performance Output (Trapezoidal)**

|Label|Trapezoid Points|
|-|-|
|Poor|\[0, 0, 30, 45]|
|Average|\[40, 55, 65, 80]|
|Good|\[70, 85, 100, 100]|

### Neural Network Architecture


Input Layer    →  4 neurons  (Attendance, Assignment, Test, Fuzzy Score)
Hidden Layer 1 → 12 neurons  (LeakyReLU, α = 0.1)
Hidden Layer 2 →  6 neurons  (LeakyReLU, α = 0.1)
Dropout        →  p = 0.2    (Regularization)
Output Layer   →  3 neurons  (Softmax → Poor, Average, Good)


* **Optimizer:** Adam (lr = 0.001)
* **Loss Function:** Categorical Cross-Entropy
* **Epochs:** 60 | **Batch Size:** 8
* **Dataset:** 150 synthetic student records (75% train / 25% test)

### How to Run

1. Open [Google Colab](https://colab.research.google.com)
2. Upload `Q2\_NeuroFuzzy\_StudentEvaluator.ipynb`
3. Click **Runtime → Run All**
4. Use `predict\_student(attendance, assignment, test)` to test custom inputs

### Outputs

* Membership function plots for all 4 variables (saved as `q2\_trapezoidal\_mf.png`)
* Fuzzy inference scores computed for all 150 students
* Neural network training history (accuracy \& loss per epoch)
* Live prediction with class probabilities for custom student inputs



## Dependencies

All dependencies are installed automatically inside the notebook using `!pip install`.

|Library|Purpose|
|-|-|
|`scikit-fuzzy`|Fuzzy logic inference system|
|`numpy`|Numerical computation|
|`matplotlib`|Plotting membership functions and graphs|
|`tensorflow / keras`|Neural network|
|`scikit-learn`|Train/test split, label encoding, evaluation|
|`pandas`|Dataset management|
|`seaborn`|Confusion matrix visualization|



## Credits

**Developed by:** Vivek Dhoot

**Course Project:** Introduction to Intelligent Systems

**Institution:** Manipal University Jaipur



## License

This project is open-source for learning and portfolio use. No commercial usage allowed without permission.

