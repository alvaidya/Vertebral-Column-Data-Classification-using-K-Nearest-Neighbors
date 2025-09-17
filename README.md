# Vertebral Column Data Classification using K-Nearest Neighbors

## 1. Project Overview
This project performs classification on the Vertebral Column dataset to distinguish between normal and abnormal cases based on spinal features. Various K-Nearest Neighbors (KNN) models are implemented, including experiments with multiple distance metrics, weighting schemes, and hyperparameter tuning to identify the optimal model for accurate classification.  

The analysis includes:  
- Data preprocessing and exploratory analysis  
- Visualization using scatterplots and boxplots  
- KNN classification with Euclidean, Manhattan, Chebyshev, and Mahalanobis distances  
- Weighted KNN experiments  
- Evaluation using accuracy, confusion matrix, true positive/negative rates, precision, recall, and F1-score  
- Learning curve analysis to study the effect of training set size  

---

## 2. Dataset
**Dataset:** Vertebral Column Dataset  
**Source:** ARFF file (`column_2C_weka.arff`)  
**Size:** 310 observations with 6 features and 1 class label  

**Features:**  
1. `pelvic_incidence`  
2. `pelvic_tilt`  
3. `lumbar_lordosis_angle`  
4. `sacral_slope`  
5. `pelvic_radius`  
6. `degree_spondylolisthesis`  

**Target:**  
- `class` (0 = Normal, 1 = Abnormal)  

---

## 3. Environment Setup
**Python Packages Used:**  
```text
pandas
numpy
seaborn
matplotlib
scipy
scikit-learn
```

**Import Statements Example:**  
```python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.io import arff
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn import metrics, neighbors
```

---

## 4. Data Preprocessing and EDA
1. **Convert class labels** from strings to integers (0 = Normal, 1 = Abnormal).  
2. **Exploratory Visualization**:  
   - Pairwise scatterplots to observe relationships between features  
   - Boxplots to detect distribution differences between normal and abnormal cases  

3. **Data Splitting:**  
   - Training dataset: Randomly selected 70 normal and 140 abnormal observations  
   - Test dataset: Remaining observations  

---

## 5. Classification Using KNN
### 5.1 Euclidean Distance
- Trained KNN classifier with various values of **k** to minimize testing error.  
- Found the optimal `k` value based on lowest test error.  
- Plotted training and testing error versus `k`.  

### 5.2 Evaluation Metrics
- **Confusion Matrix**:  
  - True Positive, True Negative, False Positive, False Negative  
- **Derived Metrics**:  
  - True Positive Rate (Sensitivity)  
  - True Negative Rate (Specificity)  
  - Precision, Recall, F1-score  

### 5.3 Learning Curve
- Studied the effect of varying training set size on KNN test error to identify optimal model complexity.  

---

## 6. Experiments with Distance Metrics
### 6.1 Minkowski Distance
- Euclidean (p=2)  
- Manhattan (p=1)  
- Chebyshev (p → ∞)  

### 6.2 Mahalanobis Distance
- Used the inverse covariance matrix of features to calculate distances  
- Determined optimal `k` to minimize testing error  

---

## 7. Weighted KNN
- Explored **uniform** and **distance-based weighting schemes** for Euclidean, Manhattan, and Chebyshev distances  
- Identified the best combination of distance metric, weighting, and `k` based on minimum test error  

---

## 8. Results Summary
- **Lowest Training Error:** 0  
- **Optimal K Values:** Found through grid search for different distance metrics  
- **Best Model:** Weighted KNN with minimal test error using Euclidean distance  

---

## 9. Key Takeaways
1. Proper preprocessing and data balancing are crucial for model accuracy.  
2. KNN performance depends heavily on choice of `k`, distance metric, and weighting.  
3. Euclidean and Manhattan distances produced the most reliable results.  
4. Visualization helped identify potential outliers and understand feature distributions.  

---

## 10. Usage
1. Load the ARFF dataset using `scipy.io.arff`.  
2. Convert class labels and perform exploratory data analysis.  
3. Split dataset into training and testing sets.  
4. Train KNN classifiers with chosen hyperparameters.  
5. Evaluate models using accuracy, confusion matrix, and other metrics.  

---

## 11. References
- UCI Machine Learning Repository: [Vertebral Column Dataset](https://archive.ics.uci.edu/ml/datasets/Vertebral+Column)  
- Scikit-learn KNN Documentation: [https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)

