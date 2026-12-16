# Handwritten Digit Recognition & Model Comparison
### SkillMe Machine Learning Internship — Week 1 & Week 2

## 📌 Project Overview

This project focuses on building and evaluating machine learning models for handwritten digit recognition using the Scikit-learn library.

Across two weeks, I explored data preprocessing, model training, model comparison, cross-validation, performance evaluation, confusion matrices, and model saving.

The project uses two handwritten digit datasets:
- **Scikit-learn Digits Dataset:** 8×8 pixel images.
- **MNIST Dataset:** 28×28 pixel images.

The goal is to train models that can recognize handwritten digits from 0 to 9 and evaluate how accurately they perform on unseen data.

---

# 📅 Week 1: Handwritten Digit Classification Using KNN

## Objective

Build a K-Nearest Neighbors (KNN) classifier to recognize handwritten digits using the Scikit-learn Digits dataset.

## Dataset

Used `load_digits()` from `sklearn.datasets`.

- Number of images: 1,797
- Image dimensions: 8×8 pixels
- Number of classes: 10 (digits 0–9)
- Features per image: 64

## Workflow

1. Loaded the handwritten digits dataset.
2. Explored the dataset and visualized sample images using Matplotlib.
3. Split the data into training and testing sets using `train_test_split()`.
4. Trained KNN models with different values of K.
5. Compared their accuracy scores.
6. Selected the best-performing K value.

## KNN Model Comparison

| K Value | Accuracy |
|---|---:|
| K = 1 | 97.78% |
| K = 3 | 98.33% |
| K = 5 | **98.61%** |
| K = 9 | 98.06% |

### Result

The KNN model with **K = 5** achieved the highest accuracy of **98.61%**.

---

# 📅 Week 2: Model Comparison and Learning from Mistakes

## Objective

Compare multiple machine learning algorithms, select the best-performing model, analyze its mistakes, and experiment with the larger MNIST dataset.

## 1. Model Comparison Using Cross-Validation

Trained and compared four machine learning algorithms:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Classifier (SVC)
- Random Forest Classifier

Used `cross_val_score()` with 5-fold cross-validation to evaluate model performance.

### Cross-Validation Results

| Model | Mean CV Accuracy |
|---|---:|
| Logistic Regression | 95.34% |
| KNN | 98.33% |
| SVC | **98.61%** |
| Random Forest | 97.36% |

### Result

SVC achieved the highest mean cross-validation accuracy of **98.61%** and was selected as the best-performing model.

## 2. Feature Scaling Using StandardScaler

Created a machine learning Pipeline combining:

- StandardScaler
- SVC

Used cross-validation to compare the scaled and unscaled SVC models.

| Model | Mean CV Accuracy |
|---|---:|
| SVC without scaling | 98.61% |
| SVC with StandardScaler | 97.77% |

### Observation

StandardScaler did not improve the SVC performance on this dataset. Therefore, the unscaled SVC model was selected.

## 3. Final Model Evaluation

Evaluated the selected SVC model on the held-out test dataset.

**Test Accuracy: 98.61%**

- Total test images: 360
- Correct predictions: 355
- Incorrect predictions: 5

## 4. Confusion Matrix

Used `ConfusionMatrixDisplay` to visualize the model's predictions.

The confusion matrix helped identify:
- Correct predictions along the diagonal.
- Incorrect predictions outside the diagonal.
- Digits that the model sometimes confused with one another.

## 5. Misclassified Image Analysis

Visualized the five incorrectly classified images and compared their actual labels with the model's predicted labels.

| Actual Digit | Predicted Digit |
|---|---|
| 5 | 6 |
| 7 | 9 |
| 8 | 9 |
| 9 | 5 |
| 9 | 7 |

### Observations

Some handwritten digits have similar visual patterns, which can make classification difficult.

Differences in handwriting styles, pixel patterns, and image shapes can lead to incorrect predictions.

---

# 6. Experimenting with the MNIST Dataset

Extended the project using the larger MNIST handwritten digit dataset.

## Dataset

Loaded MNIST using `fetch_openml()`.

- Total images: 70,000
- Image dimensions: 28×28 pixels
- Features per image: 784
- Number of classes: 10 (digits 0–9)

## Data Preprocessing

Normalized pixel values by dividing them by 255.

This converted pixel values from the range 0–255 into the range 0–1.

```python
X = X / 255.0
```

## Training and Testing

Split the dataset into:

- Training images: 56,000
- Testing images: 14,000

Selected a subset of 10,000 training images to train the SVC model.

```python
X1 = X_train[:10000]
y1 = y_train[:10000]
```

## Model Training

Used Support Vector Classifier (SVC) to train the model on the selected 10,000 images.

The model was evaluated on the 14,000 unseen test images.

### MNIST Test Result

**Test Accuracy: 95.89%**

The model achieved approximately 95.89% accuracy on the MNIST test dataset.

*Note: This accuracy was recorded before enabling `probability=True` in SVC.*

---

# 7. Model Saving Using Joblib

Used Joblib to save the trained MNIST model so it can be reused without training it again.

```python
import joblib

joblib.dump(mnist_model, 'digit_model.joblib')
```

To load the saved model:

```python
loaded_model = joblib.load('digit_model.joblib')
```

For the next stage of the project, SVC is configured with `probability=True` to support probability predictions using `predict_proba()`.

---

# 🛠️ Technologies & Libraries Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Joblib
- Jupyter Notebook / Google Colab

### Machine Learning Concepts Practiced

- Supervised Learning
- Classification
- K-Nearest Neighbors
- Logistic Regression
- Support Vector Machines
- Random Forest
- Train-Test Split
- Cross-Validation
- Feature Scaling
- Machine Learning Pipelines
- Confusion Matrix
- Model Evaluation
- Model Persistence

---

# 📚 Key Learnings

Through these two weeks, I gained practical experience in:

1. Loading and exploring machine learning datasets.
2. Visualizing handwritten digit images.
3. Training and comparing different classification algorithms.
4. Understanding K-fold cross-validation and why it is useful.
5. Applying feature scaling using StandardScaler.
6. Building machine learning Pipelines.
7. Evaluating models using accuracy scores and confusion matrices.
8. Identifying and analyzing misclassified images.
9. Working with the larger MNIST dataset.
10. Saving and loading trained machine learning models using Joblib.

---

# 🚀 Conclusion

During Week 1 and Week 2 of my SkillMe Machine Learning Internship, I worked on handwritten digit recognition using KNN and multiple classification algorithms.

I compared different models, evaluated their performance using cross-validation, analyzed incorrect predictions, and extended the project to the MNIST dataset.

This experience helped me understand the end-to-end machine learning workflow, from data preprocessing and model training to evaluation and model persistence.

**More learning and experimentation ahead!**
