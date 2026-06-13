# Fake Review Detection using Machine Learning and NLP

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning techniques to classify hotel reviews as **Fake** or **Genuine**.

The model is trained on a dataset of hotel reviews and uses text vectorization techniques along with machine learning algorithms to identify deceptive reviews.

---

## Features

* Text preprocessing and cleaning
* Bag-of-Words feature extraction using CountVectorizer
* Bigram support (1-gram and 2-gram)
* Fake vs Genuine review classification
* Comparison of multiple machine learning models
* Interactive review prediction system
* Accuracy comparison visualization

---

## Dataset Information

* Dataset Size: 1600 hotel reviews
* File Format: CSV
* Classes:

  * Fake Reviews
  * Genuine Reviews

Dataset columns:

* deceptive
* hotel
* polarity
* source
* text

The project uses only:

* Review Text
* Review Label

---

## Technologies Used

* Python
* Pandas
* Scikit-Learn
* Matplotlib
* Natural Language Processing (NLP)

---

## Machine Learning Models

### Naive Bayes

Accuracy: **87.50%**

Precision: **85.71%**

Recall: **90.00%**

F1 Score: **87.80%**

### Logistic Regression

Accuracy: **85.62%**

Precision: **85.62%**

Recall: **85.62%**

F1 Score: **85.62%**

---

## Project Workflow

1. Load Dataset
2. Clean and Filter Reviews
3. Convert Reviews into Numerical Features using CountVectorizer
4. Split Dataset into Training and Testing Sets
5. Train Machine Learning Models
6. Evaluate Performance
7. Predict User Reviews
8. Compare Model Accuracy

---

## Sample Prediction

Input:

This hotel was amazing and the staff were very friendly.

Output:

Genuine

Input:

Best hotel ever! Absolutely perfect! Everyone must stay here!

Output:

Fake

---

## Results

Naive Bayes achieved the highest performance with:

* Accuracy: 87.50%
* F1 Score: 87.80%

This indicates that Naive Bayes is more effective than Logistic Regression for this dataset.

---

## Project Results

### Accuracy Comparison

![Accuracy Graph](screenshots/accuracy_graph.png)

### Program Output

![Program Output](screenshots/Output.png)

## How to Run

Install required packages:

pip install pandas matplotlib scikit-learn

Run the project:

python fake_review.py

---

## Future Improvements

* TF-IDF Vectorization
* Support Vector Machine (SVM)
* Random Forest Classifier
* Deep Learning Models (LSTM)
* Web Application using Flask
* Real-Time Fake Review Detection

---

## Author

Meenakshi R

B.Tech Artificial Intelligence and Data Science

Machine Learning | NLP | Data Analytics
