# Fake News Detection using Machine Learning

This project focuses on detecting whether a news article is **real** or **fake** using **Natural Language Processing (NLP)** and **Machine Learning**.  
It was developed as part of my **internship at Growfinix Technology**.

---

## 📘 Overview

With the rise of digital media, misinformation spreads faster than ever.  
This project aims to detect fake news articles using text analysis and classification techniques.  
The model was trained on the **WELFake dataset** from Kaggle, achieving an impressive **96.19% accuracy** and **0.9928 ROC-AUC** using **TF-IDF** and **Logistic Regression**.

---

## 🎯 Objectives

- Build a machine learning model to classify news as real or fake  
- Apply text preprocessing and NLP-based feature extraction  
- Evaluate model performance using standard ML metrics  
- Provide reusable, interpretable, and deployable results  

---

## 🧠 Model Pipeline

### **1. Text Vectorization (TF-IDF)**

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.9,
    sublinear_tf=True
)

# min_df=3: removes words appearing in fewer than 3 documents (noise)
# max_df=0.9: removes very frequent words (like “the”, “and”)
# ngram_range=(1,2): includes single words and word pairs (unigrams and bigrams)
```

---

### **2. Model Training (Logistic Regression)**

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=2000, class_weight="balanced")
model.fit(X_train_tfidf, y_train)

# max_iter=2000: ensures full convergence
# class_weight="balanced": handles class imbalance automatically
```

---

### **3. Evaluation Metrics**

Used multiple performance metrics:

- Accuracy  
- Precision  
- Recall  
- F1-Score  
- ROC-AUC  

---

### **4. Model Saving**

```python
import joblib
joblib.dump(model, "baseline_tfidf_lr.pkl")
```

---

## 🧾 Model Performance

| Metric     | Real (0) | Fake (1) | Average |
|-------------|-----------|-----------|----------|
| Precision   | 0.9676    | 0.9567    | 0.9621   |
| Recall      | 0.9535    | 0.9698    | 0.9616   |
| F1-score    | 0.9605    | 0.9632    | 0.9618   |
| **Accuracy** |           |           | **0.9619** |
| **ROC-AUC**  |           |           | **0.9928** |

**Interpretation:**

- The model achieves **96%+ accuracy** and excellent recall for fake news.  
- **ROC-AUC near 1.0** shows strong separation between fake and real news.  

---

## 📈 Example Predictions

| Headline | Model Prediction | Fake Probability |
|-----------|------------------|------------------|
| India’s Chandrayaan-3 Successfully Lands on Moon’s South Pole | Real | 0.08 |
| NASA Confirms Earth Will Experience 15 Days of Darkness | Fake | 0.92 |
| Government Introduces National AI Mission for Education | Real | 0.11 |
| Elon Musk to Build City on Mars by 2026 | Fake | 0.87 |

---

## 💻 How to Run the Project

### **1. Clone the Repository**

```bash
git clone https://github.com/yourusername/Fake-News-Detection.git
cd Fake-News-Detection
```

### **2. Install Required Libraries**

```bash
pip install -r requirements.txt
```

### **3. Run the Model**

You can use either the Jupyter Notebook or Python script:

```bash
jupyter notebook Fake_News_Detection.ipynb
```

or

```bash
python main.py
```

### **4. Predict on Custom Text**

```python
import joblib

model = joblib.load("baseline_tfidf_lr.pkl")

text = "Government announces new AI policy for education sector."
pred = model.predict([text])[0]
prob = model.predict_proba([text])[0][1]

label = "Fake" if pred == 1 else "Real"
print(f"Prediction: {label}")
print(f"Fake Probability: {prob:.2f}")
```

---

## 🧰 Requirements

```text
pandas
numpy
scikit-learn
nltk
joblib
```

Install them using:

```bash
pip install -r requirements.txt
```

---

## 🚀 Results Summary

- **Accuracy:** 96.19%  
- **F1-Score:** 0.9618  
- **ROC-AUC:** 0.9928  
- **Precision (Fake):** 0.9567  
- **Recall (Fake):** 0.9698  

**Conclusion:**  
The model performs exceptionally well, effectively distinguishing fake and real news with high accuracy and interpretability.

---

## 🔮 Future Enhancements

- Integrate Explainable AI (LIME/ELI5) for highlighting fake-indicating words  
- Fine-tune Transformer models (DistilBERT, RoBERTa) for deeper language understanding  
- Build a FastAPI or Streamlit app for public access  
- Create a Browser Extension or API Service for real-time fake news detection  
- Add fact verification using credible sources  

---

## 🏆 Key Learnings

- Applied NLP techniques for misinformation detection  
- Learned TF-IDF feature extraction  
- Addressed class imbalance and interpretability  
- Built a solid baseline model for further improvement  

---

## 🙌 Acknowledgments

- **Growfinix Technology** – Internship opportunity and mentorship  
- **Kaggle** – WELFake dataset  
- **Scikit-learn Team** – Reliable ML tools  

---

## 🔗 References

- [WELFake Dataset – Kaggle](https://www.kaggle.com/datasets)  
- [Scikit-learn Documentation](https://scikit-learn.org/stable/documentation.html)  
- [TF-IDF Explained – Wikipedia](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)  

---

## 👤 Author

**Name:** Ashish Dubey  
**Internship:** Growfinix Technology  
**LinkedIn:** [linkedin.com/in/ashishdubey](https://linkedin.com/in/ashishdubey)  
**GitHub:** [github.com/yourusername](https://github.com/yourusername)  
**Email:** your-email@example.com  

---

## 🗂️ Repository Structure

```text
Fake-News-Detection/
│
├── Fake_News_Detection.ipynb      # Jupyter notebook (model training & analysis)
├── baseline_tfidf_lr.pkl          # Saved trained model
├── requirements.txt               # Dependencies
├── README.md                      # Documentation
└── main.py                        # (Optional) Script for prediction
```

---

## ✅ Next Steps

Save this as **README.md** in your main project folder.  
Keep these files together:

- `Fake_News_Detection.ipynb`  
- `baseline_tfidf_lr.pkl`  
- `requirements.txt`  
- `README.md`  
- *(Optional)* `main.py`
