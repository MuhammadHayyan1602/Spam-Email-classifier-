📩 Spam Email / SMS Classifier

A Machine Learning based Spam Email and SMS Classifier built using Python, Scikit-learn, TF-IDF, Multinomial Naive Bayes, and Streamlit. The application predicts whether a message is **Spam** or **Not Spam** through an interactive web interface.

🚀 Features
* Detects Spam and Legitimate (Ham) messages
* Uses Natural Language Processing (NLP)
* TF-IDF Vectorization for text feature extraction
* Multinomial Naive Bayes Classification
* Interactive Streamlit Web Application
* Real-time prediction with confidence scores
* Displays Accuracy, Precision, Recall, and F1-Score
* Professional Dark-Themed UI

🛠️ Technologies Used
* Python
* Streamlit
* Pandas
* Scikit-learn
* TF-IDF Vectorizer
* Multinomial Naive Bayes
* Machine Learning
* Natural Language Processing (NLP)

📂 Project Structure
Spam-Classifier/
├── app.py
├── spam.csv
├── requirements.txt
└── README.md

📊 Machine Learning Pipeline
1. Load Dataset (spam.csv)
2. Data Cleaning & Preprocessing
3. Split Dataset into Training and Testing Sets
4. Convert Text into Numerical Features using TF-IDF
5. Train Multinomial Naive Bayes Model
6. Evaluate Model Performance
7. Predict User Input Messages

📈 Evaluation Metrics
The model evaluates performance using:
* Accuracy
* Precision
* Recall
* F1-Score
These metrics are automatically displayed in the Streamlit sidebar after training.

📥 Dataset
Dataset Format:
| Label | Message                             
| ham   | Hello, how are you?                  
| spam  | Congratulations! You've won a prize.

The application expects:
ham,Hello friend
spam,Claim your reward now

▶️ Installation
1. Clone Repository
```bash
git clone https://github.com/yourusername/spam-classifier.git
cd spam-classifier
```

2. Install Dependencies
```bash
pip install -r requirements.txt
```

3. Run Application

```bash
streamlit run app.py
```

---

💡 Example Messages
Spam

```text
Congratulations! You've won a FREE prize. Click here to claim now!
```

```text
FREE ENTRY: Win £500 weekly cash. Text WIN to 89456.
```

Not Spam

```text
Hey, are we still meeting today at noon?
```

```text
Can you pick up some milk on your way home?
```



🎯 Future Improvements
* Support for Email Subject Analysis
* Deep Learning Models (LSTM/BERT)
* Model Deployment on Cloud
* Multi-language Spam Detection
* User Authentication
* Email Attachment Analysis


👨‍💻 Author
Muhammad Hayyan
Bachelor of Science in Artificial Intelligence (BSAI)
Dawood University of Engineering & Technology, Karachi

📜 License

This project is developed for educational and learning purposes. Feel free to use and modify it for academic projects.
