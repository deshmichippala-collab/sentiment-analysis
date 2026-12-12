# Sentiment Analysis of Tweets

Binary sentiment classification (positive / negative) of tweets using text cleaning, tokenization, TF-IDF + classical ML models and a VADER lexicon baseline. Evaluated with accuracy, precision, recall, F1 and 5-fold cross-validation.

## Dataset
- **NLTK `twitter_samples`** — 5,000 positive + 5,000 negative tweets (labels derived from emoticons).
- Source: https://www.nltk.org/nltk_data/ (downloaded automatically by the notebook via `nltk.download('twitter_samples')`).
- Copies saved in `data/` (`tweets_raw.csv`, `tweets_clean.csv`).

## Method
1. **Data cleaning** (logged in `data/cleaning_log.csv`)
   | Step | Result |
   |---|---|
   | Raw rows | 10,000 |
   | Missing values | 0 |
   | Exact duplicates | 0 |
   | Removed URLs, @mentions, RT, `#`, digits, punctuation, **emoticons** (they created the labels → would leak), lowercased | — |
   | Tweets with < 2 words removed | 442 |
   | Duplicates after cleaning (retweets) removed | 634 |
   | Length outliers (IQR rule) | 0 |
   | **Final rows** | **8,924** |
2. **Tokenization** with `TweetTokenizer`, stop-word removal (negations such as *not/no/never* are kept), WordNet lemmatization.
3. **Features:** TF-IDF with unigrams + bigrams (`min_df=2`, sublinear tf).
4. **Models:** Logistic Regression, Multinomial Naive Bayes, Linear SVM, and a pre-trained **VADER** lexicon (inference only baseline).
5. **Evaluation:** stratified 80/20 split (1,776 test tweets), 5-fold CV, confusion matrix, error analysis.

## Results (test set)
| Model | Accuracy | Precision | Recall | F1 | 5-fold CV F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.729 | 0.740 | 0.680 | 0.709 | 0.716 |
| Naive Bayes | 0.724 | 0.742 | 0.658 | 0.698 | 0.710 |
| **Linear SVM** | **0.732** | 0.738 | 0.693 | **0.715** | 0.710 |
| VADER baseline | 0.615 | 0.565 | 0.888 | 0.691 | — |

## Charts
| | |
|---|---|
| ![](charts/01_class_balance_length.png) | ![](charts/02_top_words.png) |
| ![](charts/03_model_comparison.png) | ![](charts/04_confusion_matrix.png) |
| ![](charts/05_feature_importance.png) | |

## Insights
- Classes are near-balanced (~52/48), so accuracy and F1 are both trustworthy.
- Trained TF-IDF models beat the generic VADER lexicon by ~12 points of accuracy; VADER is biased towards "positive" (recall 0.89 but precision only 0.57).
- Positive tweets feature *thanks, love, good, happy, great*; negative tweets feature negations and longing/apology words — *not, no, miss, want, sorry, please*.
- Keeping negation words in the text matters because they flip sentiment.
- 476 of 1,776 test tweets were misclassified, mostly sarcasm, very short tweets and mixed sentiment.
- **Limitations:** labels are emoticon-based (noisy); bag-of-words ignores word order and context. Next step: fine-tune a transformer (DistilBERT, or FinBERT / FinGPT for financial text).

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/sentiment_analysis.ipynb
```

## Structure
```
notebooks/sentiment_analysis.ipynb   # full, executed pipeline
data/                                # raw, cleaned data, cleaning log, model results
charts/                              # PNG charts
requirements.txt
```

## Push to GitHub
```bash
git init && git add . && git commit -m "Sentiment analysis project"
git branch -M main
git remote add origin https://github.com/<your-username>/sentiment-analysis.git
git push -u origin main
```
