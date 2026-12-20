# Fake Job Posting Detection with NLP and Machine Learning

A Python pipeline that detects fraudulent job postings from their text, built for a Business Data Mining course at Tunis Business School (Spring 2026).

## Business problem

Fake job postings harm job seekers and the platforms that host them. Fraud is rare (under 5% of postings), so a model that simply says "everything is genuine" would be 95% accurate and useless. The goal was to build and compare models that actually find the fraudulent postings, and to understand the trade-off between catching fraud and raising false alarms.

## Dataset

- "Real / Fake Job Posting Prediction" by Shivam Bansal on Kaggle (file `fake_job_postings.csv`), based on the EMSCAD dataset from the University of the Aegean.
- 17,880 job postings and 18 columns. 866 postings are fraudulent (4.84%) and 17,014 are genuine.
- The data file is not included in this repository. Search the title above on Kaggle, download `fake_job_postings.csv` and place it next to the notebook.

## Pipeline

1. **Cleaning and feature building**: combined the title, description, requirements, company profile and benefits with three binary flags (telecommuting, company logo, screening questions) into one text field. Missing text was replaced by empty strings.
2. **Text preprocessing (NLTK)**: lower-casing, removal of links and email addresses, removal of punctuation and stop words, lemmatization.
3. **TF-IDF vectorization**: up to 15,000 features, unigrams and bigrams, minimum document frequency of 2, maximum of 95%.
4. **Stratified 80/20 train/test split**: the fraud rate is the same in both sets (about 4.8%). The test set has 3,576 postings.
5. **Class imbalance**: SMOTE was applied to the training set only, after the split, so no synthetic data reaches the test set.
6. **Models**: Logistic Regression, K-Nearest Neighbors (tuned with grid search, 3-fold cross-validation on F1; best setting k=3 with distance weighting), Decision Tree, Random Forest (200 trees), Linear SVM and a neural network (MLP with one hidden layer of 100 units).
7. **Evaluation on the untouched test set**: accuracy, precision, recall, specificity, F1-score, confusion matrices, ROC curves and precision-recall curves.

## Results (test set)

| Model | Accuracy | Precision | Recall | F1-score | ROC AUC | Avg. precision |
|---|---|---|---|---|---|---|
| Linear SVM | 0.991 | 0.955 | 0.855 | **0.902** | 0.990 | 0.934 |
| Neural network (MLP) | 0.990 | 0.943 | 0.855 | 0.897 | 0.990 | 0.931 |
| Random Forest | 0.985 | 0.984 | 0.699 | 0.818 | **0.994** | **0.940** |
| Logistic Regression | 0.980 | 0.748 | 0.873 | 0.805 | 0.989 | 0.912 |
| Decision Tree | 0.971 | 0.663 | 0.798 | 0.724 | 0.889 | 0.539 |
| KNN (k=3, distance-weighted) | 0.827 | 0.216 | 0.983 | 0.355 | 0.930 | 0.290 |

The ROC and precision-recall curves for all models are in the notebook. A random guess has an average precision of about 0.05, which is the fraud rate.

## Key findings

- **Accuracy is misleading** on this data. Even the weakest model above has a high accuracy, so precision, recall and F1 are needed.
- **The best model depends on the cost of an error.** The Linear SVM gives the best balance at the default threshold (F1 = 0.90). Random Forest almost never raises a false alarm (precision 0.98) but misses 30% of fraud. KNN catches 98% of fraud but flags many genuine postings (precision 0.22).
- **Random Forest has the best ranking quality** (AUC 0.994, average precision 0.940), but its default decision threshold favours precision. Lowering the threshold would likely improve its recall.
- A platform that reviews flagged postings by hand would favour high recall. One that removes postings automatically would favour high precision.

## Limitations

- Results come from a single train/test split, without repeated cross-validation of the final models.
- The TF-IDF vectorizer was fitted on the full dataset before the split. Fitting it on the training set only would be stricter and could change the results slightly.
- SMOTE creates synthetic points in a high-dimensional text space, which may not look like real postings.
- No decision-threshold tuning was done.
- The data comes from one source and covers English-language postings only, so the results may not transfer to other platforms or languages.

## How to run

1. Open `Data_Mining_Project.ipynb` in Google Colab or Jupyter.
2. Upload `fake_job_postings.csv` when the first cell asks for it.
3. Run all cells in order.

**Tools:** Python, pandas, NLTK, scikit-learn, imbalanced-learn, seaborn, matplotlib.

## Author

Hamza Mighri, Business Analytics student (Finance minor), Tunis Business School.
[LinkedIn](https://www.linkedin.com/in/hamzamighri-7a7a94286)
