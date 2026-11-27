# Fake News Detection Using NLP

## Project Overview

This project builds a baseline **fake news classification** workflow using Natural Language Processing (NLP) and traditional machine-learning algorithms. It uses the `WelFake_Dataset.csv` dataset, prepares article text, converts the text into numerical TF-IDF features, trains multiple classifiers, compares their performance, tests a sample news article, and saves the trained models.

> **Important:** Confirm the dataset's label mapping before interpreting predictions. The notebook does not establish that `0` always means Fake and `1` always means Real.

## Workflow at a Glance

```text
WelFake_Dataset.csv
        |
        v
1. Load libraries and dataset
        |
        v
2. Inspect the dataset
        |
        v
3. Check missing values, duplicates and labels
        |
        v
4. Clean and prepare article records
        |
        v
5. Preprocess text
   - Lowercase
   - Remove HTML, URLs and email addresses
   - Remove punctuation and extra spaces
   - Tokenize
   - Remove English stop words (retain not/no/nor)
   - Apply Porter stemming
        |
        v
6. Separate features (X) and labels (y)
        |
        v
7. Split into training (80%) and testing (20%)
        |
        v
8. Convert text to TF-IDF features
        |
        v
9. Train four classification models
   - Logistic Regression
   - Linear Support Vector Machine (SVM)
   - Random Forest
   - AdaBoost
        |
        v
10. Evaluate and compare models
    - Accuracy, Precision, Recall, weighted F1
    - Classification report and confusion matrix
        |
        v
11. Select the model with the highest weighted F1
        |
        v
12. Inspect incorrect predictions
        |
        v
13. Predict the label of a new news article
        |
        v
14. Save TF-IDF vectorizer and trained models
```

## Step-by-Step Description

### 1. Import libraries and configure the notebook

The notebook imports tools for:
- Data handling: NumPy and pandas
- Visualization: Matplotlib and Seaborn
- Text processing: regular expressions, NLTK's `PorterStemmer`, and scikit-learn stop words
- Machine learning: train/test splitting, TF-IDF, classifiers and evaluation metrics
- Saving models: Joblib (imported in the final section)

A fixed `RANDOM_STATE = 42` is used for reproducible splitting and model setup.

### 2. Load the dataset

The notebook reads `WelFake_Dataset.csv` into a pandas DataFrame named `df`.

```python
df = pd.read_csv("WelFake_Dataset.csv")
```

The dataset is expected to contain at least:
- `text`: news article content
- `label`: target class used for classification
- `title`: article title (missing titles are filled with empty strings)

The notebook also prints the dataset preview, dimensions, column names and data types.

### 3. Explore data quality

The notebook checks:
- Number of rows and columns
- Column names and data types
- Missing values in each column
- Rows whose article text is missing
- Label distribution
- Duplicate rows
- Counts of each label

A chart is used to inspect the distribution of the target labels. This helps identify possible class imbalance.

### 4. Clean the dataset

A working DataFrame named `data` is created. Rows missing `text` or `label` are removed, missing titles are replaced with empty strings, text is converted to string format and whitespace is stripped.

Rows with empty article text are removed. Duplicate articles are removed using the `text` column, and the index is reset.

### 5. Preprocess the news text

The notebook creates intermediate columns so the effect of each preprocessing operation can be inspected.

| Operation | What it does |
|---|---|
| Lowercasing | Converts text to lowercase so words with different capitalization are treated consistently. |
| HTML removal | Removes HTML tags using a regular expression. |
| URL removal | Removes web links. |
| Email removal | Removes email addresses. |
| Punctuation removal | Removes punctuation characters. |
| Space normalization | Replaces repeated whitespace with a single space and trims the ends. |
| Tokenization | Splits each article into individual words using `split()`. |
| Stop-word removal | Removes common English words while retaining `not`, `no` and `nor`. |
| Stemming | Uses NLTK's Porter Stemmer to reduce words to stem forms. |
| Rejoining | Joins the processed tokens into a single string in `final_text`. |

The notebook compares an original article with its preprocessed version and removes records that become empty after preprocessing.

### 6. Define input features and target labels

- `X` contains the processed article text from `data["final_text"]`.
- `y` contains the target labels from `data["label"]`.

The model learns to predict `y` from the text in `X`.

### 7. Split the data into training and testing sets

The notebook uses an 80/20 split:
- 80% for training
- 20% for testing

`stratify=y` preserves the label proportions in both sets. `random_state=42` makes the split reproducible.

### 8. Convert text into TF-IDF features

Machine-learning models require numerical input. `TfidfVectorizer` converts the article text into sparse numerical feature vectors.

Notebook settings:
- `max_features=20000`: keep at most 20,000 vocabulary features.
- `ngram_range=(1, 2)`: use single words and two-word sequences (unigrams and bigrams).
- `min_df=2`: ignore terms that appear in fewer than two documents.

The vectorizer is **fitted only on `X_train`**. The test data is transformed using that already-fitted vectorizer. This avoids learning vocabulary information from the test set.

### 9. Train the classification models

The notebook trains four models on the training TF-IDF matrix:

1. **Logistic Regression** — a linear classification baseline.
2. **Linear SVM (`LinearSVC`)** — a linear support-vector classifier.
3. **Random Forest** — an ensemble of decision trees.
4. **AdaBoost** — a boosting ensemble using a decision tree with `max_depth=1` as its weak learner.

Predictions are generated for the held-out test set.

### 10. Evaluate each model

The `evaluate_model()` function calculates and stores:
- **Accuracy:** proportion of all predictions that are correct.
- **Precision (weighted):** weighted measure of how many predicted class assignments are correct.
- **Recall (weighted):** weighted measure of how many actual class instances are identified.
- **F1 Score (weighted):** weighted harmonic mean of precision and recall.

For each model, the notebook also displays a classification report and confusion matrix. The metrics and predictions are retained in dictionaries for later comparison.

### 11. Compare models and select the best one

The stored results are converted into a comparison DataFrame and sorted by weighted F1 Score in descending order.

The model with the highest weighted F1 Score is selected as `best_model_name`. This is the notebook's chosen criterion for selecting the best-performing model.

### 12. Perform error analysis

The notebook compares the selected model's predictions with the actual test labels. It filters the records where the predicted label differs from the actual label and displays up to ten incorrect examples.

This helps inspect examples the model struggles to classify.

### 13. Test a new news article

A sample news sentence is passed through a preprocessing sequence similar to the training text workflow. It is transformed using the already-fitted TF-IDF vectorizer and classified by the selected model.

The output is a predicted dataset label. Refer to the dataset's label definition before translating that output into “Fake” or “Real”.

### 14. Save the trained artifacts

The notebook saves two files using Joblib:

- `fake_news_tfidf_vectorizer.pkl` — the fitted TF-IDF vectorizer.
- `fake_news_models.pkl` — the dictionary containing the trained classifiers.

The vectorizer and model must be used together at inference time: preprocess new text consistently, transform it with the saved vectorizer, and pass the resulting features to the chosen model.

## Project Files

Expected files after running the notebook:

```text
project-folder/
├── Fake_News_NLP_Step_by_Step.ipynb
├── WelFake_Dataset.csv
├── fake_news_tfidf_vectorizer.pkl
└── fake_news_models.pkl
```

The notebook and dataset are inputs. The two `.pkl` files are generated outputs.

## Requirements

Install the main Python packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn nltk joblib jupyter
```

Place `WelFake_Dataset.csv` in the notebook's working directory, then open and run the notebook cells in order.

## Important Notebook Checks Before Running

The following points should be checked in the current notebook so the workflow runs from a clean kernel:

1. **Import `string`:** the punctuation-removal cell uses `string.punctuation`, but the import cell shown in the notebook does not import the `string` module. Add `import string`.
2. **Define `null_rows`:** the cell that calculates label percentages for rows with missing text refers to `null_rows`, but the notebook cells shown do not define it. Define it before that cell, for example:
   ```python
   null_rows = df[df["text"].isna()]
   ```
3. **Check the index column:** `df.drop(columns=["Unnamed: 0"])` raises an error if that column is absent. Use `errors="ignore"` if the column is optional:
   ```python
   df = df.drop(columns=["Unnamed: 0"], errors="ignore")
   ```
4. **Avoid discarding the cleaned DataFrame:** the notebook cleans `df` and then reloads the CSV into `df` in a later cell. That reload resets the earlier changes. Keep the reload only if it is intentional; otherwise remove it or continue with the cleaned DataFrame.
5. **Check AdaBoost compatibility:** the notebook uses `estimator=weak_tree`. If your installed scikit-learn version reports that `estimator` is an unexpected argument, check the version's API; older releases may use `base_estimator`.
6. **Confirm label meanings:** inspect the dataset documentation or label values before interpreting model outputs as Fake or Real.

## Notes and Limitations

- This is a supervised baseline classification experiment, not a fact-checking system. A prediction does not prove that a news story is true or false.
- The notebook evaluates on one stratified train/test split. A separate validation set or cross-validation could provide a more robust estimate.
- TF-IDF and the four traditional classifiers are the methods implemented in this notebook; it does not implement a transformer model or a live news-verification service.
- Model performance depends on dataset quality, label quality, duplicate handling and how representative the test data is.

## Conclusion

The notebook demonstrates an end-to-end baseline NLP workflow: **dataset inspection → data cleaning → text preprocessing → train/test split → TF-IDF representation → model training → evaluation and comparison → error analysis → new-text prediction → model saving**.
