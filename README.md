# Fake Review Detection using Machine Learning & NLP

In this project I classify hotel reviews as **Fake** or **Genuine** from their text alone. Each review becomes a vector of word and word-pair counts, and I train Multinomial Naive Bayes and Logistic Regression on the same features and compare them on a held-out test set.

This is a baseline study on one labelled hotel-review dataset, not a fraud-detection system.

---

## At a glance

| | |
|---|---|
| **Question** | Can word and bigram counts separate deceptive hotel reviews from truthful ones? |
| **Data** | `deceptive-opinion.csv` (columns: `deceptive`, `hotel`, `polarity`, `source`, `text`). Only `text` and `deceptive` are used. |
| **Features** | `CountVectorizer`: unigrams and bigrams, English stop words removed, vocabulary capped at 3,000 terms |
| **Models** | `MultinomialNB` and `LogisticRegression`, both with scikit-learn settings listed below |
| **Evaluation** | One stratified 80/20 split (`random_state=42`); accuracy, precision, recall and F1 with *Fake* as the positive class |
| **Reported result** | Naive Bayes 87.50% accuracy, Logistic Regression 85.62% accuracy |
| **How to read that result** | On an assumed test set of about 320 reviews, the two models differ by about 6 reviews (1.88 percentage points). That is a single-split observation, not evidence that one algorithm is better in general, and no significance test was run. |

### Evidence labels used in this README

| Label | Meaning |
|---|---|
| **[Code]** | Read directly from `fake_review.py` |
| **[Data]** | Observed by reading `deceptive-opinion.csv` (not a computed profile; commands to confirm are given where relevant) |
| **[Library default]** | Behaviour of scikit-learn that the script relies on but does not set explicitly |
| **[Reported]** | Numbers from the script's printed output, as recorded in an earlier version of this README; the earlier screenshot references have not been independently verified. The script prints them but does not save them to a results file, so the repository has no machine-readable record |
| **[Derived]** | Arithmetic on reported numbers, with assumptions stated |
| **[Open]** | Not established by anything in the repository |

---

## Reading guide

| If you are... | Read |
|---|---|
| New to ML or NLP | [Terminology](#terminology), [The problem](#the-problem), [Workflow](#workflow), [Results](#results) |
| Reviewing the methodology | [Preprocessing and features](#preprocessing-and-features), [Evaluation](#evaluation-method), [Limitations](#limitations-and-what-is-not-established) |
| Only want to run it | [How to reproduce](#how-to-reproduce) |

---

## Terminology

| Term | Plain meaning here |
|---|---|
| **Deceptive / truthful** | The dataset's own labels (`deceptive` column). The script renames them *Fake* and *Genuine*. |
| **Bag-of-words** | Representing a text by how often each word appears, ignoring word order. |
| **Bigram** | A pair of adjacent words, such as "front desk". Using bigrams recovers a little local word order. |
| **Stop words** | Very common words ("the", "and") removed before counting. |
| **CountVectorizer** | scikit-learn's tool for building the vocabulary and turning each text into a row of counts. |
| **Multinomial Naive Bayes** | A probabilistic classifier that treats word counts as independent evidence for each class. |
| **Logistic Regression** | A linear classifier that learns one weight per feature and outputs a class probability. |
| **Stratified split** | A train/test split that keeps the class proportions the same in both parts. |
| **Precision / recall / F1** | For the *Fake* class: precision is the share of reviews flagged Fake that really are; recall is the share of real fakes that were flagged; F1 combines the two. |

---

## The problem

Hotel reviews influence booking decisions, and some are written specifically to mislead: to promote a property or to damage a competitor. Fake reviews are written to read like real ones, which is what makes text-only detection hard.

I'm asking a narrower question than "can fake reviews be detected?": whether, in one labelled corpus, simple count-based text features are enough for two standard classifiers to separate the two labels, and how far apart those two classifiers end up.

---

## Dataset

**[Code]** The script reads `deceptive-opinion.csv` from the working directory with `encoding='latin-1'`, keeps the `text` and `deceptive` columns, and renames them `review` and `label`. The columns `hotel`, `polarity` and `source` are not used.

**[Code]** Labels are mapped `deceptive` → `Fake` and `truthful` → `Genuine`. The script's own comment says the full dataset is used with no balancing.

**[Data]** What I noticed reading the file:

| Observation | How to confirm |
|---|---|
| Both positive and negative reviews are present (`polarity`) | `data['polarity'].value_counts()` |
| Reviews appear to be about hotels in one city (Chicago), with around 20 distinct hotel names | `data['hotel'].nunique()` |
| Truthful rows come from `TripAdvisor` (positive) and `Web` (negative); deceptive rows come from `MTurk` | `data.groupby(['deceptive','source']).size()` |
| Some review texts appear more than once | `data['text'].duplicated().sum()` |

**[Reported]** Earlier documentation gives the dataset size as 1,600 reviews. The class balance was not stated. **[Derived]** The reported metrics (see [Results](#results)) reconcile exactly with a 320-review test set containing 160 reviews per class, which is what a stratified 20% split of 1,600 reviews with an even 800/800 class split would give. Confirm with `data['label'].value_counts()`; until then the size and balance are **[Open]**.

**Attribution:** The dataset's exact source and terms of use have not been established from the files currently included in this repository. See [Dataset attribution](#dataset-attribution-and-licence).

---

## Workflow

The diagram follows `fake_review.py` step by step. Note that the vectoriser is fitted on **all** reviews before the train/test split.

```mermaid
flowchart TD
    A["deceptive-opinion.csv<br/>read with latin-1 encoding"] --> B["Keep text and deceptive columns<br/>rename to review and label"]
    B --> C["Cast review to string<br/>drop empty and very short reviews"]
    C --> D["Map labels<br/>deceptive to Fake, truthful to Genuine"]
    D --> E["CountVectorizer<br/>1-2 grams, 3000 features, English stop words<br/>fitted on all rows"]
    E --> F["Stratified 80/20 split<br/>random_state 42"]
    F --> G["Train MultinomialNB"]
    F --> H["Train LogisticRegression<br/>max_iter 200"]
    G --> I["Accuracy, precision, recall, F1<br/>Fake as positive class"]
    H --> I
    H --> J["classification_report<br/>Logistic Regression only"]
    I --> K["Accuracy bar chart<br/>shown, not saved"]
    H --> L["Interactive prompt<br/>predicts with Logistic Regression"]
```

---

## Preprocessing and features

| Step | Detail | Evidence |
|---|---|---|
| Column selection | `text` → `review`, `deceptive` → `label` | [Code] |
| Type cast | `review` converted to `str` | [Code] |
| Row filtering | Drop reviews that are empty after stripping whitespace, or of 5 characters or fewer | [Code] |
| Label mapping | `deceptive` → `Fake`, `truthful` → `Genuine` | [Code] |
| Vectoriser | `CountVectorizer(ngram_range=(1,2), max_features=3000, stop_words='english')` | [Code] |
| Lowercasing and tokenising | Lowercased; tokens are runs of 2+ word characters | [Library default] |
| Stop-word removal and bigrams | Stop words are removed first, so a bigram can join words that were separated by a removed stop word | [Library default] |

Two things I noticed in the code. The `notna()` filter comes *after* `astype(str)`, so it removes nothing (a missing value would already be the string `"nan"`). And no stemming, lemmatisation, punctuation handling or spelling normalisation is applied beyond what the vectoriser does by default; the feature set is simple.

**Vocabulary caveat:** the 3,000-term vocabulary is chosen from all reviews, including those later used for testing. No labels are involved, so the leakage is mild, but it is not the standard protocol (fit on training data only). Its effect on the reported accuracy has not been measured.

---

## Models

| Model | Code | Settings in the code | Relies on library defaults |
|---|---|---|---|
| Multinomial Naive Bayes | `MultinomialNB()` | none | smoothing `alpha=1.0` |
| Logistic Regression | `LogisticRegression(max_iter=200)` | iteration cap of 200 | L2 penalty, `C=1.0`, `lbfgs` solver |

Both models are fitted on the same `X_train` and scored on the same `X_test`, so the comparison differs only in the classifier. Library versions are not pinned in `requirements.txt`, so the defaults above are those of whichever scikit-learn version is installed.

---

## Evaluation method

- **Split [Code]:** `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)`.
- **Metrics [Code]:** accuracy, precision, recall and F1, all with `pos_label='Fake'`. Fake is the positive class, so recall means "what fraction of fake reviews did the model catch".
- **Extra output [Code]:** a full `classification_report` is printed for Logistic Regression only.
- **Chart [Code]:** a two-bar accuracy comparison, shown with `plt.show()` and not saved by the script.
- **Not done [Code]:** no cross-validation, no repeated splits, no confusion-matrix output, no ROC curve, and no separate validation set.

---

## Results

**[Reported]** The accuracy and evaluation figures below are from the results recorded during my earlier runs. I have retained those values, but the original execution environment and complete run records are not available in the repository for independent reproduction.

| Metric (Fake = positive) | Naive Bayes | Logistic Regression |
|---|---:|---:|
| Accuracy | 87.50% | 85.62% |
| Precision | 85.71% | 85.62% |
| Recall | 90.00% | 85.62% |
| F1 | 87.80% | 85.62% |

> **Screenshots not embedded:** an earlier version of this README referenced `screenshots/accuracy_graph.png` and `screenshots/Output.png`. Those references have not yet been verified (file existence, exact spelling, and whether the contents match the numbers above), so the images are omitted here until confirmed.

### Cross-check of the reported numbers

**[Derived]** Assuming a 320-review test set with 160 reviews per class, the reported figures back-calculate to whole numbers of reviews:

| | True Fake caught | Fake missed | Genuine flagged as Fake | Genuine correct | Total correct |
|---|---:|---:|---:|---:|---:|
| Naive Bayes | 144 | 16 | 24 | 136 | 280 |
| Logistic Regression | 137 | 23 | 23 | 137 | 274 |

All four reported metrics for both models reproduce from these counts, which is a useful sign that the figures are internally consistent. It is not a substitute for re-running the script, and the confusion matrices themselves are not printed by it.

---

## How I read the results

- **On this split, Naive Bayes scored 1.88 percentage points higher in accuracy** (87.50% vs 85.62%). Under the assumed 320-review test set, that corresponds to 6 additional correct classifications (280 vs 274). **[Derived]**
- **The gap comes from recall.** Under the assumptions above, Naive Bayes caught 144 of 160 fake reviews against 137 for Logistic Regression, while both produced almost the same number of false alarms (24 vs 23). **[Derived]**
- **Whether this difference is meaningful has not been assessed.** Both models were scored on the same test set, so their predictions are paired. The uncertainty in a single model's accuracy does not give the uncertainty of the *difference* between two paired models; that needs a paired analysis, such as McNemar's test on the individual predictions. No such test was performed in this project. The script computes per-review predictions (`nb_pred`, `lr_pred`) but does not compare or save them, and it does not repeat the split or cross-validate, so nothing here shows whether the ordering would hold on a different split. **[Open]**
- **Both models reach the mid-80s on this split,** suggesting that word and bigram counts contain predictive information for the labels in this dataset. However, the possible relationship between review source and label means this performance cannot be attributed solely to linguistic differences between fake and genuine reviews.
- **Accuracy on this dataset is not detection reliability.** A fraud-detection setting would involve unlabelled real-world data, adversarial writers and a very different class balance. None of that is tested here.

---

## Prediction workflow

After the chart is closed, the script starts a loop that asks for a review and prints a label. **[Code]** It uses the **Logistic Regression** model, applies the already-fitted vectoriser, and prints a hard label (`Fake` or `Genuine`). It does not print a probability. Typing `exit` stops the loop.

The following examples were included in an earlier version of this README. Their outputs have not been independently re-checked.

| Input | Output shown earlier |
|---|---|
| "This hotel was amazing and the staff were very friendly." | Genuine |
| "Best hotel ever! Absolutely perfect! Everyone must stay here!" | Fake |

**[Reported]** These outputs are carried over from an earlier version of this README and were not re-checked here. They are single examples, not a test, and a model trained on one set of hotel reviews should not be expected to behave reliably on reviews from other platforms or domains.

---

## Limitations and what is not established

1. **One split, one seed.** All numbers come from a single `random_state=42` split. There is no cross-validation and no estimate of variance.
2. **Possible duplicate texts.** Some review texts appear more than once in the file (**[Data]**; count not established). The split is random and does not group duplicates, so identical text could land in both training and test sets and inflate accuracy. Check with `data['text'].duplicated().sum()`.
3. **Label and source are tangled.** In the file, truthful reviews come from `TripAdvisor`/`Web` and deceptive reviews from `MTurk` (**[Data]**). If the deceptive reviews were written on request by crowd workers, which the `MTurk` source suggests but the repository does not state (**[Open]**), the classifiers may be picking up differences between *how the reviews were produced* as much as differences between fake and real reviews. The script does not test this.
4. **Narrow domain.** The reviews appear to cover roughly 20 hotels in one city. Generalisation to other hotels, cities, platforms, languages or review types is not tested.
5. **Vocabulary fitted before the split.** See [Preprocessing and features](#preprocessing-and-features).
6. **Unused metadata.** `hotel`, `polarity` and `source` are unused (see [Dataset](#dataset)), so there is no breakdown by polarity or hotel and no hotel-grouped split.
7. **Positive class choice.** Precision, recall and F1 treat *Fake* as positive (see [Evaluation method](#evaluation-method)); Genuine-class metrics appear only in the Logistic Regression classification report.
8. **Simple representation.** Bag-of-words with bigrams ignores longer-range structure, meaning and context.
9. **No saved results.** The script prints metrics and shows a chart but writes nothing to disk. The reported numbers are documented in the README, and the earlier screenshot references remain unverified (see [Results](#results)).
10. **Not tested in real-world use.** It has not been tested on live reviews and should not be used to judge real reviewers or businesses.

---

## How to reproduce

The dataset file is already in the repository root, and the script reads it by relative path, so run it from that directory.

```bash
# 1. Get the code (use your own repository URL)
git clone <your-repository-url>
cd <repository-folder>

# 2. (Optional) create an environment
python -m venv .venv
# macOS/Linux:  source .venv/bin/activate
# Windows:      .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python fake_review.py
```

What to expect, in order **[Code]**:

1. The column names, then the first few cleaned reviews.
2. `Final dataset size: ...` (an earlier version of this README reports 1,600; confirm yours).
3. Accuracy, precision, recall and F1 for Naive Bayes, then for Logistic Regression, then the Logistic Regression `classification_report`.
4. A matplotlib accuracy chart. **Close the chart window to continue**: the prompt does not start until `plt.show()` returns.
5. An interactive prompt: `Enter review (or type 'exit'):`.

The Python version used is not recorded in the repository (**[Open]**). Exact metric values may differ slightly from those above if you use a different scikit-learn version, since versions are not pinned.

---

## Repository structure

```text
.
├── fake_review.py          # full pipeline: load, clean, vectorise, train, evaluate, predict
├── deceptive-opinion.csv   # dataset (columns: deceptive, hotel, polarity, source, text)
├── requirements.txt        # pandas, matplotlib, scikit-learn (unpinned)
├── .gitignore              # standard Python ignore rules
└── README.md
```

---

## Technologies

| Library | Used for |
|---|---|
| pandas | loading and cleaning the CSV |
| scikit-learn | `CountVectorizer`, `train_test_split`, `MultinomialNB`, `LogisticRegression`, and the metric functions |
| matplotlib | the accuracy bar chart |

---

## Possible next steps

These are not implemented.

- Remove duplicate texts, then re-run the comparison.
- Use repeated or k-fold cross-validation and report mean and spread rather than one split.
- Fit the vectoriser on training data only, for example inside a scikit-learn `Pipeline`.
- Split by hotel (or by `source`) to test whether performance survives outside the training hotels, and report results separately for positive and negative reviews.
- Print and save confusion matrices and metrics to a file so results are reproducible without screenshots.
- Try TF-IDF features and other classifiers (linear SVM, random forest), then, if it is justified by the results, sequence models.

---

## Dataset attribution and licence

- **Dataset source and terms:** not stated in the repository. *[To be added once confirmed: dataset name, authors, citation and licence.]*
- **Project licence:** there is no licence file in this repository.

---

## Author

Meenakshi R, B.Tech Artificial Intelligence and Data Science.
