# Intent Detection on the SNIPS Dataset
# Traditional Models, Embeddings and a Slot-Gated BiLSTM

**Report:** [Intent Detection Final Report.pdf](<Intent Detection Final Report.pdf>) &nbsp;·&nbsp; **Notebook:** [intent-prediction.ipynb](intent-prediction.ipynb)

Group 6: Zeynep Ege Kasabalı, Selman Yılmaz, Ahmet Doğaç Altın

---

## Task and Data

Intent detection maps a user utterance to what the user wants: *"play me the soundtrack ready"* → `PlayMusic`. The project reproduces the **Slot-Gated Model for Joint Slot Filling and Intent Prediction** (Goo et al., NAACL 2018) and compares it with traditional machine learning models. Every model was written from scratch, without the original papers' code.

The **SNIPS** dataset has seven intents and 72 slot labels (e.g. `B-artist`, `I-location_name`). It was re-split 70 / 15 / 15:

| **Split**  | **Sentences** |
|------------|---------------|
| train      | 10,138        |
| validation | 2,172         |
| test       | 2,174         |

<img width="560" alt="Intent distribution" src="figures/intent_distribution.png" />

The intents are balanced, so no resampling or class weighting was needed for the main models.

---

## Preprocessing and Features

### Text Cleaning
- Lower-casing, removal of special characters and extra whitespace.
- Lemmatization, so that every model sees the same normalized text.

### Representations
1. **FastText embeddings** (`wiki-news-300d-1M.vec`, 300 dimensions): chosen for a good balance of size and quality on limited hardware; subword information gives vectors for out-of-vocabulary words.
2. **TF-IDF** with up to 5,000 n-gram features.
3. **TF-IDF + FastText**, compressed to 500 dimensions with **Truncated SVD**, because the combined vector was too wide for the linear and boosted models.

---

## Model Development

| **Model** | **Input** | **Tuning** |
|-----------|-----------|------------|
| Naive Bayes (baseline) | bag of words | none |
| Logistic Regression | TF-IDF + FastText → SVD 500 | Bayesian search |
| Slot-Gated BiLSTM | trainable 300-d embedding | early stopping on validation |
| LSTM | FastText-initialised embedding | units, learning rate, batch size |
| XGBoost | TF-IDF + FastText → SVD 500 | Bayesian search |
| Decision Tree / Random Forest / Gradient Boosting | TF-IDF | GridSearchCV (5-fold) |
| Voting Classifier | the three tree models | soft voting |

### Slot-Gated BiLSTM
- Tokens are mapped to integer ids, slot labels are aligned with the tokens, sequences are padded and a mask hides the padding.
- Separate dense heads for intent and slots (ReLU, batch normalization, dropout 0.3, softmax).
- **Multi-task loss:** intent 70 %, slots 30 %, since intent prediction is the main goal. Adam optimizer.

---

## Results

| **Model** | **Intent accuracy** | **Weighted F1** | **Notes** |
|-----------|---------------------|-----------------|-----------|
| Naive Bayes | 0.9779 | 0.98 | slot accuracy 0.6350 |
| **Logistic Regression + FastText** | **0.9798** | **0.98** | best single model |
| Slot-Gated BiLSTM | 0.9692 | 0.97 | slot accuracy 0.7897 |
| LSTM + FastText | 0.9719 | 0.97 | |
| XGBoost | 0.8689 | 0.87 | the combined features hurt it |
| Decision Tree | | 0.9562 | 5-fold CV mean F1 0.9484 |
| Random Forest | | 0.9364 | |
| Gradient Boosting | | 0.96 | slowest of the tree models |
| Voting Classifier | 0.96 | 0.9656 | best tree-based model |

### Logistic Regression with FastText

<img width="425" alt="Logistic Regression confusion matrix" src="figures/logreg_confusion.png" />

With a test accuracy of 97.98 %, Logistic Regression on TF-IDF + FastText features was the strongest intent classifier. Almost all of its errors sit in one cell: `SearchScreeningEvent` sentences predicted as `SearchCreativeWork`, two intents that share words like *movie* and *film*.

<img width="425" alt="Logistic Regression ROC curves" src="figures/logreg_roc.png" />

Both the micro- and macro-average ROC curves reach an AUC of 0.999.

### Slot-Gated BiLSTM

<img width="425" alt="Slot-Gated BiLSTM confusion matrix" src="figures/bilstm_confusion.png" />

The BiLSTM reaches 96.9 % intent accuracy, the same level as the 0.97 F1 reported by Goo et al. (2018), and makes the same `SearchScreeningEvent` / `SearchCreativeWork` confusion. Its strength is the second task: **79 % token-level slot accuracy**, against 63.5 % for Naive Bayes. More training time and tuning would likely push both tasks higher.

### LSTM and XGBoost

<img width="662" alt="LSTM loss and accuracy curves" src="figures/lstm_curves.png" />

The LSTM with FastText embeddings converges within a few epochs and reaches 97.2 % test accuracy; reading the words in order is enough to separate the intents.

<img width="560" alt="XGBoost learning curve" src="figures/xgboost_logloss.png" />

XGBoost stayed at 86.9 %. The concatenated TF-IDF and FastText features were redundant, SVD lost part of the signal, and training was the most expensive of all models.

### Tree Models and the Voting Classifier

<img width="463" alt="F1 comparison of the tree models" src="figures/tree_models_f1.png" />

On TF-IDF features the Decision Tree (0.956) beat the Random Forest (0.936); Gradient Boosting was close to the top but the slowest to train. A **Voting Classifier** over the three reached a weighted F1 of **0.9656**, the best of the tree-based models.

<img width="380" alt="Voting Classifier confusion matrix" src="figures/voting_confusion.png" />

The notebook also tries SMOTE, Word2Vec features and reduced feature sets for the tree models; none of them beat the plain TF-IDF ensemble.

---

## Discussion

- With about 13,000 sentences and well-separated intents, simple models on good features are already near the ceiling: Logistic Regression is the most accurate and the cheapest.
- Sequence models (BiLSTM, LSTM) match it on intents and add what the others cannot do: the BiLSTM also fills slots.
- The hardest pair is `SearchCreativeWork` vs `SearchScreeningEvent` for every model.
- A transformer such as BERT is the natural next step, but it was beyond the project's compute budget.

All details, the appendix figures and the literature comparison are in the [final report](<Intent Detection Final Report.pdf>).

---

## Reproduction

**If you want to run the code in your own environment:**

1. Download [intent-prediction.ipynb](intent-prediction.ipynb) and data files from the repository.

2. Download [wiki-news-300d-1M.vec.zip](https://fasttext.cc/docs/en/english-vectors.html), extract it, and ensure the `.vec` file is available in your working directory.

3. **Environment**: Use Python 3.8 or higher. Running the notebook on Colab is recommended.

4. **Execution**: Open the notebook and execute the cells sequentially.

*Note*: Detailed results and approaches are thoroughly explained in the [report](<Intent Detection Final Report.pdf>).

## References

- Goo, C.-W., Gao, G., Hsu, Y.-K., Huo, C.-L., Chen, T.-C., Hsu, K.-W., & Chen, Y.-N. (2018). *Slot-Gated Modeling for Joint Slot Filling and Intent Prediction.* NAACL-HLT 2018, 753–757.
- [MiuLab/SlotGated-SLU](https://github.com/MiuLab/SlotGated-SLU)
