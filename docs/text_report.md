# Text report (Part C)

Every number here is printed by `python -m src.text` on `data/raw/tickets.csv`.

## 1. Text cleaning

`clean_text(s)` (in this order): lowercase; remove web addresses, @mentions, order references (`order #ORD000123`) and #hashtags with regular expressions; remove punctuation and digits; split into words. `preprocess(s)` then removes scikit-learn's built-in English stop words and applies the **Porter stemmer** (NLTK). Stemming was chosen because it is fast, needs no extra downloads, and for routing it only matters that variants of a word (refund/refunded/refunds) fall together, not that the result is a dictionary word.

Check over all 900 tickets: tickets whose cleaned output still contains a web address, mention, hashtag, order reference, punctuation or digit = **0**.

| original                                                                                                          | clean_text                                                                                                      | preprocess                                                               |
|:------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------|
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                                               | got paneer instead of chicken wrong item delivered this is urgent                                               | got paneer instead chicken wrong item deliv urgent                       |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT                                                 | card was charged and the app says payment pending this is urgent                                                | card charg app say payment pend urgent                                   |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474                                   | incomplete order delivered the raita is absent                                                                  | incomplet order deliv raita absent                                       |
| MONEY GOT DEBITED FROM MY ACCOUNT BUT THE ORDER WAS NOT CONFIRMED, ALSO FOOD QUALITY WAS TERRIBLE, KINDLY RESOLVE | money got debited from my account but the order was not confirmed also food quality was terrible kindly resolve | money got debit account order confirm food qualiti terribl kindli resolv |
| cancelled my order last week and the money has not returned, please help https://help.example.com/t/5162          | cancelled my order last week and the money has not returned please help                                         | cancel order week money return help                                      |

Three words from this corpus where stemming and lemmatization differ:

| word      | Porter stem (used)   | lemma (WordNet)    |
|:----------|:---------------------|:-------------------|
| delivery  | deliveri             | delivery           |
| charged   | charg                | charge (as a verb) |
| cancelled | cancel               | cancel (as a verb) |

## 2. Bag of Words and TF-IDF

Vocabulary size (after preprocessing): **170** terms.

|              | shape      |   zero_cells_pct |
|:-------------|:-----------|-----------------:|
| Bag of Words | (900, 170) |            96.13 |
| TF-IDF       | (900, 170) |            96.13 |

Worked example: ticket index 0 (`T0545`), original text: "I was promised a refund but nothing has come back to my account, very disappointed!!!". Preprocessed tokens: `['promis', 'refund', 'come', 'account', 'disappoint']`.

- tf(refund) = count / total terms = 1 / 5 = 0.200000
- idf(refund) = ln(total documents / documents containing refund) = ln(900 / 129) = 1.942582
- tf-idf = 0.200000 x 1.942582 = **0.388516**
- `tfidf_manual(corpus, 0, 'refund')` returns **0.388516**

Five highest-scoring terms of that ticket under `tfidf_manual`:

|            |   tfidf_manual |
|:-----------|---------------:|
| come       |       0.716704 |
| promis     |       0.562682 |
| account    |       0.522548 |
| disappoint |       0.507943 |
| refund     |       0.388516 |

## 3. Class balance

| category              |   tickets |
|:----------------------|----------:|
| app_or_account        |       150 |
| food_quality          |       150 |
| late_delivery         |       150 |
| payment_failure       |       150 |
| refund_status         |       150 |
| wrong_or_missing_item |       150 |

The classes are perfectly balanced, so macro-F1 and accuracy tell a similar story here.

## 4. Classifier 1: TF-IDF + logistic regression

Split 80/20 (`random_state=42`, stratified on category): 720 train, 180 test (30 per class). The vectoriser is fitted inside the pipeline on the training tickets only.

|                       |   precision |   recall |     f1 |   support |
|:----------------------|------------:|---------:|-------:|----------:|
| app_or_account        |      0.9032 |   0.9333 | 0.9180 |   30.0000 |
| food_quality          |      1.0000 |   0.9333 | 0.9655 |   30.0000 |
| late_delivery         |      0.9355 |   0.9667 | 0.9508 |   30.0000 |
| payment_failure       |      0.9375 |   1.0000 | 0.9677 |   30.0000 |
| refund_status         |      1.0000 |   0.9000 | 0.9474 |   30.0000 |
| wrong_or_missing_item |      0.9355 |   0.9667 | 0.9508 |   30.0000 |

**Macro-F1 = 0.9500**

|                            |   pred app_or_account |   pred food_quality |   pred late_delivery |   pred payment_failure |   pred refund_status |   pred wrong_or_missing_item |
|:---------------------------|----------------------:|--------------------:|---------------------:|-----------------------:|---------------------:|-----------------------------:|
| true app_or_account        |                    28 |                   0 |                    1 |                      1 |                    0 |                            0 |
| true food_quality          |                     1 |                  28 |                    0 |                      0 |                    0 |                            1 |
| true late_delivery         |                     1 |                   0 |                   29 |                      0 |                    0 |                            0 |
| true payment_failure       |                     0 |                   0 |                    0 |                     30 |                    0 |                            0 |
| true refund_status         |                     1 |                   0 |                    0 |                      1 |                   27 |                            1 |
| true wrong_or_missing_item |                     0 |                   0 |                    1 |                      0 |                    0 |                           29 |

Saved to `models/ticket_tfidf_v1.pkl`.

## 5. Classifier 2: sentence embeddings + PyTorch network

Tickets are lightly cleaned (`clean_string`, no stemming) and encoded with `all-MiniLM-L6-v2`; the code asserts the embedding matrix has 384 columns (train (720, 384), test (180, 384)). Same split as classifier 1.

Network: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`, `nn.CrossEntropyLoss` on raw logits and integer class indices, **Adam optimiser, learning rate 0.001**, 150 full-batch epochs with the five-step loop (zero_grad, forward, loss, backward, step). Regularization: **dropout 0.3**, because with only 720 training tickets and 50k+ weights the network can memorise the training set; randomly dropping hidden units forces it to spread the signal across many units.

Loss every 10 epochs (test loss computed in `eval()` mode under `torch.no_grad()`, for monitoring only):

|   epoch |   train_loss |   test_loss |   train_accuracy |
|--------:|-------------:|------------:|-----------------:|
|      10 |       1.6915 |      1.6780 |           0.7708 |
|      20 |       1.5239 |      1.5045 |           0.8847 |
|      30 |       1.3012 |      1.2765 |           0.9042 |
|      40 |       1.0489 |      1.0140 |           0.9236 |
|      50 |       0.7924 |      0.7590 |           0.9292 |
|      60 |       0.5848 |      0.5494 |           0.9389 |
|      70 |       0.4274 |      0.3999 |           0.9403 |
|      80 |       0.3352 |      0.3016 |           0.9431 |
|      90 |       0.2650 |      0.2376 |           0.9542 |
|     100 |       0.2187 |      0.1951 |           0.9625 |
|     110 |       0.1934 |      0.1659 |           0.9625 |
|     120 |       0.1670 |      0.1447 |           0.9667 |
|     130 |       0.1462 |      0.1287 |           0.9694 |
|     140 |       0.1369 |      0.1167 |           0.9750 |
|     150 |       0.1265 |      0.1074 |           0.9778 |

Test set, evaluation mode, no gradient updates:

|                       |   precision |   recall |     f1 |   support |
|:----------------------|------------:|---------:|-------:|----------:|
| app_or_account        |      0.9375 |   1.0000 | 0.9677 |   30.0000 |
| food_quality          |      1.0000 |   0.9667 | 0.9831 |   30.0000 |
| late_delivery         |      1.0000 |   0.9333 | 0.9655 |   30.0000 |
| payment_failure       |      1.0000 |   1.0000 | 1.0000 |   30.0000 |
| refund_status         |      0.9333 |   0.9333 | 0.9333 |   30.0000 |
| wrong_or_missing_item |      0.9677 |   1.0000 | 0.9836 |   30.0000 |

**Macro-F1 = 0.9722**

|                            |   pred app_or_account |   pred food_quality |   pred late_delivery |   pred payment_failure |   pred refund_status |   pred wrong_or_missing_item |
|:---------------------------|----------------------:|--------------------:|---------------------:|-----------------------:|---------------------:|-----------------------------:|
| true app_or_account        |                    30 |                   0 |                    0 |                      0 |                    0 |                            0 |
| true food_quality          |                     0 |                  29 |                    0 |                      0 |                    1 |                            0 |
| true late_delivery         |                     1 |                   0 |                   28 |                      0 |                    1 |                            0 |
| true payment_failure       |                     0 |                   0 |                    0 |                     30 |                    0 |                            0 |
| true refund_status         |                     1 |                   0 |                    0 |                      0 |                   28 |                            1 |
| true wrong_or_missing_item |                     0 |                   0 |                    0 |                      0 |                    0 |                           30 |

Overfitting: training loss falls to 0.1265 while test loss ends at 0.1074 (lowest 0.1074 at epoch 150), and training accuracy reaches 0.9778 against a test macro-F1 of 0.9722. Test loss is still falling at the last epoch, so the network has not started to overfit; the gap between training and test loss is the normal generalisation gap kept small by dropout.

Saved to `models/ticket_mlp_v1.pt`.

## 6. Compare and analyse

|                       |   tfidf_logreg_f1 |   embedding_mlp_f1 |
|:----------------------|------------------:|-------------------:|
| app_or_account        |            0.9180 |             0.9677 |
| food_quality          |            0.9655 |             0.9831 |
| late_delivery         |            0.9508 |             0.9655 |
| payment_failure       |            0.9677 |             1.0000 |
| refund_status         |            0.9474 |             0.9333 |
| wrong_or_missing_item |            0.9508 |             0.9836 |
| macro-F1              |            0.9500 |             0.9722 |

Wrong test predictions (9 distinct tickets; the better classifier's errors first, then the other's, up to four):

| classifier    | ticket_text                                                                                                                                                  | true                  | predicted             | likely_cause                                                                                         |
|:--------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------|:----------------------|:-----------------------------------------------------------------------------------------------------|
| embedding_mlp | My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665                                  | late_delivery         | refund_status         | second, distracting complaint in the same ticket (the 'also ...' clause belongs to another category) |
| embedding_mlp | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status         | wrong_or_missing_item | second, distracting complaint in the same ticket (the 'also ...' clause belongs to another category) |
| embedding_mlp | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status         | app_or_account        | second, distracting complaint in the same ticket (the 'also ...' clause belongs to another category) |
| embedding_mlp | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality          | refund_status         | second, distracting complaint in the same ticket (the 'also ...' clause belongs to another category) |
| embedding_mlp | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery         | app_or_account        | second, distracting complaint in the same ticket (the 'also ...' clause belongs to another category) |
| tfidf_logreg  | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks                                    | refund_status         | payment_failure       | second, distracting complaint in the same ticket (the 'also ...' clause belongs to another category) |
| tfidf_logreg  | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice   | wrong_or_missing_item | late_delivery         | second, distracting complaint in the same ticket (the 'also ...' clause belongs to another category) |
| tfidf_logreg  | FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART                                                          | food_quality          | app_or_account        | second, distracting complaint in the same ticket (the 'also ...' clause belongs to another category) |
| tfidf_logreg  | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck                                        | app_or_account        | late_delivery         | second, distracting complaint in the same ticket (the 'also ...' clause belongs to another category) |

**Routing choice: `embedding_mlp`.** It has the higher test macro-F1 (0.9722 vs 0.9500), and because it works on meaning rather than exact word stems it copes better with paraphrases that share no keyword with the training tickets. Its main cost, loading the embedding model, is paid anyway because Parts D and E use the same model for retrieval and memory. `classify_ticket(text)` in `src/text.py` returns `(category, confidence)` with it, where confidence is the softmax probability of the predicted class.

`classify_ticket("my order has not arrived and it is late")` -> `('late_delivery', 0.9557925462722778)`
