# RAG report (Part D)

Every number here is printed by `python -m src.rag`.

## 1. Chunking

- Section chunker: **12 chunks** (P01, P02, P03, P04, P05, P06, P07, P08, P09, P10, P11, P12), each carrying its policy ID.
- Fixed-size chunker (200 characters): **15 chunks**.

Three fixed-size chunks that begin or end in the middle of a word or sentence:

1. `F001` (chars 200-400): "more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. ## P02 - Refund Timelines Approved refunds go back to the original paym"  
   Starts mid-word: False; ends mid-word: True.

2. `F002` (chars 400-600): "ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl"  
   Starts mid-word: True; ends mid-word: True.

3. `F003` (chars 600-800): "aced. ## P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery"  
   Starts mid-word: True; ends mid-word: False.

What this does to meaning: the cut ignores words and sentences, so a chunk can hold half a word ('paym'), a number without the rule it belongs to, or the end of one policy glued to the start of the next (F001 mixes P01's credit rule with P02's heading). Its embedding is then a blend of two topics, and an answer built from it could quote a fragment such as 'the credit is 100 INR' without the condition '60 minutes or more'.

## 2. Embeddings and cosine similarity

Section matrix shape (12, 384), fixed-size matrix shape (15, 384); the code asserts 384 columns.

`cosine_sim` (dot product / product of magnitudes) was compared with `sklearn.metrics.pairwise.cosine_similarity` on **25 random vector pairs**: largest absolute difference **3.331e-16** (asserted < 1e-6).

## 3. Store and retrieve

Chunks are persisted as JSON lines in `data/processed/policy_chunks_section.jsonl` and `data/processed/policy_chunks_fixed.jsonl`; every line holds `chunk_id`, the original `text`, its character span and its 384-number `vector`. `retrieve(query, k=3)` embeds the query with the same model, scores every chunk with `cosine_sim` and returns the top k chunk IDs, texts and scores in descending score order. No vector-database library is used.

## 4. Evaluation on the 12 in-scope questions

|   # | question                                                              | correct   | section_top1   |   section_hit1 |   section_hit3 | fixed_top1   |   fixed_hit1 |   fixed_hit3 | keyword_top1   |   keyword_hit1 |   keyword_hit3 |
|----:|:----------------------------------------------------------------------|:----------|:---------------|---------------:|---------------:|:-------------|-------------:|-------------:|:---------------|---------------:|---------------:|
|   1 | My food reached after an hour, do I get anything for the wait?        | P01       | P04            |              0 |              1 | F004         |            0 |            1 | P04            |              0 |              1 |
|   2 | How long until the money is back in my bank account after cancelling? | P02       | P02            |              1 |              1 | F002         |            1 |            1 | P05            |              0 |              0 |
|   3 | They forgot to include my raita                                       | P03       | P03            |              1 |              1 | F003         |            1 |            1 | P01            |              0 |              1 |
|   4 | The biryani was stone cold and soggy when it arrived                  | P04       | P04            |              1 |              1 | F004         |            1 |            1 | P04            |              1 |              1 |
|   5 | Amount debited from my UPI but the order did not go through           | P05       | P05            |              1 |              1 | F005         |            1 |            1 | P02            |              0 |              1 |
|   6 | Can I pay by cash for a 3000 rupee order?                             | P06       | P06            |              1 |              1 | F007         |            1 |            1 | P01            |              0 |              0 |
|   7 | I changed my mind right after placing the order, any charge?          | P07       | P07            |              1 |              1 | F008         |            1 |            1 | P07            |              1 |              1 |
|   8 | Can I use two coupons together?                                       | P08       | P08            |              1 |              1 | F009         |            1 |            1 | P01            |              0 |              0 |
|   9 | I got a new SIM and need to update my registered number               | P09       | P09            |              1 |              1 | F010         |            1 |            1 | P09            |              1 |              1 |
|  10 | The app freezes whenever I open the cart                              | P10       | P10            |              1 |              1 | F012         |            1 |            1 | P10            |              1 |              1 |
|  11 | Do Gold members pay delivery fee on small orders?                     | P11       | P11            |              1 |              1 | F007         |            0 |            0 | P11            |              1 |              1 |
|  12 | Nobody solved my issue for three days, who do I talk to?              | P12       | P03            |              0 |              0 | F014         |            1 |            1 | P02            |              0 |              0 |

| method                            | hit@1         | hit@3         |
|:----------------------------------|:--------------|:--------------|
| semantic, section chunks          | 10/12 (83.3%) | 11/12 (91.7%) |
| semantic, fixed-size chunks       | 10/12 (83.3%) | 11/12 (91.7%) |
| keyword baseline (section chunks) | 5/12 (41.7%)  | 8/12 (66.7%)  |

A fixed-size chunk counts as correct if its character span overlaps the correct policy section.

Questions where the keyword baseline fails (top-1) and semantic retrieval succeeds, with the vocabulary gap:

- Q2 (P02): the customer says 'money back in my bank' and 'cancelling'; the policy says 'refunds', 'UPI', 'card'.
- Q3 (P03): 'forgot to include my raita' shares no word with 'missing or incorrect item'.
- Q5 (P05): 'amount debited ... did not go through' vs 'money is deducted ... not confirmed'; 'UPI' pulls the keyword baseline to the refund-timeline policy.
- Q6 (P06): 'pay by cash ... 3000 rupee' vs 'Cash on Delivery ... 2000 INR': only 'cash' overlaps and it ties with 'order' in P01.
- Q8 (P08): 'two coupons together' vs 'one promo code ... not combinable'.

Questions where semantic retrieval (section chunks) fails at top-1, with a likely reason:

- Q1 (P01, retrieved P04): the question is about food arriving late, but 'food ... after an hour' is semantically closest to P04's 'food ... within 1 hour of delivery'; lateness is never named as 'late' or 'ETA'.
- Q12 (P12, retrieved P03): the question needs 'three days' to be read as more than '48 hours' and 'who do I talk to' as escalation; the embedding instead matches P03's care-handling wording.

## 5. Prompt and mock LLM

`build_prompt(query, chunks, history)` (in `src/llm.py`) returns one string with the labelled sections **Goal, Context, Constraint, Format, Example** (plus History and Question). The static part is saved in `prompts/system_prompt.md`. Each context chunk is prefixed with its source tag (`[P05]` or `[MEMORY]`). `mock_llm(prompt)` is a deterministic function: it parses the Context section and builds the answer only from the first chunk (its sentences that share most words with the question, under 80 words), ending with the chunk's tag in square brackets; it returns exactly `No policy found for this question.` when the Context is marked `INSUFFICIENT CONTEXT`. It never calls a network service. Example prompt for Q6:

```text
## Goal
You are the Swiggy Care Copilot. Answer the customer's care question using the care policy handbook, so the customer gets the exact policy that applies without anything invented.

## Context
[P06] Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.
[P08] Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.
[P05] If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.

## Constraint
- Answer only from the Context section below. Do not use outside knowledge.
- Cite the source tag of the chunk you used in square brackets, for example [P01] or [MEMORY].
- If the Context does not contain the answer, or is marked INSUFFICIENT CONTEXT, reply exactly: No policy found for this question.
- Keep the answer under 80 words.

## Format
<one to three plain sentences taken from the first Context chunk> [<source tag>]

## Example
Question: My order came 45 minutes late, do I get anything?
Context:
[P01] When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit.
Answer: When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. [P01]

Question: What is the best phone to buy?
Context:
INSUFFICIENT CONTEXT
Answer: No policy found for this question.

## History
(none)

## Question
Can I pay by cash for a 3000 rupee order?
```

## 6. Hallucination check

| question                                                              | expected     | top1_chunk   |   top1_score | sufficient   | cited   | correct   | answer                                                                                                                                                                                                                                        |
|:----------------------------------------------------------------------|:-------------|:-------------|-------------:|:-------------|:--------|:----------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| My food reached after an hour, do I get anything for the wait?        | P01          | P04          |       0.4460 | True         | P04     | False     | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]       |
| How long until the money is back in my bank account after cancelling? | P02          | P02          |       0.5340 | True         | P02     | True      | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]                                                                 |
| They forgot to include my raita                                       | P03          | P03          |       0.3080 | True         | P03     | True      | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                      |
| The biryani was stone cold and soggy when it arrived                  | P04          | P04          |       0.2763 | True         | P04     | True      | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]       |
| Amount debited from my UPI but the order did not go through           | P05          | P05          |       0.5190 | True         | P05     | True      | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]            |
| Can I pay by cash for a 3000 rupee order?                             | P06          | P06          |       0.5507 | True         | P06     | True      | Cash on Delivery is available only for orders up to 2000 INR. Customers with repeated refused deliveries may lose the cash option. [P06]                                                                                                      |
| I changed my mind right after placing the order, any charge?          | P07          | P07          |       0.4088 | True         | P07     | True      | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07]                                                    |
| Can I use two coupons together?                                       | P08          | P08          |       0.4246 | True         | P08     | True      | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08]                                                                                                                        |
| I got a new SIM and need to update my registered number               | P09          | P09          |       0.4905 | True         | P09     | True      | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |
| The app freezes whenever I open the cart                              | P10          | P10          |       0.5306 | True         | P10     | True      | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                 |
| Do Gold members pay delivery fee on small orders?                     | P11          | P11          |       0.6623 | True         | P11     | True      | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                            |
| Nobody solved my issue for three days, who do I talk to?              | P12          | P03          |       0.3322 | True         | P03     | False     | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                      |
| What is the capital of Australia?                                     | out of scope | P11          |       0.0207 | False        | -       | True      | No policy found for this question.                                                                                                                                                                                                            |
| Recommend a good laptop under 60000 rupees                            | out of scope | P10          |       0.1381 | False        | -       | True      | No policy found for this question.                                                                                                                                                                                                            |
| How do I invest in mutual funds?                                      | out of scope | P02          |       0.0462 | False        | -       | True      | No policy found for this question.                                                                                                                                                                                                            |

**MIN_SCORE = 0.2.** Evidence: the out-of-scope top-1 scores are at most 0.1381, the in-scope top-1 scores are at least 0.2763; 0.2 sits in the gap between them with a margin on both sides.

- In-scope questions answered with the correct policy ID: **10 of 12**.
- Out-of-scope questions correctly refused with exactly `No policy found for this question.`: **3 of 3**.
- In-scope questions wrongly refused by MIN_SCORE: **0**. (The wrong answers above come from retrieval picking the wrong policy, not from the threshold.)

## 7. RAG versus fine-tuning

A care handbook changes often: the 30-minute and 60-minute delay limits, the 50 and 100 INR credits or the 2000 INR cash limit can be edited by the business at any time.
With retrieval, a policy change is live as soon as `policies.md` is re-chunked and re-embedded, which takes seconds and no labelled data.
A fine-tuned or retrained model would bake the old numbers into its weights and keep quoting them until it is retrained, which needs new training examples and evaluation every time.
Retrieval also lets every answer cite the exact policy ID it used, so a human can check it, and lets the system refuse when nothing relevant is retrieved instead of inventing an answer.
Retrieval is not the right tool for every task, though. **Predicting refund risk (Part B)** is better done by a trained model: the answer is a probability learned from thousands of past orders (delay, rating, items), a pattern that no handbook paragraph contains, so there is nothing to retrieve.
The same holds for routing tickets (Part C), where labelled examples teach the classifier the categories.
