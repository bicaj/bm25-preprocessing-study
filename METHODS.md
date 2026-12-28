# How to replicate results

[Home](README.md)

## Question answered by each file

| Question | File and rows |
|---|---|
| Is full preprocessing beneficial for BM25 on the primary task? | [contrasts.csv](results/contrasts.csv). Select rows with `dataset`=longmemeval_m, `unit`=turn, `metric`=lme_ndcg10, `left`=full and `right`=space. Read off `delta` and the 95% CI, `low` to `high`. |
| Is it more beneficial with the longer histories? | Same file, select rows with `dataset`=paired_history_gain, `unit`=turn, `metric`=lme_ndcg10, `left`=m and `right`=s. This gives the gain for M minus the gain for S, on matched questions, but with possibly different sets of distractors, of varying lengths. |
| What is the interaction between stemming and removal of stop words? | [factorial.csv](results/factorial.csv). Read off value for interaction, i.e. `full - stem - stop + words`. |
| Would preprocessing change the best performing method, scoring all candidates? | [means.csv](results/means.csv) and [contrasts.csv](results/contrasts.csv), locomo/turn and gorilla/api, ndcg10 |
| Would using a different set of candidates benefit a particular neural method? | [reranking_summary.csv](results/reranking_summary.csv). Select model and `metric`=hit1_after. Read off `delta`, comparing `left`=full with `right`=space. |
| Would a particular neural method improve on the original BM25 ranking? | [reranking_vs_bm25.csv](results/reranking_vs_bm25.csv). Select model and `candidates`. Read off `delta` for `left`=after minus `right`=before. |
| Does one conversation account for the gain on LoCoMo? | [influence.csv](results/influence.csv). Compare gain within each conversation with gain excluding it. Also [by_conversation.csv](results/by_conversation.csv) and [by_category.csv](results/by_category.csv). |
| Do current results agree with previous runs? | Various. [prior_check.csv](results/prior_check.csv) compares runs of BM25 on LoCoMo and LongMemEval S and M, made at an early and a later date. [gorilla_check.csv](results/gorilla_check.csv) checks agreement with selected APIs. [longbench_check.csv](results/longbench_check.csv) checks agreement of chunks and top 10 hits, scoring on characters. |

## Other columns

Rows of [query_scores.csv](results/query_scores.csv) are uniquely identified by the combination of `dataset`, `unit` and `qid`. All 3 fields should be treated as character strings.

Rows of files under [runs/](results/runs/) also require specification of `method`. Fields containing JSON should each be read as a single character string, and then parsed. `documents` gives the total number of candidates available to be scored, and `targets` the number known to be relevant. `top10` lists the document IDs in order of decreasing score. `gold` lists each relevant document ID and its grade of relevance.

A blank entry in the wide format means that no run was made for the particular combination of factors. A zero means zero score. Sufficient information is recorded to compute the main retrieval measures reported here. To compute further rankings, access to the source texts is required.

| Dataset and unit | No. questions | Details of construction of relevance labels and of document IDs |
|---|---:|---|
| longmemeval_s and longmemeval_m, turn and session | 419 each | From each of the 2 releases of 500 questions, exclude 30 with `_abs` in ID and a further 51 with no relevant user turn, leaving 419. Index only user turns. User turn ID is session ID plus 1-based index of position in original transcript. To form document for session level retrieval, concatenate all user turns with a single space between each, and use session ID. A session is relevant if any constituent user turn is relevant. For non-relevant documents, replace `answer` by `noans` in ID. If resulting ID duplicates an existing distractor ID, append `~` and 0-based index of candidate in the candidate list. |
| locomo/turn and locomo_text/turn | 1,533 each | Use question as query, score against all turns in relevant conversation. For locomo/turn include name of speaker and the text of that turn in quotes; for locomo_text/turn include message only. Exclude category 5. Identify relevant turns from list of Evidence IDs, e.g. D1:3, and exclude question if none, or if any ID not found in conversation. Form `qid` as conversation ID plus 0-based index of question in original numbering, e.g. conv-26-000. |
| locomo/session | 1,536 | Within each session concatenate all messages labelled with the speakers’ names, separated by new lines. Convert each Evidence ID to a session ID, e.g. D1:3 to D1. Exclude question if no IDs remain or any session ID is missing. This gives 3 additional questions. |
| gorilla/api | 186 | Use description of requirement in Torch Hub request. Convert each of 94 dictionaries describing an API to a single string, and score against each in turn, in order listed. Identify target as the one with `api_call` matching `api_call` in the oracle record. Assign each API an ID, e.g. `api-000`. Use this also to identify group for resampling. Other APIs may also meet the requirement. |
| longbench/chunk | 200 | Use summary as query, score against chunks forming English passage. Chunk according to rules in the released retrieval code, aiming at about 200 words per chunk, but allowing longer. Relevant if overlap with answer paragraph in the source text is at least half the length of the shorter of the two, ignoring white space. Assign IDs `chunk-000`, `chunk-001` ... in order. |
| longbench/paragraph | 200 | As above but score against each of 30 paragraphs comprising passage, and identify single relevant paragraph from information supplied. This tests effect of chunking. |
| scifact/document | 300 | Concatenate title and body, separated by 1 space, and trim leading and trailing white space. Score against all 5,183 documents. Identify relevant documents from BEIR test judgments. |
| nfcorpus/document | 323 | As above, scoring against 3,633 documents. Retain relevance grades 1 and 2. |

## Lexical methods

Apply the same transformation(s) to query and each document in the corpus. Score using BM25Okapi from rank_bm25 version 0.2.2, with parameters k1=1.5, b=0.75, epsilon=0.25. Leave documents in fixed order. [lexical.py](src/lexical.py) returns documents in order of decreasing score, i.e. np.argsort(scores)[::-1]. It then re-ranks any ties according to original order, and computes `stable_ndcg10` and `stable_lme_ndcg10`.

| Transformation | |
|---|---|
| space | Split at each occurrence of a space character. Include empty strings. |
| lower_space | As above, converting all characters to lower case. |
| lower_ws | Convert to lower case and split at each run of 1 or more white space characters. Exclude empty strings. (Step 2 of [bm25_fix_test.py](original/bm25_fix_test.py)). |
| words | Convert to lower case and extract all runs of 1 or more characters matching `\w`, i.e. Unicode alphanumeric characters and `_`. |
| stop | As words, excluding any of 33 specified common English words. |
| stem | As words, applying English Snowball stemmer. |
| full | As words, excluding stop words and applying stemmer. |
| chars | (LongBench only) Treat each character of string as an individual token. |

## Neural methods

For locomo/turn and gorilla/api, score each query against all available documents. Batch by number of tokens, and encode any identical strings only once per call. Break ties by original order. Present identical strings to each method. No special prompt or other instruction.

| Method | |
|---|---|
| mini | all-MiniLM-L6-v2. Truncate to max 256 tokens. Mean of outputs corresponding to non-padding tokens, normalize to unit length, dot product with similarly processed query. |
| contriever | facebook/contriever. As above, but truncate to 512 tokens and omit normalization. |
| stella | stella_en_1.5B_v5. Quantized ONNX. Truncate to 512 tokens. Normalize 1024-dim output labelled `sentence_embedding`, dot product. |

## Re-ranking

For each of the 419 LongMemEval-M questions, the two BM25 variants (`space` and `full`) supply separate lists of their top three turns. [rerank.py](src/rerank.py) pools the question texts and candidate texts and removes exact duplicates. The study run used 2,314 distinct strings. Each model encodes each string once, then ranks the two lists of three separately. No relevant turn is added to either list on the basis of its label.

To reproduce the count, run the commands below from the project directory with the base dependencies installed. The first downloads or verifies the cleaned M histories. The second prints the count without loading models or changing the results. The saved rankings contain IDs, so the source text is required to count distinct strings.

```bash
python src/fetch.py longmemeval_m
python src/rerank.py --count-only
```

The files in [rerank/](results/rerank/) list all three document IDs `before` and `after` reranking, the scores in input order and the indicators `hit1_before` and `hit1_after`. Each list has one `any3` value because reranking changes only the order of the same three candidates.

Columns of [query_scores.csv](results/query_scores.csv) with suffix `_any3` indicate presence of 1 or more relevant documents in top 3. Those with suffix `_top3_MODEL_hit1` indicate relevance of top hit by that model. These apply only to LongMemEval M, turn level.

## Statistics

Both nDCG measures use the first 10 ranked documents. Ranks start at 1.

- nDCG@10: sum of products of grade of relevance and 1/log2(r+1), for r=1 to 10, divided by maximum possible at rank 10 for the same relevance grades. Grades for unjudged documents assumed zero. Questions with no relevant documents excluded.
- lme_ndcg10: as above, but use 1 for r=1, and 1/log2(r) for r=2 to 10.
- hit1: 1 if 1st ranked document relevant, else 0.
- any5: 1 if 1 or more relevant documents in top 5.
- all5: 1 if all relevant documents in top 5.
- delta: difference, `full - space`, for individual questions. In the comparison tables, mean of the individual differences `left - right`.
- wins, ties, losses: numbers of questions with positive, zero and negative differences respectively. Differences at most 1e-12 in absolute value counted as zero.

### Confidence intervals

Form pairs of observations, one for each method being compared, for each question. Sample 10,000 times with replacement, using random number generator initialized with seed 0. For LoCoMo sample 10 conversations; for Gorilla 78 APIs; otherwise sample question IDs. Include all questions relating to each sampled conversation or API, i.e. some questions will appear more than once. Compute mean difference over all questions in the sample, and determine 2.5 and 97.5 percentiles. Only 10 conversations available to sample from for LoCoMo. No allowance made for number of comparisons being made.

### Comparison with earlier runs

- One fewer question with 1 or more relevant documents in top 5, using `full`, on LoCoMo turns, compared with [results_locomo.json](original/results_locomo.json). Maximum absolute difference in mean lme_ndcg10 for the 4 methods is less than 0.00024. No indication which questions differ.
- All means checked against [results_longmemeval_s.json](original/results_longmemeval_s.json) and [results_longmemeval_m.json](original/results_longmemeval_m.json) agree with the earlier summaries to better than 1e-12. Table 9 of the LongMemEval paper uses earlier histories.

## Programs

1. To compute various retrieval statistics: [eval_utils.py](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455/src/retrieval/eval_utils.py); to perform BM25 retrieval: [run_retrieval.py](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455/src/retrieval/run_retrieval.py). The latter splits query and documents at each space. Table 9 relates to an earlier set of histories than used here, see [repository](https://github.com/xiaowu0162/LongMemEval). Full-history Contriever scores against cleaned histories taken from earlier project run. No details retained of rankings for individual questions, so the reported paired confidence interval cannot be recomputed from the archive.
2. To perform retrieval: [get_llm_responses_retriever.py](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/gorilla/eval/get_llm_responses_retriever.py); BM25: [bm25.py](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/gorilla/eval/retrievers/bm25.py). Determine rank of API specified in the oracle record. Check whether 1st hit agrees with recorded choice. Other APIs may satisfy request.
3. BM25: [generate_BM25.py](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/retrieval/BM25/generate_BM25.py); to split passage: [splitter.py](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/retrieval/splitter.py). [check_sources.py](src/check_sources.py) checks texts of chunks and top 10 hits on characters. The overlap rule for judging chunk relevance is specific to this study.

The [decision rule](original/PASS_RULE.md) requires at least eight qualifying papers for a prevalence claim. The [screening list](original/PAPERS.md) does not establish that count. There is no independent record of when the rule was written. Comparisons beyond the stated tests are exploratory.
