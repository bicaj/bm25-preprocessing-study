# Rule to determine whether to publish

**21 December 2026**

The thresholds below were intended to be fixed before reviewing any LoCoMo or LongMemEval results. No independent timestamp confirms when they were written.

**space.** Split query and each document at every occurrence of a space. Do not alter case or remove punctuation. As per example in [rank_bm25](https://github.com/dorianbrown/rank_bm25#usage).

**full.** Convert all characters to lower case. Extract sequences of 1 or more characters matching `\w`, i.e. Unicode alphanumeric characters and `_`. Remove specified list of 33 common English stop words. Apply English Snowball stemmer. Use the same BM25Okapi parameters as for `space`. The initial program uses the library defaults on both benchmarks.

**Primary measure.** nDCG@10 using discounts as per LongMemEval, i.e. ndcg@10 in [bm25_fix_test.py](bm25_fix_test.py) and lme_ndcg10 in later programs. Also report results at session level, but base decision on turn level results.

## A. LoCoMo

Count `full` as better than `space` if the lower limit of the 95% confidence interval for `full - space` is greater than zero.

## B. LongMemEval M

Does pre-processing alter relative performance of BM25 and Contriever?

1. Check consistency with published results. Table 9 gives ndcg@10 for BM25 and Contriever, no additional keys, as 0.372 and 0.495 respectively, difference 0.123. Subtract ndcg@10 for space from that for Contriever. This difference must be within 0.05 of 0.123. Report both sets of figures. If outside this range, stop and investigate. Histories used here are those cleaned and released September 2025.
2. Flip. Lower 95% CL for difference, full minus Contriever, greater than 0.
3. Tie. 95% CI includes 0.
4. Fail to flip. Upper 95% CL less than 0.

Report 2, 3 or 4 as appropriate.

## C. Number of papers implementing BM25 with space-splitting, and comparing with at least one other method

Count once only per paper. Require code implementing BM25 and applying space-splitting, and data and comparison method, to be publicly available.

- With 15 or more qualifying papers, publish a full-length paper.
- With 8 to 14, publish a shorter workshop paper.
- With fewer than 8, omit any claim about how common this practice is.

Also count and report number implementing BM25 with other pre-processing. [PAPERS.md](PAPERS.md) lists likely candidates.
