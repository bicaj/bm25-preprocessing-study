# Under what circumstances does text preprocessing affect which retriever performs best?

[Six-page draft paper](BM25_Retrieval_Study.pdf) · [Scores for each question](results/query_scores.csv) · [Point estimates and confidence intervals for paired differences](results/contrasts.csv) · [Details of methods](METHODS.md)

**It depends on the comparator.** Preprocessing the input text to BM25 increased standard nDCG@10 on LoCoMo turns from 0.268 to 0.423. This was sufficient to overtake MiniLM. BM25 scored slightly higher than Contriever, but the confidence interval includes zero. Stella retained a small lead over BM25.

| Comparator | Space-split BM25 minus comparator | Fully preprocessed BM25 minus comparator | 95% CI for fully preprocessed BM25 minus comparator |
|---|---:|---:|---:|
| MiniLM | −0.102 | +0.053 | +0.024 to +0.082 |
| Contriever | −0.151 | +0.004 | −0.013 to +0.019 |
| Stella English 1.5B v5, quantized ONNX | −0.186 | −0.031 | −0.057 to −0.002 |

Each of the three comparators scored all candidate turns in the corresponding conversation for each of the 1,533 questions. The paired 95% confidence intervals (CIs) come from resampling whole conversations. Only ten conversations were available. The intervals are exploratory and have no adjustment for multiple comparisons.

![Paired 95% confidence intervals for both versions of BM25 relative to each neural retriever on LoCoMo and Gorilla](figures/dense_comparisons.png)

## Changes to BM25

With space splitting only, **240 out of 419 questions** in LongMemEval-M had at least one relevant document among the top five returned by BM25. This increased to **335 out of 419** using all preprocessing steps. Using LongMemEval's own rank discount, mean nDCG@10 increased from 0.435 to 0.627, a gain of 0.193 (95% CI 0.166 to 0.221). Differences throughout are calculated before rounding.

After lowercasing and splitting on whitespace, extracting individual words raised the score from 0.4586 to 0.5852. This accounted for 0.127 of the overall improvement. Stemming added a further 0.040. Comparing the full procedure with stemming alone gave an additional 0.002 for stop-word removal (95% CI −0.008 to +0.012). When both steps were used, stop words were removed **before** stemming.

![Effect of individual preprocessing steps on LongMemEval-M](figures/ablation.png)

## Replication

- **LongMemEval.** Both sizes of cleaned history were used. The BM25 reruns matched this project's [earlier S](original/results_longmemeval_s.json) and [M](original/results_longmemeval_m.json) summaries to numerical precision. [Table 9 of Wu et al.](https://arxiv.org/pdf/2410.10813#page=27) reports 0.372 for BM25 and 0.495 for Contriever with unexpanded round keys. On cleaned M histories the earlier project run gave 0.435 and 0.543, respectively. Fully preprocessed BM25 scored 0.627. The archived difference relative to Contriever was +0.084 (95% CI +0.054 to +0.115). The archive lacks the individual full-history Contriever rankings needed to recompute that interval.
- **Gorilla.** On the Torch Hub split, space-split BM25 identified the same top document as the released run for 177 of 186 questions. In all nine disagreements the released choice tied for the maximum score. The released run placed the annotated API first for 14 questions. The space-split rerun did so for 16 and fully preprocessed BM25 for 33.
- **LongBench.** On the English passage task, the authors' retrieval code passes strings to BM25, which scores them character by character. All 200 top-ten lists of chunks agreed with a separate calculation using the released splitter. Standard nDCG@10 was 0.316 with characters, 0.986 with space splitting and 0.994 with full preprocessing. For this comparison, a chunk was relevant if it overlapped the answer paragraph by at least half the length of the shorter text, counting non-whitespace characters.

These comparisons concern document retrieval. No downstream tasks were performed. LoCoMo, SciFact and NFCorpus provide further comparisons of BM25 with and without full preprocessing. The study makes no estimate of the prevalence of inadequate BM25 baselines in the published literature.

As a further check on LongMemEval-M, each neural retriever reranked the top three documents returned by each of the two BM25 variants. All three placed a relevant document first more often when given candidates from fully preprocessed BM25. Stella did so for 204 questions, up from 163. Fully preprocessed BM25 alone placed a relevant document first for 221 questions, compared with 151 for space-split BM25. See the separate comparisons of [which candidates were supplied](results/reranking_summary.csv) and [what reranking added](results/reranking_vs_bm25.csv).

The [reranking instructions](METHODS.md#re-ranking) include a way to count unique input texts without downloading any models.

## Check key results without downloading the datasets

Extract the ZIP, open the `bm25-study` directory and run the following commands with Python 3.12. After installing the dependencies you can work offline. These commands update the derived tables, figures and paper in the extracted copy.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python src/analyze.py
python src/export.py
python src/figures.py
python paper/build.py
```

In Windows PowerShell, replace the activation command with `.\.venv\Scripts\Activate.ps1`. If you have many processors, setting `OPENBLAS_NUM_THREADS=1` may speed up some calculations.

You should find 92 sets of means, 988 paired differences with CIs, 7,487 rows giving results for individual questions under different conditions, and 57,966 lists of the top ten documents. The 2,514 records of three-document rerankings are stored separately. Some questions occur in more than one condition.

The analysis checks that the methods use matching questions and relevance labels, recalculates both nDCG scores and the other retrieval metrics, and checks the order of documents after reranking. Two additional columns in the BM25 runs record nDCG when ties are broken in the original document order.

## Run one set of calculations

The first two commands download only the four Gorilla files and run the lexical comparison, writing the new results to `scratch/runs`.

```bash
python src/fetch.py gorilla
python src/lexical.py --sets gorilla/api --workers 1 --output scratch/runs
python src/audit.py
```

Compare `scratch/runs/gorilla_api_bm25.csv` with [the equivalent file supplied](results/runs/gorilla_api_bm25.csv). The final command checks the **packaged** results against the earlier project summaries and the released list of Gorilla API choices. Because many scores tie, small differences in how NumPy orders them can affect the result.

## Replicate the calculations starting from the original data

Extract another copy of the ZIP, enter its `bm25-study` directory and activate the environment with the dependencies installed above. These commands overwrite many files in `results`. The [input manifest](inputs.json) gives filenames, download locations, sizes and checksums. The total is about 5.36 GB, excluding the virtual environment, caches and output. Files already present at the correct location with a matching size and checksum are reused.

```bash
python src/fetch.py data
python src/lexical.py --workers 3
python src/check_sources.py --histories
```

To check the LongBench chunks against the original splitter, create a `scratch` directory if needed, download [splitter.py](https://raw.githubusercontent.com/THUDM/LongBench/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/retrieval/splitter.py) to `scratch/splitter.py` and run `python src/check_sources.py --splitter scratch/splitter.py`. The program verifies the file's checksum before loading it.

The following commands reproduce the neural retrieval and reranking calculations using the Linux CPU build of PyTorch and ONNX Runtime.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dense.txt
python src/fetch.py models
python src/fetch.py --verify-only all
python src/dense.py --model mini --threads 2
python src/dense.py --model contriever --threads 2
python src/dense.py --model stella --threads 4
python src/rerank.py --model mini contriever --threads 2 --cache .checkpoints
python src/rerank.py --model stella --threads 3 --cache .checkpoints
python src/analyze.py
python src/export.py
python src/audit.py
python src/figures.py
python paper/build.py
python -m unittest discover -s tests
```

The dense search program writes a checkpoint after each collection of documents. Add `--resume` to the same `dense.py` command to continue an interrupted run. The reranking program reuses saved batches when given the same `--cache` directory. Use fresh output and cache directories after changing inputs or settings. Near ties can cause small differences across processors or batch sizes. The regression tests use the values obtained for this release.

The following optional command runs Stella over all candidate turns for every LongMemEval-M question. It takes considerably longer. The paper reports only Stella's three-candidate reranking experiment on this dataset.

```bash
python src/dense.py --model stella --sets longmemeval_m/turn --output scratch/full_history
```

## Contents of directories

- [METHODS.md](METHODS.md) describes the methods, program versions, filenames and fields.
- [results/](results/) contains the individual question results, summaries and cross-checks. [figures/](figures/) contains each of the three figures in PDF, SVG and PNG formats.
- [paper/](paper/) contains the Typst source and `build.py`. The figures and neural comparison tables use values from the analysis files. Review the text and remaining table entries if the data change.
- [original/](original/) contains my research question, initial program and decision rules, along with the literature notes and earlier results.
- [src/](src/) and [tests/](tests/) contain the analysis programs and tests.

## Use of Claude

I used Claude as a tutor to explain concepts and answer questions. It also helped me recall Python syntax when needed, reviewed my code, and gave feedback on the project as a whole. GPT was used to format the report in Typst.

## Sources and licenses

Input data and neural network weights are available from the sources listed in the manifest. See the individual licence agreements for their terms. The IBM Plex Sans fonts used in the paper are included under the [OFL licence](paper/fonts/OFL.txt).
