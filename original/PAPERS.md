# Papers

**Repository screening, 21 December 2026**

The search covered roughly 120 repositories that appeared to accompany research papers. Most appeared to use a different tokenizer or had no identifiable BM25 implementation. The screening did not yield a complete count by tokenization method.

The candidate implementations below appear to split queries, documents or both on spaces or runs of whitespace. A matching code path alone does not establish which tokenizer produced a published score. Line numbers refer to the versions examined during screening. The list does not establish the eight qualifying papers required by the [decision rule](PASS_RULE.md).

## Possible uses of space splitting

| Paper | Lines of code | Comments |
|---|---|---|
| LongMemEval | 107-110 of `src/retrieval/run_retrieval.py` | First paper selected for testing. Splits queries and documents at each space. |
| MemoryAgentBench | 876-885 of `agent.py` | Presumably uses LangChain BM25Retriever. Check version and default tokenizer. |
| SeCom | 201 of `secom/secom.py` | As above. Can also use BM25 for retrieval, so tokenization may affect both sides of comparison. |
| LaMP | 42-45 of `LaMP/rank_profiles.py` | Compares with Contriever. Check tokenization for profile ranking separately from scoring of generated answers. |
| LongLaMP | 91-94 of `longLaMP/prompts/prompts.py` | Check whether tokenization matches LaMP for both queries and profiles. |
| Gorilla | 136 of `gorilla/eval/get_llm_responses_retriever.py` | Searches descriptions of available APIs. Check whether it applies the same tokenization to description of desired action. See [results/gorilla_check.csv](../results/gorilla_check.csv). |

## Others to investigate

| Paper | What to check |
|---|---|
| LongLLMLingua | 1862-1865 of `prompt_compressor.py`. Determine method used to pre-process queries and documents for BM25 runs reported in paper. |
| From BM25 to Corrective RAG | Paper lists white space splitting for BM25. Locate relevant code and confirm. Effect of altering this unknown. |

## Other methods

- Various search engines and associated text processing: BRIGHT, ReasonIR, SWE-bench, BrowseComp-Plus, GAM, one method under CodeRAG-Bench.
- Various other pre-processing: MultiHop-RAG, ToolRet, CRAG.

## Locating further examples

Two patterns help locate candidate implementations.

- `BM25Retriever.from_documents` with no argument specifying `preprocess_func`. Determine default for version used.
- `BM25Okapi` together with `split(" ")` or `split()`. Look back through program for other pre-processing.
