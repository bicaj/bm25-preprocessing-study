#let ink=rgb("#142f41")
#let teal=rgb("#00756c")
#let muted=rgb("#455e6c")
#let light=rgb("#eaf3f2")
#let gray=rgb("#f1f5f6")
#let stroke=rgb("#c7d5d9")
#let sans="IBM Plex Sans"
#let serif="Libertinus Serif"
#let tag(s)=text(font:sans,weight:"bold",size:8.35pt,tracking:.65pt,fill:teal,s)
#set document(title:"When, and to what extent, does tokenization affect the ranking of various methods of retrieving documents to answer a query?",author:"Gjon Bicaj",keywords:("BM25","retrieval","LoCoMo","LongMemEval"))
#set page(paper:"us-letter",margin:(top:56pt,bottom:54pt,x:54pt),
 header: context [
  #set text(font:sans,size:8.4pt,fill:muted)
  #text(weight:"bold",fill:ink)[INFORMATION RETRIEVAL] #h(7pt) / #h(7pt) Replication study #h(1fr) #text(fill:teal,weight:"bold")[BM25 AND TOKENIZATION]
  #v(-3pt)#line(length:100%,stroke:.55pt+stroke)
 ],
 footer: context [
   #line(length:100%,stroke:.55pt+stroke)#v(2pt)
   #set text(font:sans,size:8.25pt,fill:muted)
   Gjon Bicaj #h(7pt) / #h(7pt) Draft paper #h(1fr) 24 December 2026 #h(9pt) #text(weight:"bold",fill:ink)[#counter(page).display("01") / 0#counter(page).final().at(0)]
 ])
#set text(font:serif, size:11.1pt, fill:ink,lang:"en")
#set par(leading:.51em,spacing:.66em,justify:true)
#show raw: set text(font:"DejaVu Sans Mono",size:.84em,fill:ink)
#show link: set text(fill:teal)
#let title(s)=block(above:0pt,below:10pt)[
  #set par(leading:4pt,justify:false)
  #text(font:sans,weight:"bold",size:21pt,tracking:-.32pt,fill:ink,s)
]
#let section(s)=block(above:10pt,below:6pt)[#text(font:sans,size:13pt,weight:"bold",fill:ink,s)]
#let cap(s)=block(above:4pt,below:9pt)[#set par(leading:3.5pt,justify:false);#text(font:sans,size:9pt,fill:muted,s)]
#let note(s)=block(width:100%,fill:light,inset:(x:11pt,y:8pt),above:9pt,below:8pt)[#set par(leading:4.2pt,justify:false);#text(font:sans,size:10pt,fill:ink,s)]
#let chart(file)=block(width:100%,above:8pt,below:4pt)[#image("../figures/"+file+".svg",width:100%)]
#let data(cols,aligns,..cells)=block(width:100%,above:7pt,below:4pt)[
  #set text(font:sans,size:9.25pt)
  #set par(leading:3.5pt,justify:false)
  #table(columns:cols,align:aligns,inset:(x:6pt,y:4pt),stroke:none,
   fill:(_,y)=>if y==0 {ink} else if calc.odd(y) {gray} else {white},
   ..cells.pos().enumerate().map(((i,v))=>if i < cols.len(){text(weight:"bold",fill:white,v)}else{v}),
   table.hline(stroke:.6pt+stroke))
]
#let num(s)=text(font:sans,weight:"bold",fill:teal,s)
#let cite(s)=text(font:sans,fill:muted,size:8.2pt,box(baseline:0pt)[\[#s\]])
#let metric=[nDCG\@10]
#block(above:0pt,below:10pt)[
 #set par(justify:false,leading:5.2pt)
 #text(font:sans,size:23pt,weight:"bold",tracking:-.42pt)[When, and to what extent, does tokenization affect the ranking of various methods of retrieving documents to answer a query?]
]
#text(font:sans,size:11pt,weight:"bold")[Gjon Bicaj] #h(8pt) #text(font:sans,size:9.8pt,fill:muted)[Independent study of lexical and dense retrievers]
#v(3pt)
#section[Abstract]
The relative performance of retrieval methods can depend on how queries and documents are tokenized. Each comparison held the BM25 scoring rule and its parameters fixed and applied the same preprocessing to queries and documents. With full preprocessing, 80.0% of the 419 eligible queries from the cleaned LongMemEval-M histories had at least one relevant user turn in the top 5, compared with 57.3% when splitting on spaces alone. On the 1,533 eligible LoCoMo turn-level queries, standard nDCG\@10 for BM25 increased from 0.268 to 0.423, exceeding the 0.370 for MiniLM and approaching the 0.455 for Stella. On Gorilla API requests, the difference between fully preprocessed BM25 and Stella was inconclusive. Extracting individual words gave the largest single improvement on LongMemEval-M. The estimated effect of removing common words was small and uncertain.
#section[Why this may be important]
One query in LongMemEval-M asks how long a daily commute takes. There is a space after 'commute' in the query. In one relevant message there is a comma. So, tokenizing on spaces alone would fail to match 'commute,' with 'commute'. For query 118b2229 from the M set of histories, tokenizing by splitting lower-case text on spaces failed to place the relevant message in the top 10. Extracting individual words placed it first. This comparison does not isolate the effect of the comma alone.
#chart("corpus_effects")
#cap[*Figure 1.* Change in standard nDCG\@10 from splitting on literal spaces to full preprocessing. Paired 95% confidence intervals are based on 10,000 bootstrap samples. The same 419 questions make up the S and M sets. The LongBench result compares word-based retrieval methods on chunks. See p. 5 for the character-based comparison.]
#section[Scope]
McKee #cite("8") discusses several reasons why an FTS5 implementation of BM25 might outperform the BM25 result reported by Wu et al. #cite("1"). One is tokenization. This study varies how the text is processed while holding the scoring function and its parameters fixed. It examines three public retrieval implementations and three additional collections with queries and relevance judgments. The outcome is the rank of relevant documents. Whether a system can extract a correct answer from those documents is a separate question.

#pagebreak()
#title[1 / Details of methods used]
All BM25 calculations used BM25Okapi from the `rank_bm25` package, version 0.2.2, and the usual values of k1 = 1.5, b = 0.75, epsilon = 0.25. For any one set of comparisons, identical sets of queries, documents and qrels were used, in the same order. Each variant of BM25 applied the same set of operations to both queries and documents. The primary comparison used individual user turns from LongMemEval-M. Other comparisons used whole sessions, intermediate stages of preprocessing and various dense retrievers. Differences throughout were calculated before rounding.
#data((103pt,50pt,84pt,1fr),(left,right,left,left),
 [Collection],[Queries],[Document],[Unit for evaluation and sampling],
 [LongMemEval-M],[419],[User turn],[One history per query. Pair each query with S.],
 [LongMemEval-S],[419],[User turn],[Same queries as M, with shorter histories.],
 [LoCoMo],[1,533],[Dialogue turn],[Resample the ten whole dialogues.],
 [Gorilla],[186],[API description],[94 Torch Hub APIs. Resample 78 target APIs.],
 [LongBench],[200],[Text chunk],[One search per English passage summary.],
 [SciFact],[300],[Whole document],[5,183 documents. Resample queries.],
 [NFCorpus],[323],[Whole document],[3,633 documents. Resample queries.])
#cap[*Table 1.* Main retrieval conditions. Only LongMemEval-M and LongMemEval-S share the same queries.]
#section[Preparation of documents to be searched]
There are 500 queries in each cleaned LongMemEval file #cite("1"). 30 are abstentions, and a further 51 do not have any user turn marked as relevant. This leaves 419 queries, the same for S and M, with identical query IDs and texts, and the same relevant user messages. Only user turns were indexed. For session retrieval, all user turns in a session were concatenated. Repeated distractors were retained and distinguished by a unique suffix in the saved rankings.

Each turn in LoCoMo #cite("2") consists of name and utterance. Adversarial questions and 7 further queries with missing or invalid turn references were omitted. In a second series of runs names and formatting of utterances were omitted. Concatenating all turns comprising one session allowed 3 additional references to be resolved, increasing the number of queries to 1,536.
#section[Two methods of discounting by rank]
Both methods sum the products of relevance and rank weight for positions 1 to 10, then divide by the maximum possible sum for that query at the same cutoff. Relevant documents received a score of 1, except for NFCorpus, where the positive grades were 1 and 2. Irrelevant and unjudged documents received zero. For position r, the factor used for standard nDCG\@10 is 1/log2(r+1). That used by Wu et al. #cite("1") is 1 if r = 1, otherwise 1/log2 r, i.e. positions 1 and 2 are weighted equally.

Hit\@1 is 1 if the top-ranked document is relevant, otherwise 0. Any\@5 is 1 if any of the top 5 documents is relevant, otherwise 0. All\@5 is 1 if all relevant documents are in the top 5 and 0 otherwise. It is always 0 when there are more than 5 relevant documents.
#section[95% confidence intervals]
The analysis pairs results for the same queries and draws 10,000 bootstrap samples with replacement, using seed 0. For LoCoMo, each sample contains 10 draws from the 10 dialogues. For Gorilla, each contains 78 draws from the 78 target APIs. Each draw includes all queries associated with that dialogue or API. For other collections, each sample has as many draws as there are query IDs. The 2.5th and 97.5th percentiles of the sample mean differences give approximate 95% confidence limits. The intervals have no adjustment for multiple comparisons.

#pagebreak()
#title[2 / Contributions of individual operations to improved performance]
The decision rule related to comparing the order of various retrievers when applied to individual turns from LongMemEval-M. Accordingly most results in this section relate to this collection, and use the discounting factors applied by Wu et al. #cite("1").
#data((1fr,88pt,80pt,88pt,125pt),(left,right,right,right,right),
 [Queries],[Space only],[Full],[Difference],[95% limits],
 [419],[0.435],[0.627],[+0.193],[+0.166 to +0.221])
219 queries benefited from full transformation, 163 were unaffected, and 37 deteriorated.
#section[Effect of each operation in turn]
The baseline split text on literal spaces, preserving case and empty tokens. The next three variants lowercased the text and then split it on literal spaces, split it on runs of whitespace, or extracted sequences of letters, digits and underscores using the Unicode pattern `\w+`. Thus "don't" would yield "don" and "t", and "`under_score`" would remain unaltered. English Snowball stemming and removal of certain common words could then each be applied, or not, independently.
#chart("ablation")
#cap[*Figure 2.* Each point gives the change from the preceding method. The final point compares full preprocessing with stemming alone. When both removal of common words and stemming are applied, the former is done first. The size of each step depends on the order of comparison.]
#section[Stemming accounts for most of the additional improvement]
#data((1fr,78pt,75pt,96pt),(left,right,right,right),
 [After word extraction],[No stemming],[Stemming],[Stem effect],
 [Keep all words],[0.5852],[0.6255],[+0.0403],
 [Omit common words],[0.5882],[0.6274],[+0.0392],
 [Effect of omitting common words],[+0.0030],[+0.0019],[−0.0011])
#cap[*Table 2.* Mean benchmark nDCG\@10 for 419 queries. The bottom-right cell is the interaction between stemming and omitting common words. Its 95% CI is −0.0117 to +0.0095.]
As noted above, splitting on spaces only gave a mean nDCG\@10 of 0.435. Lowercasing and splitting on runs of whitespace gave 0.4586. Extracting individual words raised this to 0.5852, i.e. an improvement of 0.127, or 66% of the total improvement of 0.193. Stemming added a further 0.040. With stemming applied, omitting the list of 33 common words increased the mean by 0.0019 (95% CI −0.0084 to +0.0120). Omitting 'no' and 'not', for example, can remove useful distinctions.
#section[Comparison of shorter and longer histories]
Full preprocessing increased mean benchmark nDCG\@10 by 0.164 on S and 0.193 on M. Pairing the same queries across histories gave a difference in gains of 0.029 (95% CI 0.006 to 0.051). Histories differ in other respects besides length. On M, 99 queries went from no relevant turn in the top 5 to at least one, and 4 changed in the opposite direction. The percentage with all relevant turns in the top 5 increased from 35.6 to 55.4.

#pagebreak()
#let vals=json("values.json")
#let value(d,m)=vals.means.at(d+"_"+m)
#let rr(m)=vals.rerank.at(m)
#title[3 / Comparison with dense retrievers]
In each case all available documents were scored. For LoCoMo each dialogue was treated as a separate set of documents. For Gorilla, the 94 descriptions of APIs available under Torch Hub were scored against each query. So 5 methods each produced a ranked list of documents for each query. Results below, and in Fig. 3, use standard nDCG\@10.
#data((1fr,72pt,54pt,62pt,70pt,72pt),(left,right,right,right,right,right),
 [Collection],[Space only],[Full],[MiniLM],[Contriever],[Stella 1.5B],
 [LoCoMo],value("locomo","space"),value("locomo","full"),value("locomo","mini"),value("locomo","contriever"),value("locomo","stella"),
 [Gorilla],value("gorilla","space"),value("gorilla","full"),value("gorilla","mini"),value("gorilla","contriever"),value("gorilla","stella"))
#cap[*Table 3.* MiniLM, Contriever and Stella all ran locally. Stella is quantized ONNX version of English 1.5B v5.]
#chart("dense_comparisons")
#cap[*Figure 3.* Difference: BM25 minus each dense retriever. Square = split on spaces only, circle = fully transformed. Lines are 95% CI. Where these span zero, order of methods is indeterminate.]
#section[One clear reversal of order, several close results]
With split on spaces only, BM25 trailed MiniLM by 0.102 on LoCoMo. With full transformation it led by 0.053 (0.024 to 0.082). It led Contriever by 0.004 (−0.013 to +0.019), i.e. order indeterminate. Stella continued to lead, by 0.031 (0.002 to 0.057), the lower limit being close to zero. On Gorilla, with split on spaces only, BM25 trailed Contriever by 0.005, again indeterminate. With full transformation it led by 0.102 (0.036 to 0.170). The difference from Stella was −0.007 (−0.067 to +0.051).

MiniLM and Contriever #cite("9") used mean token embeddings excluding padding. MiniLM normalized the means and Contriever did not. Stella produced 1,024-dimensional embeddings, which were normalized. All three used dot products. Token limits were 256, 512 and 512 respectively. No special prompt was prefixed to queries. Any or all of quantization, truncation and prompting may alter these comparisons.
#section[Original results]
Wu et al. #cite("1"), Table 9, quote 0.372 for BM25, 0.495 for Contriever, using unexpanded keys. An earlier run of programs described here, on cleaned-up M histories, gave 0.435 and 0.543 respectively, i.e. difference 0.109, compared with 0.123. With full transformation, BM25 achieved 0.627, i.e. exceeded Contriever by 0.084 (archived 95% CI 0.054 to 0.115). Only BM25 was recalculated over all histories in M, so individual scores for Contriever are not available to recalculate this interval.

#pagebreak()
#title[4 / Check runs]
#section[Effect of selecting different sets of documents for second-stage ranking]
For each of the 419 queries in M, the top 3 documents were selected, both with split on spaces only, and fully transformed. Each of the 3 dense retrievers then ranked these 3 documents. The percentage with 1 or more relevant in the top 3 increased from 51.6 to 72.6. Obviously no more than this percentage can have the top document relevant.
#data((1fr,83pt,83pt,69pt,102pt),(left,right,right,right,right),
 [Final ranker],[Space Hit\@1],[Full Hit\@1],[Gain (pp)],[95% limits (pp)],
 [BM25 alone],[36.0%],[52.7%],[+16.7],[\[+12.2, +21.5\]],
 [MiniLM],..rr("mini"),
 [Contriever],..rr("contriever"),
 [Stella 1.5B],..rr("stella"))
#cap[*Table 4.* pp = percentage points. A gain does not, of itself, indicate superiority of dense retriever over BM25.]
With full transformation, Stella selected a relevant document as top for 204 queries, compared with 163 with split on spaces only. BM25, fully transformed, selected a relevant top document for 221. Reranking the same lists with Stella reduced the count from 221 to 204, a change of −4.1 pp (95% CI −8.4 to +0.2). So Stella benefited from the better selection of top 3 documents. It is not clear whether it is beneficial to add it as a second stage reranker.
#section[Checks against original results]
*LongMemEval.* BM25 scores agree to numerical precision with those archived for previous runs on S and M, including session-based. For S, BM25, fully transformed, exceeded Contriever by 0.027 on individual turns, but trailed by 0.025 on sessions. For M the corresponding figures are +0.084 and +0.041, all with benchmark discounting.

*Gorilla.* Space-split run agreed with 177 out of 186 top ranked descriptions in results supplied with #cite("3"). In all 9 disagreements, the description selected in the supplied results shared the maximum BM25 score. Supplied results placed the 'correct' API top for 14 queries, space-split for 16, fully transformed for 33. Another API may well answer the query.

*LongBench.* Programs supplied with #cite("4") pass the query and each chunk of text to BM25, which treats them as strings of individual characters. All 200 character-based top-10 lists matched a separate run using the released splitter, which targets about 200 words per chunk. A chunk was deemed relevant if its overlap with the answer paragraph in the source text covered at least half the shorter of the two, measured in non-whitespace characters. Using standard nDCG\@10, this gave 0.316 scoring character by character, 0.986 split on spaces, 0.994 fully transformed. Scoring whole paragraphs gave 1.000 with either method of splitting. So most of the gain relates to splitting into words rather than characters.
#section[Other checks]
Omitting names and formatting of utterances from LoCoMo still gave an increase of 0.144. Omitting any one dialogue from the 10 used for main results left increases of 0.151 to 0.161.

Moving from splitting on spaces to full preprocessing increased standard nDCG\@10 for SciFact #cite("5") from 0.516 to 0.686, and for NFCorpus #cite("6") from 0.214 to 0.326. Titles were indexed with body of document, and BEIR qrels used #cite("7"). No assumptions are made as to methods of splitting text in #cite("5") and #cite("6").

#pagebreak()
#title[5 / Conclusions]
At least the method of identifying 'words' in queries and documents should be stated when comparing dense retrievers with BM25, and results quoted for simple splitting on spaces. Most of the improvement on the principal task resulted from identifying individual words, with further benefit from stemming. There was much weaker evidence of benefit from removing common words. Clearly if these operations affect the order of merit of the methods being compared, this should be stated.
#section[Limitations]
All queries and documents are in English. Only 10 dialogues were used to calculate results for LoCoMo, so the bootstrap intervals may be imprecise and generalization to other dialogues is uncertain. Results relate only to the collections available. Some relevant documents may not be marked as such. There is no indication how prevalent poor BM25 'baselines' may be in other publications.
#section[Decision rule]
The decision rule required the LongMemEval-M turn-level gap between Contriever and space-split BM25 to be within 0.05 of the published gap of 0.123. A reversal required the entire 95% CI for fully preprocessed BM25 minus Contriever to be positive. The archived comparison met both conditions. For LoCoMo, the rule separately required a positive BM25 gain with a 95% interval wholly above zero. The rule also set a minimum of 8 qualifying papers for a prevalence claim. That threshold was not established. There is no independent record of when the rule was formulated. Comparisons beyond these tests are exploratory.
#section[Reproducibility]
The `original/` directory contains the initial program, decision rules and results. The archive contains top-10 document IDs and relevance labels for 57,966 rankings, plus 2,514 records of reranking 3 documents. Breaking BM25 ties in original document order changes the primary LongMemEval-M gain by less than 0.0001. Across the four comparable LoCoMo turn-level variants, the largest absolute difference between current and earlier mean benchmark nDCG\@10 scores is below 0.00024. With full preprocessing, the rerun had one fewer query with a top-5 hit than the earlier run. The earlier summary lacks the individual results needed to trace the discrepancy.
#section[References]
#let ref(n,url,entry)=block(above:5.5pt,below:5.5pt)[
 #set par(leading:3.1pt,justify:false)
 #set text(size:10.5pt)
 #grid(columns:(21pt,1fr),[#text(font:sans,weight:"bold",size:8.6pt,fill:teal)[\[#n\]]],[#link(url,entry)])
]
#ref(1,"https://arxiv.org/pdf/2410.10813#page=27")[D. Wu et al. (2025). LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory. ICLR, Table 9. Programs to perform retrieval as at 9e0b455. Cleaned-up histories issued Sep 2025.]
#ref(2,"https://aclanthology.org/2024.acl-long.747/")[A. Maharana et al. (2024). Evaluating Very Long-Term Conversational Memory of LLM Agents. ACL, 13851-13870.]
#ref(3,"https://proceedings.neurips.cc/paper_files/paper/2024/hash/e4c61f578ff07830f5c37378dd3ecb0d-Abstract-Conference.html")[S. G. Patil et al. (2024). Gorilla: Large Language Model Connected with Massive APIs. NeurIPS. Data on APIs, and program to perform retrieval, as at 6ea5797.]
#ref(4,"https://aclanthology.org/2024.acl-long.172/")[Y. Bai et al. (2024). LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding. ACL. Programs to perform retrieval as at 2e00731.]
#ref(5,"https://aclanthology.org/2020.emnlp-main.609/")[D. Wadden et al. (2020). Fact or Fiction: Verifying Scientific Claims. EMNLP.]
#ref(6,"https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/")[V. Boteva et al. (2016). A Full-Text Learning to Rank Dataset for Medical Information Retrieval. ECIR.]
#ref(7,"https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html")[N. Thakur et al. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS Datasets and Benchmarks.]
#ref(8,"https://arxiv.org/abs/2604.02431")[M. McKee (2026). SelRoute: Query-Type-Aware Routing for Long-Term Conversational Memory Retrieval. arXiv:2604.02431, section 6.3.]
#ref(9,"https://arxiv.org/abs/2112.09118")[G. Izacard et al. (2022). Unsupervised Dense Information Retrieval with Contrastive Learning. TMLR.]
#cap[*Model details.* #link("https://huggingface.co/facebook/contriever")[Contriever]; #link("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2")[all-MiniLM-L6-v2]; #link("https://huggingface.co/NovaSearch/stella_en_1.5B_v5")[Stella English 1.5B v5]. Input files and checksums listed in manifest. Weights downloaded separately.]
#note[*Use of Claude.* I used Claude as a tutor to explain concepts and answer questions. It also helped me recall Python syntax when needed, reviewed my code, and gave feedback on the project as a whole.]
