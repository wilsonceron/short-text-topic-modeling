# Method

## Weighted word-transition network

The proposed method is inspired by Markov chains, but it is implemented as a
**weighted word-transition network**, not as normalized transition
probabilities:

1. **Preprocess** each post with the multilingual pipeline in
   `src/pre_processor.py` (below).
2. **Vertices are words.** Every token of the preprocessed corpus becomes a
   vertex of a directed igraph graph (`src/markovChain.py`).
3. **Edges are transitions.** Every consecutive word pair inside a post
   becomes a directed edge; identical pairs are aggregated with pandas
   `groupby`, and the raw repetition count becomes the edge weight.
4. **Communities are topics.** Community detection runs on the weighted
   network — Walktrap with 128 steps by default — and each detected
   community of words is interpreted as a topic. The graph layer
   (`src/complexNetwork.py`) also dispatches to other igraph algorithms
   used in the thesis experiments, including Louvain (`Multilevel`) and
   Leiden, and exports word clouds, edge lists, tweet lists and statistics
   for inspecting each community.

The intuition: in very short documents, co-occurrence inside one document is
almost empty, but word *order* is still informative. Words that repeatedly
appear next to each other across thousands of tiny posts tend to belong to
the same topic.

## Thread merging

Before building the network, consecutive posts are merged into one document
when they are at most 120 seconds apart (`find_thread` in each CLI). In the
original studies this reconstructed threads that authors split across
several tweets, giving the methods slightly longer documents to work with.
The same merging is applied for all three methods.

## Preprocessing

`pre_processor.py` normalizes each post into uppercase tokens:

- URLs, datetimes, numbers, accents and punctuation are removed;
- mentions, hashtags, emojis and reserved words are removed with
  `tweet-preprocessor`;
- known compound expressions are joined (for example `BOM_DIA`,
  `JORNAL_NACIONAL`) and domain vocabulary from the original
  Portuguese/Spanish fact-checking studies is normalized;
- Portuguese stopwords are removed when requested, plus any words in an
  optional `customstopwords.txt` next to the scripts;
- optional RSLP stemming is available, but the thesis pipeline runs with
  `stop_words=True` and `stem=None` — stemming was deliberately not used
  for Portuguese in the thesis;
- tokens of 30 or more characters are dropped, and posts left with at most
  one token are discarded by the CLIs.

!!! note
    The normalization rules include Portuguese/Spanish fact-checking
    vocabulary from the original studies. Adapt them to your domain before
    reusing the pipeline on a different corpus.

## The LDA and LSA baselines

For a fair comparison, both baselines share the **same command-line
interface, the same preprocessing, the same thread merging and the same
time-window loop** as the proposed method, so the three methods always saw
exactly the same data:

- **LDA** (`src/lda.py`, Gensim): builds a dictionary from the window's
  documents (terms appearing in more than half the documents are dropped),
  transforms the bag-of-words corpus with TF-IDF, and trains
  `LdaMulticore` with 2 passes and 4 workers. Topics are written as text
  files with their weighted words.
- **LSA** (`src/lsa.py`, scikit-learn): vectorizes with TF-IDF
  (max 10,000 features, 1–3 grams, terms in more than half the documents
  dropped), reduces the matrix with randomized SVD, writes the top 7 terms
  per component, and saves a KMeans/UMAP cluster plot.

Each CLI first runs over the whole period, then over consecutive windows of
`-r` days (7 by default), writing one dated output folder per window. That
window loop is what let the thesis follow how fact-checking agendas moved
over time.

## Limitations of the implementation

- Research code from a PhD, cleaned up for publication but not a product:
  no automated tests, limited error handling, outputs are files
  (CSV/GML/PNG/TXT) rather than an API.
- Community-detection hyperparameters (for example Walktrap steps) were
  chosen for the thesis corpora and are not tuned per dataset.
- Transition weights are raw counts, not normalized probabilities.
- Dependencies are heavy (igraph, gensim, umap-learn). The synthetic demo
  in `examples/` exists so the core idea can be inspected without
  installing them.
