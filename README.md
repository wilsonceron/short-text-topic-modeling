# Short-Text Topic Modeling: Markov-Inspired Word Networks vs. LDA and LSA

Topic modeling for very short texts (tweets and similar posts), comparing a
graph-based method I proposed in my PhD against the two classic baselines,
LDA and LSA, on the same corpus and the same time windows.

## The problem

Classic topic models struggle with short text. A tweet has at most a few
dozen words, low lexical diversity, slang, hashtags, mentions and URLs.
Bag-of-words models such as LDA and LSA see very sparse documents and often
produce topics that are hard to interpret or simply wrong.

## The method

The proposed method is inspired by Markov chains, but implemented as a
**weighted word-transition network**:

1. Preprocess each post (multilingual pipeline: URLs, mentions, hashtags,
   emojis, accents and stopwords removed; see `src/pre_processor.py`).
2. Treat every word as a vertex. Every consecutive word pair in a post
   becomes a directed edge; repeated transitions accumulate weight.
3. Run community detection on the weighted network (Walktrap by default;
   the graph layer supports 11 algorithms, including Louvain and Leiden).
4. Interpret each detected community of words as a topic.

Word order carries information that bag-of-words models discard: words that
repeatedly appear next to each other in real posts tend to belong to the
same topic, even when each individual document is tiny.

For a fair comparison, LDA (Gensim) and LSA (TF-IDF + randomized SVD +
KMeans) were implemented with the same command-line interface, the same
preprocessing and the same time-window loop as the proposed method, so the
three methods always saw exactly the same data.

## Results

Controlled experiment from the thesis: 902,535 tweets collected from
19 accounts of 6 news outlets (2015–2019), evaluated on a sample of
100 tweets per news section across 5 sections.

| Method | Category identification |
|---|---:|
| Markov-inspired word network (proposed) | **0.97** |
| LSA | 0.70 |
| LDA | 0.30 |

Honest caveats, because they matter:

- The evaluation was **binary and done by the authors themselves**, without
  independent annotators. Treat 0.97 as an upper bound, not a benchmark.
- LDA performing at 0.30 says as much about LDA on very short text as it
  does about the proposed method.
- The method was later applied to fact-checking agendas in Brazil
  (5,115 tweets) and across six Latin American countries (100,916 tweets
  after cleaning), in Portuguese and Spanish.

## Repository structure

```
src/
  markov.py          CLI: builds word networks per time window, detects topics
  markovChain.py     Weighted word-transition network construction
  lda.py             LDA baseline (Gensim), same CLI and time windows
  lsa.py             LSA baseline (TF-IDF + SVD + KMeans + UMAP), same CLI
  pre_processor.py   Multilingual short-text preprocessing pipeline
  complexNetwork.py  Graph layer over igraph (metrics, 11 community algorithms)
examples/
  synthetic_example.py  Dependency-free demo of the core idea
  sample_posts.csv      Tiny synthetic input in the expected CSV format
```

## How to run

Quick demo, no dependencies beyond Python 3:

```bash
python3 examples/synthetic_example.py
```

Full research pipeline:

```bash
pip install -r requirements.txt
python3 -c "import nltk; nltk.download('stopwords'); nltk.download('rslp')"
cd src
python3 markov.py -i ../examples/sample_posts.csv -o demo -r 7 -a Walktrap
python3 lda.py    -i ../examples/sample_posts.csv -o demo -r 7 -t 4
python3 lsa.py    -i ../examples/sample_posts.csv -o demo -r 7 -t 4
```

Input CSV format: a header row, then `datetime,id,author,text` with
datetime as `YYYY-MM-DD HH:MM:SS`. The `-r` flag sets the time-window
interval in days. An optional `customstopwords.txt` next to the scripts
adds domain stopwords to the preprocessing step.

Note: the sample file is intentionally tiny and synthetic, just to show
the input format and the demo. The full pipeline was designed for corpora
with thousands of posts per time window; on six posts it will not produce
meaningful topics.

## Limitations

- Research code from a PhD, cleaned up for publication but not a product:
  no automated tests, limited error handling, outputs are files (CSV/GML)
  rather than an API.
- Community-detection hyperparameters (e.g. Walktrap steps) were chosen
  for the thesis corpora and are not tuned per dataset.
- The transition weights are raw counts, not normalized transition
  probabilities.
- Preprocessing rules include Portuguese/Spanish fact-checking vocabulary
  from the original studies; adapt them to your domain.
- Dependencies are heavy (igraph, gensim, umap-learn). The synthetic demo
  exists so the core idea can be inspected without installing them.

## Origin

Developed during my PhD in Computer Science at UNIFESP (2022),
*Complex networks across disciplines: community detection methods in
social and meteorological networks*. All programming in this repository
is mine. The method was applied to disinformation and fact-checking
agendas in Brazil and Latin America.

## License

MIT. See [LICENSE](LICENSE).
