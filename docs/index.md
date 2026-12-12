# Short-Text Topic Modeling

Topic modeling for very short texts (tweets and similar posts), comparing a
graph-based method I proposed in my PhD against the two classic baselines,
LDA and LSA, on the same corpus and the same time windows.

## The problem

Classic topic models struggle with short text. A tweet has at most a few
dozen words, low lexical diversity, slang, hashtags, mentions and URLs.
Bag-of-words models such as LDA and LSA see very sparse documents and often
produce topics that are hard to interpret or simply wrong.

## The method in one paragraph

The proposed method is inspired by Markov chains, but implemented as a
**weighted word-transition network**: every word is a vertex, every
consecutive word pair in a post is a directed edge, and repeated transitions
accumulate weight. Community detection on this network (Walktrap by default)
groups words that repeatedly appear next to each other, and each detected
community is interpreted as a topic. Word order carries information that
bag-of-words models discard. See [Method](method.md) for details.

## Results at a glance

Controlled experiment from the thesis: 902,535 tweets collected from
19 accounts of 6 news outlets (2015–2019), evaluated on a sample of
100 tweets per news section across 5 sections.

| Method | Category identification |
|---|---:|
| Markov-inspired word network (proposed) | **0.97** |
| LSA | 0.70 |
| LDA | 0.30 |

!!! warning "Read the caveats"
    The evaluation was binary and done by the authors themselves, without
    independent annotators, so 0.97 is an upper bound, not a benchmark.
    See [Results](results.md) for the full picture.

## Where to go next

- [Method](method.md) — how the word network, preprocessing and the
  LDA/LSA baselines work.
- [Results](results.md) — numbers from the thesis, with honest caveats.
- [Usage](usage.md) — install, run the synthetic demo and the full pipeline.
- [API reference](api.md) — documentation generated from the code.

## Origin

Developed during my PhD in Computer Science at UNIFESP (2022),
*Complex networks across disciplines: community detection methods in
social and meteorological networks*. All programming in this repository
is mine. The method was applied to disinformation and fact-checking
agendas in Brazil and Latin America.

License: MIT.
