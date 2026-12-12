# Results

## Controlled experiment

The comparison comes from the thesis: **902,535 tweets** collected from
19 accounts of 6 news outlets (2015–2019), evaluated on a sample of
100 tweets per news section across 5 sections. All three methods received
the same preprocessed corpus and the same time windows.

| Method | Category identification |
|---|---:|
| Markov-inspired word network (proposed) | **0.97** |
| LSA | 0.70 |
| LDA | 0.30 |

## Honest caveats

!!! warning "Upper bound, not a benchmark"
    The evaluation was **binary and done by the authors themselves**,
    without independent annotators. Treat 0.97 as an upper bound obtained
    under favorable conditions, not as a reproducible benchmark number.

- LDA at 0.30 says as much about LDA on very short text — sparse
  bag-of-words documents, TF-IDF-transformed input — as it does about the
  proposed method.
- Hyperparameters (Walktrap steps, number of LDA/LSA topics, preprocessing
  rules) were chosen for the thesis corpora; there is no per-dataset tuning
  or stability analysis across runs in this code.
- The transition weights are raw counts, not normalized transition
  probabilities, so the "Markov" name refers to the inspiration
  (word-to-word transitions), not to a probabilistic chain model.

## Where the method was applied

After the controlled experiment, the same pipeline was used in the thesis
to study disinformation and fact-checking agendas:

- **Brazil:** 5,115 tweets from fact-checking agencies, in Portuguese,
  analyzed in 15-day windows with 23 thematic codes.
- **Latin America:** 100,916 tweets after cleaning, from fact-checking
  agencies in six countries, in Portuguese and Spanish, showing
  disinformation narratives crossing borders with delays of a few days
  between countries.

These applications are described in the thesis (*Complex networks across
disciplines: community detection methods in social and meteorological
networks*, UNIFESP, 2022). This repository contains the topic-modeling
code, not the collected corpora.
