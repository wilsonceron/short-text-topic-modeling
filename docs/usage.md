# Usage

## Quick demo (no dependencies)

The core idea — building the weighted word-transition network — can be
inspected with plain Python 3 and synthetic sentences:

```bash
python3 examples/synthetic_example.py
```

It prints the vocabulary size, the number of distinct transitions and the
strongest word transitions. In the full pipeline, community detection on
this network groups related words into topics.

## Full research pipeline

Install the dependencies and the NLTK data used by preprocessing:

```bash
pip install -r requirements.txt
python3 -c "import nltk; nltk.download('stopwords'); nltk.download('rslp')"
```

Then run the three methods from inside `src/` (the scripts import each
other as sibling modules):

```bash
cd src
python3 markov.py -i ../examples/sample_posts.csv -o demo -r 7 -a Walktrap
python3 lda.py    -i ../examples/sample_posts.csv -o demo -r 7 -t 4
python3 lsa.py    -i ../examples/sample_posts.csv -o demo -r 7 -t 4
```

!!! note "The sample is only a format example"
    `examples/sample_posts.csv` has six synthetic posts. The pipeline was
    designed for corpora with thousands of posts per time window; on six
    posts it will not produce meaningful topics.

## Input format

A CSV file with a header row, then one post per row:

```csv
datetime,id,author,text
2026-01-01 09:00:00,1,synthetic,"vaccine campaign starts today in the city"
```

- `datetime` must be formatted as `YYYY-MM-DD HH:MM:SS`;
- `id` is kept to trace communities back to their posts;
- `author` is present in the format but not used by the current code;
- `text` is the raw post, preprocessed by the pipeline.

An optional `customstopwords.txt` next to the scripts (one word per line)
adds domain stopwords to the preprocessing step.

## Command-line options

All three CLIs share the same interface:

| Option | Meaning | Required | Default |
|---|---|---|---|
| `-i`, `--input` | CSV input file | yes | — |
| `-o`, `--output` | Output name; folders are created as `<output>_markov`, `<output>_LDA` or `<output>_LSA` | yes | — |
| `-r`, `--interval` | Time-window length in days | no | `7` |
| `-a`, `--algorithm` | Community-detection algorithm (`markov.py` only) | no | `Walktrap` |
| `-t`, `--topics` | Number of topics (`lda.py` and `lsa.py` only) | yes | — |

Each run first processes the whole period, then each `-r`-day window,
writing one dated subfolder per window with that window's outputs:
corpus statistics, edge lists, community word clouds and tweet lists for
the word network; topic text files for LDA; topic terms and a cluster plot
for LSA.

## Building this documentation

This site is generated with MkDocs Material from the Markdown files in
`docs/`, with the API reference pulled from the code docstrings by
mkdocstrings. To build it locally:

```bash
pip install -r requirements-docs.txt
mkdocs serve   # preview
mkdocs build   # static site in site/
```

On every push to `main`, GitHub Actions rebuilds and publishes the site to
GitHub Pages.
