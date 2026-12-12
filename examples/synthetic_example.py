#!/usr/bin/env python3
"""Synthetic, dependency-free demo of the core idea in this repository.

Short texts are turned into a weighted word-transition network: every
consecutive word pair becomes a directed edge, and repeated transitions
accumulate weight. In the full research pipeline (src/markov.py +
src/markovChain.py), communities detected on this network are interpreted
as topics. This demo only builds and prints the transition network, using
small synthetic sentences, so it runs anywhere with plain Python 3.
"""

from collections import Counter

SYNTHETIC_POSTS = [
    "vaccine campaign starts today in the city",
    "city health campaign offers vaccine today",
    "football team wins the match today",
    "team celebrates match victory with fans",
    "vaccine protects city residents says health team",
    "fans celebrate football victory in the city",
]


def build_transition_network(posts):
    """Return a Counter of weighted directed word -> word transitions."""
    edges = Counter()
    for post in posts:
        words = post.lower().split()
        for current, following in zip(words, words[1:]):
            edges[(current, following)] += 1
    return edges


def main():
    edges = build_transition_network(SYNTHETIC_POSTS)
    vocabulary = sorted({word for pair in edges for word in pair})
    print(f"Synthetic posts: {len(SYNTHETIC_POSTS)}")
    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Distinct transitions: {len(edges)}")
    print("\nStrongest word transitions (weight, source -> target):")
    for (source, target), weight in edges.most_common(10):
        print(f"  {weight}  {source} -> {target}")
    print(
        "\nIn the full pipeline, community detection on this weighted "
        "network groups related words into topics."
    )


if __name__ == "__main__":
    main()
