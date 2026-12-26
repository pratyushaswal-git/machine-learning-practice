# Apriori association rules, written by hand (no library)
from itertools import combinations
from pathlib import Path

import pandas as pd

# An itemset must appear in at least this many baskets
SUPPORT = 10
# A rule "if A then B" must hold at least this often
CONFIDENCE = 0.8


def load_baskets(path):
    # Each row is one basket; empty cells are items that were not bought
    df = pd.read_csv(path, header=None)
    return [frozenset(row.dropna()) for _, row in df.iterrows()]


def frequent_itemsets(baskets, support):
    # Start with single items, then keep joining the ones that were frequent enough
    counts = {}
    candidates = {frozenset([item]) for basket in baskets for item in basket}
    while candidates:
        frequent = []
        for itemset in candidates:
            count = sum(itemset <= basket for basket in baskets)
            if count >= support:
                counts[itemset] = count
                frequent.append(itemset)
        candidates = {a | b for a, b in combinations(frequent, 2) if len(a | b) == len(a) + 1}
    return counts


def association_rules(counts, confidence):
    # confidence(A -> B) = baskets with A and B / baskets with A
    rules = []
    for itemset, count in counts.items():
        for size in range(1, len(itemset)):
            for left in map(frozenset, combinations(itemset, size)):
                score = count / counts[left]
                if score >= confidence:
                    rules.append((sorted(left), sorted(itemset - left), score, count))
    return sorted(rules, key=lambda rule: (-rule[2], -rule[3], rule[0], rule[1]))


if __name__ == '__main__':
    baskets = load_baskets(Path(__file__).parent / 'data' / 'baskets.csv')
    counts = frequent_itemsets(baskets, SUPPORT)
    print(len(baskets), 'baskets,', len(counts), 'frequent itemsets')
    for left, right, score, count in association_rules(counts, CONFIDENCE):
        print(f"{' + '.join(left)} -> {' + '.join(right)}: {score:.0%} ({count} baskets)")
