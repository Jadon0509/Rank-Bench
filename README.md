# Rank Bench

Evaluate ranked search results using precision, recall, reciprocal rank and normalized discounted gain.

**INFORMATION RETRIEVAL** · Vanilla JavaScript · Local processing · No dependencies

**[Launch interactive demo ↗](https://jadon0509.github.io/Rank-Bench/)**

## Run offline

Download [index.html](index.html) using GitHub's Download raw file button and open it in a modern browser. The sample runs immediately. Edit the input and click **Run analysis**. **Reset sample** restores the example.

First line = cutoff K. Each row uses relevant IDs | ranked IDs. Separate IDs with spaces.

```text
4
a b c | a x b z c
p q | w p q t
1 2 | 3 4 5 2
k | k l m
```

## Design and trade-offs

Binary relevance, macro averages and log₂ discounts. Missing positions count as misses. Duplicate results consume rank without receiving credit twice. Bars show per-query nDCG. Incomplete judgments can understate relevance.

The pure function `analyze(input)` returns a headline, an interpretation and a list of labelled results. The UI renders user values with text nodes. Data stays in memory in this tab. Use synthetic examples for evaluation.

## Verify

Click **Run self-tests**. The following cases are embedded in the page.

| Input | Expected headline |
| --- | --- |
| 2<br>a &#124; a a | nDCG@2 1.000 |
| 2<br>a &#124; x a | nDCG@2 0.631 |
| 0<br>a &#124; a | Input rejected |

[Harshit Singh Jadon](https://www.linkedin.com/in/jadon-harshit-singh) · [Portfolio](https://jadon0509.github.io/)
