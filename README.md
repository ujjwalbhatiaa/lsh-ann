# lsh-ann

An approximate nearest-neighbour index for cosine similarity, in pure Python with no dependencies. Random-hyperplane locality-sensitive hashing, multi-table search, and a recall harness that measures the index against exact search instead of asking you to trust it.

Built for the shape of real retrieval work: build the index once, query it many times, and know what recall you are trading for the speed.

## How it works

Two vectors land on the same side of a random hyperplane with probability `1 - theta/pi`, where `theta` is the angle between them. So a single hyperplane is a weak similarity hash, and a stack of them is a coarse one. `lsh-ann` uses the standard two-level construction:

- `rows` hyperplanes per table produce a bit signature, and vectors with identical signatures share a bucket.
- `tables` independent tables each index every vector, so a near-duplicate only has to collide in *one* of them to be found.
- A query hashes into every table, unions the candidate buckets, then scores those candidates with exact cosine. Candidates are rescored exactly, so a returned score is never an approximation, only the candidate set is.

More tables raise recall and cost memory; more rows per table sharpen each bucket and lower the chance of a collision. The test suite pins both directions of that trade-off.

## Quickstart

```python
import random
from lsh_index import LSHIndex

rng = random.Random(0)
dim = 32
index = LSHIndex(dim=dim, tables=12, rows=3, seed=42)
for i in range(1000):
    index.add(f"doc{i}", [rng.gauss(0, 1) for _ in range(dim)])

for doc_id, score in index.query([rng.gauss(0, 1) for _ in range(dim)], k=5):
    print(doc_id, round(score, 3))

print("recall@10:", index.recall([[rng.gauss(0, 1) for _ in range(dim)] for _ in range(50)]))
```

## Tests

```bash
python3 -m pytest -q test_lsh_index.py
# 11 passed
```

| Test | What it pins down |
| --- | --- |
| `test_identical_vectors_have_similarity_one` | the cosine primitive |
| `test_orthogonal_vectors_have_similarity_zero` | orthogonal vectors do not score as similar |
| `test_zero_vector_is_zero_not_a_crash` | a zero vector scores 0 instead of dividing by zero |
| `test_add_rejects_wrong_dimension` | dimensional mistakes fail loudly at insert time |
| `test_query_returns_k_results_sorted` | results are ranked, not just returned |
| `test_self_query_finds_the_vector_itself_first` | an indexed vector is its own nearest neighbour |
| `test_recall_is_high_on_random_data` | recall@10 stays above 0.55 on 400 random 32-d vectors |
| `test_more_tables_improve_recall` | 16 tables beat 2 tables on the same data |
| `test_empty_index_returns_nothing` | an empty index answers instead of raising |
| `test_exact_search_matches_brute_force_ordering` | the approximate top hit agrees with exact search |

## Design notes

- **Gaussian hyperplanes, not sparse ones.** The planes are drawn from a normal distribution and stored as plain lists, which keeps the dot product a one-liner and the whole thing dependency-free.
- **Empty buckets fall back to a scan.** If a query collides with nothing, the index scans rather than returning an empty list: slower, never wrong. Recall numbers therefore measure the hashing, not a silent miss.
- **Deterministic by seed.** Same seed, same planes, same buckets, so recall comparisons between configurations are apples to apples.
- **Recall is measured, not assumed.** `recall()` runs exact cosine over the same queries and reports the overlap, which is what makes the tables/rows knobs tunable rather than folklore.

## When not to use this

For corpora that fit comfortably in memory and queries that are not latency-critical, `brute_force()` is exact and simple. This index earns its keep when the candidate scan is the bottleneck: hundreds of thousands of vectors, high query volume, or a recall budget you can tune.
