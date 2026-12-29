import random
import unittest

from lsh_index import LSHIndex, cosine


def random_vector(rng, dim):
    return [rng.gauss(0.0, 1.0) for _ in range(dim)]


class CosineTest(unittest.TestCase):
    def test_identical_vectors_have_similarity_one(self):
        self.assertAlmostEqual(cosine([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)

    def test_orthogonal_vectors_have_similarity_zero(self):
        self.assertAlmostEqual(cosine([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_zero_vector_is_zero_not_a_crash(self):
        self.assertEqual(cosine([0.0, 0.0], [1.0, 1.0]), 0.0)


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(7)
        self.dim = 32
        self.index = LSHIndex(dim=self.dim, tables=12, rows=3, seed=42)
        for i in range(400):
            self.index.add(f"v{i}", random_vector(self.rng, self.dim))

    def test_add_rejects_wrong_dimension(self):
        with self.assertRaises(ValueError):
            self.index.add("bad", [1.0, 2.0])

    def test_len_tracks_insertions(self):
        self.assertEqual(len(self.index), 400)

    def test_query_returns_k_results_sorted(self):
        results = self.index.query(random_vector(self.rng, self.dim), k=5)
        self.assertEqual(len(results), 5)
        scores = [score for _, score in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_self_query_finds_the_vector_itself_first(self):
        probe = self.index._vectors[17]
        top = self.index.query(probe, k=1)
        self.assertEqual(top[0][0], "v17")
        self.assertAlmostEqual(top[0][1], 1.0)

    def test_recall_is_high_on_random_data(self):
        queries = [random_vector(self.rng, self.dim) for _ in range(50)]
        self.assertGreater(self.index.recall(queries, k=10), 0.55)

    def test_more_tables_improve_recall(self):
        small = LSHIndex(dim=self.dim, tables=2, rows=3, seed=1)
        large = LSHIndex(dim=self.dim, tables=16, rows=3, seed=1)
        data = [(f"x{i}", random_vector(self.rng, self.dim)) for i in range(300)]
        small.add_many(data)
        large.add_many(data)
        queries = [random_vector(self.rng, self.dim) for _ in range(40)]
        self.assertGreater(large.recall(queries, k=10), small.recall(queries, k=10))

    def test_empty_index_returns_nothing(self):
        self.assertEqual(LSHIndex(dim=4).query([1.0, 0.0, 0.0, 0.0]), [])

    def test_exact_search_matches_brute_force_ordering(self):
        probe = random_vector(self.rng, self.dim)
        exact = self.index.brute_force(probe, k=10)
        approximate = self.index.query(probe, k=10)
        # approximate results are scored exactly, so the top hit must agree
        self.assertEqual(approximate[0][0], exact[0][0])


if __name__ == "__main__":
    unittest.main()
