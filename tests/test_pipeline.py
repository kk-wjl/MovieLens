import unittest

from movie_rec.pipeline import Rating, evaluate_popularity, global_time_split


class PipelineTests(unittest.TestCase):
    def test_global_split_never_trains_on_future_events(self):
        rows = [Rating(1, 1, 5, 1), Rating(2, 2, 5, 2), Rating(1, 3, 5, 3), Rating(2, 4, 5, 4), Rating(1, 2, 5, 5)]
        train, test, cutoff = global_time_split(rows, 0.6)
        self.assertTrue(all(row.timestamp < cutoff for row in train))
        self.assertTrue(all(row.timestamp >= cutoff for row in test))

    def test_popularity_uses_only_train_and_excludes_seen(self):
        train = [Rating(1, 10, 5, 1), Rating(2, 10, 5, 1), Rating(1, 20, 5, 2), Rating(2, 20, 5, 2)]
        test = [Rating(1, 20, 5, 3), Rating(1, 99, 5, 4)]
        result = evaluate_popularity(train, test, k=1)
        self.assertEqual(result["train_catalog_size"], 2)
        self.assertEqual(result["test_positives_unavailable_in_train_catalog"], 1)
        self.assertEqual(result["hit_rate_at_k"], 0.0)

    def test_metric_denominator_is_warm_catalog_positives(self):
        train = [Rating(1, 10, 5, 1), Rating(2, 20, 5, 1), Rating(3, 20, 5, 1), Rating(4, 30, 5, 1)]
        test = [Rating(1, 20, 5, 2), Rating(1, 30, 5, 3)]
        result = evaluate_popularity(train, test, k=1)
        self.assertEqual(result["recall_at_k_macro"], 0.5)
        self.assertEqual(result["hit_rate_at_k"], 1.0)


if __name__ == "__main__":
    unittest.main()
