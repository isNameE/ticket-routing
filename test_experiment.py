import unittest
from pandas.testing import assert_frame_equal
from experiment import CASES, evaluate, make_data, split


class TicketExperimentTests(unittest.TestCase):
    def test_seed_and_no_duplicates(self):
        data = make_data()
        self.assertFalse(data.text.duplicated().any())
        assert_frame_equal(data, make_data())
        self.assertFalse(data.equals(make_data(123)))

    def test_groups_and_classes_disjoint(self):
        train, test = split(make_data())
        self.assertFalse(set(test.scenario) & set(train.scenario))
        self.assertEqual(set(test.label), set(CASES))
        self.assertEqual(set(train.label), set(CASES))
        self.assertTrue((test.groupby("label").scenario.nunique() == 2).all())

    def test_both_models_predict_holdout(self):
        train, test = split(make_data())
        metrics, out = evaluate(train, test)
        self.assertEqual(len(out), len(test))
        self.assertEqual(set(metrics.index), {"majority", "tfidf_logreg"})
        self.assertTrue(metrics.apply(lambda col: col.between(0, 1)).all().all())
        self.assertTrue(set(out.tfidf_logreg) <= set(CASES))


if __name__ == "__main__":
    unittest.main()
