import unittest
from pandas.testing import assert_frame_equal
from comparison import MODELS, compare_on_train, scenario_folds, scenario_scores
from experiment import CASES, make_data, split


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = split(make_data())

    def test_group_cv_is_exhaustive_disjoint_and_stratified(self):
        validation_indices = []
        for fit, valid in scenario_folds(self.train):
            self.assertTrue(set(fit.scenario).isdisjoint(valid.scenario))
            self.assertTrue(set(valid.scenario).isdisjoint(self.test.scenario))
            self.assertEqual(set(valid.label), set(CASES))
            self.assertTrue((valid.groupby("label").scenario.nunique() == 1).all())
            validation_indices += list(valid.index)
        self.assertCountEqual(validation_indices, self.train.index)

    def test_bad_group_structure_is_rejected(self):
        missing = self.train[self.train.label != "billing"]
        with self.assertRaises(ValueError):
            list(scenario_folds(missing))

    def test_choice_is_deterministic_and_does_not_need_test_data(self):
        scores, ranking, choice = compare_on_train(self.train)
        self.assertEqual(len(scores), 10)
        self.assertEqual(choice, ranking.mean_macro_f1.idxmax())
        self.assertEqual(set(ranking.index), set(MODELS))
        self.assertTrue(scores.macro_f1.between(0, 1).all())
        _, again, repeat_choice = compare_on_train(self.train.sample(frac=1, random_state=1))
        assert_frame_equal(ranking, again)
        self.assertEqual(choice, repeat_choice)

    def test_scenario_breakdown_reconciles_row_counts_and_errors(self):
        pred = self.test.label.to_numpy().copy()
        pred[0] = "unknown"
        by_scenario = scenario_scores(self.test, pred)
        self.assertEqual(len(by_scenario), self.test.scenario.nunique())
        self.assertEqual(by_scenario.examples.sum(), len(pred))
        self.assertEqual(by_scenario.correct.sum(), len(pred) - 1)
        self.assertTrue(by_scenario.accuracy.is_monotonic_increasing)
