from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from src.experiments import folds, synthetic, summarize

ROOT = Path(__file__).resolve().parents[1] / 'results'


class Audit(unittest.TestCase):
    def test_predictions(self):
        df = pd.read_csv(ROOT / 'clip_v1_external.csv')
        self.assertEqual(len(df), 32)
        self.assertEqual((df.actual == df.predicted).sum(), 21)
        self.assertAlmostEqual(f1_score(df.actual, df.predicted, average='macro'), .6611, places=4)
        self.assertEqual(confusion_matrix(df.actual, df.predicted).tolist(), [[7,1,1],[4,7,2],[0,3,7]])

    def test_training_only(self):
        self.assertTrue(synthetic('SYNTH-01.png') and synthetic('synth_02.jpg'))
        self.assertFalse(synthetic('synthesis.png'))
        y = np.repeat(['civilian','combatant','creature'], [34,47,31])
        mask = np.arange(len(y)) >= 103
        parts = folds(y,mask)
        for (train, val), (extra, v) in zip(*parts.values()):
            np.testing.assert_array_equal(val,v)
            self.assertFalse(mask[val].any() or mask[train].any())
            self.assertEqual(mask[extra].sum(),9)
            self.assertFalse(set(extra) & set(v))

    def test_folds(self):
        df = pd.read_csv(ROOT / 'repeated_cv.csv')
        self.assertEqual(len(df.drop_duplicates(['C','repeat','fold'])),250)
        self.assertEqual(summarize(df).loc[10,'accuracy'],72.1238)
        self.assertEqual(summarize(df).macro_f1.idxmax(),25)
