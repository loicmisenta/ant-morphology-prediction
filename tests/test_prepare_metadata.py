import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_metadata as pm


class MetadataTests(unittest.TestCase):
    def test_split_counts_and_order_independence(self):
        ids = [f'ant{i:05d}' for i in range(3506)]
        p = pm.make_partitions(ids)
        self.assertEqual(p.split.value_counts().to_dict(), pm.EXPECTED)
        pd.testing.assert_frame_equal(p, pm.make_partitions(ids[::-1]))
        with tempfile.TemporaryDirectory() as d:
            ref = Path(d) / 'splits.csv'
            canonical = pm.canonical_splits(p)
            canonical.to_csv(ref, index=False)
            pm.verify_partitions(p, [ref])
            i = canonical.index[canonical.split.eq('development')][0]
            canonical.loc[i, 'fold'] = (canonical.loc[i, 'fold']+1) % 5
            canonical.to_csv(ref, index=False)
            with self.assertRaisesRegex(RuntimeError, 'differ'):
                pm.verify_partitions(p, [ref])
        with self.assertRaisesRegex(RuntimeError, 'size mismatch'):
            pm.verify_partitions(pm.make_partitions(ids[:-1]), [])

    def test_raw_inputs_to_partitions(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            images = root / 'images'
            scales = root / 'extract_results'
            for p in [images/'original', images/'mask', scales]:
                p.mkdir(parents=True)
            ids = [f'ant{i:03d}' for i in range(23)]
            for i, ident in enumerate(ids):
                mask = np.zeros((12,16), dtype=np.uint8)
                if i != 20:
                    mask[2:9,3:12] = 2
                Image.fromarray(mask).save(images/'mask'/f'{ident}_p_1.png')
                Image.new('RGB', (16,12), 'white').save(images/'original'/f'{ident}_p_1.jpg')
            scale = [.1]*23
            scale[21] = 0
            wl = [1.]*23
            wl[22] = 0
            pd.DataFrame({'image':[x+'_p_1.jpg' for x in ids], 'number':1, 'unit':'mm',
                          'bar_px':10, 'mm_per_px':scale, 'comments':['ok']*23}).to_csv(scales/'scale_results_mock.csv',index=False)
            annotations = root/'WL_digitalized.txt'
            pd.DataFrame({'X1_scale':0,'Y1_scale':0,'X2_scale':10,'Y2_scale':0,'scale':1},
                         index=[x+'_p_1.jpg' for x in ids]).to_csv(annotations, sep=' ')
            rdata = {'mor_dig':pd.DataFrame({'WL':wl}), 'ant':pd.DataFrame({'ant':ids}),
                     'spe':pd.DataFrame({'spe':['sp']*23})}
            with patch.dict(sys.modules, {'pyreadr':types.SimpleNamespace(read_r=lambda _:rdata)}), patch.object(pm,'EXPECTED',{'development':16,'test':4}):
                table,p = pm.build_metadata(root/'mor_dig.RData',images,scales,annotations,1,[])
            self.assertEqual(set(p.specimen_id),set(ids[:20]))
            self.assertEqual(table.eligible.sum(),20)
            self.assertAlmostEqual(table.mm_per_px_manual.iloc[0],.1)
            self.assertFalse(table.loc[20,'visual_ready'])
            self.assertFalse(table.loc[21,'scale_valid'])
            self.assertFalse(table.loc[22,'target_valid'])

    def test_duplicate_images_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for sub in ['a','b']:
                (root/sub).mkdir()
                (root/sub/'ant.jpg').touch()
            with self.assertRaisesRegex(ValueError,'duplicate'):
                pm.inventory(root,'.jpg','image_path')

if __name__ == '__main__':
    unittest.main()
