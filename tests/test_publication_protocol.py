"""Publication bootstrap checks use synthetic metadata and empty file placeholders."""
import csv
import hashlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import tomllib
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BOOT = runpy.run_path(str(ROOT / 'scripts/prepare_dataset.py'), run_name='bootstrap_tests')


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


class PublicationProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.protocol = self.root / 'protocol'; self.protocol.mkdir()
        self.ann = self.root / 'data/annotations'; self.ann.mkdir(parents=True)
        (self.ann / 'splits').mkdir()
        (self.ann / 'splits/train_list.txt').write_text('train_a\nval_b\n')
        (self.ann / 'splits/test_list.txt').write_text('test_c\n')
        write_csv(self.ann / 'classes.txt', [{'id': i, 'code': f'C{i}', 'gesture': f'G{i}'} for i in range(15)])
        split, timeline, counts, projection = [], [], [], []
        for name, fold in [('train_a','train'), ('val_b','validation'), ('test_c','test')]:
            official = 'test' if fold == 'test' else 'train'
            split.append(dict(video_id=name, official_split=official, proposed_train_val_test=fold, group_prefix_proxy=name))
            timeline.append(dict(video_id=name, frames_ipnhands_expected=4, video_frames_decoded=4))
            counts.append(dict(video=name, set=official, frames_ipnhands=4, frames_ipnhand_original=4))
            for rel in [f'data/raw/videos/videos/{name}.avi', f'data/landmarks/mp_hands/landmarks_mp_hands/{name}.json']:
                p=self.root/rel; p.parent.mkdir(parents=True, exist_ok=True); p.touch()
            p=self.ann / f'temporal_annotations/{name}.txt'; p.parent.mkdir(exist_ok=True); p.write_text('0,1,2\n1,3,4\n')
            projection.append([name,1,1,3,4,fold])
        write_csv(self.ann/'frame_counts.csv', counts)
        write_csv(self.protocol/'train_validation_split.csv', split)
        write_csv(self.protocol/'video_timeline_counts.csv', timeline)
        self.contract = dict(split_sha256=BOOT['sha256'](self.protocol/'train_validation_split.csv'), timeline_sha256=BOOT['sha256'](self.protocol/'video_timeline_counts.csv'), source_metadata_sha256={}, eligible_projection_sha256=hashlib.sha256(json.dumps(sorted(projection),separators=(',',':')).encode()).hexdigest(), expected_counts={f: {'videos':1,'segments':1} for f in ['train','validation','test']})
        self.refresh_contract()

    def refresh_contract(self):
        self.contract['source_metadata_sha256']={p.relative_to(self.root).as_posix():BOOT['sha256'](p) for p in self.ann.rglob('*') if p.is_file()}
        (self.protocol/'dataset_contract.json').write_text(json.dumps(self.contract))

    def build(self):
        return BOOT['build_metadata'](self.root,self.protocol)

    def test_bootstrap_reads_metadata_only_and_preserves_nog_for_filtering(self):
        with patch('cv2.VideoCapture', side_effect=AssertionError('must not decode')):
            rows, split, counts = self.build()
        self.assertEqual(len(rows),6)
        self.assertEqual(sum(r['class_id']==0 for r in rows),3)
        self.assertEqual(counts,self.contract['expected_counts'])
        self.assertFalse((self.root/'results').exists())
        self.assertEqual(split,(self.protocol/'train_validation_split.csv').read_bytes())

    def test_changed_annotation_is_rejected(self):
        (self.ann/'temporal_annotations/train_a.txt').write_text('1,1,4\n')
        with self.assertRaisesRegex(ValueError,'Missing/different'): self.build()

    def test_protocol_tampering_is_rejected(self):
        with (self.protocol/'train_validation_split.csv').open('a') as f: f.write('bad\n')
        with self.assertRaisesRegex(ValueError,'checksum'): self.build()

    def test_official_split_overlap_is_rejected(self):
        (self.ann/'splits/test_list.txt').write_text('test_c\ntrain_a\n')
        self.refresh_contract()
        with self.assertRaisesRegex(ValueError,'Official split overlap'): self.build()

    def test_missing_video_is_rejected_without_decoding(self):
        (self.root/'data/raw/videos/videos/train_a.avi').unlink()
        with self.assertRaises(FileNotFoundError): self.build()

    def test_changed_eligible_projection_is_rejected(self):
        (self.ann/'temporal_annotations/train_a.txt').write_text('0,1,1\n1,2,4\n')
        self.refresh_contract()
        with self.assertRaisesRegex(ValueError,'Eligible segments differ'): self.build()

    def test_exclusive_write_preserves_existing_audit(self):
        rows, split, _ = self.build()
        BOOT['write_metadata'](self.root,rows,split)
        p=self.root/'results/audit/dataset_manifest.csv'; before=p.read_bytes()
        with self.assertRaises(FileExistsError): BOOT['write_metadata'](self.root,rows,split)
        self.assertEqual(before,p.read_bytes())

    def test_published_registry_has_16_valid_hashed_configs(self):
        entries=json.loads((ROOT/'protocol/experiment_registry.json').read_text())
        self.assertEqual(len(entries),16)
        self.assertEqual(len({e['run_id'] for e in entries}),16)
        for e in entries:
            p=ROOT/e['config']; self.assertEqual(BOOT['sha256'](p),e['published_config_sha256'])
            config=tomllib.loads(p.read_text())
            self.assertEqual(config['data']['gesture_class_ids'],list(range(1,15)))

    def test_frozen_split_is_disjoint_with_expected_video_counts(self):
        rows=BOOT['read_csv'](ROOT/'protocol/train_validation_split.csv')
        self.assertEqual(len(rows),len({r['video_id'] for r in rows}))
        self.assertEqual({f:sum(r['proposed_train_val_test']==f for r in rows) for f in ['train','validation','test']},{'train':124,'validation':24,'test':52})


if __name__ == '__main__': unittest.main()
