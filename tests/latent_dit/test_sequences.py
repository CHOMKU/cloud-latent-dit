import importlib.util
import tempfile
import unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path
from dataclasses import replace
from tests.latent_dit.fixtures import sequence_files
from cloud_latent_dit.archive import scan_archive,RawReader
from cloud_latent_dit.contracts import Window,AccessPolicy
from cloud_latent_dit.config import Config


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('cloud_latent_dit.sequences'),'Causal sequence feature is not implemented')
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        sequence_files(self.tmp.name)
        self.cfg=Config();self.m=scan_archive(Path(self.tmp.name),self.cfg)
        self.issue=datetime(2026,6,1,3,13,30,tzinfo=timezone.utc)

    def case(self):
        from cloud_latent_dit.sequences import make_case
        return make_case(self.m,self.issue,Window(0,0,12,12),'train',self.cfg)

    def test_latency_boundary_and_positive_leads(self):
        c=self.case()
        self.assertEqual(len(c.history),8)
        self.assertEqual(len(c.targets),20)
        self.assertTrue(all(r.available_utc<=self.issue for r in c.history))
        self.assertEqual(c.history[-1].nominal_utc.hour,2)
        self.assertEqual(c.history[-1].nominal_utc.minute,30)
        self.assertEqual((c.targets[0].estimated_mid_utc-self.issue).total_seconds(),900)
        self.assertEqual((c.targets[-1].estimated_mid_utc-self.issue).total_seconds(),18000)

    def test_past_reader_rejects_future_and_records_only_actual_reads(self):
        from cloud_latent_dit.sequences import PastReader,TemporalAccessError
        r=RawReader(self.m,AccessPolicy({'train'}));past=PastReader(r,self.case())
        with self.assertRaises(TemporalAccessError):past.read(self.m.frames[-1],Window(0,0,4,4))
        self.assertEqual(r.payload_reads,0)
        past.read(self.case().history[-1],Window(0,0,4,4))
        self.assertEqual(len(past.used_ids),1)

    def test_missing_sensor_has_missing_truth_not_copies(self):
        from cloud_latent_dit.sequences import make_case,read_targets
        self.m.frames=[r for r in self.m.frames if r.sensor=='3R']
        c=make_case(self.m,self.issue,Window(0,0,12,12),'train',self.cfg)
        truth,valid=read_targets(RawReader(self.m,AccessPolicy({'train'})),c,target_pixels=8)
        self.assertEqual(truth.shape,(20,3,8,8))
        for i,s in enumerate(c.targets):
            self.assertEqual(bool(valid[i].any()),s.sensor=='3R')

    def test_naive_issue_off_clock_and_empty_history_reject(self):
        from cloud_latent_dit.sequences import make_case,InsufficientHistoryError
        with self.assertRaisesRegex(ValueError,'timezone'):make_case(self.m,self.issue.replace(tzinfo=None),Window(0,0,12,12),'train',self.cfg)
        with self.assertRaisesRegex(ValueError,'clock'):make_case(self.m,self.issue+timedelta(seconds=1),Window(0,0,12,12),'train',self.cfg)
        with self.assertRaises(InsufficientHistoryError):make_case(self.m,self.issue-timedelta(days=1),Window(0,0,12,12),'train',self.cfg)

    def test_split_boundary_and_partial_target_reject(self):
        from cloud_latent_dit.sequences import make_case
        with self.assertRaisesRegex(ValueError,'partition'):
            make_case(self.m,self.issue,Window(0,0,12,12),'validation',self.cfg)
        first=self.case().targets[0].observed
        self.m.frames=[replace(r,start_utc=self.issue-timedelta(seconds=10)) if r.id==first.id else r for r in self.m.frames]
        with self.assertRaisesRegex(ValueError,'acquisition'):
            self.case()

    def test_off_cadence_history_retains_elapsed_time(self):
        c=self.case();chosen=c.history[-1]
        shifted=replace(chosen,nominal_utc=chosen.nominal_utc+timedelta(minutes=2),start_utc=chosen.start_utc+timedelta(minutes=2),end_utc=chosen.end_utc+timedelta(minutes=2),mid_utc=chosen.mid_utc+timedelta(minutes=2),available_utc=chosen.available_utc+timedelta(minutes=2))
        self.m.frames=[shifted if r.id==chosen.id else r for r in self.m.frames]
        self.assertEqual(self.case().history[-1].mid_utc,shifted.mid_utc)
