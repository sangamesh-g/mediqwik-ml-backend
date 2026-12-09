import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from v3.research.cases import save_partitions
from v3.research.schema import Case, Diagnosis


def case(source_id, group, split, label):
    return Case(case_id=source_id,group_id=group,source='test-fixture',revision='1',
                split=split,diagnosis_verification='unknown',label_quality='schema test',
                presentation='Fixture description',diagnosis=Diagnosis(name=label))


class V3DatasetTest(unittest.TestCase):
    def test_source_train_overlap_cannot_survive_in_test(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            rows=[case('train','same','train','fixture-label'),
                  case('duplicate','same','test','fixture-label'),
                  case('new','independent','test','fixture-label')]
            report=save_partitions(rows,root)
            saved=[json.loads(line) for line in (root/'cases-test.jsonl').read_text().splitlines()]
            self.assertEqual([row['case_id'] for row in saved],['new'])
            self.assertEqual(report['cross_split_duplicate_groups'],1)

    def test_conflicting_labels_are_removed_from_all_partitions(self):
        with TemporaryDirectory() as folder:
            report=save_partitions([case('a','same','train','a'),case('b','same','test','b')],Path(folder))
            self.assertEqual(report['rows_after'],0)
            self.assertEqual(report['conflicting_groups_removed'],1)
