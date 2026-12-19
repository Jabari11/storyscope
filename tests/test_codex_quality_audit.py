"""Consensus does not turn missing values or reference differences into truth."""

from types import SimpleNamespace
import unittest

from storyscope.research.artifacts import Feature
from tools.audit_codex_study import agreement_groups


class AgreementGroupsTests(unittest.TestCase):
    def test_disjoint_consensus_groups_preserve_ineligible_values(self):
        definition = {'type': 'categorical', 'values': ['A', 'B']}
        features = {fid: Feature('dimension', 'aspect', definition)
                    for fid in ('same', 'different', 'unstable', 'missing', 'reference_na')}
        features['multi'] = Feature('dimension', 'aspect', {'type': 'multi_select', 'values': ['X', 'Y']})
        taxonomy = SimpleNamespace(features=features)
        released = dict(same='A', different='A', unstable='A', missing='A', reference_na='n/a', multi='X|Y')
        left = dict(same=' a ', different='B', unstable='A', missing=None, reference_na='A', multi=['Y', 'X'])
        right = dict(left, unstable='B', missing='A', multi=['X', 'Y'])
        result = agreement_groups({'left': left, 'right': right}, released, taxonomy)
        self.assertEqual(result['stable_matches_released'], ['same', 'multi'])
        self.assertEqual(result['stable_differs_from_released'], ['different'])
        self.assertEqual(result['stable_reference_ineligible'], ['reference_na'])
        self.assertEqual(result['unstable'], ['unstable'])
        self.assertEqual(result['not_jointly_eligible'], ['missing'])
        self.assertEqual(sum(map(len, result.values())), len(features))


if __name__ == '__main__':
    unittest.main()
