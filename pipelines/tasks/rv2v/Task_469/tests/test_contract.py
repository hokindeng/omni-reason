import unittest
from core.contract import validate_sample_id, validate_reference_path
from src.reference import reference_spec
class ContractTests(unittest.TestCase):
  def test_task_bound_id(self): validate_sample_id('Task_469_reference_initialized_soccer_team_position_minimap_reconstruction_000000001')
  def test_reference_is_frame_zero_only(self):
    self.assertEqual(reference_spec([{'role':'player','team':'left'},{'role':'player','team':'right'}])['frame_indices'],[0])
  def test_future_reference_rejected(self):
    with self.assertRaises(ValueError): reference_spec([{'role':'player','team':'left'}])
  def test_path(self): validate_reference_path('reference/initial-state.png')
if __name__=='__main__': unittest.main()
