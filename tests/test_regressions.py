"""Regression tests for filename parsing and quaternion conventions."""

import unittest

import numpy as np

from manipulation_strategy_generator.utils import extract_object_id
from robot_action_execution_module.utils.vis_utils import quaternion_wxyz_to_xyzw


class ObjectIdTests(unittest.TestCase):
    def test_standard_flatlab_names(self):
        expected = {
            "Book_view5_Book1_Scale0_Position1_Wood_Obj.ply": "Book1",
            "Photo_Album_view5_Photo_Album1_Scale_1_Position1_Wood_Obj.ply": "Photo_Album1",
            "Disk_Case_view5_Disk_Case1_Scale0_Position1_Wood_Obj.ply": "Disk_Case1",
            "Mouse_Pad_view5_Mouse_Pad1_Deformable_Position1_Wood_Obj.ply": "Mouse_Pad1",
        }
        for filename, object_id in expected.items():
            with self.subTest(filename=filename):
                self.assertEqual(extract_object_id(filename), object_id)


class QuaternionTests(unittest.TestCase):
    def test_identity_wxyz_to_xyzw(self):
        np.testing.assert_allclose(
            quaternion_wxyz_to_xyzw([1.0, 0.0, 0.0, 0.0]),
            [0.0, 0.0, 0.0, 1.0],
        )

    def test_normalization_and_reordering(self):
        np.testing.assert_allclose(
            quaternion_wxyz_to_xyzw([2.0, 2.0, 0.0, 0.0]),
            [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)],
        )


if __name__ == "__main__":
    unittest.main()
