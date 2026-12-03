"""Prevent half-tie percentage mislabelling in the published candidate budget."""
import unittest
from coprojnet_tutorials.core import percent_label

class ConsensusPercentageTest(unittest.TestCase):
    def test_exact_count_half_up(self):
        self.assertEqual(percent_label(1593,3600),'44.3%')
        self.assertEqual(percent_label(1698,3600),'47.2%')

    def test_endpoints_and_two_decimals(self):
        self.assertEqual(percent_label(0,3600),'0.0%')
        self.assertEqual(percent_label(3600,3600),'100.0%')
        self.assertEqual(percent_label(1593,3600,places=2),'44.25%')

if __name__=='__main__':unittest.main()
