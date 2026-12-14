import struct
import unittest
import generate as generator

class TestGenerator(unittest.TestCase):
    def test_mixture(self):
        _,gen,ll=generator.make()
        self.assertTrue(all(b>=a-1e-8 for a,b in zip(ll,ll[1:])))
        self.assertGreater(ll[-1],ll[0])
        self.assertTrue((gen[:,0] < -1).any() and (gen[:,0] > 1).any())
