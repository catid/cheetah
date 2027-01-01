import os
import unittest


@unittest.skipUnless(os.getenv("CHEETAH_LIB_PATH"), "requires shared library")
class StripeTest(unittest.TestCase):
    def test_recovery(self):
        from cheetah_ctypes import encode, recover
        original = [bytes([i])*128 for i in range(6)]
        self.assertEqual(encode(original, 0), [])
        shards = original + encode(original, 3)
        self.assertEqual(recover([None]+shards[1:7]+[None]*2, 6), shards)
        with self.assertRaises(ValueError):
            encode([b"x", b"yy"], 1)
