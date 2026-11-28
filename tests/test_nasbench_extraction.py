import base64
import struct
import unittest

from experiments.extract_nasbench101 import final_metrics


def observation(epoch, validation, test):
    body = b''.join(bytes([(field << 3) | 1]) + struct.pack('<d', value)
                    for field, value in ((1, epoch), (4, validation), (5, test)))
    return bytes([10, len(body)]) + body


class NASBenchExtractionTests(unittest.TestCase):
    def test_uses_final_validation_and_test_from_protobuf(self):
        data = observation(0, .1, .2) + observation(54, .3, .4) + observation(108, .91, .89)
        self.assertEqual(final_metrics(base64.b64encode(data)), (.91, .89))


if __name__ == '__main__':
    unittest.main()
