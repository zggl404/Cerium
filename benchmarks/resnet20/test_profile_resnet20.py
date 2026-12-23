"""Run with python3 -m unittest discover -s benchmarks/resnet20."""
import unittest

from analysis_b33.analyze import CATEGORIES, classify
from profile_resnet20 import markdown


class ProfileTests(unittest.TestCase):
    def test_instruction_classes(self):
        key = '// mul t1(0): v0(0), k2(0)\n'
        scalar = '// mul v3(0): t1(0), s4(0)\n'
        vector = '// mup t3(0): p4(0), v1(0)\n'
        permute = '// rot v3(0): v0(0)\n// add v5(0): v3(0), v6(0)\n'
        for body, expected in [(key, 'IP'), (scalar, 'Elem-Op'), (key + scalar, 'Fused'),
                               (key + vector, 'Fused'), (permute, 'Other'),
                               (vector + permute, 'Elem-Op')]:
            with self.subTest(body=body):
                self.assertEqual(classify(body)[0], expected)
        with self.assertRaises(ValueError):
            classify('// unknown v1(0): v0(0)')

    def test_table_uses_unrounded_total_and_per_image_counts(self):
        rows = [dict(category=cat, ms=0.0004, percent=100/6, calls=1000) for cat in CATEGORIES]
        report = dict(categories=rows, kernel_sum_ms=0.0024, calls=6000, total_calls=30000)
        table = markdown(report).splitlines()
        self.assertEqual(table[0], '| Model | NTT | BConv | IP | Elem-Op | Fused | Other | Kernel Sum |')
        self.assertTrue(table[2].endswith('| **0.002** |'))
        self.assertEqual(table[3].count('16.67%'), 6)
        self.assertTrue(table[3].endswith('| 100% |'))
        self.assertEqual(table[4].count('1,000'), 6)
        self.assertTrue(table[4].endswith('| 6,000 |'))
        report['calls'] = 6001
        with self.assertRaises(ValueError):
            markdown(report)


if __name__ == '__main__':
    unittest.main()
