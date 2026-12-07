"""CPU-only: the boxed-answer extractor and scorer of eval_gsm8k.py, with no torch installed.

    python3 competition/ft_qwen/test_extract.py
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gsm8k as ev  # noqa: E402


class TestExtract(unittest.TestCase):
    def test_import_needs_no_torch(self):
        self.assertNotIn('torch', sys.modules)
        self.assertNotIn('transformers', sys.modules)

    def test_last_boxed_wins_and_nested_braces_survive(self):
        self.assertEqual(ev.extract_answer('x \\\\boxed{7} then $\\\\boxed{\\\\frac{1}{2}}$ done'), '\\\\frac{1}{2}')
        self.assertEqual(ev.extract_answer('\\\\boxed{18}'), '18')

    def test_strips_dollar_commas_and_spaces(self):
        self.assertEqual(ev.extract_answer('The answer is \\boxed{$1, 234 }.}'), '1234')

    def test_unclosed_or_escaped_box(self):
        self.assertIsNone(ev.extract_answer('no box here'))
        self.assertIsNone(ev.extract_answer('\\\\boxed{42'))
        self.assertIsNone(ev.extract_answer('\\\\boxed{  }'))
        self.assertEqual(ev.extract_answer('\\\\\\\\boxed{9}'), '9')


class TestMatch(unittest.TestCase):
    def test_decimal_and_text(self):
        self.assertTrue(ev.answers_match('1,000', '1000'))
        self.assertTrue(ev.answers_match('42.0', 42))
        self.assertTrue(ev.answers_match('1e3', '1000'))
        self.assertTrue(ev.answers_match(' 4 ', 'Natalia sold it for $4. #### 4'))
        self.assertTrue(ev.answers_match('012', '12'))
        self.assertFalse(ev.answers_match('17', '7'))
        self.assertFalse(ev.answers_match('1_0', '10'))
        # Only plain decimal text takes the numeric path; non-words compare as text and never as numbers.
        self.assertIsNone(ev._number('NaN'))
        self.assertIsNone(ev._number('Infinity'))
        self.assertIsNone(ev._number('1_0'))
        self.assertIsNone(ev._number('nan'))
        self.assertFalse(ev.answers_match('NaN', '0'))
        # Decimal, not float: exact on values beyond double precision.
        self.assertTrue(ev.answers_match('1e999', '1' + '0' * 999))
        self.assertFalse(ev.answers_match('100000000000000000001', '100000000000000000000'))
        self.assertTrue(ev.answers_match('\\frac{1}{2}', '\\frac{1}{2}'))
        self.assertFalse(ev.answers_match('\\frac{1}{2}', '0.5'))

    def test_empty_never_correct(self):
        self.assertFalse(ev.answers_match(None, '5'))
        self.assertFalse(ev.answers_match(None, ''))
        self.assertFalse(ev.answers_match('', ''))
        self.assertFalse(ev.answers_match('5', ''))


class TestRowsAndScore(unittest.TestCase):
    def test_rows_accept_text_or_messages(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'eval.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in (
                {'id': 'a', 'prompt': 'Q1', 'answer': '#### 3'},
                {'prompt': [{'role': 'user', 'content': 'Q2'}], 'answer': '7'},
                {'id': 3, 'prompt': [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'Q3'}], 'answer': 'x'},
            )) + '\n')
            rows = ev.rows_of(path)
        self.assertEqual([r['id'] for r in rows], ['a', 2, 3])
        self.assertEqual(rows[0]['prompt'], [{'role': 'user', 'content': 'Q1'}])
        self.assertEqual(rows[2]['prompt'][0]['role'], 'system')
        self.assertEqual(ev.score(rows, lambda r: {'a': '\\boxed{3}', 2: 'wrong', 3: '\\boxed{x}'}[r['id']]),
                         {'correct': 2, 'total': 3, 'exact_match': 2 / 3})
        self.assertEqual(ev.score([], lambda r: ''), {'correct': 0, 'total': 0, 'exact_match': 0.0})

    def test_rejects_bad_rows(self):
        bad = ('{"id": 1, "answer": "1"}', '["prompt", "answer"]', '{"prompt": "", "answer": "1"}',
               '{"prompt": [{"role": "user"}], "answer": "1"}', '{"prompt": [], "answer": "1"}',
               '{"prompt": "q", "answer": "1", "id": 1}\n{"prompt": "q", "answer": "1", "id": 1}', 'not json',
               '{"prompt": [{"role": "user", "content": "   "}], "answer": "1"}')
        with tempfile.TemporaryDirectory() as d:
            for text in bad:
                path = Path(d) / 'bad.jsonl'
                path.write_text(text)
                with self.assertRaises(SystemExit, msg=text):
                    ev.rows_of(path)
            path = Path(d) / 'empty.jsonl'
            for text in ('', '\n'):
                path.write_text(text)
                with self.assertRaises(SystemExit):
                    ev.rows_of(path)
            with self.assertRaises(SystemExit):
                ev.rows_of(Path(d) / 'missing.jsonl')


class TestAdapterGuard(unittest.TestCase):
    def test_bad_adapter_dirs_exit_nonzero_before_torch(self):
        with tempfile.TemporaryDirectory() as d:
            no_weights, no_dir = Path(d) / 'no-weights', Path(d) / 'no-such-dir'
            empty = Path(d) / 'empty'
            empty.mkdir()
            no_weights.mkdir()
            (no_weights / 'adapter_config.json').write_text('{}')
            cases = ((empty, 'adapter_config.json is missing'),
                     (no_weights, 'adapter_model.safetensors is missing'),
                     (no_dir, 'no such directory'))
            for target, message in cases:
                proc = subprocess.run([sys.executable, ev.__file__, '--eval', 'eval.jsonl', '--model', 'both',
                                       '--adapter-path', str(target)], capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0, target)
                # The guard runs before torch is imported, so no stack trace and no import error leaks out.
                self.assertNotIn('Traceback', proc.stderr)
                self.assertNotIn('ModuleNotFoundError', proc.stderr)
                self.assertIn(f'--adapter-path {target}: {message}', proc.stderr)
                self.assertEqual(proc.stdout, '')

    def test_adapter_flag_needs_a_path(self):
        proc = subprocess.run([sys.executable, ev.__file__, '--eval', 'eval.jsonl', '--model', 'adapter'],
                               capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('needs --adapter-path', proc.stderr)

    def test_bad_rows_exit_nonzero_before_torch(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'bad.jsonl'
            path.write_text('{"prompt": "q", "answer": "1"}\n{"id": 1, "prompt": "q", "answer": "1"}\n')
            proc = subprocess.run([sys.executable, ev.__file__, '--eval', str(path), '--model', 'base'],
                                   capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn('Traceback', proc.stderr)
            self.assertIn(f'{path}:2: duplicate or invalid id 1', proc.stderr)


if __name__ == '__main__':
    unittest.main()