"""Check the article renderer's navigation and accessible table output."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SpeedArticleTests(unittest.TestCase):
    def test_render_links_headings_and_wraps_tables(self):
        script = ROOT / 'scripts' / 'build_qwen4_speed.py'
        self.assertTrue(script.is_file(), 'The speed article renderer is missing')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'scripts').mkdir()
            shutil.copyfile(script, root / 'scripts' / script.name)
            (root / 'index.html').write_text(
                '<header class="mast"><a href="index.html">Field Notes</a></header>',
                encoding='utf-8',
            )
            (root / 'QWEN4-SPEED.md').write_text(
                '# Speed guide\n\nA measured 3.17× gap.\n\n'
                'Reviewed December 20, 2026\n\n## Measure first\n\n'
                '| Method | Rate |\n| --- | --- |\n| Plain | 63 |\n',
                encoding='utf-8',
            )
            result = subprocess.run(
                [sys.executable, str(root / 'scripts' / script.name)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            html = (root / 'qwen4-speed.html').read_text(encoding='utf-8')
            self.assertIn('href="#measure-first"', html)
            self.assertIn('id="measure-first"', html)
            self.assertIn('<p class="lede">A measured 3.17× gap.</p>', html)
            self.assertIn('<p class="stamp">Reviewed December 20, 2026</p>', html)
            self.assertIn('tabindex="0" role="region"', html)
            self.assertIn('</table></div>', html)
            self.assertIn('href="QWEN4-SPEED.md"', html)
            self.assertIn('href="#main"', html)
            self.assertIn('id="main"', html)


if __name__ == '__main__':
    unittest.main()
