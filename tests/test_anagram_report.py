"""Report projection and DOCX conversion do not need Anagram or model weights."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

spec=importlib.util.spec_from_file_location('anagram_report',Path(__file__).parents[1]/'tools/anagram_report.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def result(segments):
    return dict(verdict='Mixed',ai_share=.5,status='adjusted',coverage={'retained_fraction':.8},
                character_counts={'H':3,'AA':0,'AG':3},findings=[],passages=[{'segments':segments}])


class AnagramReportTests(unittest.TestCase):
    def test_projection_gaps_unicode_multiple_ranges_and_conflicts(self):
        text='éabc def!'
        data=result([{'label':'H','source_ranges':[[0,3],[4,5]]},{'label':'AG','source_ranges':[[2,4],[6,9]]}])
        runs=module.mapped_runs(text,data)
        self.assertEqual(''.join(text[r['start']:r['end']] for r in runs),text)
        self.assertEqual([r['label'] for r in runs],['H','CONFLICT','AG','H','NA','AG'])
        data['passages'][0]['segments'][0]['source_ranges']=[[0,100]]
        with self.assertRaises(ValueError):module.mapped_runs(text,data)

    def test_html_escapes_manuscript_and_metadata_and_never_marks_gaps_human(self):
        text='<script>alert("x")</script>'
        data=result([{'label':'AA','source_ranges':[[0,8]]}])
        rendered=module.render_report(text,data,{'input_filename':'<img src=x>'})
        self.assertNotIn('<script>',rendered);self.assertNotIn('<img src=x>',rendered)
        self.assertIn('&lt;script&gt;',rendered);self.assertIn('class="NA"',rendered)
        self.assertIn('default-src',rendered)

    def test_docx_body_order_tabs_breaks_and_exact_saved_text(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'scene.docx'
            xml='<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Mara’s hand</w:t><w:tab/><w:t>shook.</w:t><w:br/><w:t>Again.</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>Next.</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>'
            with ZipFile(path,'w') as archive:archive.writestr('word/document.xml',xml)
            text,metadata=module.extract_text(path)
            self.assertEqual(text,'Mara’s hand\tshook.\nAgain.\n\nNext.')
            self.assertEqual(metadata['tables'],1)
            for paragraph in metadata['paragraph_mapping']:
                self.assertTrue(text[paragraph['start']:paragraph['end']])
            plain=Path(root)/'scene.txt';plain.write_bytes(b'A\r\nB')
            self.assertEqual(module.extract_text(plain)[0],'A\r\nB')

    def test_docx_revision_text_is_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'scene.docx'
            xml='<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:ins><w:r><w:t>Added words</w:t></w:r></w:ins></w:p></w:body></w:document>'
            with ZipFile(path,'w') as archive:archive.writestr('word/document.xml',xml)
            with self.assertRaises(ValueError):module.extract_text(path)


if __name__=='__main__':unittest.main()
