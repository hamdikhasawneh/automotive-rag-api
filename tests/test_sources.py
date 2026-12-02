import unittest
from pipeline import source_blocks, materialize

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.units = {'E1':dict(text='Stop when stationary. Note: Only if equipped.',manual_id='a',section='Switch'),
                      'E2':dict(text='The ignition remains on.',manual_id='b',section='Engine')}
        self.blocks=source_blocks(self.units)

    def test_wrong_owner(self):
        claims,errors=materialize({'a':['E2_1']}, self.blocks,self.units,{'manual_ids':['a']})
        self.assertFalse(claims)
        self.assertTrue(errors)

    def test_no_generated_additions(self):
        claims,errors=materialize({'a':['E1_1'],'b':['invented']},self.blocks,self.units,{'manual_ids':['a','b']})
        self.assertEqual(len(claims),1)
        self.assertNotIn('ignition',claims[0]['text'])
        self.assertTrue(errors)

    def test_no_selection(self):
        self.assertEqual(materialize({},self.blocks,self.units,{'manual_ids':['a']}),([],[]))

    def test_unrelated_dimension(self):
        from pipeline import quantity_supported
        self.assertFalse(quantity_supported('What driving range is guaranteed?', 'State of charge: 100 percent.'))
        self.assertFalse(quantity_supported('What torque is needed?', 'There are 5 clips.'))

    def test_warning_stays_attached(self):
        self.assertIn('Only if equipped',self.blocks['E1_1']['text'])
