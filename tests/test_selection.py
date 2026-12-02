import unittest
from grounding import applicable_slots, feature_conflict, answers_condition, block_limit


class SelectionTests(unittest.TestCase):
    def test_asymmetric_comparison(self):
        manuals=[dict(manual_id="a",aliases=["first"]),dict(manual_id="b",aliases=["second"])]
        self.assertEqual(applicable_slots(["How is it opened on First","when is it locked on Second"],manuals),{"a":[0],"b":[1]})
        self.assertEqual(applicable_slots(["Compare First and Second","what is their limit"],manuals),{"a":[0,1],"b":[0,1]})

    def test_feature_identity(self):
        rows=[dict(section="ABC (Automatic Brake Control)"),dict(section="LDA (Lane Departure Alert)")]
        self.assertTrue(feature_conflict("Does Automatic Brake Control warn?",rows[1]["section"],rows))
        self.assertFalse(feature_conflict("Does the LDA warn?",rows[1]["section"],rows))

    def test_condition_evidence(self):
        self.assertTrue(answers_condition("When does the pump stop?",dict(text="The pump will stop when the tank is full.")))
        self.assertFalse(answers_condition("When does the pump stop?",dict(text="Press the pump switch.")))
        self.assertEqual(block_limit("What sound indicates unlocking?"),1)

    def test_complement_requires_same_object_and_question(self):
        from grounding import paired_instructions
        b={k:dict(source_id="E",manual_id="a",text=t) for k,t in
           [("1","To open the hatch: Pull."),("2","To close the hatch: Push."),
            ("3","To close the valve: Turn.")]}
        self.assertEqual(paired_instructions(["1"],"How do I open and close it?",b,"a"),["1","2"])
        self.assertEqual(paired_instructions(["1"],"How do I open it?",b,"a"),["1"])
