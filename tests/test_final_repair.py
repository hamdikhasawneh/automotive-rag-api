import unittest
from answer_support import align
from grounding import display_text,source_blocks,requested_parts,evaluate_selection
from routing import conversational_reply,resolve


def answer(q,text,section="Sensor cover",context=None):
    unit=dict(manual_id="a",text=text,section=section,pdf_pages=[3])
    blocks=source_blocks({"E":unit})
    claims,_,_=evaluate_selection({"a":{"part1":list(blocks)}},[q],blocks,{"E":unit},
        {"manual_ids":["a"],"query":context or q},align)
    return " ".join(c["text"] for c in claims)


class RepairTests(unittest.TestCase):
    def test_supported_answer_types(self):
        supported = [
            ("What does the service cost?", "The service costs $40.", "Service"),
            ("How long is the interval?", "The interval is 15 minutes.", "Timer"),
            ("How far does it travel?", "It travels 8 miles.", "Range"),
            ("How many clips are used?", "Eight clips secure the panel.", "Panel"),
            ("Where is the switch?", "The switch is behind the console.", "Switch"),
        ]
        for question, text, section in supported:
            with self.subTest(question=question):
                self.assertTrue(answer(question, text, section))

    def test_comparison_does_not_mix_subpart_evidence(self):
        ev = {
            "A": dict(text="The pump primes for 5 seconds.", section="Pump", manual_id="a", pdf_pages=[2]),
            "B": dict(text="The pump is near the rear door.", section="Pump", manual_id="b", pdf_pages=[7]),
        }
        parts = requested_parts("How long does the pump prime and where is it?")
        claims, rejected, missing = evaluate_selection(
            {"a": {"part1": ["A_1"], "part2": ["B_1"]}, "b": {"part1": ["B_1"]}},
            parts, source_blocks(ev), ev,
            dict(query="pump prime and location", manual_ids=["a", "b"]),
            align,
        )
        self.assertTrue(claims)
        self.assertTrue(rejected)
        self.assertTrue(missing)
        self.assertTrue(all(c["manual_id"] == "a" for c in claims))

    def test_irrelevant_procedure_is_removed(self):
        text = "The latch is on the left. Open the glove box by selecting the button."
        result = answer("Where is the latch?", text, "Latch")
        self.assertIn("The latch is on the left.", result)
        self.assertNotIn("glove box", result)

    def test_caption_is_removed_but_diagram_question_is_allowed(self):
        text = "The cupholder is in the console. Front cupholder Rear cupholder"
        self.assertNotIn("Rear cupholder", answer("Where is the cupholder?", text))
        self.assertTrue(answer("What cupholder labels are shown?", text))

    def test_restriction_only_excludes_locations(self):
        text = "Drink holders are located in the console and doors. NOTE: Only use containers that fit. Never put overfull containers in the holder."
        result = answer("What containers must not be used in the holder?", text)
        self.assertIn("Never put overfull", result)
        self.assertNotIn("located", result)

    def test_decline_only_excludes_acceptance(self):
        text = "To accept the call, select Accept on the touchscreen. To reject the call, select Reject on the touchscreen."
        result = answer("How do I decline an incoming call?", text)
        self.assertIn("Reject", result)
        self.assertNotIn("Accept", result)

    def test_accept_and_decline_preserves_both(self):
        text = "To accept the call, select Accept on the touchscreen. To reject the call, select Reject on the touchscreen."
        result = answer("How do I accept or decline an incoming call?", text)
        self.assertIn("Accept", result)
        self.assertIn("Reject", result)

    def test_lock_only_and_lock_unlock_both(self):
        text = "To unlock the door, grip the handle. To lock the door, touch the sensor."
        lock_only = answer("How do I lock the door?", text)
        both = answer("How do I lock and unlock the door?", text)
        self.assertIn("touch the sensor", lock_only)
        self.assertNotIn("grip the handle", lock_only)
        self.assertIn("grip the handle", both)
        self.assertIn("touch the sensor", both)

    def test_vehicle_specific_evidence_not_universal(self):
        from grounding import universal_scope_supported
        vehicle_text = "The factory-set, five-digit code is found on this Mach-E's wallet card."
        self.assertFalse(universal_scope_supported(
            "What exact five-digit code works for every Mach-E?",
            vehicle_text,
        ))
        self.assertTrue(universal_scope_supported(
            "What exact code works for every Mach-E?",
            "For every Mach-E, use the code found on the wallet card.",
        ))
        self.assertTrue(universal_scope_supported(
            "What purpose does each guide state?",
            "The guide helps reduce fuel consumption.",
        ))

    def test_feature_condition_alignment(self):
        self.assertTrue(answer(
            "When does the lane tracing system apply to a broken white line?",
            "When the system detects a broken white line on the side which the lane change is to be performed.",
            "Lane Change Assist",
        ))
        self.assertFalse(answer(
            "When does the lane tracing system apply to a broken white line?",
            "Support uses surrounding vehicles when lane lines are difficult to see.",
            "Lane Tracing Assist",
        ))
    def test_count_and_torque_subject_alignment(self):
        self.assertTrue(answer(
            "How many exterior zones are available?",
            "Select from up to four exterior zone lighting areas.",
            "Exterior zone lighting",
        ))
        self.assertFalse(answer(
            "What exact torque is required for a fender flare?",
            "Use the hex tool to tighten the door hinge bolts to 22 lb.ft (30 Nm).",
            "Door removal",
        ))
    def test_paired_remove_refit_sources(self):
        text = "To remove the fender flares: Turn five clips counterclockwise. To install the fender flares: Press five pushpins."
        result = answer("How do I remove and refit the fender flares?", text)
        self.assertIn("remove", result.lower())
        self.assertIn("install", result.lower())
    def test_price(self):
        self.assertFalse(answer("What does the sensor cover cost?","Only use genuine replacement sensor covers."))
        self.assertIn("$25",answer("What does the sensor cover cost?","A replacement sensor cover costs $25."))
        self.assertFalse(answer("What does the sensor cover cost?","A service plan costs $99."))

    def test_numbers(self):
        for q,good,bad in [
            ("How long does the pump prime?","The pump primes for 5 seconds.","The pump is near the front."),
            ("How far can the cart travel?","The cart can travel 8 miles.","The cart travels at 8 mph."),
            ("How many clips secure the lid?","Three clips secure the lid.","There are 3 slots near the clips."),
        ]:
            with self.subTest(q=q):
                self.assertTrue(answer(q,good,"Operation"))
                self.assertFalse(answer(q,bad,"Operation"))

    def test_wrong_relation(self):
        self.assertFalse(answer("Where is the switch?","Press the switch.","Switch"))
        self.assertTrue(answer("Where is the switch?","The switch is under the tray.","Switch"))
        self.assertFalse(answer("How do I open the cover?","The cover is silver.","Cover"))
        self.assertFalse(answer("How do I open the hood?","Open the glove box.","Glove box"))
        self.assertFalse(answer("What conditions are required?","The mirror is rectangular.","Mirror"))

    def test_retain_warning_and_procedure(self):
        phrase="Before opening the cover, park on level ground. Lift the latch. Do not touch hot parts. If equipped."
        result=answer("How do I open the cover?",phrase)
        for fact in ("level ground","Lift the latch","Do not touch","If equipped"):self.assertIn(fact,result)

    def test_caption_boundary(self):
        body="The switch is under the handle. Front switch Rear switch"
        self.assertNotIn("Rear switch",answer("Where is the switch?",body))
        self.assertIn("Rear switch",answer("What diagram labels are shown?",body))
        self.assertIn("switch A",answer("How do I adjust the column?","Move switch A up or down.","Adjust the column"))

    def test_mixed_scope(self):
        ev={"A":dict(text="The sensor costs $5.",section="Sensor",manual_id="a",pdf_pages=[2]),
            "B":dict(text="Only fit genuine sensors.",section="Sensor",manual_id="b",pdf_pages=[7])}
        parts=requested_parts("What does the sensor cost and where is it?")
        c,e,m=evaluate_selection({"a":{"part1":["A_1"],"part2":["B_1"]},"b":{"part1":["B_1"]}},parts,source_blocks(ev),ev,dict(query="sensor cost",manual_ids=["a","b"]),align)
        self.assertEqual([x["manual_id"] for x in c],["a"])
        self.assertEqual(ev[c[0]["source_ids"][0]]["pdf_pages"],[2])
        self.assertEqual(len(m),3)
        self.assertTrue(e)

    def test_social(self):
        for q in ("hello!","Hey, how are you today?","How are you?","Thanks!"):
            self.assertTrue(conversational_reply(q))
        self.assertIsNone(conversational_reply("Hello, how do I use BMW lane assist?"))
        import json
        from environment import ROOT
        manuals=json.loads((ROOT/"manuals.json").read_text())
        route=resolve("What if it stops?",[{"role":"user","content":[{"text":"When is BMW Lane Change Assistant available?"}]},{"role":"user","content":"How are you?"}],manuals)
        self.assertEqual(route["manual_ids"],["bmw_adas_2024"])
        self.assertNotIn("how are you",route["query"].lower())
