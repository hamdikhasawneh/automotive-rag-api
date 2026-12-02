import json
import unittest
from pathlib import Path

from grounding import (source_blocks, evaluate_selection, merge_spans,
                       materialize, quantity_supported, requested_parts)
from pipeline import Pipeline, latest_corpus


class SourceIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=latest_corpus()
        cls.units=cls.data["units"]

    def unit(self, vehicle,page,text):
        return next(u for u in self.units if vehicle in u["manual_id"] and
                    u["pdf_page"]==page and text in u["text"])

    def test_columns_and_region(self):
        import pymupdf
        u=self.unit("mache",16,"owner’s wallet")
        manual=next(m for m in self.data["manuals"] if m["manual_id"]==u["manual_id"])
        page=pymupdf.open(manual["path"])[15]
        self.assertIn("owner’s wallet"," ".join(page.get_text(clip=pymupdf.Rect(u["bbox"])).split()))
        self.assertLess(u["bbox"][2],290)
        self.assertRegex(u["text"],r"five seconds of each other\.$")
        self.assertNotRegex(u["text"],r"alarm|MyKey")

    def test_toyota_qualified(self):
        u=self.unit("toyota",19,"broken white line")
        self.assertIn("qualifier_region",u)
        self.assertTrue(all("If equipped" in b["text"] for b in source_blocks({"E":u}).values()))

    def test_uncertain_tail_not_displayed(self):
        u=self.unit("toyota",11,"depressed further")
        self.assertFalse(any(b["text"].endswith("Further") for b in source_blocks({"E":u}).values()))

    def test_table_footnote(self):
        u=next(u for u in self.units if "bronco" in u["manual_id"] and u["pdf_page"]==16
               and "NORMAL" in u["text"].upper() and "4L is selected" in u["text"])
        self.assertNotIn("Automatically engaged",u["text"])


class Grounding(unittest.TestCase):
    def setUp(self):
        self.u={"E1":dict(manual_id="a",section="Door",text="The key must be carried. Unlocking doors: Grip the handle. The door opens. Locking doors: Touch the sensor.",pdf_pages=[4],manual_name="A",unit_id="A1"),
                "E2":dict(manual_id="b",section="Lamp",text="Switch on the lamp. Note: Only in poor visibility. If equipped.",pdf_pages=[6],manual_name="B",unit_id="B1")}
        self.b=source_blocks(self.u)
        self.route=dict(manual_ids=["a","b"],query="Compare the vehicles",comparison=True)
        self.p=object.__new__(Pipeline)
        self.p.manual_by_id={k:dict(name=k,vehicle=k) for k in ["a","b"]}

    def test_relevant_operation_only(self):
        text=self.b["E1_2"]["text"]
        self.assertIn("key must be carried",text)
        self.assertNotIn("Touch the sensor",text)

    def test_warning_qualification(self):
        self.assertIn("Only in poor visibility. If equipped.",self.b["E2_1"]["text"])

    def test_duplicate_overlap(self):
        self.assertEqual(merge_spans([(2,6),(0,4),(0,4)]),[(0,6)])
        c,_=materialize({"a":["E1_1","E1_2","E1_2"]},self.b,self.u,self.route)
        self.assertEqual(c[0]["text"].count("must be carried"),1)

    def test_independent_ownership(self):
        c,e,m=evaluate_selection({"a":{"part1":["E2_1"]},"b":{"part1":["E2_1"]}},["compare"],self.b,self.u,self.route)
        self.assertEqual([x["manual_id"] for x in c],["b"])
        self.assertTrue(e and m)
        ans,refs,status=self.p._format_answer(self.route,self.u,c,True,e)
        self.assertIn("a: insufficient evidence",ans)
        self.assertEqual(refs[0]["pdf_pages"],[6])

    def test_multipart(self):
        parts=requested_parts("Where is the switch and what happens if I press it?")
        _,_,missing=evaluate_selection({"a":{"part1":["E1_2"]}},parts,self.b,self.u,dict(manual_ids=["a"]))
        self.assertEqual([x["part"] for x in missing],[parts[1]])

    def test_complete_comparison_and_citations(self):
        c,e,m=evaluate_selection({"a":{"part1":["E1_2"]},"b":{"part1":["E2_1"]}},["compare"],self.b,self.u,self.route)
        ans,refs,status=self.p._format_answer(self.route,self.u,c,bool(m),e)
        self.assertEqual(status,"grounded_answer")
        self.assertNotIn("every requested detail",ans)
        self.assertEqual([(r["manual_id"],r["pdf_pages"]) for r in refs],[("a",[4]),("b",[6])])

    def test_wrong_quantity(self):
        self.assertFalse(quantity_supported("What driving range is guaranteed?", "Travel is estimated at 200 miles."))
        self.assertFalse(quantity_supported("What wheel torque?", "Adjust within 5 seconds."))
        self.assertFalse(quantity_supported("How long must I wait for the wipers?", "Hold the window switch for five seconds."))
        self.assertTrue(quantity_supported("What wheel torque?", "Tighten the wheel to 110 Nm."))
