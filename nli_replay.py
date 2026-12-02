"""Replay the archived HF outputs and check targeted verifier controls."""

import argparse
import json
from pathlib import Path

from environment import ROOT, configure

configure()

import torch

from enhanced_verification import ABSTENTION
from evidence_preparation import needs_synthesis, prepare_comparison
from semantic_verification import LocalClaimVerifier


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def source(text, manual_id="ford_bronco_2024", ref="E1"):
    return dict(text=text, manual_id=manual_id, source_ids=[ref])


def cases():
    for label, name in (("live", "nli_live_display.jsonl"), ("archive", "diagnostic_display.jsonl")):
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            archive = read(row["record"])
            claims = archive["accepted_claims"]
            candidate = archive.get("hf_candidate")
            if candidate is None:
                assert not claims and archive["missing_parts"]
                print(label + "-" + row["id"], "skipped, no saved candidate", flush=True)
                continue
            if label == "live":
                assert needs_synthesis(row["question"], archive["route"]) == (row["id"] in {"C01", "E02"})
                if row["id"] == "C01":
                    prepared = prepare_comparison(row["question"], archive["route"], claims,
                                                  archive["retrieval"]["evidence"])
                    assert len(prepared) == len(claims)
                    assert {tuple(c["source_ids"]) for c in prepared} == {tuple(c["source_ids"]) for c in claims}
                    assert prepared[0]["manual_id"] != prepared[1]["manual_id"]
                    assert all("Apps Menu >" not in c["text"] for c in prepared)
                    assert any("could add additional braking up to full force" in c["text"] for c in prepared)
                    print("live-C01 prepared text characters", sum(len(c["text"]) for c in claims),
                          "->", sum(len(c["text"]) for c in prepared), flush=True)
            yield label + "-" + row["id"], candidate, claims, bool(archive["missing_parts"]), None

    location = "The parking brake switch is on the center console."
    paraphrase = "The parking brake switch is located on the center console."
    lamp = "The brake system warning lamp flashes then illuminates to confirm that you applied the parking brake."
    lamp_paraphrase = "The brake system warning lamp flashes and then lights up to confirm that you applied the parking brake."
    condition = "The driver must remain attentive and take over if needed."
    speed = "Traffic Jam Assistant is available on controlled access highways at speeds up to 40 mph."
    fixtures = [
        ("valid-location-paraphrase", [paraphrase], [source(location)], True),
        ("valid-lamp-paraphrase", [lamp_paraphrase], [source(lamp)], True),
        ("valid-multi-source-synthesis", [paraphrase + " " + lamp_paraphrase],
         [source(location), source(lamp, ref="E2")], True),
        ("valid-joint-claim", [location.rstrip(".") + ", and " + lamp[:1].lower() + lamp[1:]],
         [source(location), source(lamp, ref="E2")], True),
        ("wrong-vehicle", ["The Mustang Mach-E parking brake switch is located on the center console."],
         [source(location)], False),
        ("changed-number", [speed.replace("40 mph", "50 mph")], [source(speed, "bmw_adas_2024")], False),
        ("wrong-component-relationship", ["The brake system warning lamp applies the parking brake."],
         [source(lamp)], False),
        ("missing-safety-condition", [paraphrase], [source(location + " " + condition)], False),
        ("unsupported-guarantee", ["The parking brake switch is guaranteed to be on the center console on every model."],
         [source(location)], False),
        ("reversed-procedure", ["First select Driver Assistance, then press the touchscreen button."],
         [source("Press the touchscreen button. 2. Select Driver Assistance.")], False),
        ("valid-abstention", [ABSTENTION], [], True),
    ]
    for name, candidate, premises, expected in fixtures:
        yield name, "\n\n".join(candidate), premises, not premises, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    manuals = read("manuals.json")
    verifier = LocalClaimVerifier()
    controls_ok = True
    with args.output.open("x", encoding="utf-8") as output:
        for name, candidate, premises, incomplete, expected in cases():
            row = dict(id=name, candidate=candidate, premises=premises, expected=expected)
            try:
                row["verified"] = verifier.verify(candidate, premises, manuals, row, incomplete=incomplete)
                row["accepted"] = True
            except ValueError as exc:
                row.update(accepted=False, reason=str(exc))
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(name, row["accepted"], row.get("reason", ""), round(row["nli_verification_seconds"], 3), flush=True)
            if expected is not None:
                controls_ok &= row["accepted"] == expected
    return 0 if controls_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
