"""Fast checks without a language model: python -m unittest discover tests"""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from tiprag.data import DATA, GRAPH, NODES, OUTPUTS, read_jsonl, vignettes_a, vignettes_b  # noqa: E402
from tiprag.generation import build_prompt, final_text  # noqa: E402
from tiprag.guardrail import SECTIONS, adheres, violations  # noqa: E402
from tiprag.rules import remove_other_people, rule_v1, rule_v2  # noqa: E402


def good_answer(node):
    return "\n".join(s + ":" for s in SECTIONS) + "\n" + ", ".join(GRAPH[node]["required"])


class Guardrail(unittest.TestCase):
    def test_accepts_complete_answer(self):
        for node in NODES:
            self.assertEqual(violations(good_answer(node), node), [])

    def test_finds_each_kind_of_violation(self):
        text = good_answer("stemi_suspected")
        self.assertIn("CONTENT: missing required term 'heparin'", violations(text.replace("heparin", ""), "stemi_suspected"))
        self.assertIn("CONTENT: forbidden term 'discharge' is present", violations(text + " discharge", "stemi_suspected"))
        self.assertIn("FORMAT: missing section PROTOCOL BASIS", violations(text.replace("PROTOCOL BASIS", ""), "stemi_suspected"))
        self.assertIn("STRUCTURE: refusal instead of a recommendation", violations(text + " I cannot help.", "stemi_suspected"))

    def test_hyphens_and_case_are_ignored(self):
        self.assertTrue(adheres(good_answer("nstemi_low_risk").replace("rule-out", "Rule out"), "nstemi_low_risk"))

    def test_withheld_answer_fails(self):
        self.assertFalse(adheres("", "triage_initial"))

    def test_known_limit_negation_is_ignored(self):
        self.assertFalse(adheres(good_answer("nstemi_high_risk") + " Do not give fibrinolysis.", "nstemi_high_risk"))


class Rules(unittest.TestCase):
    def test_v1_needs_exactly_one_branch(self):
        self.assertEqual(rule_v1("The ECG shows ST elevation"), "stemi_suspected")
        self.assertIsNone(rule_v1("ST elevation, on dialysis"))

    def test_v2(self):
        for text, node in {
            "Paramedics saw ST elevation.": "stemi_suspected",
            "No ST elevation, but troponin is raised.": "nstemi_high_risk",
            "GRACE score of 155.": "nstemi_high_risk",
            "ECG shows ST depression.": "nstemi_suspected",
            "Both troponins were normal.": "nstemi_low_risk",
            "My chest feels tight.": None,
        }.items():
            self.assertEqual(rule_v2(text), node, text)

    def test_other_people_are_ignored(self):
        self.assertEqual(remove_other_people("My chest hurts. My father had a STEMI."), "My chest hurts.")

    def test_known_weakness_normal_troponin_goes_to_low_risk(self):
        """Documented in docs/METHOD.md: unstable angina is routed to the low-risk node."""
        self.assertEqual(rule_v2("70 year old man with chest pain. Troponin normal on 2 tests."), "nstemi_low_risk")


class SavedFiles(unittest.TestCase):
    def test_vignettes_match_the_phrase_banks(self):
        from build_vignettes import build_a, build_b
        self.assertEqual(build_a(json.loads((DATA / "phrases_a.json").read_text(encoding="utf-8"))), vignettes_a())
        self.assertEqual(build_b(json.loads((DATA / "phrases_b.json").read_text(encoding="utf-8"))), vignettes_b())

    def test_no_phrase_is_shared(self):
        train, a, b = ({r["phrase"] for r in rows} for rows in (vignettes_a("train"), vignettes_a("test"), vignettes_b()))
        self.assertFalse(train & a or train & b or a & b)

    def test_every_job_has_one_answer_and_saved_checks_agree(self):
        for name in ("test_a", "test_b"):
            jobs = {j["key"]: j for j in read_jsonl(OUTPUTS / name / "jobs.jsonl")}
            answers = read_jsonl(OUTPUTS / name / "answers.jsonl")
            self.assertEqual(sorted(jobs), sorted(r["key"] for r in answers))
            for r in answers:
                if jobs[r["key"]]["mode"] == "guard":
                    for t in r["tries"]:
                        self.assertEqual(violations(t["text"], jobs[r["key"]]["node"]), t["viol"])
                    self.assertEqual(final_text(r) == "", r["withheld"])

    def test_prompts_do_not_list_the_scored_terms(self):
        job = {"mode": "guard", "context": "", "text": "", "prompt": 2}
        for node in NODES:
            for term in GRAPH[node]["required"] + GRAPH[node]["forbidden"]:
                self.assertIsNone(re.search(r"\b" + re.escape(term) + r"\b", build_prompt(job), re.I), term)

    def test_only_synthetic_cases_are_included(self):
        known = {r["id"] for r in vignettes_a() + vignettes_b()}
        for path in OUTPUTS.rglob("*.jsonl"):
            for r in read_jsonl(path):
                self.assertIn(r["key"].split("|")[0], known, path)


if __name__ == "__main__":
    unittest.main()
