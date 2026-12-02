"""The plain-text patient file: reading, writing, and the round trip between them.

The file holds no calendar dates (IRB): times are the day of therapy (Day 1 =
the day of the first dose) and a clock time; age is years, months and days.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import vankedoodle as vd
from vankedoodle import casefile as cf

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_TXT = ROOT / "example_case.txt"
EXAMPLE_JSON = ROOT / "example_case.json"


def _auc(request, model="smit2021"):
    req = {**request, "options": {"model": model, "series": False}}
    return vd.evaluate(req)["results"][0]["current"]["auc24"]


def test_example_file_matches_the_json_example():
    from_txt = vd.read_case_text(EXAMPLE_TXT.read_text(encoding="utf8"))
    assert from_txt["options"]["model"] == "smit2021"
    assert from_txt["patient"]["age_years"] == pytest.approx(7.0)
    assert "birthdate" not in from_txt["patient"]
    assert [d["time"] for d in from_txt["doses"]] == [8.0, 16.0, 24.0, 32.0, 40.0]
    assert [l["time"] for l in from_txt["levels"]] == [31.5, 34.0, 39.5]
    as_json = json.loads(EXAMPLE_JSON.read_text(encoding="utf8"))
    assert _auc(from_txt) == pytest.approx(_auc(as_json), rel=1e-9)


def test_example_files_hold_no_dates():
    import re
    for path in (EXAMPLE_TXT, EXAMPLE_JSON):
        assert not re.search(r"\d{1,4}[/-]\d{1,2}[/-]\d{1,4}", path.read_text(encoding="utf8"))


def test_writing_and_reading_round_trip_exactly():
    text = EXAMPLE_TXT.read_text(encoding="utf8")
    again = vd.write_case_text(vd.read_case_text(text))
    assert again == text
    assert vd.read_case_text(again) == vd.read_case_text(text)


def test_therapy_time_helpers():
    assert cf.therapy_hours(1, 8) == 8.0
    assert cf.therapy_hours(3, 14, 30) == 62.5
    assert cf.day_and_clock(62.5) == (3, "14:30")
    assert cf.day_and_clock(23.9999) == (2, "00:00")         # rounds to the minute
    assert cf.format_therapy_time(31.5) == "Day 2 07:30"
    with pytest.raises(ValueError):
        cf.therapy_hours(0, 8)
    with pytest.raises(ValueError):
        cf.therapy_hours(1, 24)


@pytest.mark.parametrize("text,days", [
    ("2 y 3 m 15 d", 2 * 365.25 + 3 * 365.25 / 12 + 15),
    ("18 months", 18 * 365.25 / 12),
    ("3 weeks 2 days", 23.0),
    ("7", 7 * 365.25),
    ("2y 3m", 2 * 365.25 + 3 * 365.25 / 12),
])
def test_age_is_read_in_years_months_days(text, days):
    r = vd.read_case_text(f"Age: {text}\nWeight (kg): 12\nHeight (cm): 85\n"
                          "Creatinine (mg/dL): 0.3\n[Doses]\n1 08:00 150 1\n")
    assert r["patient"]["postnatal_age_days"] == pytest.approx(days)
    assert r["patient"]["age_years"] == pytest.approx(days / 365.25)


def test_age_in_days_from_the_key_unit():
    r = vd.read_case_text("Age (days): 12\nWeight (kg): 3\nHeight (cm): 50\n"
                          "Creatinine (mg/dL): 0.6\nGestational age (weeks): 36\n"
                          "[Doses]\n1 08:00 45 1\n")
    assert r["patient"]["postnatal_age_days"] == 12.0


def test_age_parts_round_trip():
    for y, m, d in [(0, 0, 3), (0, 5, 20), (2, 3, 15), (16, 11, 30)]:
        assert cf.age_parts(cf.age_days_from_parts(y, m, d)) == (y, m, d)


def test_a_regular_schedule_is_written_dose_by_dose():
    req = {"patient": {"age_years": 7, "weight_kg": 23, "height_cm": 122,
                       "scr_mg_dl": 0.33},
           "regimen": {"dose_mg": 450, "interval_h": 8, "n_doses": 3, "infusion_h": 1,
                       "start": 22.0},
           "levels": [{"time": 45.5, "conc_mg_l": 6.2}],
           "options": {"model": "xu2026"}}
    text = vd.write_case_text(req)
    back = vd.read_case_text(text)
    assert [d["time"] for d in back["doses"]] == [22.0, 30.0, 38.0]
    assert "2      06:00  450" in text
    assert back["levels"] == [{"time": 45.5, "conc_mg_l": 6.2}]
    assert back["options"]["model"] == "xu2026"


HAND_WRITTEN = """\
patient id: bed 4
AGE: 7 years
sex: male
weight: 23
height (cm): 122
creatinine (µmol/L): 29
gestational age (weeks):
model: SMIT2021

[doses]
1, 08:00, 450, 1
D1\t16:00\t450
Day 2 00:00 450 1.5   # a slower infusion

[ Levels ]
day2 07:30 6.2
"""


def test_reading_is_forgiving():
    r = vd.read_case_text(HAND_WRITTEN)
    assert r["case_id"] == "bed 4"
    p = r["patient"]
    assert p == {"age_years": 7.0, "postnatal_age_days": 7 * 365.25, "sex": "M",
                 "weight_kg": 23.0, "height_cm": 122.0, "scr_umol_l": 29.0}
    assert r["options"]["model"] == "smit2021"
    assert [d["time"] for d in r["doses"]] == [8.0, 16.0, 24.0]
    assert [d["infusion_h"] for d in r["doses"]] == [1.0, 1.0, 1.5]   # default of 1 h
    assert r["levels"] == [{"time": 31.5, "conc_mg_l": 6.2}]
    assert vd.evaluate({**r, "options": {"model": "smit2021", "series": False}})["ok"]


def test_dates_are_refused():
    text = """Birthdate: 2016-05-15
Height: 140.0
Weight: 35.0
Creatinine: 0.5

[Doses]
2026-09-20 08:00, 500, 1.0
09/20/2026 16:00 500 1

[Levels]
2 07:30 9.5
"""
    with pytest.raises(vd.CaseFileError) as err:
        vd.read_case_text(text)
    problems = err.value.problems
    assert any(p.startswith("Line 1:") and "birthdates are not allowed" in p for p in problems)
    assert any(p.startswith("Line 7:") and "calendar dates" in p for p in problems)
    assert any(p.startswith("Line 8:") and "calendar dates" in p for p in problems)
    assert "Missing 'Age'" not in problems          # already reported on line 1


def test_every_problem_is_reported_with_its_line():
    bad = """Age: 2 parsecs
Weight (lb): 50
Model: smith
[Doses]
1 8:00
1 25:00 450
0 08:00 450
[Levels]
2 07:30 abc
[Notes]
"""
    with pytest.raises(vd.CaseFileError) as err:
        vd.read_case_text(bad)
    problems = err.value.problems
    assert problems[0].startswith("Line 1:") and "unit" in problems[0]
    assert any(p.startswith("Line 2:") and "kg" in p for p in problems)
    assert any(p.startswith("Line 3:") and "smit2021" in p for p in problems)
    assert any(p.startswith("Line 5:") and "dose" in p for p in problems)
    assert any(p.startswith("Line 6:") and "HH:MM" in p for p in problems)
    assert any(p.startswith("Line 7:") and "Day 1" in p for p in problems)
    assert any(p.startswith("Line 9:") and "not a number" in p for p in problems)
    assert any(p.startswith("Line 10:") and "section" in p for p in problems)
    # a field already reported as bad is not reported again as missing
    assert "Missing 'Age'" not in problems
    assert "Missing 'Height (cm)'" in problems


def test_writing_needs_hours_and_an_age():
    with pytest.raises(ValueError, match="age"):
        vd.write_case_text({"patient": {"weight_kg": 20}})
    with pytest.raises(ValueError, match="Birthdates"):
        vd.write_case_text({"patient": {"birthdate": "2019-01-01", "weight_kg": 20}})
    with pytest.raises(ValueError, match="Calendar dates"):
        vd.write_case_text({"patient": {"age_years": 7, "weight_kg": 20,
                                        "height_cm": 110, "scr_mg_dl": 0.3},
                            "doses": [{"time": "2026-03-02 08:00", "amount_mg": 400}]})


def test_gestational_age_is_kept_when_given():
    req = {"patient": {"postnatal_age_days": 10, "weight_kg": 3.4, "height_cm": 50,
                       "scr_mg_dl": 0.6, "gestational_age_weeks": 34},
           "doses": [{"time": 8.0, "amount_mg": 50, "infusion_h": 1}]}
    text = vd.write_case_text(req)
    assert "Gestational age (weeks): 34" in text
    assert "Age: 0 y 0 m 10 d" in text
    back = vd.read_case_text(text)["patient"]
    assert back["gestational_age_weeks"] == 34.0
    assert back["postnatal_age_days"] == pytest.approx(10.0)
