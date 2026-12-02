"""A plain-text patient file that can be written and edited by hand.

The file holds everything specific to one patient: age and the other
covariates, the population model to use, and every vancomycin dose and level,
each on its own line. ``read_case_text`` turns it into a request for
:func:`vankedoodle.evaluate`; ``write_case_text`` turns a request back into the
same format, so a file can be loaded, added to, and saved again.

**No calendar dates.** Times are the day of therapy (Day 1 = the day of the
first dose) and a 24-hour clock time; age is years, months and days. Dates are
refused with a message saying what to write instead. Internally a time is the
number of hours since midnight at the start of Day 1, so Day 1 08:00 is hour 8
and Day 3 14:30 is hour 62.5.

Example::

    # VankeDoodle patient file
    Patient ID: example
    Age: 7 y 0 m 0 d
    Sex: M
    Weight (kg): 23
    Height (cm): 122
    Creatinine (mg/dL): 0.33
    Model: smit2021

    [Doses]
    # Day  Time   Dose (mg)  Infusion (h)
    1      08:00  450        1
    1      16:00  450        1

    [Levels]
    # Day  Time   Level (mg/L)
    2      07:30  6.2

Reading is forgiving: keys are case-insensitive and their units optional,
values may be separated by spaces, tabs or commas, a day may be written 3, D3
or Day3, age may be "2 y 3 m 15 d", "18 months" or "Age (days): 12", and
infusion time defaults to one hour. Every problem found is reported together,
with its line number.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .models import MODELS

TIME_FORMAT = "%H:%M"
DEFAULT_INFUSION_H = 1.0
DAYS_PER_YEAR = 365.25
DAYS_PER_MONTH = DAYS_PER_YEAR / 12.0

__all__ = ["CaseFileError", "read_case_text", "write_case_text",
           "therapy_hours", "day_and_clock", "format_therapy_time",
           "age_days_from_parts", "age_parts", "format_age"]


class CaseFileError(ValueError):
    """A patient file that could not be read; the message lists every problem,
    each with its line number."""

    def __init__(self, problems: List[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


# ----------------------------------------------------------------------------
# therapy time and age (no calendar dates anywhere)
# ----------------------------------------------------------------------------
def therapy_hours(day: int, hour: int, minute: int = 0) -> float:
    """Hours since midnight at the start of Day 1 (the day of the first dose)."""
    if int(day) != day or day < 1:
        raise ValueError(f"day {day!r} must be a whole number, 1 or more (Day 1 = first dose)")
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"{hour:02d}:{minute:02d} is not a 24-hour time")
    return (int(day) - 1) * 24.0 + hour + minute / 60.0


def day_and_clock(hours: float) -> Tuple[int, str]:
    """(day of therapy, "HH:MM") for hours since the start of Day 1, to the minute."""
    total = int(round(float(hours) * 60.0))
    day, minutes = divmod(total, 24 * 60)
    return day + 1, f"{minutes // 60:02d}:{minutes % 60:02d}"


def format_therapy_time(hours: float) -> str:
    """'Day 3 14:30'."""
    day, clock = day_and_clock(hours)
    return f"Day {day} {clock}"


def age_days_from_parts(years: float = 0, months: float = 0, days: float = 0) -> float:
    """Age in days from years, months and days (a month = 1/12 of 365.25 days)."""
    if min(years, months, days) < 0:
        raise ValueError("age parts cannot be negative")
    return float(years) * DAYS_PER_YEAR + float(months) * DAYS_PER_MONTH + float(days)


def age_parts(age_days: float) -> Tuple[int, int, int]:
    """Whole (years, months, days) for an age in days; the inverse of
    :func:`age_days_from_parts` to the nearest day."""
    total = max(0.0, float(age_days))
    years = int(total // DAYS_PER_YEAR)
    rest = total - years * DAYS_PER_YEAR
    months = int(rest // DAYS_PER_MONTH)
    days = int(round(rest - months * DAYS_PER_MONTH))    # 0-30
    return years, months, days


def format_age(age_days: float) -> str:
    """'2 y 3 m 15 d'."""
    y, m, d = age_parts(age_days)
    return f"{y} y {m} m {d} d"


_AGE_UNITS = {"y": "y", "yr": "y", "yrs": "y", "year": "y", "years": "y",
              "m": "m", "mo": "m", "mos": "m", "month": "m", "months": "m",
              "w": "w", "wk": "w", "wks": "w", "week": "w", "weeks": "w",
              "d": "d", "day": "d", "days": "d"}


def _parse_age(value: str, unit: str) -> float:
    """Age in days from '2 y 3 m 15 d', '18 months', '7.5' (unit from the key)."""
    text = value.strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        u = _AGE_UNITS.get(unit.strip().lower(), "y" if not unit else None)
        if u is None:
            raise ValueError(f"age unit '{unit}' not understood (use years, months, weeks or days)")
        parts = [(float(text), u)]
    else:
        parts = []
        for num, word in re.findall(r"(\d+(?:\.\d+)?)\s*([a-z]+)", text):
            if word not in _AGE_UNITS:
                raise ValueError(f"'{word}' in the age is not a unit (use y, m, w or d)")
            parts.append((float(num), _AGE_UNITS[word]))
        leftover = re.sub(r"(\d+(?:\.\d+)?)\s*([a-z]+)", "", text).strip(" ,")
        if not parts or leftover:
            raise ValueError(f"age '{value}' not understood (write it like 2 y 3 m 15 d)")
    total = {"y": 0.0, "m": 0.0, "w": 0.0, "d": 0.0}
    for num, u in parts:
        total[u] += num
    return age_days_from_parts(total["y"], total["m"], total["d"] + 7.0 * total["w"])


# ----------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------
_SECTIONS = {"doses": "doses", "dose": "doses", "levels": "levels", "level": "levels",
             "concentrations": "levels", "patient": "patient"}
_DATE_LIKE = re.compile(r"\d{1,4}[/-]\d{1,2}([/-]\d{1,4})?")
NO_DATES = ("calendar dates are not allowed; use the day of therapy instead "
            "(Day 1 = the day of the first dose), e.g. '2  07:30'")


def _parse_day(text: str) -> int:
    t = text.strip()
    if _DATE_LIKE.fullmatch(t):
        raise ValueError(NO_DATES)
    m = re.fullmatch(r"(?:d|day)?\s*(\d+)", t, flags=re.I)
    if not m:
        raise ValueError(f"'{text}' is not a day of therapy (use 1, 2, 3 ...)")
    day = int(m.group(1))
    if day < 1:
        raise ValueError("days start at 1 (Day 1 = the day of the first dose)")
    return day


def _parse_time(text: str) -> Tuple[int, int]:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", text.strip())
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        raise ValueError(f"'{text}' is not a time (use 24-hour HH:MM)")
    return int(m.group(1)), int(m.group(2))


def _number(text: str, what: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{what} '{text}' is not a number") from None
    if value <= 0:
        raise ValueError(f"{what} must be greater than zero")
    return value


def _fields(line: str) -> List[str]:
    return [f for f in re.split(r"[,\t ]+", line.strip()) if f]


def _timed_row(line: str, n_values: int, names: Tuple[str, ...]) -> Tuple[float, List[float]]:
    """Day, time and up to ``n_values`` numbers from one line; the time as hours
    since the start of Day 1."""
    parts = _fields(line)
    if parts and (_DATE_LIKE.fullmatch(parts[0]) or any(_DATE_LIKE.fullmatch(p) for p in parts[:2])):
        raise ValueError(NO_DATES)
    if len(parts) >= 2 and re.fullmatch(r"day", parts[0], flags=re.I):
        parts = [parts[0] + parts[1]] + parts[2:]          # "Day 3 08:00"
    if len(parts) < 3:
        raise ValueError(f"expected a day, a time and {names[0]}")
    day = _parse_day(parts[0])
    hh, mm = _parse_time(parts[1])
    values = parts[2:]
    if len(values) > n_values:
        raise ValueError(f"too many values; expected {' and '.join(names)}")
    return therapy_hours(day, hh, mm), [_number(v, n) for v, n in zip(values, names)]


def _model_name(text: str) -> str:
    wanted = text.strip().lower()
    for name in MODELS:
        if name.lower() == wanted:
            return name
    raise ValueError(f"unknown model '{text.strip()}' (choose from {', '.join(sorted(MODELS))})")


def read_case_text(text: str) -> Dict[str, Any]:
    """Read a patient file into a request for :func:`vankedoodle.evaluate`.

    Raises :class:`CaseFileError` listing every problem, each with its line number.
    """
    patient: Dict[str, Any] = {}
    options: Dict[str, Any] = {}
    doses: List[Dict[str, Any]] = []
    levels: List[Dict[str, Any]] = []
    case_id: Optional[str] = None
    problems: List[str] = []
    attempted = set()          # fields given, even if their value was rejected
    dose_lines = 0
    section = "patient"

    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        header = re.fullmatch(r"\[\s*([A-Za-z ]+?)\s*\]", line)
        if header:
            key = header.group(1).lower()
            if key not in _SECTIONS:
                problems.append(f"Line {number}: unknown section [{header.group(1)}] "
                                "(use [Doses] or [Levels])")
                section = "unknown"
            else:
                section = _SECTIONS[key]
            continue
        try:
            if section == "patient":
                if ":" not in line:
                    raise ValueError("expected 'Name: value'")
                key, value = (s.strip() for s in line.split(":", 1))
                unit = (re.search(r"\(([^)]*)\)", key) or [None, ""])[1].lower()
                key = re.sub(r"\([^)]*\)", "", key).strip().lower()
                if not value:
                    continue                                  # left blank on purpose
                attempted.add({"scr": "creatinine", "serum creatinine": "creatinine",
                               "postnatal age": "age", "birthdate": "age", "birth date": "age",
                               "date of birth": "age", "dob": "age"}.get(key, key))
                if key in ("patient id", "patient", "id", "case id", "label", "name"):
                    case_id = value
                elif key in ("birthdate", "birth date", "date of birth", "dob"):
                    raise ValueError("birthdates are not allowed; give the age instead, "
                                     "e.g. 'Age: 2 y 3 m 15 d'")
                elif key in ("age", "postnatal age"):
                    days = _parse_age(value, unit)
                    patient["age_years"] = days / DAYS_PER_YEAR
                    patient["postnatal_age_days"] = days
                elif key == "weight":
                    if unit not in ("", "kg"):
                        raise ValueError(f"weight must be in kg, not {unit}")
                    patient["weight_kg"] = _number(value, "Weight")
                elif key == "height":
                    if unit not in ("", "cm"):
                        raise ValueError(f"height must be in cm, not {unit}")
                    patient["height_cm"] = _number(value, "Height")
                elif key == "sex":
                    sex = value.strip().upper()[:1]
                    if sex not in ("M", "F"):
                        raise ValueError(f"sex '{value}' should be M or F")
                    patient["sex"] = sex
                elif key in ("creatinine", "scr", "serum creatinine"):
                    v = _number(value, "Creatinine")
                    if "umol" in unit or "µmol" in unit or "μmol" in unit:
                        patient["scr_umol_l"] = v
                    else:
                        patient["scr_mg_dl"] = v
                elif key in ("gestational age", "ga"):
                    patient["gestational_age_weeks"] = _number(value, "Gestational age")
                elif key == "model":
                    options["model"] = _model_name(value)
                else:
                    raise ValueError(f"unknown field '{key}'")
            elif section == "doses":
                dose_lines += 1
                hours, vals = _timed_row(line, 2, ("a dose (mg)", "an infusion time (h)"))
                if not vals:
                    raise ValueError("missing the dose (mg)")
                doses.append({"time": hours, "amount_mg": vals[0],
                              "infusion_h": vals[1] if len(vals) > 1 else DEFAULT_INFUSION_H})
            elif section == "levels":
                hours, vals = _timed_row(line, 1, ("a level (mg/L)",))
                if not vals:
                    raise ValueError("missing the level (mg/L)")
                levels.append({"time": hours, "conc_mg_l": vals[0]})
        except ValueError as exc:
            problems.append(f"Line {number}: {exc}")

    for key, field, label in (("age", "age_years", "Age"),
                              ("weight", "weight_kg", "Weight (kg)"),
                              ("height", "height_cm", "Height (cm)")):
        if field not in patient and key not in attempted:
            problems.append(f"Missing '{label}'")
    if ("scr_mg_dl" not in patient and "scr_umol_l" not in patient
            and "creatinine" not in attempted):
        problems.append("Missing 'Creatinine (mg/dL)'")
    if not doses and not dose_lines:
        problems.append("No doses: list them under [Doses]")
    if problems:
        raise CaseFileError(problems)

    request: Dict[str, Any] = {"patient": patient,
                               "doses": sorted(doses, key=lambda d: d["time"]),
                               "levels": sorted(levels, key=lambda l: l["time"]),
                               "options": options}
    if case_id:
        request["case_id"] = case_id
    return request


# ----------------------------------------------------------------------------
# writing
# ----------------------------------------------------------------------------
def _num(x: float) -> str:
    return f"{float(x):g}"


def _hours_of(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("A patient file needs times as hours since the start of Day 1; "
                         f"got {value!r}. Calendar dates are not written.")
    if value < 0:
        raise ValueError("A time falls before Day 1.")
    return float(value)


def _expand_regimen(reg: Mapping) -> List[Dict[str, Any]]:
    start = _hours_of(reg.get("start", 0.0))
    return [{"time": start + i * float(reg["interval_h"]),
             "amount_mg": reg["dose_mg"], "infusion_h": reg.get("infusion_h", 1.0)}
            for i in range(int(reg.get("n_doses", 1)))]


def _age_days(p: Mapping) -> float:
    if p.get("postnatal_age_days") is not None:
        return float(p["postnatal_age_days"])
    if p.get("age_years") is not None:
        return float(p["age_years"]) * DAYS_PER_YEAR
    raise ValueError("A patient file needs the age.")


def _row(hours: float) -> str:
    day, clock = day_and_clock(hours)
    return f"{day:<6} {clock}"


def write_case_text(request: Mapping) -> str:
    """Write a request (as built for :func:`vankedoodle.evaluate`) as a patient file.

    Times must be hours since the start of Day 1 and the patient must carry an
    age; no calendar date is ever written. A regular schedule is written out dose
    by dose, so the file can be edited one dose at a time.
    """
    p = request.get("patient") or {}
    if p.get("birthdate"):
        raise ValueError("Birthdates are not written to a patient file; give the age.")
    age_days = _age_days(p)
    doses = list(request.get("doses") or [])
    if request.get("regimen"):
        doses = _expand_regimen(request["regimen"])
    doses = [{**d, "time": _hours_of(d.get("time", d.get("start")))} for d in doses]
    levels = [{**l, "time": _hours_of(l.get("time"))} for l in request.get("levels") or []]

    lines = ["# VankeDoodle patient file",
             "# Lines starting with # are notes and are ignored.",
             "# No calendar dates: times are the day of therapy (Day 1 = the day of the",
             "# first dose) and a 24-hour HH:MM clock time; age is years, months, days.",
             ""]
    if request.get("case_id"):
        lines.append(f"Patient ID: {request['case_id']}")
    lines.append(f"Age: {format_age(age_days)}")
    if p.get("sex"):
        lines.append(f"Sex: {p['sex']}")
    lines.append(f"Weight (kg): {_num(p['weight_kg'])}")
    lines.append(f"Height (cm): {_num(p['height_cm'])}")
    if p.get("scr_umol_l") is not None and p.get("scr_mg_dl") is None:
        lines.append(f"Creatinine (umol/L): {_num(p['scr_umol_l'])}")
    else:
        lines.append(f"Creatinine (mg/dL): {_num(p['scr_mg_dl'])}")
    if p.get("gestational_age_weeks") is not None:
        lines.append(f"Gestational age (weeks): {_num(p['gestational_age_weeks'])}")
    model = (request.get("options") or {}).get("model")
    if model and model != "all":
        lines.append(f"Model: {model}")

    lines += ["", "[Doses]", "# Day   Time   Dose (mg)  Infusion (h)"]
    for d in sorted(doses, key=lambda d: d["time"]):
        lines.append(f"{_row(d['time'])}  {_num(d.get('amount_mg', d.get('dose_mg'))):<10} "
                     f"{_num(d.get('infusion_h', DEFAULT_INFUSION_H))}")

    lines += ["", "[Levels]", "# Day   Time   Level (mg/L)"]
    for l in sorted(levels, key=lambda l: l["time"]):
        lines.append(f"{_row(l['time'])}  {_num(l['conc_mg_l'])}")
    return "\n".join(lines) + "\n"
