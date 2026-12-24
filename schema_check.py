"""Validation reports faults without changing incoming records."""
SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def missing(value):
    return value is None or (isinstance(value, str) and value.strip() in ("", "NA", "null", "None"))


def safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def validate_record(record, schema):
    errors = []
    for field, rules in schema.items():
        value = record.get(field)
        if missing(value):
            if rules.get("required"):
                errors.append((field, "required"))
            continue
        kind = rules["type"]
        value = safe_int(value) if kind == "int" else safe_float(value) if kind == "float" else value
        if value is None or (kind == "str" and not isinstance(value, str)):
            errors.append((field, "type"))
            continue
        if "min" in rules and value < rules["min"]:
            errors.append((field, "min"))
        if "max" in rules and value > rules["max"]:
            errors.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            errors.append((field, "allowed"))
    return errors
