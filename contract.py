"""Single source of truth for extraction prompts and result validation."""
import json
import re

CONTRACT={
    "reasoning":{"type":"string","description":"One sentence","max_sentences":1},
    "customer_name":{"type":"string","nullable":True},
    "product":{"type":"string","nullable":True},
    "issue_type":{"type":"string","allowed":["billing","technical","cancellation","other"]},
    "urgency":{"type":"string","allowed":["urgent","normal","low"]},
    "refund_requested":{"type":"boolean"},
    "amount_inr":{"type":"number","nullable":True},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!","").split())


def build_prompt(text,feedback=""):
    return ("Write only valid JSON following this contract\n"+json.dumps(CONTRACT)+"\n"+
            (feedback+"\n" if feedback else "")+"MESSAGE: "+clean_for_prompt(text))


def parse(raw):
    if not isinstance(raw, str):
        raise ValueError("Expected JSON text")
    result=json.loads(raw,parse_constant=lambda x:(_ for _ in ()).throw(ValueError("Invalid JSON constant")))
    if not isinstance(result,dict):
        raise ValueError("Expected a JSON object")
    return result


def check(result):
    problems=[]
    for key,rule in CONTRACT.items():
        if key not in result:
            problems.append(f"{key} missing")
            continue
        value=result[key]
        if value is None and rule.get("nullable",False):
            continue
        kind=rule["type"]
        valid=(isinstance(value,str) if kind=="string" else isinstance(value,bool) if kind=="boolean"
               else isinstance(value,(int,float)) and not isinstance(value,bool))
        if not valid:
            problems.append(f"{key} wrong type")
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"{key} not in allowed values")
        elif "max_sentences" in rule:
            sentences=[part for part in re.split(r"(?<=[.!?])\s+",value.strip()) if part]
            if not 1<=len(sentences)<=rule["max_sentences"]:
                problems.append(f"{key} must contain one sentence")
    return problems
