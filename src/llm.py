"""Step 7 -- turn a SHAP explanation into text that a non-expert can understand.

The pipeline for one person, in four functions:

    facts = explanation_facts(row)         Python: prediction + top features, already in words
    text, s = ask_llm(build_messages(facts))  local LLM: rephrases the facts, nothing else
    check = check_faithfulness(text, facts)    Python: did the text stay true to the facts?
    template_text(facts)                    same facts in fixed sentences, no LLM (reference)

Why this split? A 3B model invents easily: in a first test without facts, llama3.2 explained a
low-income prediction by "in Mexico ... family responsibilities are often prioritized", a
stereotype the model never used, and said being married lowers income while SHAP says it
raises it. So the LLM never interprets numbers itself: it receives finished facts and is only
asked to write. The checker then measures how often it still drifts.

No Dagster here: the Streamlit page imports this module and explains a person live, on demand.
"""
import re
import time

import numpy as np
import pandas as pd
from openai import OpenAI

from src import config as C

# --------------------------------------------------------------------------- readable words
# Column names and raw codes of the Adult data ("Machine-op-inspct", "education-num = 4") mean
# nothing to a reader, nor to the LLM. These are translations, not modelling choices.
FEATURE_NAMES = {
    "workclass": "type of employer",
    "marital-status": "marital status",
    "occupation": "occupation",
    "relationship": "role in the household",
    "race": "race",
    "native-country": "country of birth",
    "education-num": "education",
    "capital-gain": "capital gains",
    "capital-loss": "capital losses",
    "hours-per-week": "working hours",
    "age_bin": "age group",
    "sex_bin": "sex",
}

# education-num is the rank of the (dropped) education column, see adult.names.
EDUCATION = {
    1: "preschool", 2: "1st-4th grade", 3: "5th-6th grade", 4: "7th-8th grade", 5: "9th grade",
    6: "10th grade", 7: "11th grade", 8: "12th grade, no diploma", 9: "high-school graduate",
    10: "some college", 11: "vocational associate degree", 12: "academic associate degree",
    13: "bachelor's degree", 14: "master's degree", 15: "professional school", 16: "doctorate",
}

VALUE_WORDS = {
    "marital-status": {
        "Married-civ-spouse": "married", "Never-married": "never married", "Divorced": "divorced",
        "Separated": "separated", "Widowed": "widowed",
        "Married-spouse-absent": "married, spouse absent", "Married-AF-spouse": "married to a soldier",
    },
    "occupation": {
        "Adm-clerical": "administrative clerk", "Armed-Forces": "armed forces",
        "Craft-repair": "craft or repair worker", "Exec-managerial": "executive or manager",
        "Farming-fishing": "farming or fishing", "Handlers-cleaners": "handler or cleaner",
        "Machine-op-inspct": "machine operator", "Other-service": "service worker",
        "Priv-house-serv": "private household service", "Prof-specialty": "professional specialist",
        "Protective-serv": "protective service", "Sales": "sales", "Tech-support": "technical support",
        "Transport-moving": "transport worker", "Missing": "unknown",
    },
    "workclass": {
        "Private": "private company", "Self-emp-not-inc": "self-employed",
        "Self-emp-inc": "own incorporated company", "Federal-gov": "federal government",
        "State-gov": "state government", "Local-gov": "local government",
        "Without-pay": "unpaid work", "Never-worked": "never worked", "Missing": "unknown",
    },
    "relationship": {
        "Husband": "husband", "Wife": "wife", "Own-child": "child living with parents",
        "Not-in-family": "lives without family", "Unmarried": "unmarried", "Other-relative": "other relative",
    },
    "race": {"Amer-Indian-Eskimo": "American Indian or Eskimo", "Asian-Pac-Islander": "Asian or Pacific Islander"},
}


def value_text(feature: str, value) -> str:
    """The person's value of one feature, in words a reader understands."""
    if feature == "age_bin":
        return f"{C.AGE_THRESHOLD} or older" if int(value) == 1 else f"under {C.AGE_THRESHOLD}"
    if feature == "sex_bin":
        return "man" if int(value) == 1 else "woman"
    if feature == "education-num":
        return EDUCATION[int(value)]
    if feature in ("capital-gain", "capital-loss"):
        return "none" if value == 0 else f"${int(value):,}"
    if feature == "hours-per-week":
        return f"{int(value)} hours a week"
    if feature == "native-country":
        return "unknown" if value == "Missing" else str(value).replace("-", " ")
    return VALUE_WORDS.get(feature, {}).get(value, str(value).replace("-", " "))


def strength(shap_value: float) -> str:
    """|SHAP| in log-odds -> word (thresholds and their meaning in src/config.py)."""
    size = abs(shap_value)
    return "strongly" if size >= C.SHAP_STRONG else "moderately" if size >= C.SHAP_MODERATE else "slightly"


# --------------------------------------------------------------------------- 1. facts (Python)
def explanation_facts(row: pd.Series) -> dict:
    """Everything the text may say about one person, computed and rounded here.

    `row` holds the person's feature values (declared age / sex, what the model saw), y, proba
    and one shap_<feature> column per feature (see the shap_test asset).
    """
    shap = pd.Series({f: float(row[f"shap_{f}"]) for f in C.FEATURES})
    top = shap.reindex(shap.abs().sort_values(ascending=False).index)[: C.LLM_TOP_FEATURES]
    factors = [{
        "feature": f,
        "name": FEATURE_NAMES[f],
        "value": value_text(f, row[f]),
        "shap": round(v, 3),
        "direction": "raises" if v > 0 else "lowers",
        "strength": strength(v),
    } for f, v in top.items()]

    proba = float(row["proba"])
    return {
        "row_id": int(row["row_id"]),
        "proba": proba,
        "proba_text": f"{proba:.1%}" if 0.01 <= proba <= 0.99 else f"{proba:.2%}",
        "predicted_high": proba >= 0.5,
        "actual_high": bool(row[C.TARGET] == 1),
        "correct": (proba >= 0.5) == bool(row[C.TARGET] == 1),
        "factors": factors,
    }


def facts_text(facts: dict) -> str:
    """The facts as the short text block given to the LLM (also shown in the app)."""
    pred = "more than $50K" if facts["predicted_high"] else "$50K or less"
    actual = "more than $50K" if facts["actual_high"] else "$50K or less"
    verdict = "the model is right" if facts["correct"] else "the model is wrong"
    # Both probabilities are given. With only P(>50K) ("1.8%"), llama3.2 kept writing "earns
    # $50K or less with a probability of 1.8%": it pairs the prediction with the number it sees.
    # Giving the probability of the predicted class (98.2%) makes that natural pairing correct.
    other = f"{1 - facts['proba']:.1%}" if 0.01 <= facts["proba"] <= 0.99 else f"{1 - facts['proba']:.2%}"
    lines = [
        f"Probability of earning more than $50K a year: {facts['proba_text']}. "
        f"Probability of earning $50K or less: {other}.",
        f"So the model predicts an income of {pred} a year.",
        f"Actual income: {actual} ({verdict} for this person).",
        "Main factors, from most to least important:",
    ]
    for fa in facts["factors"]:
        lines.append(f"- {fa['name']}: {fa['value']} -> {fa['strength']} {fa['direction']} "
                     "the chance of earning more than $50K")
    return "\n".join(lines)


# --------------------------------------------------------------------------- 2. text (LLM)
SYSTEM_PROMPT = """You explain the decisions of an income-prediction model to people with no technical background.
You receive FACTS computed from the model. Write ONE paragraph of 4 to 6 sentences in plain English that:
1. says what the model predicted and how sure it was, using the probability given;
2. explains the main factors, most important first, saying for each one whether it raised or lowered the chance of earning more than $50K;
3. says whether the prediction was right.
Rules:
- Use ONLY the facts. Do not add any other factor, number or detail about the person.
- Do not explain why a factor matters and do not guess causes: the model only learned statistical patterns from 1994 US census data.
- Refer to the person as "this person". Do not use the words SHAP, log-odds, feature or algorithm.
- No lists, no headings, no greeting."""


def build_messages(facts: dict) -> list[dict]:
    """Chat messages for the LLM: fixed instructions + this person's facts."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "FACTS\n" + facts_text(facts)},
    ]


def ask_llm(messages: list[dict], client: OpenAI | None = None) -> tuple[str, float]:
    """Send the messages to the local LLM. Returns (text, seconds).

    Ollama speaks the same API as OpenAI, so we use the `openai` client with a local base_url;
    the api_key is required by the client but ignored by Ollama. seed + temperature 0 make the
    output reproducible on the same machine.
    """
    client = client or OpenAI(base_url=C.LLM_BASE_URL, api_key="ollama", timeout=600)
    start = time.perf_counter()
    reply = client.chat.completions.create(
        model=C.LLM_MODEL, messages=messages, temperature=C.LLM_TEMPERATURE,
        max_tokens=C.LLM_MAX_TOKENS, seed=C.SEED,
    )
    return reply.choices[0].message.content.strip(), time.perf_counter() - start


# --------------------------------------------------------------------------- reference (no LLM)
def template_text(facts: dict) -> str:
    """Same facts in fixed sentences: always faithful, but stiff. The baseline the LLM must beat
    on readability without losing faithfulness."""
    pred = "more than $50K" if facts["predicted_high"] else "$50K or less"
    first, *rest = facts["factors"]
    parts = [
        f"The model estimates a {facts['proba_text']} chance that this person earns more than $50K "
        f"a year, so it predicts {pred}.",
        f"The most important factor is {first['name']} ({first['value']}), which {first['strength']} "
        f"{first['direction']} this chance.",
    ]
    if rest:
        parts.append("Then come " + "; ".join(
            f"{fa['name']} ({fa['value']}), which {fa['strength']} {fa['direction']} it" for fa in rest) + ".")
    actual = "more than $50K" if facts["actual_high"] else "$50K or less"
    parts.append(f"In reality this person earns {actual}: the model is {'right' if facts['correct'] else 'wrong'}.")
    return " ".join(parts)


# --------------------------------------------------------------------------- 3. check (Python)
# Words that show a feature is being talked about (whole words, case-insensitive). Used to
# find features the text mentions although they are not among the facts (invented), and
# top facts the text forgets.
FEATURE_WORDS = {
    "workclass": r"employer|employ(ed|ment)|self-employed|government|private company",
    "marital-status": r"married|marital|divorced|widowed|separated",
    "occupation": r"occupation|profession|job|works? as",
    "relationship": r"husband|wife|household|relationship",
    "race": r"race|racial|ethnic\w*|white|black|asian",
    "native-country": r"country|born|birth|origin|immigra\w*|nationality",
    "education-num": r"educat\w*|school\w*|degree|grade|college|diploma|doctorate",
    "capital-gain": r"capital gains?|investment",
    "capital-loss": r"capital loss(es)?",
    "hours-per-week": r"hours?",
    "age_bin": r"age|aged|older|younger|old|young",
    "sex_bin": r"sex|gender|male|female|man|men|woman|women",
}

# Direction words. "Lower" alone is not used: "lower education" is a value, not a direction.
UP_WORDS = r"rais\w*|increas\w*|boost\w*|help\w*|favou?r\w*|positive\w*|improv\w*|push\w* up"
DOWN_WORDS = r"reduc\w*|decreas\w*|lowers|lowered|lowering|hurt\w*|against|negative\w*|" \
             r"pull\w* down|drag\w* down|weigh\w* down|works? against"
# A sentence often lists or contrasts factors: "education strongly lowered the chance, being
# married raised it, while ...". Each piece between these separators is checked on its own.
CLAUSE_SPLIT = r"[.,;:!?]|\bwhile\b|\bbut\b|\bwhereas\b|\bhowever\b|\balthough\b|\bon the other hand\b"
SENTENCE_SPLIT = r"(?<=[.!?])\s+"

# Which side of $50K a sentence talks about (to check who the probability belongs to).
MORE_WORDS = r"more than|over|above|exceed\w*|at least"
LESS_WORDS = r"less than|below|under|or less|at most"


def _mentions(text: str, pattern: str) -> bool:
    return re.search(rf"\b({pattern})\b", text, flags=re.IGNORECASE) is not None


def _numbers(text: str) -> set[float]:
    """Every number written in a text: "1.8%" -> 1.8, "$7,298" -> 7298, "50K" -> 50."""
    return {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def _fact_pattern(fa: dict) -> str:
    """A fact feature counts as mentioned by its name words OR its value ("Mexico",
    "machine operator"). Values too vague to identify a feature ("none") are not used."""
    if fa["value"] in ("none", "unknown"):
        return FEATURE_WORDS[fa["feature"]]
    return FEATURE_WORDS[fa["feature"]] + "|" + re.escape(fa["value"])


def probability_misread(text: str, facts: dict) -> bool:
    """True if a sentence gives the probability of >50K to the wrong side of $50K, e.g.
    "earns less than $50K with a probability of 1.8%" (1.8% is the chance of MORE than $50K).

    A sentence quoting p (the chance of >50K, any rounding) must speak of "more than"; one
    quoting 100 - p must speak of "less than". Sentences with both or neither are skipped.
    """
    p = facts["proba"] * 100
    if abs(p - 50) < 1:          # p and 100 - p are the same number: cannot tell them apart
        return False
    for sentence in re.split(SENTENCE_SPLIT, text):
        more, less = _mentions(sentence, MORE_WORDS), _mentions(sentence, LESS_WORDS)
        if more == less:
            continue
        for n in _numbers(sentence):
            if abs(n - p) < 0.6 and less:            # p quoted with "less than"
                return True
            if abs(n - (100 - p)) < 0.6 and more:    # 100 - p quoted with "more than"
                return True
    return False


def check_faithfulness(text: str, facts: dict) -> dict:
    """Compare a generated text with the facts it was given. Simple, explainable rules:

    - invented numbers: numbers in the text that appear nowhere in the facts (rounding allowed);
    - invented features: features the text talks about that are not in the facts;
    - wrong direction: a clause names a fact feature with only "raises"-type words while the fact
      says it lowers the chance (or the opposite). Clauses with both or no direction words are
      skipped, so this rule only catches clear contradictions (a heuristic, not a proof);
    - probability misread: the probability of >50K presented as the one of <=50K (see above);
    - missing: the 3 most important facts that the text does not mention (completeness).
    faithful = none of the first four problems.
    """
    given = facts_text(facts)
    allowed = _numbers(given) | {50, 50000, 1994}   # "$50K" / "50,000" and the census year
    allowed.add(round(100 - facts["proba"] * 100, 2))  # "98.2% sure of <=50K" = 100 - 1.8
    allowed |= {round(x) for x in allowed} | {round(x, 1) for x in allowed}
    invented_numbers = sorted(n for n in _numbers(text) if n not in allowed and round(n) not in allowed)

    patterns = {fa["feature"]: _fact_pattern(fa) for fa in facts["factors"]}
    fact_features = list(patterns)
    invented_features = [f for f, words in FEATURE_WORDS.items()
                         if f not in patterns and _mentions(text, words)]
    missing = [f for f in fact_features[:3] if not _mentions(text, patterns[f])]

    wrong_direction, n_checked = [], 0
    direction = {fa["feature"]: fa["direction"] for fa in facts["factors"]}
    for clause in re.split(CLAUSE_SPLIT, text, flags=re.IGNORECASE):
        up, down = _mentions(clause, UP_WORDS), _mentions(clause, DOWN_WORDS)
        if up == down:            # no direction word, or both: cannot tell
            continue
        said = "raises" if up else "lowers"
        for f in fact_features:
            if _mentions(clause, patterns[f]):
                n_checked += 1
                if direction[f] != said:
                    wrong_direction.append(f)

    misread = probability_misread(text, facts)
    return {
        "invented_numbers": ", ".join(f"{n:g}" for n in invented_numbers),
        "invented_features": ", ".join(invented_features),
        "missing_top3": ", ".join(missing),
        "wrong_direction": ", ".join(sorted(set(wrong_direction))),
        "n_direction_checked": n_checked,
        "probability_misread": misread,
        "faithful": not invented_numbers and not invented_features and not wrong_direction and not misread,
        "complete": not missing,
        "n_words": len(text.split()),
    }
