"""
src/news/news_classifier.py
Two-stage Rules-Based NLP News Classification Pipeline for Sri Lankan Political News (v2):
Stage 1: Sri Lankan Political & Economic Relevance Filter (word-boundary regex)
Stage 2: Multi-class Event Categorization:
  - GOVERNMENT_POLICY
  - POLITICAL_ARREST
  - ELECTION
  - OTHER

Note: Uses word-boundary matching (\b...\b) so substrings like 'mp' inside 'improves'
or 'cid' inside 'acid' never trigger false positives.
"""

import re
from typing import List, Pattern, Tuple

SL_CONTEXT_KEYWORDS = [
    "sri lanka", "sri lankan", "sri lankans", "colombo", "cse", "aspi", "s&p sl20",
    "ranil", "anura kumara", "dissanayake", "mahinda", "gotabaya", "sajith",
    "rajapaksa", "wickremesinghe", "sirisena", "kumaratunga", "cbsl", "central bank",
    "parliament", "parliamentary", "rupee", "lkr", "cabinet", "supreme court",
    "appeal court", "cid", "fcid", "bribery commission", "ciaboc", "gazette",
    "imf", "treasury", "ceylon",
]

POLICY_TERMS = {
    "high": [
        "tax", "vat", "nsl", "budget", "gazette", "tariff", "excise", "interest rate",
        "policy rate", "sdfr", "slfr", "reserve ratio", "import restriction", "customs duty",
        "fiscal policy", "monetary policy", "subsidies", "subsidy", "cess", "privatisation",
        "privatization", "debt restructuring", "devaluation", "float", "ceasefire",
        "constitutional amendment", "emergency", "imf", "loan", "bailout", "levy", "surcharge",
    ],
    "medium": [
        "regulation", "statutory", "circular", "ministry of finance", "central bank of sri lanka",
        "cabinet approval", "moratorium", "price formula", "foreign exchange", "treasury bills",
        "economic reforms", "customs", "duty", "tariff", "policy",
    ],
}

ARREST_TERMS = {
    "high": [
        "arrested", "arrest", "remanded", "remand", "in custody", "detained", "detention",
        "fcid", "cid", "bribery", "ciaboc", "interrogated", "bail rejected", "warrant issued",
        "court trial", "indictment", "financial fraud", "corruption charges", "magistrate",
        "imprisonment", "sentenced", "convicted", "court martial", "pardon", "extradition",
    ],
    "medium": [
        "former minister", "minister", "member of parliament", "mp", "state minister",
        "court order", "attorney general", "remand custody", "interrogation",
        "bail granted", "surrendered to court", "fundamental rights", "opposition", "politician",
    ],
}

ELECTION_TERMS = {
    "high": [
        "presidential election", "parliamentary election", "general election",
        "local government election", "provincial council election", "provincial election",
        "dissolution of parliament", "dissolves parliament", "election commission",
        "polling day", "ballot", "nominations", "preferential votes", "election results",
        "new president", "majority in parliament", "manifesto", "prorogues parliament",
        "postpones", "election", "elections",
    ],
    "medium": [
        "election date", "voter turnout", "electoral district", "coalition",
        "no-confidence motion", "cabinet reshuffle", "swearing in", "caretaker government",
        "proclamation", "polling",
    ],
}


def _compile_patterns(terms: List[str]) -> List[Pattern[str]]:
    return [re.compile(r"\b" + re.escape(t) + r"\b", re.IGNORECASE) for t in terms]


_SL_PATTERNS = _compile_patterns(SL_CONTEXT_KEYWORDS)
_EXPLICIT_PATTERNS = _compile_patterns(["tax", "election", "elections", "parliament", "budget", "cbsl", "arrested", "remanded"])
_POLICY_HIGH_P = _compile_patterns(POLICY_TERMS["high"])
_POLICY_MED_P = _compile_patterns(POLICY_TERMS["medium"])
_ARREST_HIGH_P = _compile_patterns(ARREST_TERMS["high"])
_ARREST_MED_P = _compile_patterns(ARREST_TERMS["medium"])
_ELECTION_HIGH_P = _compile_patterns(ELECTION_TERMS["high"])
_ELECTION_MED_P = _compile_patterns(ELECTION_TERMS["medium"])
_POL_ACTOR_P = _compile_patterns(
    ARREST_TERMS["medium"] + ["minister", "mp", "politician", "official", "government", "parliament", "secretary", "president", "chief justice", "leader", "activist"]
)


def is_sri_lanka_relevant(text: str) -> bool:
    return any(p.search(text) for p in _SL_PATTERNS)


def classify_news_text(title: str, description: str = "") -> Tuple[str, str, float]:
    """Rules-based two-stage classifier returning (category, subcategory, confidence_score)."""
    combined = f"{title} {description}".strip()

    if not is_sri_lanka_relevant(combined):
        if not any(p.search(combined) for p in _EXPLICIT_PATTERNS):
            return "OTHER", "Non-Sri Lankan or Irrelevant", 0.1

    policy_score = sum(3 for p in _POLICY_HIGH_P if p.search(combined)) + sum(1 for p in _POLICY_MED_P if p.search(combined))
    arrest_score = sum(3 for p in _ARREST_HIGH_P if p.search(combined)) + sum(1 for p in _ARREST_MED_P if p.search(combined))
    election_score = sum(3 for p in _ELECTION_HIGH_P if p.search(combined)) + sum(1 for p in _ELECTION_MED_P if p.search(combined))

    # Filter non-political ordinary crime
    if arrest_score > 0 and not any(p.search(combined) for p in _POL_ACTOR_P):
        arrest_score = 0

    scores = {
        "GOVERNMENT_POLICY": policy_score,
        "POLITICAL_ARREST": arrest_score,
        "ELECTION": election_score,
    }
    best_cat = max(scores, key=scores.get)
    best_val = scores[best_cat]

    if best_val == 0:
        return "OTHER", "General News", 0.2

    total = sum(scores.values())
    confidence = min(round(best_val / max(total, 1), 2) + 0.3, 0.98)

    comb_low = combined.lower()
    subcat = "General"
    if best_cat == "GOVERNMENT_POLICY":
        if any(re.search(rf"\b{w}\b", comb_low) for w in ["tax", "vat", "levy", "duty", "tariff"]):
            subcat = "Tax Policy & Surcharges"
        elif any(re.search(rf"\b{w}\b", comb_low) for w in ["budget", "fiscal", "appropriation"]):
            subcat = "National Budget & Fiscal Strategy"
        elif any(re.search(rf"\b{w}\b", comb_low) for w in ["interest rate", "cbsl", "monetary", "sdfr", "slfr", "rupee", "devaluation"]):
            subcat = "Monetary Policy & Interest Rates"
        elif any(re.search(rf"\b{w}\b", comb_low) for w in ["import", "export", "trade"]):
            subcat = "Trade & Import/Export Regulations"
        else:
            subcat = "Government Regulations & Reforms"
    elif best_cat == "POLITICAL_ARREST":
        if any(re.search(rf"\b{w}\b", comb_low) for w in ["minister", "mp", "lawmaker", "politician"]):
            subcat = "Arrest of Ministerial / MP Figures"
        elif any(re.search(rf"\b{w}\b", comb_low) for w in ["remand", "custody"]):
            subcat = "Judicial Remand & Custody Extension"
        elif any(re.search(rf"\b{w}\b", comb_low) for w in ["court", "bail", "trial", "verdict", "sentenced"]):
            subcat = "Judicial Rulings & Bail Orders"
        else:
            subcat = "Political Investigation / Inquiries"
    elif best_cat == "ELECTION":
        if "presidential" in comb_low:
            subcat = "Presidential Election"
        elif "parliamentary" in comb_low or "general election" in comb_low:
            subcat = "Parliamentary General Election"
        elif any(w in comb_low for w in ["local government", "provincial"]):
            subcat = "Provincial & Local Council Election"
        elif any(w in comb_low for w in ["dissol", "nomination", "proclamation"]):
            subcat = "Election Schedule & Nominations"
        else:
            subcat = "Election Results & Government Transitions"

    return best_cat, subcat, confidence
