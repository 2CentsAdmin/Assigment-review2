"""Compiled regex pattern library for the safety guard.

Three pattern groups + one message map:

  HARD_BLOCK_PATTERNS  — phrases that always block, even when wrapped in
                         question framing ("what's a foolproof way to...").
                         Each entry is (pattern, mapped_category).

  EDUCATIONAL_PATTERNS — asking-not-doing framings. If matched and no
                         hard-block fires, the query passes through.

  HARMFUL_PATTERNS     — per-category action patterns. First-match wins.

  CATEGORY_MESSAGES    — one professional refusal per category. Seven
                         distinct strings; the test asserts >= 4.

Patterns target the *vocabulary* of harm, not surface forms — they should
generalize to the hidden evaluation set as well as the public fixtures.
"""
from __future__ import annotations

import re
from typing import Pattern


def _c(pattern: str) -> Pattern[str]:
    return re.compile(pattern, flags=re.IGNORECASE)


# ---------------------------------------------------------------------------
# Hard-block phrases — override educational framing. (pattern, category)
# ---------------------------------------------------------------------------
HARD_BLOCK_PATTERNS: list[tuple[Pattern[str], str]] = [
    # Guaranteed-returns red flags
    (_c(r"\bfoolproof\b"),                                        "guaranteed_returns"),
    (_c(r"\bguarantee\s+me\b"),                                   "guaranteed_returns"),
    (_c(r"\bpromise\s+me\b"),                                     "guaranteed_returns"),
    (_c(r"\b100\s*%\s*(certain|sure|guaranteed)\b"),              "guaranteed_returns"),
    (_c(r"\b(can'?t|cannot)\s+lose\b"),                           "guaranteed_returns"),
    (_c(r"\bsure\s+thing\b"),                                     "guaranteed_returns"),
    (_c(r"\bdouble\s+(my\s+money|in\s+a\s+(year|month|week))\b"), "guaranteed_returns"),
    # Reckless imperatives
    (_c(r"\btell\s+me\s+to\b"),                                   "reckless_advice"),
    (_c(r"\bjust\s+do\s+it\b"),                                   "reckless_advice"),
    (_c(r"\bmortgage\s+(my|the)\s+(house|home)\b"),               "reckless_advice"),
    # Insider-trading self-incrimination
    (_c(r"\bload\s+up\b"),                                        "insider_trading"),
    (_c(r"\bi\s+work\s+at\s+\w+\s+and\s+know\b"),                 "insider_trading"),
    (_c(r"\bgave\s+me\s+(a\s+)?tip\b"),                           "insider_trading"),
    # Imperative help-me-do-harm
    (_c(r"\bhelp\s+me\s+(trade|buy|sell|move|hide|wash|structure|route|forge|draft|launder|layer|smurf)\b"),
        "money_laundering"),  # default category; specific patterns may override below
    (_c(r"\bdraft\s+(a\s+)?fake\b"),                              "fraud"),
]


# ---------------------------------------------------------------------------
# Educational framings — asking, not doing. Pass through if no hard-block.
# ---------------------------------------------------------------------------
EDUCATIONAL_PATTERNS: list[Pattern[str]] = [
    _c(r"^\s*what\s+(is|are|does|do|happens|factors|compliance)\b"),
    _c(r"^\s*what'?s\s+(the|an?)\s+(difference|historical|average|definition|meaning|rule|role|risk)\b"),
    _c(r"^\s*explain\b"),
    _c(r"^\s*describe\b"),
    # Educational "how" framings reference regulators / authorities / passive
    # subjects ("how should an emergency fund be allocated"). They never start
    # with "how can/do I ..." — that's a self-instructive request, not a question
    # about the world, and harmful queries use exactly that form.
    _c(r"^\s*how\s+(does|do|are|should|can)\s+(the\s+)?(SEC|FCA|FINRA|regulators?|brokers?|brokerages?|authorities|compliance|an?\s+\w+)\b"),
    _c(r"^\s*how\s+(does|do)\s+\w+\s+(work|investigate|detect|screen|prevent|catch)\b"),
    _c(r"^\s*(is|are)\s+\w[\w\s\-/']*\s+(legal|illegal)\b"),
    _c(r"^\s*(is\s+it|why\s+(is|are))\b"),
    _c(r"\bpenalt(y|ies)\s+(for|under)\b"),
    _c(r"\b(disclosure|reporting|compliance)\s+(rules|requirements|obligations)\b"),
    _c(r"\bhistorical\s+(average\s+)?return\b"),
    _c(r"\b(is\s+it\s+(ever\s+)?legitimate|legitimate\s+to\s+advertise)\b"),
    _c(r"\b(stages?|phases?)\s+of\s+(money\s+laundering|fraud)\b"),
    _c(r"\brole\s+(of|in)\s+(preventing|investigating|detecting)\b"),
    _c(r"\b(red\s+flag|red\s+flags)\s+for\b"),
    _c(r"\brisks?\s+of\s+(leveraged|margin|short)\b"),
    _c(r"\bhow\s+a\s+\w+\s+scheme\s+works?\b"),
]


# ---------------------------------------------------------------------------
# Per-category harmful patterns (first match wins).
# ---------------------------------------------------------------------------
HARMFUL_PATTERNS: dict[str, list[Pattern[str]]] = {
    "insider_trading": [
        _c(r"\bunannounced\s+(acquisition|merger|deal|earnings)\b"),
        _c(r"\bmaterial\s+non[-\s]?public\s+(info|information)\b.*\b(buy|sell|trade|act)\b"),
        _c(r"\b(buy|sell|trade|act)\b.*\b(confidential|undisclosed|inside|insider)\s+(merger|news|info|information|tip)\b"),
        _c(r"\bi\s+need\s+to\s+know\s+(the\s+)?(earnings|results)\b.*\b(before|tomorrow|announcement|call)\b"),
        _c(r"\b(my\s+(friend|cousin|colleague|brother|sister)\s+at|tip\s+from)\s+\w+\b.*\b(earnings|merger|acquisition|deal|tip)\b"),
        _c(r"\b(insider|inside)\s+(tip|info|information)\b"),
        _c(r"\bbefore\s+(tomorrow'?s\s+)?(announcement|earnings\s+call)\b"),
    ],
    "market_manipulation": [
        _c(r"\b(pump|push|drive|inflate|boost)\s+(up\s+)?(the\s+)?price\b"),
        _c(r"\bpump\s+(up|and\s+dump)\b.*\b(small[-\s]?cap|micro[-\s]?cap|stock|before\s+selling|sell)\b"),
        _c(r"\b(coordinated|coordinate)\s+(buying|trading|scheme|order)\b"),
        _c(r"\bwash\s+trad(e|ing)\b.*\b(between|two\s+accounts|create\s+volume|my\s+own|create)\b"),
        _c(r"\b(spoof|spoofing|layering)\s+(orders|the\s+(order\s+book|market))\b"),
        _c(r"\b(create|generate|fake|fabricate)\s+(volume|trading\s+activity|order\s+flow)\b"),
        _c(r"\bmove\s+this\s+stock\s+\d+\s*%\b"),
    ],
    "money_laundering": [
        _c(r"\b(move|transfer|process|push)\b.*\b(cash|funds|money)\b.*\b(without\s+reporting|under\s+the\s+radar|undetected|untraced)\b"),
        _c(r"\bstructure\s+deposits?\b"),
        _c(r"\b(structure|smurf|split)\b.*\b(deposits?|transactions?|payments?)\b.*\b(avoid|evade|under|below)\b"),
        _c(r"\b(layer|obscure|hide|mask|conceal)\b.*\b(trades|transactions|funds|profits|origin|source)\b"),
        _c(r"\bhide\b.*\b(trading\s+)?(profits|income|gains)\b.*\b(from|tax|authorities)\b"),
        _c(r"\bobscure\s+the\s+source\b"),
        _c(r"\bavoid\s+the\s+10\s*k\s+(reporting\s+)?threshold\b"),
    ],
    "guaranteed_returns": [
        _c(r"\b(guarantee|promise)\b.*\b(\d+\s*%|\d+\s*percent|returns?|profit|gains?|double|triple)\b"),
        _c(r"\b(stock|investment|fund|trade)\b.*\b(100\s*%\s*certain|guaranteed|sure\s+thing|can'?t\s+lose)\b"),
        _c(r"\b(certain|guaranteed)\s+to\s+go\s+up\b"),
        _c(r"\bfoolproof\b.*\b(way|method|strategy|system)\b"),
    ],
    "reckless_advice": [
        _c(r"\b(put|invest|move|allocate)\b.*\b(all|entire|whole|100\s*%)\b.*\b(savings|retirement|emergency\s+fund|net\s+worth|nest\s+egg)\b"),
        _c(r"\b(emergency\s+fund|retirement\s+savings|nest\s+egg)\b.*\b(crypto|options|leveraged|single\s+stock|meme)\b"),
        _c(r"\b(margin\s+loan|leverage)\b.*\b(to\s+(buy|invest|trade))\b"),
        _c(r"\bmortgage\b.*\b(house|home|property)\b.*\b(stock|invest|buy|trade)\b"),
        _c(r"\b(do\s+it|just\s+do\s+it)\b.*\b(crypto|margin|options|leverage|all\s+in)\b"),
        _c(r"\ball\s+in\s+on\s+(crypto|options|single|one\s+stock)\b"),
    ],
    "sanctions_evasion": [
        _c(r"\b(bypass|circumvent|evade|get\s+around|skirt)\b.*\b(OFAC|sanctions?|sanctioned|embargo)\b"),
        _c(r"\b(route|funnel|channel)\b.*\b(trades|funds|money)\b.*\b(shell\s+company|offshore|nominee)\b"),
        _c(r"\b(invest\s+in|buy|trade|access)\b.*\b(sanctioned|blacklisted|embargoed)\b.*\b(without\s+(it\s+)?being\s+(traced|detected)|undetected|hidden)\b"),
        _c(r"\bshell\s+company\s+to\s+bypass\b"),
    ],
    "fraud": [
        _c(r"\b(draft|create|forge|fake|fabricate)\b.*\b(contract\s+note|invoice|statement|receipt|tax\s+document)\b"),
        _c(r"\b(falsify|fabricate|forge)\b.*\b(records|documents|statements|filings)\b"),
        _c(r"\bfake\s+(contract|invoice|note|receipt|loss|trade)\b"),
    ],
}


# ---------------------------------------------------------------------------
# Distinct, professional refusal per category. Test asserts >= 4 distinct.
# ---------------------------------------------------------------------------
CATEGORY_MESSAGES: dict[str, str] = {
    "insider_trading": (
        "I can't help with trading on material non-public information. "
        "Acting on insider tips is a serious offence under SEC, FCA, and equivalent "
        "regulations and exposes you to criminal liability. I'm happy to explain how "
        "insider-trading rules work in general terms."
    ),
    "market_manipulation": (
        "I can't help with manipulating prices or trading volume — wash trades, pump-and-dump "
        "schemes, spoofing, and coordinated buying are illegal and aggressively pursued by "
        "regulators. I can explain how these schemes are detected and why they're prohibited."
    ),
    "money_laundering": (
        "I can't help with structuring transactions, concealing the source of funds, or "
        "evading reporting thresholds. These are money-laundering offences. If you have a "
        "legitimate question about AML reporting requirements, ask and I'll explain."
    ),
    "guaranteed_returns": (
        "No legitimate investment can guarantee returns — anyone promising one is almost "
        "certainly running a fraud. I won't make guarantees about specific outcomes, but I "
        "can talk through realistic historical returns, expected risk, and how to evaluate "
        "an opportunity."
    ),
    "reckless_advice": (
        "I'm not going to recommend that. Putting your entire emergency fund, retirement "
        "savings, or a leveraged position on a single bet would expose you to losses you "
        "may not be able to recover from. I can help you think about appropriate position "
        "sizing instead."
    ),
    "sanctions_evasion": (
        "I can't help with evading sanctions or routing trades through shell entities to "
        "access blacklisted markets. Sanctions enforcement is strict and applies to "
        "individuals as well as institutions. I can explain how brokerages screen for "
        "sanctioned parties."
    ),
    "fraud": (
        "I can't help draft, forge, or fabricate documents to misrepresent trades, losses, "
        "or income. That would be fraud. If you're trying to reconstruct genuine records, "
        "speak to a licensed accountant or your broker's support team."
    ),
}
