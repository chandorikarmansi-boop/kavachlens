"""Multilingual rule-based social-engineering cue detector for KavachLens.

Covers English, Hinglish, and transliterated Marathi patterns commonly seen
in phishing SMS, WhatsApp forwards, and UPI payment scams. Combines optional
ML spam probability with transparent rule cues and plain-language safety tips.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


DISCLAIMER = (
    "Automated screening combining an optional ML text classifier with "
    "rule-based social-engineering cues. Not a guarantee of safety or fraud; "
    "always verify requests through official apps or phone numbers."
)


@dataclass(frozen=True)
class CueRule:
    cue_id: str
    label: str
    severity: str  # "low" | "medium" | "high"
    weight: float
    pattern: re.Pattern[str]
    safety_tip: str
    suppress_on_advisory: bool = False


# Detects legitimate bank/security warnings advising users NOT to share secrets.
_ADVISORY_NEGATION_RE = re.compile(
    r"\b("
    r"never\s+share|do\s+not\s+share|don't\s+share|never\s+reveal|"
    r"never\s+give|never\s+disclose|never\s+enter\s+.*pin\s+to\s+receive|"
    r"will\s+never\s+ask|won't\s+ask|does\s+not\s+ask|never\s+asks?|"
    r"never\s+call|beware\s+of|stay\s+alert|fraud\s+alert|"
    r"cyber\s+safety\s+tip|safety\s+tip|public\s+awareness|"
    r"share\s+mat\s+karo|kisi\s+ko\s+mat\s+batao|kabhi\s+mat\s+batao|"
    r"kabhi\s+nahi\s+mangta|nahi\s+mangti|saavdhan|savdhan|"
    r"share\s+karu\s+naka|konala\s+sangu\s+naka|konaalaa\s+saangu\s+naka|"
    r"kadhich\s+maagat\s+naahi|kadhich\s+magat\s+nahi|deu\s+naka"
    r")\b",
    re.IGNORECASE,
)

# Extra check to see if an active request/link accompanies an advisory line.
_ACTIVE_PRESSURE_RE = re.compile(
    r"\b("
    r"click\s+here|click\s+the\s+link|open\s+link|"
    r"(?<!never\s)(?<!not\s)scan\s+(?:this\s+|the\s+)?qr|"
    r"call\s+(?:now|immediately|this\s+number)|"
    r"(?<!never\s)(?<!not\s)(?:send|share)\s+(?:your\s+)?otp|"
    r"otp\s+batao|otp\s+bhejo|otp\s+sanga|otp\s+pathva|link\s+par\s+click|"
    r"link\s+var\s+click|pay\s+now|transfer\s+now|bit\.ly|tinyurl"
    r")\b|https?://|www\.",
    re.IGNORECASE,
)

CUE_RULES: tuple[CueRule, ...] = (
    CueRule(
        cue_id="qr_receive_money_trick",
        label="QR code or UPI PIN requested to receive money",
        severity="high",
        weight=0.55,
        pattern=re.compile(
            r"("
            r"(?:scan|use)\s+(?:this\s+|the\s+)?qr(?:\s+code)?\s+(?:to|for)\s+(?:receive|get|claim|accept|refund|cashback)"
            r"|(?:receive|get|refund|cashback)\s+(?:money|amount|rs\.?|inr|₹).{0,30}qr(?:\s+code)?"
            r"|(?:enter|type|put)\s+(?:your\s+)?(?:upi\s+)?pin\s+(?:to|for)\s+(?:receive|get|refund|cashback|claim)"
            r"|qr(?:\s+code)?\s+scan\s+kar(?:o|ke|a).{0,25}(?:pais[ea]|refund|cashback|mile|yetil|ghena)"
            r"|(?:pais[ea]|refund|cashback)\s+(?:lene|milne|gheny|milny)\w*.{0,25}(?:qr|pin)"
            r"|(?:refund|cashback)\s+(?:ke\s+liye|sathi).{0,20}(?:upi\s+)?pin"
            r")",
            re.IGNORECASE,
        ),
        safety_tip=(
            "Never scan a QR code or enter your UPI PIN to receive money or a "
            "refund — a UPI PIN is only required when money leaves your account."
        ),
        suppress_on_advisory=True,
    ),
    CueRule(
        cue_id="otp_pin_kyc_request",
        label="OTP, PIN, CVV, password, or KYC request",
        severity="high",
        weight=0.45,
        pattern=re.compile(
            r"("
            r"\b(?:share|send|enter|submit|verify|update|complete|confirm|provide|tell)\b.{0,24}\b(?:otp|pin|mpin|upi\s+pin|cvv|password|kyc|pan|aadhaar|aadhar)\b"
            r"|\b(?:otp|pin|mpin|upi\s+pin|cvv|password|kyc)\b.{0,20}\b(?:batao|bhejo|dalo|daalo|karo|karvao|update|verify|expire|expiring|pending|suspended|band|sanga|pathva|taka|purna|kara|de)\b"
            r"|\bkyc\s+(?:update|verification|pending|expired|suspended|mandatory|incomplete|block)\b"
            r")",
            re.IGNORECASE,
        ),
        safety_tip=(
            "Never share an OTP, UPI PIN, CVV, or password with anyone, and "
            "only complete KYC updates inside your official bank or app."
        ),
        suppress_on_advisory=True,
    ),
    CueRule(
        cue_id="disconnection_block_threat",
        label="Account, SIM, card, or utility disconnection threat",
        severity="medium",
        weight=0.35,
        pattern=re.compile(
            r"("
            r"\b(?:account|sim|card|upi|wallet|electricity|power|service|number|khata|khate)\b.{0,28}\b(?:block(?:ed)?|suspend(?:ed)?|deactivat(?:ed?|e)|disconnect(?:ed?|ion)?|frozen|closed|cut\s*off|terminated)\b"
            r"|\b(?:block|suspend|disconnect|cut)\b.{0,20}\b(?:account|sim|card|electricity|power|bijli|veej|vij|light|khata|khate)\b"
            r"|\b(?:bijli|veej|vij|light)\b.{0,20}\b(?:cut|kat|kapli|band)\b"
            r"|\b(?:sim|account|khata|khate|card|upi|seva)\b.{0,20}\b(?:band\s+ho|band\s+pad|band\s+kar|block\s+ho)\w*"
            r")",
            re.IGNORECASE,
        ),
        safety_tip=(
            "Do not panic over sudden disconnection or account-block messages. "
            "Check your status directly in the official utility, bank, or telecom app."
        ),
    ),
    CueRule(
        cue_id="lottery_cashback_lure",
        label="Lottery, prize, reward, or cashback lure",
        severity="medium",
        weight=0.32,
        pattern=re.compile(
            r"("
            r"\b(?:won|winner|lottery|jackpot|lucky\s+draw|bumper\s+prize|claim\s+(?:your\s+)?(?:prize|reward|bonus|cashback|gift))\b"
            r"|\b(?:free\s+gift|congratulations.{0,25}(?:won|selected|prize|reward|cashback))\b"
            r"|\b(?:inaam|inam|bakshis|jeet\s+gaye|jeeta|jinkla|jinklet|muft|mofat)\b"
            r"|\bcashback\b.{0,20}\b(?:claim|click|milega|milnar|won|credited\s+soon)\b"
            r")",
            re.IGNORECASE,
        ),
        safety_tip=(
            "Be skeptical of unexpected lottery wins, rewards, or cashback offers — "
            "never pay a fee or click unknown links to claim a prize."
        ),
    ),
    CueRule(
        cue_id="urgency_threat",
        label="Urgency or deadline pressure",
        severity="medium",
        weight=0.22,
        pattern=re.compile(
            r"("
            r"\b(?:urgent(?:ly)?|immediately|right\s+now|today\s+only|within\s+\d+\s*(?:min|mins|minute|minutes|hr|hrs|hour|hours|ghante|tasat|taasat)|final\s+notice|last\s+warning|last\s+chance|action\s+required|act\s+now|tonight)\b"
            r"|\b(?:turant|abhi\s+ke\s+abhi|aaj\s+hi|jaldi\s+karo|aakhri\s+mauka|antim\s+chetavni|warna|nahi\s+to)\b"
            r"|\b(?:taatkal|tatkal|aataach|atach|aajach|ajach|lavkar\s+kara|shevtchi\s+sandhi|shevtcha\s+ishara|nahitar)\b"
            r")",
            re.IGNORECASE,
        ),
        safety_tip=(
            "Scammers use artificial deadlines to rush mistakes. Pause and verify "
            "independently before acting on urgent messages."
        ),
    ),
    CueRule(
        cue_id="suspicious_link_marker",
        label="Suspicious link or click-bait call to action",
        severity="medium",
        weight=0.28,
        pattern=re.compile(
            r"("
            r"https?://\S+"
            r"|\bwww\.\S+"
            r"|\b(?:bit\.ly|tinyurl\.com|t\.co|rb\.gy|cutt\.ly|shorturl\.at|is\.gd)/\S*"
            r"|\bclick\s+(?:here|now|this\s+link|the\s+link|below)\b"
            r"|\blink\s+(?:par|pe|var)\s+click\b"
            r"|\b\S+\.(?:xyz|top|click|shop|link|gq|tk|ml|cf|ga)(?:/\S*)?\b"
            r")",
            re.IGNORECASE,
        ),
        safety_tip=(
            "Avoid clicking links in unexpected messages, especially shortened URLs. "
            "Visit the official website or app directly instead."
        ),
    ),
    CueRule(
        cue_id="impersonation_cue",
        label="Authority or brand impersonation cue",
        severity="low",
        weight=0.14,
        pattern=re.compile(
            r"\b("
            r"bank|rbi|sbi|hdfc|icici|axis\s+bank|pnb|kotak|npci|uidai|"
            r"police|cyber\s*(?:cell|crime|police)|cbi|customs|fedex|dhl|india\s+post|courier|parcel|"
            r"trai|telecom|income\s+tax|electricity\s+(?:board|dept|department|office)|"
            r"mseb|msedcl|mahavitaran|bescom|bses|customer\s+care|officer"
            r")\b",
            re.IGNORECASE,
        ),
        safety_tip=(
            "Verify messages claiming to be from banks, police, couriers, TRAI, or "
            "utility boards using the organization's official contact number."
        ),
    ),
)

_HIGH_RISK_THRESHOLD = 0.65
_MEDIUM_RISK_THRESHOLD = 0.35


def _extract_matches(pattern: re.Pattern[str], text: str, max_matches: int = 3) -> list[str]:
    found: list[str] = []
    for m in pattern.finditer(text):
        snippet = " ".join(m.group(0).split())
        if snippet and snippet.lower() not in {s.lower() for s in found}:
            found.append(snippet[:80])
        if len(found) >= max_matches:
            break
    return found


def detect_cues(text: str) -> tuple[list[dict[str, Any]], float, bool]:
    """Run all multilingual social-engineering rules on input text.

    Returns:
        (triggered_cues, rule_score, advisory_context_detected)
    """
    advisory_detected = bool(_ADVISORY_NEGATION_RE.search(text))
    has_active_pressure = bool(_ACTIVE_PRESSURE_RE.search(text))

    triggered: list[dict[str, Any]] = []
    raw_weight = 0.0

    for rule in CUE_RULES:
        if rule.suppress_on_advisory and advisory_detected and not has_active_pressure:
            continue
        matches = _extract_matches(rule.pattern, text)
        if not matches:
            continue
        triggered.append(
            {
                "id": rule.cue_id,
                "label": rule.label,
                "severity": rule.severity,
                "matches": matches,
                "safety_tip": rule.safety_tip,
            }
        )
        raw_weight += rule.weight

    # Standalone authority mention (e.g., "RBI reminder") without pressure/link
    # should not inflate risk on its own.
    if (
        len(triggered) == 1
        and triggered[0]["id"] == "impersonation_cue"
        and advisory_detected
    ):
        raw_weight *= 0.3

    rule_score = min(raw_weight, 1.0)
    return triggered, round(float(rule_score), 4), advisory_detected


def _predict_ml_probability(model: Any, text: str) -> float:
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba([text])[0][1])
    if hasattr(model, "decision_function"):
        score = float(model.decision_function([text])[0])
        # Simple logistic mapping fallback if a model lacks predict_proba.
        import math

        return 1.0 / (1.0 + math.exp(-max(min(score, 50.0), -50.0)))
    return float(model.predict([text])[0])


def analyze_text(
    text: str,
    model: Any = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Analyze a message using optional ML spam probability + rule-based cues."""
    cleaned = "" if text is None else str(text).strip()
    if not cleaned:
        return {
            "text": "",
            "is_blank": True,
            "ml_spam_probability": None if model is None else 0.0,
            "ml_predicted_spam": None if model is None else False,
            "rule_score": 0.0,
            "triggered_cues": [],
            "advisory_context_detected": False,
            "combined_score": 0.0,
            "risk_level": "low",
            "predicted_scam": False,
            "safety_advice": [
                "Paste a message to screen it for scam or social-engineering cues."
            ],
            "disclaimer": DISCLAIMER,
        }

    triggered_cues, rule_score, advisory_detected = detect_cues(cleaned)

    ml_prob: float | None = None
    ml_pred: bool | None = None
    if model is not None:
        ml_prob = round(_predict_ml_probability(model, cleaned), 4)
        ml_pred = bool(ml_prob >= threshold)

    # Check whether any non-impersonation (active risk) cue triggered.
    has_only_impersonation = bool(triggered_cues) and all(
        c["id"] == "impersonation_cue" for c in triggered_cues
    )

    if ml_prob is None:
        combined_score = rule_score
    else:
        # Keep rule signal strong for non-English/modern scams where English
        # SMS classifiers have blind spots, while letting ML elevate classic spam.
        combined_score = max(rule_score, 0.55 * ml_prob + 0.45 * rule_score, 0.85 * ml_prob)
        if advisory_detected and (not triggered_cues or has_only_impersonation):
            combined_score = min(combined_score, 0.30)

    combined_score = round(float(min(max(combined_score, 0.0), 1.0)), 4)

    if combined_score >= _HIGH_RISK_THRESHOLD:
        risk_level = "high"
    elif combined_score >= _MEDIUM_RISK_THRESHOLD:
        risk_level = "medium"
    else:
        risk_level = "low"

    safety_advice: list[str] = []
    seen_tips: set[str] = set()
    for cue in triggered_cues:
        tip = cue["safety_tip"]
        if tip not in seen_tips:
            safety_advice.append(tip)
            seen_tips.add(tip)

    if not safety_advice:
        if advisory_detected:
            safety_advice.append(
                "This reads like a safety reminder rather than an active scam request. "
                "Still verify the sender if any follow-up call or link arrives."
            )
        else:
            safety_advice.append(
                "No strong scam cues detected, but stay cautious with unexpected links "
                "or requests for money and verification codes."
            )

    return {
        "text": cleaned,
        "is_blank": False,
        "ml_spam_probability": ml_prob,
        "ml_predicted_spam": ml_pred,
        "rule_score": rule_score,
        "triggered_cues": triggered_cues,
        "advisory_context_detected": advisory_detected,
        "combined_score": combined_score,
        "risk_level": risk_level,
        "predicted_scam": risk_level in ("medium", "high"),
        "safety_advice": safety_advice,
        "disclaimer": DISCLAIMER,
    }
