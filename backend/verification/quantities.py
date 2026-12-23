"""Conservative deterministic checks. Passing them never proves semantic support."""

import re
from decimal import Decimal, InvalidOperation, localcontext

NUMBER = r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?!\w|\.\d)"
UNITS = {
    "days": "day",
    "hours": "hour",
    "minutes": "minute",
    "seconds": "second",
    "dollars": "usd",
    "$": "usd",
    "rupees": "inr",
    "percent": "%",
}


def unit(value):
    value = value.strip().casefold()
    return UNITS.get(value, value)


def decimal(value, bounded=True):
    try:
        result = Decimal(value.replace(",", ""))
    except (InvalidOperation, AttributeError) as exc:
        raise ValueError("Invalid decimal operand") from exc
    if (
        not result.is_finite()
        or bounded
        and (abs(result) > Decimal("1e18") or result.as_tuple().exponent < -12)
    ):
        raise ValueError("Decimal outside supported arithmetic range")
    return result


def numbers(text):
    return {decimal(m.group(), bounded=False) for m in re.finditer(NUMBER, text)} | {
        value for value, _ in quantities(text)
    }


def quantities(text):
    body = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
    suffix = {
        (decimal(value, bounded=False), unit(measure))
        for value, measure in re.findall(
            rf"(?<![\w.])({body})\s*([a-zA-Z%$]+)(?![\w])", text
        )
    }
    prefix = {
        (decimal(value, bounded=False), unit(measure))
        for measure, value in re.findall(
            rf"(?<!\w)(USD|INR|EUR|GBP|\$)\s*({body})(?!\w|\.\d)", text, re.IGNORECASE
        )
    }
    return suffix | prefix


def arithmetic(candidate):
    calculation = candidate.calculation
    if calculation is None:
        return "Derived claim requires structured operands"
    try:
        operands = calculation.operands
        values = [decimal(o.value) for o in operands]
        for operand, value in zip(operands, values):
            if operand.evidence_index >= len(candidate.evidence):
                return "Operand references an unknown evidence span"
            quote = candidate.evidence[operand.evidence_index].quote
            if value not in numbers(quote) or (
                operand.unit and (value, unit(operand.unit)) not in quantities(quote)
            ):
                return "Operand value/unit is absent from its referenced evidence"
        units = [unit(o.unit) for o in operands]
        op = calculation.operation
        with localcontext() as context:
            context.prec = 28
            if op in ("sum", "difference"):
                if len(set(units)) != 1 or unit(calculation.unit) != units[0]:
                    return "Arithmetic requires matching operand and result units"
                if op == "difference" and len(values) != 2:
                    return "Difference requires exactly two operands"
                expected = sum(values) if op == "sum" else values[0] - values[1]
            elif op in ("ratio", "percent"):
                if len(values) != 2 or values[1] == 0 or units[0] != units[1]:
                    return "Ratio requires two matching units and a nonzero denominator"
                if unit(calculation.unit) != ("%" if op == "percent" else ""):
                    return "Incorrect ratio/percentage result unit"
                expected = values[0] / values[1] * (100 if op == "percent" else 1)
            else:
                if len(values) != 2 or units[0] and units[1]:
                    return "Product supports one unitless scalar only"
                if unit(calculation.unit) != (units[0] or units[1]):
                    return "Incorrect product result unit"
                expected = values[0] * values[1]
        actual = decimal(calculation.result)
        if actual != expected:
            return "Application recomputation disagrees with the claimed result"
        if actual not in numbers(candidate.text):
            return "Claim text does not contain the computed result"
        if calculation.unit and (actual, unit(calculation.unit)) not in quantities(
            candidate.text
        ):
            return "Claim text does not contain the result with its correct unit"
    except (ValueError, ArithmeticError):
        return "Arithmetic values are invalid or exceed supported precision"
    return None


def deterministic_checks(candidate):
    quote = " ".join(e.quote for e in candidate.evidence)
    if candidate.type == "derived":
        error = arithmetic(candidate)
        if error:
            return "contradicted", error
    else:
        if candidate.calculation is not None:
            return (
                "insufficient_evidence",
                "Only derived claims may supply calculations",
            )
        if not numbers(candidate.text) <= numbers(quote):
            return (
                "insufficient_evidence",
                "Claim contains a quantity/date absent from cited evidence",
            )
        pairs = quantities(quote)
        for value, measure in quantities(candidate.text):
            if (
                measure
                in {
                    "day",
                    "hour",
                    "minute",
                    "second",
                    "usd",
                    "inr",
                    "%",
                    "mb",
                    "gb",
                    "kg",
                }
                and (value, measure) not in pairs
            ):
                return "contradicted", "Claimed quantity has the wrong unit"
    # Narrow, applicable rules only. Ambiguous paraphrases go to the semantic verifier.
    normalize = lambda s: re.sub(r"[^a-z0-9 ]", "", s.casefold())
    negation = r"\b(?:do not|does not|not|never|cannot)\b\s*"
    claim_words, evidence_words = normalize(candidate.text), normalize(quote)
    if re.sub(negation, "", claim_words) == re.sub(
        negation, "", evidence_words
    ) and bool(re.search(negation, claim_words)) != bool(
        re.search(negation, evidence_words)
    ):
        return "contradicted", "Negation reverses the cited statement"
    relation = r"(.+?) reports to (.+)"
    a, b = re.fullmatch(relation, claim_words), re.fullmatch(relation, evidence_words)
    if a and b and a[1] == b[2] and a[2] == b[1] and a[1] != a[2]:
        return "contradicted", "The subject and object are swapped"
    for positive, negative in (
        ("greater than", "less than"),
        ("more than", "fewer than"),
        ("before", "after"),
    ):
        if (
            positive in claim_words
            and negative in evidence_words
            and claim_words.replace(positive, "@")
            == evidence_words.replace(negative, "@")
        ):
            return "contradicted", "Comparison direction is reversed"
        if (
            negative in claim_words
            and positive in evidence_words
            and claim_words.replace(negative, "@")
            == evidence_words.replace(positive, "@")
        ):
            return "contradicted", "Comparison direction is reversed"
    return (
        None,
        "Span, literal quantity and applicable rule checks passed; semantic verification still required",
    )
