"""Grounding checks: what counts as a stated number, a causal claim, a wrong direction."""

from __future__ import annotations

import pytest

from decisense.evidence.formatting import (
    compact,
    filters_text,
    join_names,
    p_value_text,
    period_text,
    signed,
    value_text,
)
from decisense.evidence.grounding import (
    MINUS,
    causal_claims,
    check_text,
    direction_conflicts,
    extract_numbers,
    matching_keys,
    numeric_leaves,
    string_leaves,
)

# --------------------------------------------------------------------------- formatting


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (482_857.43, "482.9K"),
        (1_234_567.0, "1.23M"),
        (2_500_000_000.0, "2.50B"),
        (54_074.57, "54.1K"),
        (9_999.4, "9,999"),
        (950.25, "950"),
        (12.5, "12.50"),
        (-59_164.74, "-59.2K"),
        (0.0, "0.00"),
    ],
)
def test_compact(value: float, expected: str) -> None:
    assert compact(value) == expected


def test_value_and_signed_formats() -> None:
    assert value_text(11.4043, "percent") == "11.4%"
    assert value_text(1182.0, "count") == "1,182"
    assert value_text(None) == "not available"
    assert signed(-59_164.74) == "-59.2K"
    assert signed(22.0) == "+22.00"
    assert signed(5.0, "percent") == "+5.0 percentage points"
    assert p_value_text(0.00001) == "p < 0.001"
    assert p_value_text(0.0312) == "p = 0.031"


def test_period_and_list_text() -> None:
    assert period_text("2026-Q3") == "Q3 2026"
    assert period_text("2026-07") == "July 2026"
    assert period_text("2026") == "2026"
    assert period_text("2026-07-01..2026-08-15") == "2026-07-01 to 2026-08-15"
    assert join_names(["A"]) == "A"
    assert join_names(["A", "B", "C"]) == "A, B and C"
    assert filters_text([{"column": "product_category", "op": "eq", "value": "Electronics"}]) == (
        " for product category = Electronics"
    )
    assert filters_text([]) == ""


# --------------------------------------------------------------------------- reading numbers


def stated(text: str, names: tuple[str, ...] = ()) -> list[str]:
    return [m.text for m in extract_numbers(text, names)]


def test_reads_quantities_and_ignores_labels() -> None:
    text = "Revenue was 482.9K in Q3 2026, down 11.4% (-59.2K) from 542.0K in Q2 2026."
    assert stated(text) == ["482.9K", "11.4%", "-59.2K", "542.0K"]
    mentions = {m.text: m for m in extract_numbers(text)}
    assert mentions["482.9K"].value == pytest.approx(482_900)
    assert mentions["482.9K"].tolerance == pytest.approx(50, rel=1e-3)
    assert mentions["11.4%"].is_percent
    assert mentions["-59.2K"].negative
    assert mentions["-59.2K"].explicit_sign
    assert mentions["-59.2K"].value == pytest.approx(59_200)


@pytest.mark.parametrize(
    "text",
    [
        "in 2025",
        "on 2025-05-12",
        "week of 2025-05-12 10:30",
        "in 2026-07",
        "during 2026-Q3 and Q2",
        "July 2026 and May 12, 2025 and 12 May 2025",
        "the top 3 products, 2 of 5",
        "the 3rd and 21st",
        "tool version 1.0.0",
        "product P-101, order ORD-0000123, evidence ev_12ab",
        "Tablet 10in, Coffee Beans 1kg, Protein Bars 12pk, Green Tea 100ct, Olive Oil 1L, a 3x lift",
    ],
)
def test_labels_are_not_quantities(text: str) -> None:
    assert stated(text) == []


@pytest.mark.parametrize(
    ("text", "value", "tolerance", "is_percent"),
    [
        ("12 products", 12, 0.5, False),
        ("2,025 units", 2025, 0.5, False),
        ("$1,200.50", 1200.5, 0.005, False),
        ("p < 0.001", 0.001, 0.0005, False),
        ("1.23M", 1_230_000, 5_000, False),
        ("2.5 million", 2_500_000, 50_000, False),
        ("3bn", 3e9, 0.5e9, False),
        ("4.0B", 4e9, 0.05e9, False),
        ("17k", 17_000, 500, False),
        ("58.3%", 58.3, 0.05, True),
        ("58 percent", 58, 0.5, True),
        ("5.0 percentage points", 5.0, 0.05, True),
        ("11.4 %", 11.4, 0.05, True),
    ],
)
def test_scales_units_and_tolerance(
    text: str, value: float, tolerance: float, is_percent: bool
) -> None:
    (mention,) = extract_numbers(text)
    assert mention.value == pytest.approx(value)
    assert mention.tolerance == pytest.approx(tolerance, rel=1e-3)
    assert mention.is_percent is is_percent


def test_ranges_names_and_signs() -> None:
    assert stated("between 174.4K-201.7K") == ["174.4K", "201.7K"]
    assert all(not m.negative for m in extract_numbers("between 174.4K-201.7K"))
    assert stated(f"95% interval from -1.20 to {MINUS}0.88") == ["95%", "-1.20", f"{MINUS}0.88"]
    # A name passed explicitly is masked even if it would otherwise read as a number.
    assert stated("Area 51 grew 5.2%", names=("Area 51",)) == ["5.2%"]
    assert stated("Area 51 grew 5.2%") == ["51", "5.2%"]


# --------------------------------------------------------------------------- matching values

VALUES = {
    "ev_1:current_value": 482_857.43,
    "ev_1:comparison_value": 542_022.17,
    "ev_1:absolute_change": -59_164.74,
    "ev_1:percentage_change": -11.4043,
    "ev_2:members.West.share": 0.5831,
    "ev_2:member_count": 20.0,
}


def grounded(text: str) -> bool:
    (mention,) = extract_numbers(text)
    return bool(matching_keys(mention, VALUES))


@pytest.mark.parametrize(
    "text",
    [
        "482.9K",
        "482,857",
        "482,857.43",
        "0.48M",
        "11.4%",
        "-11.4%",
        "11%",
        "59.2K",
        "58.3%",
        "58%",
        "20 products",
    ],
)
def test_correctly_rounded_values_are_grounded(text: str) -> None:
    assert grounded(text)


@pytest.mark.parametrize(
    "text",
    [
        "483.0K",  # 143 away; the text claims +/-50
        "482,900",  # claims +/-0.5
        "11.5%",
        "12%",
        "58.4%",
        "0.58%",  # a share is not a percentage unless written as one hundred times larger
        "25%",
        "21 products",
        "1.2M",
    ],
)
def test_wrong_or_misrounded_values_are_not_grounded(text: str) -> None:
    assert not grounded(text)


def test_share_rule_applies_only_to_percentages() -> None:
    (plain,) = extract_numbers("a score of 58.3")
    assert matching_keys(plain, VALUES) == []
    (percent,) = extract_numbers("a share of 58.3%")
    assert matching_keys(percent, VALUES) == ["ev_2:members.West.share"]


def test_numeric_and_string_leaves() -> None:
    data = {
        "total": 10,
        "flag": True,  # booleans are not numbers
        "missing": None,
        "nan": float("nan"),
        "by_dimension": [
            {"dimension": "category", "contributors": [{"member": "Tablet 10in", "change": -5.5}]}
        ],
        "points": [{"value": 1.5}, {"value": 2.5}],
    }
    assert numeric_leaves(data) == {
        "total": 10.0,
        "by_dimension.category.contributors.Tablet 10in.change": -5.5,
        "points.0.value": 1.5,
        "points.1.value": 2.5,
    }
    assert string_leaves(data) == {"category", "Tablet 10in"}


# --------------------------------------------------------------------------- causal wording


@pytest.mark.parametrize(
    ("text", "phrases"),
    [
        ("Advertising caused the decline.", ["caused"]),
        ("The decline was due to lower prices.", ["due to"]),
        ("Lower volume led to lower revenue.", ["led to"]),
        ("Revenue fell because of the price increase.", ["because of"]),
        ("The price change resulted in fewer units.", ["resulted in"]),
        ("This is a causal effect of price on demand.", ["causal"]),
        ("The reason for the drop is weak demand in the West.", ["The reason for"]),
        ("Revenue fell 5%. That was due to pricing.", ["due to"]),
    ],
)
def test_asserted_causes_are_flagged(text: str, phrases: list[str]) -> None:
    assert causal_claims(text) == phrases


@pytest.mark.parametrize(
    "text",
    [
        "Electronics accounts for 90.0% of the decline.",
        "The change comes from lower volume, not from prices.",
        "An anomaly marks an unusual value; it does not explain what caused it.",
        "This is an estimated association, not a proven causal effect.",
        "The drop may be due to seasonality.",
        "We cannot say whether price changes led to lower demand.",
        "Test whether the price increase caused the fall in units.",
        "A 1% higher price is associated with about 1.04% fewer units sold.",
        "Investigate what caused the dip in the West.",
    ],
)
def test_hedged_negated_and_arithmetic_statements_are_not_flagged(text: str) -> None:
    assert causal_claims(text) == []


# --------------------------------------------------------------------------- direction


def test_direction_of_a_change_must_match_its_sign() -> None:
    assert direction_conflicts("Revenue rose 11.4% from the prior quarter.", VALUES) == ["11.4%"]
    assert direction_conflicts("Revenue fell 11.4% from the prior quarter.", VALUES) == []
    assert direction_conflicts("Revenue was 482.9K, down 11.4% (-59.2K) from 542.0K.", VALUES) == []
    assert direction_conflicts("Revenue changed by +59.2K.", VALUES) == ["+59.2K"]
    # The nearest direction word before the number is the one that counts.
    assert direction_conflicts("Costs rose while revenue declined 11.4%.", VALUES) == []
    # No direction word, or a value that is not a change: nothing to check.
    assert direction_conflicts("The change was 11.4%.", VALUES) == []
    assert direction_conflicts("Revenue rose to 482.9K.", VALUES) == []


def test_direction_word_after_the_number_and_ambiguous_matches() -> None:
    anomaly = {"ev_3:anomalies.2025-05-12.deviation_pct": 112.3}
    assert direction_conflicts("2025-05-12 was 112.3% below its expected level.", anomaly) == [
        "112.3%"
    ]
    assert direction_conflicts("2025-05-12 was 112.3% above its expected level.", anomaly) == []
    both = {
        "ev_4:contributors.A.percentage_change": 20.0,
        "ev_4:contributors.B.percentage_change": -20.0,
    }
    assert direction_conflicts("B fell 20.0% while A rose 20.0%.", both) == []


# --------------------------------------------------------------------------- combined


def test_check_text_reports_every_kind_of_problem() -> None:
    text = "Revenue rose 11.4% to 483.5K because of a 25% price cut."
    codes = sorted(issue.code for issue in check_text(text, VALUES))
    assert codes == [
        "causal_language",
        "direction_conflict",
        "ungrounded_number",
        "ungrounded_number",
    ]
    fragments = {issue.fragment for issue in check_text(text, VALUES)}
    assert fragments == {"11.4%", "483.5K", "25%", "because of"}

    clean = "Revenue was 482.9K in Q3 2026, down 11.4% (-59.2K) from 542.0K in Q2 2026."
    assert check_text(clean, VALUES) == []
    assert check_text("No numbers and no claims here.", {}) == []


def test_only_fraction_fields_may_be_quoted_as_percentages() -> None:
    values = {
        "ev_1:elasticity": -0.4,
        "ev_1:p_value": 0.03,
        "ev_1:r_squared": 0.42,
        "ev_2:score_weights.size": 0.35,
        "ev_2:segments.Champions.value_share": 0.6001,
    }

    def keys(text: str) -> list[str]:
        (mention,) = extract_numbers(text)
        return matching_keys(mention, values)

    # An elasticity of -0.4 is not "40%", and a p-value of 0.03 is not "3%".
    assert keys("40%") == []
    assert keys("3%") == []
    assert keys("an elasticity of -0.40") == ["ev_1:elasticity"]
    assert keys("p = 0.030") == ["ev_1:p_value"]
    # Fractions read naturally as percentages, and only as the right ones.
    assert keys("42%") == ["ev_1:r_squared"]
    assert keys("35%") == ["ev_2:score_weights.size"]
    assert keys("60.0%") == ["ev_2:segments.Champions.value_share"]
    assert keys("0.60%") == []
    assert keys("R-squared of 0.42") == ["ev_1:r_squared"]


def test_numeric_category_labels_do_not_corrupt_or_trigger_the_check() -> None:
    # A flag column has the values "0" and "1"; a store column has the value "404".
    names = ("0", "1", "404", "Tablet 10in")
    values = {"ev:contribution_pct": 90.5, "ev:other": 110.0}
    # Masking the label "0" must not eat the zero inside 90.5 or 110.
    assert [m.text for m in extract_numbers("0 accounts for 90.5% and 1 for 110", names)] == [
        "90.5%",
        "110",
    ]
    assert check_text("By promotion, 0 accounts for 90.5% of it.", values, names) == []
    # A numeric label can be named without a calculation behind it...
    assert check_text("Store 404 accounts for 90.5% of the decline.", values, names) == []
    # ...but the same digits written as a quantity are still checked.
    assert [i.fragment for i in check_text("Store 404 grew 404%.", values, names)] == ["404%"]
    assert [m.text for m in extract_numbers("Tablet 10in grew 10.5%", names)] == ["10.5%"]


def test_model_written_text_is_held_to_the_numbers_it_was_shown() -> None:
    from decisense.evidence.grounding import stated_values

    shown = ["Running Shoes scored 71.8 with revenue of 33.6K, up 1.0%, margin 52.8%."]
    stated = stated_values(shown, ())
    assert sorted(stated.values()) == [1.0, 52.8, 71.8, 33_600.0]
    # Evidence behind the statement contains many more numbers, e.g. another product's 42.1% margin.
    evidence = {"ev:members.Running Shoes.margin_pct": 52.8, "ev:members.Blender.margin_pct": 42.1}

    # Against the raw evidence, an invented "42%" happens to match an unrelated value...
    assert check_text("Expect a 42% uplift.", evidence) == []
    # ...against what was actually stated, it does not.
    assert [i.fragment for i in check_text("Expect a 42% uplift.", stated)] == ["42%"]
    # Repeating a stated number, or rounding it more coarsely, is fine.
    assert check_text("Margin is 52.8%, about 53%, on revenue of roughly 34K.", stated) == []
    assert [i.fragment for i in check_text("Margin is 52.9%.", stated)] == ["52.9%"]
