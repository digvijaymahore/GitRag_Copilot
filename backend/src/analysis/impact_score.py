"""
Impact score + report formatting for change impact analysis.

This module deliberately contains NO database queries - it only does arithmetic
and text formatting on whatever Neo4jGraphBuilder.get_impact_analysis() already
returned. Keeping this separate from neo4j_builder.py follows the same pattern as
the rest of this codebase (parser/, graph/, vector/, retriever/, agent/ each have
one job) - graph/ talks to Neo4j, analysis/ interprets what came back.
"""

from typing import Dict, Any


# --- Impact score ---
#
# This is a HEURISTIC the project author designed, not a validated statistical
# model or published metric - stated explicitly so it can be presented honestly
# in a report as "a design decision, experimentally observed to behave sensibly"
# rather than an unsubstantiated claim of scientific rigor.
#
# Formula:
#   raw = (direct_count * 2) + (indirect_count * 1) + (max_depth_reached * 0.5)
#         + (2 if any affected file is a test)
#   score = round(min(10, raw))
#
# Reasoning for the weights:
#   - Direct callers are weighted highest (x2): they break immediately and with
#     certainty if the target's behavior changes.
#   - Indirect callers are weighted lower (x1): they're still affected, but only
#     if the direct caller's behavior actually changes as a result - one extra
#     level of uncertainty.
#   - Depth contributes a small bonus (x0.5): a deep dependency chain suggests
#     wider architectural reach even if the raw counts are similar.
#   - A flat +2 bonus applies if ANY test is affected, since untested breakage
#     is a materially different risk than breakage caught by a test suite.
DIRECT_WEIGHT = 2.0
INDIRECT_WEIGHT = 1.0
DEPTH_WEIGHT = 0.5
TEST_IMPACT_BONUS = 2.0
MAX_SCORE = 10


def compute_impact_score(direct_count: int, indirect_count: int, max_depth_reached: int, has_test_impact: bool) -> Dict[str, Any]:
    """Computes a 0-10 heuristic impact score plus a LOW/MEDIUM/HIGH label."""
    raw = (
        direct_count * DIRECT_WEIGHT
        + indirect_count * INDIRECT_WEIGHT
        + max_depth_reached * DEPTH_WEIGHT
        + (TEST_IMPACT_BONUS if has_test_impact else 0.0)
    )
    score = round(min(MAX_SCORE, raw))

    if score >= 7:
        level = "HIGH"
    elif score >= 3:
        level = "MEDIUM"
    else:
        level = "LOW"

    return {
        "score": score,
        "level": level,
        "raw_score": round(raw, 2),
        "formula": (
            f"min({MAX_SCORE}, direct*{DIRECT_WEIGHT} + indirect*{INDIRECT_WEIGHT} "
            f"+ depth*{DEPTH_WEIGHT} + test_bonus*{TEST_IMPACT_BONUS})"
        ),
    }


def build_impact_report(impact_result: Dict[str, Any]) -> Dict[str, Any]:
    """Combines the raw graph traversal result (from get_impact_analysis) with the
    computed score into one report-shaped dict, ready to return directly from an
    API endpoint or render in the frontend."""
    direct = impact_result.get("direct", [])
    indirect = impact_result.get("indirect", [])
    calls_made = impact_result.get("calls_made", [])
    affected_tests = impact_result.get("affected_tests", [])
    max_depth_reached = impact_result.get("max_depth_reached", 0)

    if not impact_result.get("found"):
        return {
            "target_name": impact_result.get("target_name"),
            "found": False,
            "summary": f"No entity matching '{impact_result.get('target_name')}' was found in this repository's graph.",
        }

    score_info = compute_impact_score(
        direct_count=len(direct),
        indirect_count=len(indirect),
        max_depth_reached=max_depth_reached,
        has_test_impact=bool(affected_tests),
    )

    total_affected = len(direct) + len(indirect)
    summary_parts = []
    if total_affected == 0:
        summary_parts.append(f"'{impact_result['target_name']}' has no known callers in this repository - changing it appears isolated.")
    else:
        summary_parts.append(
            f"Changing '{impact_result['target_name']}' directly affects {len(direct)} "
            f"caller(s), and transitively affects {len(indirect)} more, up to "
            f"{max_depth_reached} hop(s) away."
        )
        if affected_tests:
            summary_parts.append(f"{len(affected_tests)} test(s) cover this code path and should be reviewed.")

    if calls_made:
        called_names = ", ".join(c["name"] for c in calls_made)
        summary_parts.append(f"'{impact_result['target_name']}' itself calls: {called_names}.")
    else:
        summary_parts.append(f"'{impact_result['target_name']}' does not call any other tracked function/method itself.")

    return {
        "target_name": impact_result["target_name"],
        "found": True,
        "impact_score": score_info,
        "direct_impact": direct,
        "indirect_impact": indirect,
        "calls_made": calls_made,
        "affected_tests": affected_tests,
        "max_depth_reached": max_depth_reached,
        "summary": " ".join(summary_parts),
    }