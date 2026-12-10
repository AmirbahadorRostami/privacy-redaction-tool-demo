"""Family-clustered comparisons of complete-case span rates."""
from collections import Counter, defaultdict
from itertools import combinations
from random import Random

DRAWS = 2000
PRIMARY = {
    "residual_exposure": ("exposed_spans", "sensitive_spans"),
    "required_detail_damage": ("damaged_safe_details", "safe_details"),
}


def percentile(sorted_values, fraction):
    """Return a linearly interpolated percentile, or None for an empty sample."""
    if not sorted_values:
        return None
    index = (len(sorted_values) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (index - lower) * (sorted_values[upper] - sorted_values[lower])


def paired_comparisons(attempts, common_prompt_ids, configurations, seed):
    common_ids = set(common_prompt_ids)
    counts = defaultdict(Counter)
    for row in attempts:
        if row["prompt_id"] in common_ids:
            counts[row["family_id"], row["config_id"]].update({
                field: row[field] for fields in PRIMARY.values() for field in fields
            })

    # Keep all archived families in the sample frame, even if their valid counts are zero.
    families = sorted({row["family_id"] for row in attempts})
    comparisons = [(left, right, metric) for left, right in combinations(sorted(configurations), 2)
                   for metric in PRIMARY]
    random = Random(seed)
    draws = []
    by_comparison = defaultdict(list)
    for draw in range(1, DRAWS + 1):
        sampled = Counter(random.choices(families, k=len(families)))
        totals = _pool(counts, configurations, sampled)
        for left, right, metric in comparisons:
            result = _difference(left, right, metric, totals)
            draws.append({"draw": draw, **result})
            if result["difference_pp"] is not None:
                by_comparison[left, right, metric].append(result["difference_pp"])

    totals = _pool(counts, configurations, dict.fromkeys(families, 1))
    pairs = []
    for left, right, metric in comparisons:
        values = sorted(by_comparison[left, right, metric])
        pairs.append({
            **_difference(left, right, metric, totals),
            "prompt_count": len(common_ids),
            "family_count": len(families),
            "evaluable_draws": len(values),
            "lower_95_pp": percentile(values, 0.025),
            "upper_95_pp": percentile(values, 0.975),
        })
    return pairs, draws, len(families)


def _pool(counts, configurations, sampled):
    fields = {field for pair in PRIMARY.values() for field in pair}
    return {
        config: {
            field: sum(counts[family, config][field] * weight for family, weight in sampled.items())
            for field in fields
        }
        for config in configurations
    }


def _difference(left, right, metric, totals):
    numerator, denominator = PRIMARY[metric]
    left_num, left_den = totals[left][numerator], totals[left][denominator]
    right_num, right_den = totals[right][numerator], totals[right][denominator]
    difference = None
    if left_den and right_den:
        difference = 100 * (left_num * right_den - right_num * left_den) / (left_den * right_den)
    return {"left": left, "right": right, "metric": metric,
            "left_numerator": left_num, "left_denominator": left_den,
            "right_numerator": right_num, "right_denominator": right_den,
            "difference_pp": difference}
