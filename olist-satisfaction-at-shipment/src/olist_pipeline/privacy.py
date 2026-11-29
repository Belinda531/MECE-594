"""Privacy and Responsible-AI helpers.

Measures implemented here (documented in ``docs/privacy_and_responsible_ai.md``):

1. **Pseudonymisation** of every identifier with a keyed hash (HMAC-SHA256).
   Without the secret salt, hashes cannot be linked back to Olist's raw ids.
2. **Data minimisation**: free-text reviews, city names, ``review_id`` and raw
   zip prefixes are dropped before anything is saved (see ``io.py`` and
   :func:`assert_no_pii`).
3. **Sensitive-proxy handling**: location columns are flagged so teammates can
   audit fairness by region or drop them.
4. **k-anonymity audit** over quasi-identifier combinations.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re

import pandas as pd

LOGGER = logging.getLogger(__name__)

# Used only when the env var is missing, so the pipeline still runs in CI.
INSECURE_DEFAULT_SALT = "dev-only-insecure-salt-change-me"

# Column names (or fragments) that must never appear in a saved dataset.
FORBIDDEN_COLUMN_PATTERNS = [
    r"^customer_id$",
    r"^customer_unique_id$",
    r"^seller_id$",
    r"^order_id$",
    r"^product_id$",
    r"^review_id$",
    r"zip",
    r"city",
    r"comment",
    r"review_comment",
    r"_lat$",
    r"_lng$",
    r"^lat$",
    r"^lng$",
]


def get_salt(env_var: str) -> str:
    """Return the hashing salt from the environment.

    Falls back to an insecure development salt with a loud warning, so CI runs
    but real releases are never silently weakly protected.
    """
    salt = os.environ.get(env_var)
    if not salt:
        LOGGER.warning(
            "Environment variable %s is not set: using an INSECURE development salt. "
            "Set it to a long random secret before sharing any output.",
            env_var,
        )
        return INSECURE_DEFAULT_SALT
    return salt


def pseudonymize(values: pd.Series, salt: str, namespace: str, length: int = 16) -> pd.Series:
    """Replace identifiers by a deterministic keyed hash.

    The same input always maps to the same output (so joins and grouped
    splits still work), but the mapping cannot be reproduced without ``salt``.
    ``namespace`` stops the same raw string from producing the same hash in two
    different columns (e.g. an order id and a customer id).

    Args:
        values: Series of raw identifiers.
        salt: Secret key.
        namespace: Column family label, e.g. ``"order"``.
        length: Hex characters kept (16 hex = 64 bits, collision-safe here).

    Returns:
        Series of hex strings with the same index. Missing values stay missing.
    """
    key = salt.encode("utf-8")

    def _hash(value: str) -> str:
        message = f"{namespace}:{value}".encode()
        return hmac.new(key, message, hashlib.sha256).hexdigest()[:length]

    uniques = values.dropna().unique()
    lookup = {v: _hash(str(v)) for v in uniques}
    return values.map(lookup)


def find_forbidden_columns(columns: list[str]) -> list[str]:
    """Return the columns whose name matches a forbidden PII pattern."""
    hits = []
    for col in columns:
        if any(re.search(pattern, col) for pattern in FORBIDDEN_COLUMN_PATTERNS):
            hits.append(col)
    return hits


def assert_no_pii(df: pd.DataFrame, allowed: set[str] | None = None) -> None:
    """Raise if a dataframe still contains raw identifiers or location detail.

    Args:
        df: Dataframe about to be written to disk.
        allowed: Column names that are explicitly allowed despite matching a pattern.

    Raises:
        ValueError: listing the offending columns.
    """
    allowed = allowed or set()
    offending = [c for c in find_forbidden_columns(list(df.columns)) if c not in allowed]
    if offending:
        raise ValueError(f"Potential PII columns present in output: {offending}")


def k_anonymity_report(df: pd.DataFrame, quasi_identifiers: list[str], k: int) -> dict:
    """Audit how many rows sit in small quasi-identifier groups.

    This is an *audit*, not a guarantee: it reports the smallest group size and
    the share of rows in groups smaller than ``k``.

    Args:
        df: Output dataframe.
        quasi_identifiers: Columns that together might single out a person.
        k: Threshold group size.

    Returns:
        Dict with ``min_group_size``, ``groups_below_k``, ``rows_below_k`` and
        ``share_rows_below_k``.
    """
    sizes = df.groupby(quasi_identifiers, observed=True, dropna=False).size()
    below = sizes[sizes < k]
    return {
        "quasi_identifiers": quasi_identifiers,
        "k": k,
        "n_groups": int(len(sizes)),
        "min_group_size": int(sizes.min()) if len(sizes) else 0,
        "groups_below_k": int(len(below)),
        "rows_below_k": int(below.sum()),
        "share_rows_below_k": float(below.sum() / max(len(df), 1)),
    }
