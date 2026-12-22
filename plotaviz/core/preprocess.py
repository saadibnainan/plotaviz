"""The preprocessing pipeline — an ordered, replayable list of steps.

This module is deliberately not a set of functions that mutate a dataframe. Every transformation
is a :class:`Step` object that can be serialized, replayed, reordered, removed, and rendered as
source code. One design buys four features:

* **Undo/redo** — drop the last step and re-run from the original frame.
* **Session replay** — a ``.pviz`` file stores the step list, not the cleaned data.
* **Code generation** — each step knows how to write itself as pandas source.
* **Cheap type overrides** — changing an inferred type re-runs a short list, not a bespoke path.

Steps never mutate their input. Each returns a new frame plus a :class:`StepReport` describing
what changed, and those reports are what the cleaning report in the UI is built from.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, cast

import numpy as np
import pandas as pd

from .errors import PlotaVizError, PreprocessError
from .profiler import BOOLEAN, CATEGORICAL, CURRENCY_SYMBOLS, DATETIME, NUMERIC, TEXT

#: Missing-value strategies accepted by :class:`FillMissing`.
FILL_STRATEGIES: tuple[str, ...] = ("drop", "mean", "median", "mode", "ffill", "bfill", "zero")

#: Missing-value choices offered to users: ``"keep"`` (leave gaps alone — the default, because
#: imputing silently invents data) or one of :data:`FILL_STRATEGIES`.
MISSING_CHOICES: tuple[str, ...] = ("keep", *FILL_STRATEGIES)

#: What to do with outliers: nothing, add ``<column>__outlier`` flags, or drop the rows.
OUTLIER_ACTIONS: tuple[str, ...] = ("off", "flag", "drop")

#: Outlier detection methods accepted by :class:`FlagOutliers`.
OUTLIER_METHODS: tuple[str, ...] = ("iqr", "zscore")

#: Column appended by :class:`FlagOutliers`. Flagging is non-destructive by default.
OUTLIER_FLAG_SUFFIX = "__outlier"


@dataclass
class StepReport:
    """What one step actually did.

    Attributes:
        step: The step's ``kind``.
        summary: One-line, user-facing description of the change.
        rows_before: Row count entering the step.
        rows_after: Row count leaving it.
        details: Structured extras (per-column counts, chosen fill values).
    """

    step: str
    summary: str
    rows_before: int = 0
    rows_after: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def rows_removed(self) -> int:
        """Rows dropped by this step (never negative)."""
        return max(0, self.rows_before - self.rows_after)


class Step:
    """Base class for a replayable preprocessing step.

    Subclasses implement :meth:`apply` and :meth:`to_code`, declare a unique :attr:`kind`, and
    are registered automatically for deserialization.
    """

    #: Unique identifier used in session files and the registry.
    kind: ClassVar[str] = "step"

    #: Populated by ``__init_subclass__``; maps ``kind`` to the class.
    registry: ClassVar[dict[str, type[Step]]] = {}

    #: Human-readable label for the UI's step list.
    label: str = "Step"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.kind != "step":
            Step.registry[cls.kind] = cls

    # ------------------------------------------------------------------ contract

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, StepReport]:
        """Return a new frame plus a report. Must not mutate ``df``."""
        raise NotImplementedError

    def to_code(self) -> list[str]:
        """Return pandas source lines reproducing this step on a variable named ``df``."""
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        """Serialize for a session file."""
        payload = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        return {"kind": self.kind, **payload}

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Step:
        """Rebuild a step from its serialized form.

        Raises:
            PreprocessError: If ``kind`` is missing or unknown (e.g. a newer session file).
        """
        data = dict(data)
        kind = data.pop("kind", None)
        if kind is None:
            raise PreprocessError("A preprocessing step is missing its 'kind' field.")
        cls = Step.registry.get(str(kind))
        if cls is None:
            raise PreprocessError(
                f"Unknown preprocessing step {kind!r}.",
                hint="This session may have been saved by a newer version of PlotaViz.",
            )
        try:
            return cls(**data)
        except TypeError as exc:
            raise PreprocessError(
                f"Preprocessing step {kind!r} has parameters this version does not understand.",
                hint=str(exc),
            ) from exc

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if not k.startswith("_"))
        return f"{type(self).__name__}({args})"


# ---------------------------------------------------------------------------- steps


class NormalizeColumnNames(Step):
    """Strip whitespace and convert column names to ``snake_case``.

    Runs first in the default pipeline so every later step, filter, and generated script can
    refer to columns by a predictable name.

    Args:
        enabled: ``False`` leaves names alone.
        keep_unicode: Keep letters outside a–z (``Größe`` → ``größe``) instead of replacing them,
            which turned ``Größe`` into ``gr_e`` and ``名前`` into ``column``. Off by default only
            so that sessions saved before this existed keep the names their filters and charts
            refer to; :func:`default_pipeline` turns it on.
    """

    kind = "normalize_columns"
    label = "Normalize column names"

    def __init__(self, enabled: bool = True, keep_unicode: bool = False) -> None:
        self.enabled = enabled
        self.keep_unicode = keep_unicode

    @staticmethod
    def normalize(name: Any, *, keep_unicode: bool = False) -> str:
        """Convert one column name to snake_case, preserving digits and collapsing separators."""
        text = str(name).strip()
        if keep_unicode:
            # NFKC joins letters macOS stores as letter + accent. Marks (category M) are the vowel
            # signs of Bengali, Hindi, Thai…: part of the word, though not "alphanumeric".
            text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
        if keep_unicode:
            text = "".join(
                c if c.isalnum() or unicodedata.category(c)[0] == "M" else "_" for c in text
            )
        else:
            text = re.sub(r"[^0-9a-zA-Z]+", "_", text)
        text = re.sub(r"_+", "_", text).strip("_").lower()
        return text or "column"

    def names(self, columns: Iterable[Any]) -> list[str]:
        """The new name of every column, in order, with collisions numbered (``a``, ``a_2``)."""
        if not self.enabled:
            return [str(column) for column in columns]
        names: list[str] = []
        used: set[str] = set()
        for column in columns:
            base = name = self.normalize(column, keep_unicode=self.keep_unicode)
            number = 2
            while name in used:
                name, number = f"{base}_{number}", number + 1
            used.add(name)
            names.append(name)
        return names

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, StepReport]:
        if not self.enabled:
            return df, StepReport(self.kind, "Column names left as they are.", len(df), len(df))

        names = self.names(df.columns)
        renamed = {str(old): new for old, new in zip(df.columns, names, strict=True) if old != new}
        # By position: a lookup by name misses headers that are not text (an Excel column 2024).
        out = df.copy(deep=False)
        out.columns = pd.Index(names)
        summary = (
            f"Renamed {len(renamed)} column(s) to snake_case."
            if renamed
            else "Column names were already clean."
        )
        return out, StepReport(self.kind, summary, len(df), len(out), {"renamed": renamed})

    def to_code(self) -> list[str]:
        if not self.enabled:
            return []
        return [
            "# Normalize column names to snake_case",
            *self.helper_code(),
            "df.columns = _clean_names(df.columns)",
        ]

    def helper_code(self) -> list[str]:
        """Source of ``_clean_names``, the generated script's copy of :meth:`names`."""
        if self.keep_unicode:
            imports = "import re, unicodedata"
            text = "unicodedata.normalize('NFKC', str(name).strip())"
            replace = [
                "        text = ''.join(c if c.isalnum() or unicodedata.category(c)[0] == 'M' "
                "else '_'",
                "                       for c in text)",
            ]
        else:
            imports, text = "import re", "str(name).strip()"
            replace = ["        text = re.sub(r'[^0-9a-zA-Z]+', '_', text)"]
        return [
            imports,
            "def _clean_names(columns):",
            "    names = []",
            "    for name in columns:",
            f"        text = re.sub(r'([a-z0-9])([A-Z])', r'\\1_\\2', {text})",
            *replace,
            "        base = text = re.sub(r'_+', '_', text).strip('_').lower() or 'column'",
            "        number = 2",
            "        while text in names:  # two columns with the same clean name",
            "            text, number = f'{base}_{number}', number + 1",
            "        names.append(text)",
            "    return names",
        ]


class CoerceTypes(Step):
    """Apply column type decisions — inferred roles and any user overrides.

    Args:
        types: ``{column: role}`` where role is one of the profiler's roles. Columns not listed
            are left alone.
        formats: ``{column: decimal mark}`` for text columns of amounts with a unit (``$1,250.50``,
            ``1.250,50 €``, ``12%``), from :func:`~plotaviz.core.profiler.unit_number_mark`. The
            unit and grouping are removed before the column is read as numbers; ``12%`` becomes 12.
    """

    kind = "coerce_types"
    label = "Apply column types"

    def __init__(
        self, types: dict[str, str] | None = None, formats: dict[str, str] | None = None
    ) -> None:
        self.types = dict(types or {})
        self.formats = dict(formats or {})

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, StepReport]:
        out = df.copy()
        applied: dict[str, str] = {}
        failed: dict[str, str] = {}
        infinite: dict[str, int] = {}
        with_unit: list[str] = []
        unreadable = 0

        for col, role in self.types.items():
            if col not in out.columns:
                continue
            try:
                if role == DATETIME:
                    out[col] = pd.to_datetime(out[col], errors="coerce", format="mixed")
                elif role == NUMERIC:
                    values = out[col]
                    has_unit = col in self.formats and not pd.api.types.is_numeric_dtype(values)
                    if has_unit:
                        values = _strip_units(values, self.formats[col])
                    numbers = pd.to_numeric(values, errors="coerce")
                    if has_unit:
                        with_unit.append(col)
                        unreadable += int((numbers.isna() & out[col].notna()).sum())
                    # No axis or histogram can span infinity: treat it as a missing value.
                    unbounded = numbers.isin([np.inf, -np.inf])
                    if unbounded.any():
                        infinite[col] = int(unbounded.sum())
                        numbers = numbers.mask(unbounded)
                    out[col] = numbers
                elif role == BOOLEAN:
                    out[col] = _to_boolean(out[col])
                elif role in (CATEGORICAL, TEXT):
                    out[col] = out[col].astype("object")
                else:
                    continue
            except Exception as exc:
                failed[col] = str(exc)
                continue
            applied[col] = role

        parts = []
        if applied:
            parts.append(f"Applied types to {len(applied)} column(s).")
        if failed:
            parts.append(f"{len(failed)} column(s) could not be converted and were left as-is.")
        if with_unit:
            parts.append(f"Read currency or percent text as numbers: {', '.join(with_unit)}.")
        if unreadable:
            parts.append(f"{unreadable:,} value(s) in them are not numbers and are now missing.")
        if infinite:
            parts.append(
                f"{sum(infinite.values()):,} infinite value(s) in {', '.join(infinite)} "
                "are treated as missing."
            )
        summary = " ".join(parts) or "No type changes were needed."
        return out, StepReport(
            self.kind, summary, len(df), len(out), {"applied": applied, "failed": failed}
        )

    def to_code(self) -> list[str]:
        # Mirrors apply() exactly: `format="mixed"` for dates (without it pandas infers one format
        # from the first value and silently drops the rest), the same true/false token mapping,
        # and the object cast for categories, which changes how later steps treat the column.
        lines: list[str] = []
        needs_bool_helper = False
        for col, role in self.types.items():
            if role == DATETIME:
                lines.append(
                    f"df[{col!r}] = pd.to_datetime(df[{col!r}], errors='coerce', format='mixed')"
                )
            elif role == NUMERIC:
                source = f"df[{col!r}]"
                if col in self.formats:
                    lines.append(f"# {col}: remove the unit and digit grouping")
                    lines += [
                        f"if not pd.api.types.is_numeric_dtype({source}):",
                        f"    {source} = {_strip_units_code(source, self.formats[col])}",
                    ]
                lines.append(f"{source} = pd.to_numeric({source}, errors='coerce')")
            elif role == BOOLEAN:
                needs_bool_helper = True
                lines.append(f"df[{col!r}] = _to_boolean(df[{col!r}])")
            elif role in (CATEGORICAL, TEXT):
                lines.append(f"df[{col!r}] = df[{col!r}].astype('object')")
        if not lines:
            return []
        numeric = [col for col, role in self.types.items() if role == NUMERIC]
        if numeric:
            lines += [
                "# Infinite values cannot be drawn; treat them as missing",
                f"for column in {numeric!r}:",
                "    df[column] = df[column].mask(df[column].isin([float('inf'), float('-inf')]))",
            ]
        helper = (
            [
                "def _to_boolean(s):",
                "    if pd.api.types.is_bool_dtype(s):",
                "        return s.astype('boolean')",
                f"    tokens = {_BOOLEAN_TOKENS!r}",
                "    return s.map(lambda v: tokens.get(str(v).strip().lower())).astype('boolean')",
                "",
            ]
            if needs_bool_helper
            else []
        )
        return ["# Column types", *helper, *lines]


class FillMissing(Step):
    """Handle missing values with an explicit, reported strategy.

    Args:
        strategy: One of :data:`FILL_STRATEGIES`. ``"drop"`` removes rows with any null in the
            targeted columns; the rest impute.
        columns: Columns to act on. ``None`` means every column the strategy makes sense for.
    """

    kind = "fill_missing"
    label = "Handle missing values"

    def __init__(self, strategy: str = "median", columns: list[str] | None = None) -> None:
        if strategy not in FILL_STRATEGIES:
            raise PreprocessError(
                f"Unknown missing-value strategy {strategy!r}.",
                hint=f"Choose one of: {', '.join(FILL_STRATEGIES)}.",
            )
        self.strategy = strategy
        self.columns = list(columns) if columns else None

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, StepReport]:
        out = df.copy()
        targets = [c for c in (self.columns or out.columns) if c in out.columns]
        before_missing = {c: int(out[c].isna().sum()) for c in targets}
        touched = {c: n for c, n in before_missing.items() if n > 0}

        if not touched:
            return out, StepReport(
                self.kind, "No missing values to handle.", len(df), len(out), {"filled": {}}
            )

        fills: dict[str, Any] = {}
        if self.strategy == "drop":
            out = out.dropna(subset=list(touched))
        else:
            for col in touched:
                series = out[col]
                value: Any = None
                # Booleans count as numeric to pandas, but a median of True/False is 0.5 or 1.0
                # and filling a boolean column with it raises — which used to abort the whole
                # load for any yes/no column with a blank cell. They are left missing instead.
                is_measure = pd.api.types.is_numeric_dtype(
                    series
                ) and not pd.api.types.is_bool_dtype(series)
                if self.strategy == "mean" and is_measure:
                    value = series.mean()
                elif self.strategy == "median" and is_measure:
                    value = series.median()
                elif self.strategy == "zero" and is_measure:
                    value = 0
                elif self.strategy == "mode":
                    modes = series.mode(dropna=True)
                    value = modes.iloc[0] if not modes.empty else None
                elif self.strategy == "ffill":
                    out[col] = series.ffill()
                    fills[col] = "forward-filled"
                    continue
                elif self.strategy == "bfill":
                    out[col] = series.bfill()
                    fills[col] = "back-filled"
                    continue

                if value is None or (isinstance(value, float) and np.isnan(value)):
                    # A non-numeric column under a numeric strategy: leave it, and say so.
                    continue
                out[col] = series.fillna(value)
                fills[col] = value

        summary = (
            f"Dropped rows with missing values in {len(touched)} column(s)."
            if self.strategy == "drop"
            else f"Filled missing values in {len(fills)} column(s) using the "
            f"{self.strategy} strategy."
        )
        return out, StepReport(
            self.kind,
            summary,
            len(df),
            len(out),
            {"strategy": self.strategy, "missing_before": touched, "filled": _stringify(fills)},
        )

    def to_code(self) -> list[str]:
        # `select_dtypes('number')` excludes booleans, matching apply(), which leaves them alone.
        targets = (
            f"[_c for _c in {self.columns!r} if _c in df.columns]"
            if self.columns
            else "list(df.columns)"
        )
        numeric = (
            f"[_c for _c in df.select_dtypes('number').columns if _c in {self.columns!r}]"
            if self.columns
            else "df.select_dtypes('number').columns"
        )
        if self.strategy == "drop":
            subset = f"subset={targets}" if self.columns else ""
            return ["# Missing values: drop", f"df = df.dropna({subset})"]
        if self.strategy in {"ffill", "bfill"}:
            method = "ffill" if self.strategy == "ffill" else "bfill"
            if not self.columns:
                return [f"# Missing values: {method}", f"df = df.{method}()"]
            return [
                f"# Missing values: {method}",
                f"_cols = {targets}",
                f"df[_cols] = df[_cols].{method}()",
            ]
        if self.strategy == "zero":
            return [
                "# Missing values: fill numeric columns with 0",
                f"_num = {numeric}",
                "df[_num] = df[_num].fillna(0)",
            ]
        if self.strategy == "mode":
            return [
                "# Missing values: fill with the most frequent value",
                f"for _c in {targets}:",
                "    _modes = df[_c].mode(dropna=True)",
                "    if not _modes.empty:",
                "        df[_c] = df[_c].fillna(_modes.iloc[0])",
            ]
        return [
            f"# Missing values: fill numeric columns with the column {self.strategy}",
            f"_num = {numeric}",
            f"df[_num] = df[_num].fillna(df[_num].{self.strategy}())",
        ]


class FlagOutliers(Step):
    """Flag outliers without removing them.

    Non-destructive by default: a boolean ``<column>__outlier`` companion column is added and the
    count is reported. Removing data silently is how people end up with charts that lie.

    Args:
        method: ``"iqr"`` (Tukey fences) or ``"zscore"``.
        threshold: IQR multiplier, or the absolute z-score cutoff.
        columns: Numeric columns to check. ``None`` checks all numeric columns.
        drop: When True, drop flagged rows instead of marking them.
    """

    kind = "flag_outliers"
    label = "Flag outliers"

    def __init__(
        self,
        method: str = "iqr",
        threshold: float = 1.5,
        columns: list[str] | None = None,
        drop: bool = False,
    ) -> None:
        if method not in OUTLIER_METHODS:
            raise PreprocessError(
                f"Unknown outlier method {method!r}.",
                hint=f"Choose one of: {', '.join(OUTLIER_METHODS)}.",
            )
        self.method = method
        self.threshold = float(threshold)
        self.columns = list(columns) if columns else None
        self.drop = bool(drop)

    def _mask(self, series: pd.Series) -> pd.Series:
        """Boolean mask of outliers in one numeric series.

        Both methods have a degenerate case: a column where most values are identical has an IQR
        (and a standard deviation) of zero, and the naive fence then flags nothing — including a
        value a thousand times larger than the rest, which is exactly the case a user cares about.
        When that happens both fall back to the **modified z-score** built on the median absolute
        deviation, with the conventional 3.5 cutoff.
        """
        values = pd.to_numeric(series, errors="coerce")

        if self.method == "iqr":
            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            iqr = q3 - q1
            if pd.isna(iqr):
                return pd.Series(False, index=series.index)
            if iqr != 0:
                low, high = q1 - self.threshold * iqr, q3 + self.threshold * iqr
                return ((values < low) | (values > high)).fillna(False)
            return self._mad_mask(values)

        std = values.std()
        if pd.isna(std):
            return pd.Series(False, index=series.index)
        if std != 0:
            return (((values - values.mean()).abs() / std) > self.threshold).fillna(False)
        return self._mad_mask(values)

    @staticmethod
    def _mad_mask(values: pd.Series) -> pd.Series:
        """Modified z-score fallback for distributions with no usable spread."""
        median = values.median()
        deviation = (values - median).abs()
        mad = deviation.median()
        if pd.isna(mad):
            return pd.Series(False, index=values.index)
        if mad == 0:
            # Every value but a handful is identical; anything that differs is the anomaly.
            return (values != median).fillna(False)
        return ((0.6745 * deviation / mad) > 3.5).fillna(False)

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, StepReport]:
        out = df.copy()
        targets = self.columns or list(out.select_dtypes(include="number").columns)
        targets = [c for c in targets if c in out.columns]

        counts: dict[str, int] = {}
        any_mask = pd.Series(False, index=out.index)
        for col in targets:
            mask = self._mask(out[col]).fillna(False)
            n = int(mask.sum())
            if n == 0:
                continue
            counts[col] = n
            any_mask |= mask
            if not self.drop:
                out[f"{col}{OUTLIER_FLAG_SUFFIX}"] = mask

        if self.drop and counts:
            out = out.loc[~any_mask]

        total = int(any_mask.sum())
        if not counts:
            summary = "No outliers detected."
        elif self.drop:
            summary = f"Removed {total:,} outlier row(s) across {len(counts)} column(s)."
        else:
            summary = (
                f"Flagged {total:,} outlier row(s) across {len(counts)} column(s). "
                "The rows are kept; flag columns were added."
            )
        return out, StepReport(
            self.kind,
            summary,
            len(df),
            len(out),
            {"method": self.method, "threshold": self.threshold, "per_column": counts},
        )

    def to_code(self) -> list[str]:
        cols = repr(self.columns) if self.columns else "list(df.select_dtypes('number').columns)"
        # The modified z-score fallback is emitted too, so the script flags the same rows the app
        # did on columns whose spread is zero.
        helper = [
            "def _mad_outliers(s):",
            '    """Modified z-score, used when a column has no usable spread."""',
            "    _med = s.median()",
            "    _dev = (s - _med).abs()",
            "    _mad = _dev.median()",
            "    if _mad == 0:",
            "        return (s != _med).fillna(False)",
            "    return ((0.6745 * _dev / _mad) > 3.5).fillna(False)",
            "",
        ]
        if self.method == "iqr":
            body = [
                f"for _c in {cols}:",
                "    _q1, _q3 = df[_c].quantile(0.25), df[_c].quantile(0.75)",
                "    _iqr = _q3 - _q1",
                "    if _iqr:",
                f"        _mask = ((df[_c] < _q1 - {self.threshold} * _iqr) | "
                f"(df[_c] > _q3 + {self.threshold} * _iqr)).fillna(False)",
                "    else:",
                "        _mask = _mad_outliers(df[_c])",
            ]
        else:
            body = [
                f"for _c in {cols}:",
                "    _std = df[_c].std()",
                "    if _std:",
                f"        _mask = (((df[_c] - df[_c].mean()).abs() / _std) > "
                f"{self.threshold}).fillna(False)",
                "    else:",
                "        _mask = _mad_outliers(df[_c])",
            ]
        # Only touch the frame when something was actually flagged — matching the app, which
        # does not add an all-False flag column for a column with no outliers.
        tail = (
            ["    if _mask.any():", "        df = df.loc[~_mask]"]
            if self.drop
            else ["    if _mask.any():", f"        df[_c + {OUTLIER_FLAG_SUFFIX!r}] = _mask"]
        )
        return [f"# Outliers ({self.method})", *helper, *body, *tail]


class Deduplicate(Step):
    """Remove duplicate rows and report how many went.

    Args:
        subset: Columns that define a duplicate. ``None`` means the whole row.
        keep: Which duplicate to keep — ``"first"``, ``"last"``, or ``False`` to drop all.
    """

    kind = "deduplicate"
    label = "Remove duplicate rows"

    def __init__(self, subset: list[str] | None = None, keep: str = "first") -> None:
        self.subset = list(subset) if subset else None
        self.keep = keep

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, StepReport]:
        subset = [c for c in self.subset if c in df.columns] if self.subset else None
        keep = cast(Literal["first", "last", False], self.keep)
        out = df.drop_duplicates(subset=subset, keep=keep)
        removed = len(df) - len(out)
        summary = (
            f"Removed {removed:,} duplicate row(s)." if removed else "No duplicate rows found."
        )
        return out, StepReport(self.kind, summary, len(df), len(out), {"removed": removed})

    def to_code(self) -> list[str]:
        subset = f"subset={self.subset!r}, " if self.subset else ""
        return ["# Duplicates", f"df = df.drop_duplicates({subset}keep={self.keep!r})"]


class QueryFilter(Step):
    """Filter rows with a pandas ``query`` expression — the free-text filter bar.

    Args:
        expression: A pandas query string, e.g. ``"revenue > 1000 and region == 'EMEA'"``.
    """

    kind = "query_filter"
    label = "Query filter"

    def __init__(self, expression: str) -> None:
        self.expression = str(expression)

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, StepReport]:
        expr = self.expression.strip()
        if not expr:
            return df, StepReport(self.kind, "Empty filter — nothing applied.", len(df), len(df))
        try:
            out = df.query(expr)
        except Exception as exc:
            raise PreprocessError(
                f"The filter {expr!r} could not be applied.",
                hint=(
                    "Use pandas query syntax, e.g. revenue > 1000 and region == 'EMEA'. "
                    f"Underlying error: {exc}"
                ),
            ) from exc
        return out, StepReport(
            self.kind,
            f"Filter {expr!r} kept {len(out):,} of {len(df):,} rows.",
            len(df),
            len(out),
            {"expression": expr},
        )

    def to_code(self) -> list[str]:
        return ["# Filter", f"df = df.query({self.expression!r})"]


class ColumnFilter(Step):
    """Filter one column with a structured predicate — the per-column filter widgets.

    Args:
        column: Column to filter on.
        op: ``"between"`` (numeric range or date range), ``"in"`` (multi-select), or
            ``"contains"`` (case-insensitive text search).
        value: ``[low, high]`` for ``between``, a list of allowed values for ``in``, or the text to
            look for.
    """

    kind = "column_filter"
    label = "Column filter"

    def __init__(self, column: str, op: str, value: Any) -> None:
        if op not in {"between", "in", "contains"}:
            raise PreprocessError(f"Unknown filter operation {op!r}.")
        self.column = str(column)
        self.op = op
        self.value = value

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, StepReport]:
        if self.column not in df.columns:
            return df, StepReport(
                self.kind,
                f"Column {self.column!r} is not present; filter skipped.",
                len(df),
                len(df),
            )
        series = df[self.column]
        if self.op == "between":
            low, high = self.value
            described = f"{self.column} between {low} and {high}"
            if pd.api.types.is_datetime64_any_dtype(series):
                low, high = _date_bounds(low, high, getattr(series.dt, "tz", None))
            mask = series.between(low, high)
        elif self.op == "contains":
            described = f"{self.column} contains {self.value!r}"
            text = series.astype("string").str.lower()
            mask = text.str.contains(str(self.value).lower(), regex=False)
        else:
            allowed = list(self.value)
            mask = series.isin(allowed)
            shown = ", ".join(map(str, allowed[:4]))
            described = f"{self.column} in [{shown}{' …' if len(allowed) > 4 else ''}]"

        out = df.loc[mask.fillna(False)]
        return out, StepReport(
            self.kind,
            f"Filter {described} kept {len(out):,} of {len(df):,} rows.",
            len(df),
            len(out),
            {"column": self.column, "op": self.op, "value": _stringify(self.value)},
        )

    def to_code(self) -> list[str]:
        if self.op == "between":
            low, high = self.value
            if _is_date_only(high):
                # A date-only upper bound means "through the end of that day", and the bounds
                # take the column's timezone — exactly as apply() does.
                return [
                    "# Column filter (the end date is inclusive)",
                    f"_lo = pd.Timestamp({low!r})",
                    f"_hi = pd.Timestamp({high!r}) + pd.Timedelta(days=1) - pd.Timedelta(1, 'ns')",
                    f"_tz = getattr(df[{self.column!r}].dt, 'tz', None)",
                    "if _tz is not None:",
                    "    _lo, _hi = _lo.tz_localize(_tz), _hi.tz_localize(_tz)",
                    f"df = df[df[{self.column!r}].between(_lo, _hi)]",
                ]
            return [
                "# Column filter",
                f"df = df[df[{self.column!r}].between({low!r}, {high!r})]",
            ]
        if self.op == "contains":
            return [
                "# Column filter (text search, ignoring case)",
                f"_text = df[{self.column!r}].astype('string').str.lower()",
                f"df = df[_text.str.contains({str(self.value).lower()!r}, regex=False)"
                ".fillna(False)]",
            ]
        return ["# Column filter", f"df = df[df[{self.column!r}].isin({list(self.value)!r})]"]


class JoinDataset(Step):
    """Bring in columns from a second file by matching key columns — a pandas ``merge``.

    The second file's column names are normalized exactly like the main file's, so keys line up
    after renaming. Rows are matched on ``on``; ``how="left"`` keeps every row of the main data,
    ``"inner"`` keeps only rows found in both. The report says how many rows matched, and warns
    when the second file repeats a key — which multiplies rows, the classic join surprise.

    Args:
        path: The second dataset.
        on: Key columns (normalized names) in the main data.
        how: ``"left"`` or ``"inner"``.
        read_options: Import options for the second file (as for the main one).
        sha256: Hash of the second file when the join was set up, to flag later changes.
        suffix: Appended to second-file columns whose names clash with the main data.
        normalize: Whether the second file's column names are normalized.
        keep_unicode: As for :class:`NormalizeColumnNames`; must match the main data's setting.
        right_on: The key columns' names in the second file, in the order of ``on``, when they
            differ (``customer_id`` ↔ ``id``). The result keeps the main data's names.
    """

    kind = "join_dataset"
    label = "Join another dataset"

    def __init__(
        self,
        path: str,
        on: list[str],
        how: str = "left",
        read_options: dict[str, Any] | None = None,
        sha256: str = "",
        suffix: str = "_right",
        normalize: bool = True,
        keep_unicode: bool = False,
        right_on: list[str] | None = None,
    ) -> None:
        if how not in {"left", "inner"}:
            raise PreprocessError(f"Unknown join type {how!r}.", hint="Use 'left' or 'inner'.")
        if not on:
            raise PreprocessError("A join needs at least one key column.")
        self.path = str(path)
        self.on = [str(c) for c in on]
        self.how = how
        self.read_options = dict(read_options or {})
        self.sha256 = sha256
        self.suffix = suffix
        self.normalize = bool(normalize)
        self.keep_unicode = bool(keep_unicode)
        self.right_on = [str(c) for c in right_on] if right_on else None
        if self.right_on is not None and len(self.right_on) != len(self.on):
            raise PreprocessError("A join needs the same number of key columns on both sides.")
        self._frame: pd.DataFrame | None = None
        self._read_options = self.read_options  # as asked for; as detected once the file is read
        self._renames: dict[str, str] = {}
        self._changed = False

    def other(self) -> pd.DataFrame:
        """The second dataset with normalized column names and its key columns named like the main
        data's (read once, then reused)."""
        if self._frame is None:
            from pathlib import Path

            from . import loader

            if not Path(self.path).exists():
                raise PreprocessError(
                    f"The joined file {self.path} is missing.",
                    hint="Put it back, or remove the join step in the Cleaning tab.",
                )
            # Never sampled: a lookup table cut to a random subset would silently leave most
            # rows unmatched. The file is also hashed here (once), for change detection.
            result = loader.load(
                self.path, options=self.read_options or None, large_file_mb=float("inf")
            )
            if not self.sha256:
                self.sha256 = result.file_hash
            self._changed = result.file_hash != self.sha256
            frame = self._rename_step().apply(result.df)[0]
            self._renames = join_key_renames(frame, self.on, self.right_on, self.suffix)
            self._read_options = result.read_options
            self._frame = frame.rename(columns=self._renames)
        return self._frame

    def _rename_step(self) -> NormalizeColumnNames:
        return NormalizeColumnNames(self.normalize, self.keep_unicode)

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, StepReport]:
        other = self.other()
        missing = [c for c in self.on if c not in df.columns or c not in other.columns]
        if missing:
            raise PreprocessError(
                f"The join key(s) {', '.join(map(repr, missing))} are not in both datasets.",
                hint="Pick key columns that exist in both files (after name normalization).",
            )
        duplicated = int(other.duplicated(subset=self.on).sum())
        how = cast(Literal["left", "inner"], self.how)
        merged = df.merge(
            other, on=self.on, how=how, suffixes=("", self.suffix), indicator="__pv_join"
        )
        matched = int((merged["__pv_join"] == "both").sum())
        merged = merged.drop(columns="__pv_join")
        added = [c for c in merged.columns if c not in df.columns]
        name = self.path.replace("\\", "/").rsplit("/", 1)[-1]
        parts = [
            f"Joined {name} on {', '.join(self.on)} ({self.how}): {matched:,} of "
            f"{len(merged):,} rows matched; added {len(added)} column(s)."
        ]
        if duplicated:
            parts.append(
                f"{duplicated:,} key value(s) repeat in {name}, so some rows were multiplied."
            )
        if self._changed:
            parts.append(f"{name} has changed since the join was set up.")
        return merged, StepReport(
            self.kind,
            " ".join(parts),
            len(df),
            len(merged),
            {"matched": matched, "added": added, "duplicate_keys": duplicated},
        )

    def to_code(self) -> list[str]:
        import contextlib

        from .loader import read_lines_for

        # How the file was really read (encoding, decimal comma…) and which columns moved is only
        # known once it has been read. If it is gone, the script falls back to what was asked for.
        with contextlib.suppress(PlotaVizError):
            self.other()
        renames = self._renames or {
            right: left
            for left, right in zip(self.on, self.right_on or self.on, strict=True)
            if left != right
        }
        rename = (
            [*self._rename_step().helper_code(), "_other.columns = _clean_names(_other.columns)"]
            if self.normalize
            else []
        )
        if renames:
            rename.append(f"_other = _other.rename(columns={renames!r})")
        return [
            "# Join another dataset",
            *read_lines_for(self.path, self._read_options or None, target="_other"),
            *rename,
            f"df = df.merge(_other, on={self.on!r}, how={self.how!r}, "
            f"suffixes=('', {self.suffix!r}))",
        ]


def join_key_renames(
    other: pd.DataFrame, on: list[str], right_on: list[str] | None, suffix: str = "_right"
) -> dict[str, str]:
    """Renames that give the second dataset's key columns the main data's names.

    A different column that already has such a name moves aside first (``id`` → ``id_right``), so
    matching ``customer_id`` with ``id`` never leaves two columns called ``customer_id``.

    Raises:
        PreprocessError: If a key is not in the second dataset, or is used twice.
    """
    if right_on is None or right_on == on:
        return {}
    missing = [name for name in right_on if name not in other.columns]
    if missing:
        raise PreprocessError(
            f"The join key(s) {', '.join(map(repr, missing))} are not in the second dataset.",
            hint="Pick key columns that exist in the second file (after name normalization).",
        )
    if len(set(right_on)) != len(right_on):
        raise PreprocessError("A column of the second dataset can be used for one key only.")
    renames = {right: left for left, right in zip(on, right_on, strict=True) if left != right}
    taken = {str(name) for name in other.columns} | set(on)
    for left in renames.values():
        if left in other.columns and left not in right_on:
            aside, number = f"{left}{suffix}", 2
            while aside in taken:
                aside, number = f"{left}{suffix}_{number}", number + 1
            taken.add(aside)
            renames = {**renames, left: aside}
    return renames


def join_preview(df: pd.DataFrame, other: pd.DataFrame, on: list[str]) -> dict[str, int]:
    """How a join would turn out, before applying it: matched rows and repeated keys."""
    keys = df[on].drop_duplicates()
    hits = keys.merge(other[on].drop_duplicates(), on=on, how="inner")
    matched_rows = int(df.merge(hits, on=on, how="inner").shape[0])
    return {
        "rows": len(df),
        "matched_rows": matched_rows,
        "duplicate_keys_in_other": int(other.duplicated(subset=on).sum()),
    }


# ---------------------------------------------------------------------------- pipeline


@dataclass
class PipelineResult:
    """The output of running a pipeline.

    Attributes:
        df: The cleaned frame.
        reports: One :class:`StepReport` per step, in execution order.
        rows_before: Rows in the input frame.
        rows_after: Rows in :attr:`df`.
    """

    df: pd.DataFrame
    reports: list[StepReport]
    rows_before: int
    rows_after: int

    @property
    def rows_removed(self) -> int:
        """Total rows removed across the whole pipeline."""
        return max(0, self.rows_before - self.rows_after)

    def cleaning_report(self) -> str:
        """Render the reports as the plain-text cleaning summary shown after loading."""
        lines = [
            f"Rows: {self.rows_before:,} → {self.rows_after:,}"
            + (f"  ({self.rows_removed:,} removed)" if self.rows_removed else ""),
            "",
        ]
        for i, report in enumerate(self.reports, start=1):
            lines.append(f"{i}. {report.summary}")
        return "\n".join(lines)


class Pipeline:
    """An ordered list of steps applied to a dataframe.

    The pipeline holds no data — it is a recipe. Re-running it against the original frame is how
    undo, type overrides, and filter changes all work.

    Args:
        steps: Initial steps, applied in order.
    """

    def __init__(self, steps: list[Step] | None = None) -> None:
        self.steps: list[Step] = list(steps or [])

    # ------------------------------------------------------------------ mutation

    def add(self, step: Step) -> Pipeline:
        """Append a step and return self, so calls chain."""
        self.steps.append(step)
        return self

    def remove(self, index: int) -> Step:
        """Remove and return the step at ``index``."""
        return self.steps.pop(index)

    def replace_filters(self, filters: list[Step]) -> Pipeline:
        """Swap every filter step for a new set, leaving cleaning steps untouched.

        Filters change on every widget interaction; cleaning does not. Keeping them separable is
        what makes live filtering cheap.
        """
        self.steps = [s for s in self.steps if not isinstance(s, (QueryFilter, ColumnFilter))]
        self.steps.extend(filters)
        return self

    @property
    def filters(self) -> list[Step]:
        """Just the filter steps, in order."""
        return [s for s in self.steps if isinstance(s, (QueryFilter, ColumnFilter))]

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)

    # ------------------------------------------------------------------ execution

    def run(self, df: pd.DataFrame) -> PipelineResult:
        """Apply every step in order to a copy of ``df``.

        Raises:
            PreprocessError: If a step fails. The message names the step so the user knows which
                one to fix.
        """
        rows_before = len(df)
        current = df
        reports: list[StepReport] = []
        for step in self.steps:
            try:
                current, report = step.apply(current)
            except PreprocessError:
                raise
            except Exception as exc:
                raise PreprocessError(f"The step {step.label!r} failed.", hint=str(exc)) from exc
            reports.append(report)
        return PipelineResult(current, reports, rows_before, len(current))

    # ------------------------------------------------------------------ serialization

    def to_list(self) -> list[dict[str, Any]]:
        """Serialize every step for a session file."""
        return [step.to_dict() for step in self.steps]

    @classmethod
    def from_list(cls, data: list[dict[str, Any]]) -> Pipeline:
        """Rebuild a pipeline from serialized steps."""
        return cls([Step.from_dict(item) for item in data])

    def to_code(self) -> list[str]:
        """Render the whole pipeline as pandas source lines."""
        lines: list[str] = []
        for step in self.steps:
            code = step.to_code()
            if code:
                lines.extend(code)
                lines.append("")
        return lines


def default_pipeline(
    types: dict[str, str] | None = None,
    *,
    formats: dict[str, str] | None = None,
    missing_strategy: str = "keep",
    flag_outliers: bool = True,
    deduplicate: bool = True,
) -> Pipeline:
    """Build the standard cleaning pipeline applied right after loading.

    The order matters: names first so everything downstream can address columns predictably,
    then types (which is what user overrides feed into), then row-level cleaning.

    Args:
        types: Column role decisions, including user overrides.
        formats: Number formats for :class:`CoerceTypes`.
        missing_strategy: One of :data:`MISSING_CHOICES`. ``"keep"`` adds no missing-value step.
        flag_outliers: Whether to add outlier flag columns.
        deduplicate: Whether to drop duplicate rows.
    """
    pipeline = Pipeline([NormalizeColumnNames(keep_unicode=True)])
    if types:
        pipeline.add(CoerceTypes(types, formats))
    if deduplicate:
        pipeline.add(Deduplicate())
    if missing_strategy != "keep":
        pipeline.add(FillMissing(strategy=missing_strategy))
    if flag_outliers:
        pipeline.add(FlagOutliers())
    return pipeline


# ---------------------------------------------------------------------------- helpers


#: Text tokens read as booleans. Shared by :func:`_to_boolean` and the code it generates.
_BOOLEAN_TOKENS: dict[str, bool] = {
    "true": True,
    "yes": True,
    "y": True,
    "t": True,
    "1": True,
    "on": True,
    "false": False,
    "no": False,
    "n": False,
    "f": False,
    "0": False,
    "off": False,
}

_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_date_only(value: Any) -> bool:
    """Whether a filter bound is a bare ``YYYY-MM-DD`` date, as the date pickers produce."""
    return isinstance(value, str) and bool(_DATE_ONLY.match(value.strip()))


def _date_bounds(low: Any, high: Any, tz: Any = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Turn a date filter's bounds into timestamps comparable with the column.

    A bare date as the upper bound is extended to the last instant of that day — "up to
    2024-03-31" must include rows timestamped 2024-03-31 14:00 — and both bounds take the
    column's timezone so a tz-aware column does not raise on comparison.
    """
    start, end = pd.Timestamp(low), pd.Timestamp(high)
    if _is_date_only(high):
        end = end + pd.Timedelta(days=1) - pd.Timedelta(1, "ns")
    if tz is not None:
        start = start.tz_localize(tz) if start.tzinfo is None else start.tz_convert(tz)
        end = end.tz_localize(tz) if end.tzinfo is None else end.tz_convert(tz)
    return start, end


def _strip_units(series: pd.Series, mark: str) -> pd.Series:
    """Remove currency and percent signs, spaces, and digit grouping; use a decimal point."""
    text = series.astype("string").str.replace(_unit_pattern(mark), "", regex=True)
    return text.str.replace(",", ".", regex=False) if mark == "," else text


def _strip_units_code(source: str, mark: str) -> str:
    code = f"{source}.astype('string').str.replace({_unit_pattern(mark)!r}, '', regex=True)"
    return f"{code}.str.replace(',', '.', regex=False)" if mark == "," else code


def _unit_pattern(mark: str) -> str:
    return rf"[\s%{CURRENCY_SYMBOLS}{'.' if mark == ',' else ','}]"


def _to_boolean(series: pd.Series) -> pd.Series:
    """Coerce common truthy/falsey tokens to a nullable boolean dtype."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")
    return series.map(lambda v: _BOOLEAN_TOKENS.get(str(v).strip().lower())).astype("boolean")


def _stringify(value: Any) -> Any:
    """Make report details JSON-safe."""
    if isinstance(value, dict):
        return {str(k): _stringify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_stringify(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)
