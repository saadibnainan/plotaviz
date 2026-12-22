"""The filter panel — per-column widgets plus a raw pandas-query bar.

Filters are :class:`~plotaviz.core.preprocess.Step` objects, exactly like the cleaning steps.
That is not a detail: because a filter *is* a pipeline step, it serializes into sessions and
appears in generated code for free, with no separate code path and no chance of the exported
script disagreeing with what is on screen.

Re-rendering is debounced. Dragging a range slider fires continuously, and re-running a pipeline
plus a chart on every pixel is how an app earns a reputation for being slow.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from PySide6.QtCore import QDate, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDateEdit,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..core.preprocess import ColumnFilter, QueryFilter, Step
from ..core.profiler import BOOLEAN, CATEGORICAL, DATETIME, NUMERIC, TEXT, DatasetProfile

#: Milliseconds of quiet before a filter change triggers a re-render.
DEBOUNCE_MS = 350

#: Categorical columns with more distinct values than this get a search box instead of a list.
MAX_LISTED_CATEGORIES = 200


class FilterPanel(QWidget):
    """Builds filter widgets from a dataset profile.

    Signals:
        filters_changed: Emitted with a list of filter steps after the debounce interval.
    """

    filters_changed = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._profile: DatasetProfile | None = None
        self._numeric: dict[str, tuple[QDoubleSpinBox, QDoubleSpinBox]] = {}
        self._categorical: dict[str, QListWidget] = {}
        self._datetime: dict[str, tuple[QDateEdit, QDateEdit]] = {}
        self._date_bounds: dict[str, tuple[QDate, QDate]] = {}
        self._boolean: dict[str, QCheckBox] = {}
        self._search: dict[str, QLineEdit] = {}
        #: Applied filters no widget here can show (from a session made elsewhere). They are kept
        #: and re-emitted, or touching any other filter would silently remove them.
        self._unshown: list[Step] = []
        self._last_emitted: list[dict[str, Any]] | None = None

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(DEBOUNCE_MS)
        self._debounce.timeout.connect(self._emit_filters)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)

        # --- free-text pandas query
        query_box = QGroupBox("Query", self)
        query_layout = QVBoxLayout(query_box)
        self.query_edit = QLineEdit(self)
        self.query_edit.setPlaceholderText("revenue > 1000 and region == 'EMEA'")
        self.query_edit.setClearButtonEnabled(True)
        self.query_edit.returnPressed.connect(self._emit_filters)
        query_layout.addWidget(self.query_edit)
        hint = QLabel("pandas query syntax. Press Enter to apply.", self)
        hint.setStyleSheet("color: palette(mid); font-size: 11px;")
        query_layout.addWidget(hint)
        self.query_error = QLabel("", self)
        self.query_error.setWordWrap(True)
        self.query_error.setStyleSheet("color: #C0392B; font-size: 11px;")
        self.query_error.hide()
        query_layout.addWidget(self.query_error)
        outer.addWidget(query_box)

        # --- per-column widgets, scrollable
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._container = QWidget()
        self._container_layout = QVBoxLayout(self._container)
        self._container_layout.setContentsMargins(0, 0, 0, 0)
        self._container_layout.addStretch(1)
        self._scroll.setWidget(self._container)
        outer.addWidget(self._scroll, stretch=1)

        buttons = QHBoxLayout()
        self.clear_button = QPushButton("Clear all filters", self)
        self.clear_button.clicked.connect(self.clear)
        buttons.addWidget(self.clear_button)
        buttons.addStretch(1)
        outer.addLayout(buttons)

    # ------------------------------------------------------------------ population

    def set_profile(self, profile: DatasetProfile) -> None:
        """Rebuild the per-column widgets for a dataset."""
        self._profile = profile
        self._numeric.clear()
        self._categorical.clear()
        self._datetime.clear()
        self._date_bounds.clear()
        self._boolean.clear()
        self._search.clear()
        self._unshown = []
        self._last_emitted = None

        while self._container_layout.count():
            item = self._container_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        for name, prof in profile.columns.items():
            if prof.is_derived:
                continue
            if prof.role == TEXT:  # names and codes too: looking one up is what they are for
                self._container_layout.addWidget(self._search_widget(name, prof))
                continue
            if prof.is_identifier:
                continue
            if prof.role == NUMERIC:
                self._container_layout.addWidget(self._numeric_widget(name, prof))
            elif prof.role == DATETIME:
                widget = self._datetime_widget(name, prof)
                if widget is not None:
                    self._container_layout.addWidget(widget)
            elif prof.role == BOOLEAN:
                self._container_layout.addWidget(self._boolean_widget(name))
            elif prof.role == CATEGORICAL and prof.n_unique <= MAX_LISTED_CATEGORIES:
                self._container_layout.addWidget(self._categorical_widget(name, prof))
            elif prof.role == CATEGORICAL:
                self._container_layout.addWidget(self._search_widget(name, prof))

        self._container_layout.addStretch(1)

    def _numeric_widget(self, name: str, prof: object) -> QWidget:
        """A low/high pair bounded by the column's actual range."""
        stats = getattr(prof, "stats", {}) or {}
        low_value = float(stats.get("min", 0.0))
        high_value = float(stats.get("max", 0.0))
        span = high_value - low_value or 1.0

        box = QGroupBox(name, self)
        form = QFormLayout(box)
        low = QDoubleSpinBox(box)
        high = QDoubleSpinBox(box)
        for spin in (low, high):
            spin.setRange(low_value - span, high_value + span)
            spin.setDecimals(4 if span < 10 else 2)
            spin.setSingleStep(span / 100.0)
        low.setValue(low_value)
        high.setValue(high_value)
        # Connect only after the initial values are set. Connecting first meant building the
        # panel fired the debounce, so every load ran a filter pass nobody asked for.
        for spin in (low, high):
            spin.valueChanged.connect(self._schedule)
        form.addRow("From", low)
        form.addRow("To", high)
        self._numeric[name] = (low, high)
        return box

    def _datetime_widget(self, name: str, prof: object) -> QWidget | None:
        """A start/end date pair bounded by, and initialised to, the column's actual range.

        ``QDateEdit`` starts at 2000-01-01 with a minimum of 1752-09-14. The pickers used to be
        left there, so an untouched date column always looked "filtered" and every filter pass
        restricted the data to 2000-01-01 — an empty chart for almost any real dataset.
        """
        bounds = _date_range(getattr(prof, "stats", {}) or {})
        if bounds is None:
            return None
        first, last = bounds

        box = QGroupBox(name, self)
        form = QFormLayout(box)
        start, end = QDateEdit(box), QDateEdit(box)
        for edit in (start, end):
            edit.setCalendarPopup(True)
            edit.setDisplayFormat("yyyy-MM-dd")
            edit.setDateRange(first, last)
        start.setDate(first)
        end.setDate(last)
        for edit in (start, end):
            edit.dateChanged.connect(self._schedule)
        form.addRow("From", start)
        form.addRow("To", end)
        self._datetime[name] = (start, end)
        self._date_bounds[name] = (first, last)
        return box

    def _boolean_widget(self, name: str) -> QWidget:
        """A single checkbox meaning "only rows where this is true"."""
        box = QGroupBox(name, self)
        layout = QVBoxLayout(box)
        check = QCheckBox("Only true", box)
        check.stateChanged.connect(self._schedule)
        layout.addWidget(check)
        self._boolean[name] = check
        return box

    def _categorical_widget(self, name: str, prof: object) -> QWidget:
        """A multi-select list of the column's values, everything selected by default."""
        box = QGroupBox(name, self)
        layout = QVBoxLayout(box)
        listing = QListWidget(box)
        listing.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        listing.setMaximumHeight(140)
        for value, count in getattr(prof, "top_values", []) or []:
            item = QListWidgetItem(f"{value}  ({count:,})")
            item.setData(0x0100, value)  # Qt.UserRole
            listing.addItem(item)
            item.setSelected(True)
        listing.itemSelectionChanged.connect(self._schedule)
        layout.addWidget(listing)
        self._categorical[name] = listing
        return box

    def _search_widget(self, name: str, prof: object) -> QWidget:
        """A text search, for columns with too many values to list."""
        box = QGroupBox(name, self)
        layout = QVBoxLayout(box)
        edit = QLineEdit(box)
        edit.setPlaceholderText(f"Contains…  ({getattr(prof, 'n_unique', 0):,} different values)")
        edit.setClearButtonEnabled(True)
        edit.setAccessibleName(f"Show rows where {name} contains")
        edit.textChanged.connect(self._schedule)
        layout.addWidget(edit)
        self._search[name] = edit
        return box

    # ------------------------------------------------------------------ filter building

    def set_filters(self, steps: list[Step]) -> None:
        """Show existing filter steps in the widgets without emitting anything.

        Used when a session is restored and after undo/redo, so the panel describes the filters
        that are actually applied instead of looking empty.
        """
        widgets: list[QWidget] = [self.query_edit]
        widgets += [w for pair in self._numeric.values() for w in pair]
        widgets += [w for pair in self._datetime.values() for w in pair]
        widgets += [
            *self._categorical.values(),
            *self._boolean.values(),
            *self._search.values(),
        ]
        for widget in widgets:
            widget.blockSignals(True)
        try:
            self._reset_widgets()
            for step in steps:
                self._show_step(step)
        finally:
            for widget in widgets:
                widget.blockSignals(False)
        self._last_emitted = [step.to_dict() for step in self.filters()]

    def _reset_widgets(self) -> None:
        """Put every widget back to "no filter"."""
        self._unshown = []
        self.query_edit.clear()
        for edit in self._search.values():
            edit.clear()
        for name, (low, high) in self._numeric.items():
            stats = getattr(self._profile.columns.get(name) if self._profile else None, "stats", {})
            low.setValue(float((stats or {}).get("min", low.minimum())))
            high.setValue(float((stats or {}).get("max", high.maximum())))
        for name, (start, end) in self._datetime.items():
            first, last = self._date_bounds[name]
            start.setDate(first)
            end.setDate(last)
        for listing in self._categorical.values():
            listing.selectAll()
        for check in self._boolean.values():
            check.setChecked(False)

    def _show_step(self, step: Step) -> None:
        """Reflect one filter step in its widget, if the panel has one for it."""
        if isinstance(step, QueryFilter):
            joined = " and ".join(t for t in (self.query_edit.text(), step.expression) if t)
            self.query_edit.setText(joined)
            return
        if not isinstance(step, ColumnFilter):
            return
        name = step.column
        if step.op == "between" and name in self._numeric:
            low, high = self._numeric[name]
            low.setValue(float(step.value[0]))
            high.setValue(float(step.value[1]))
        elif step.op == "between" and name in self._datetime:
            start, end = self._datetime[name]
            start.setDate(QDate.fromString(str(step.value[0])[:10], "yyyy-MM-dd"))
            end.setDate(QDate.fromString(str(step.value[1])[:10], "yyyy-MM-dd"))
        elif step.op == "in" and name in self._boolean:
            self._boolean[name].setChecked(list(step.value) == [True])
        elif step.op == "in" and name in self._categorical:
            allowed = list(step.value)
            listing = self._categorical[name]
            for row in range(listing.count()):
                item = listing.item(row)
                item.setSelected(item.data(0x0100) in allowed)
        elif step.op == "contains" and name in self._search and not self._search[name].text():
            self._search[name].setText(str(step.value))
        else:
            self._unshown.append(step)

    def filters(self) -> list[Step]:
        """Build the current filter steps.

        Widgets left at their full range contribute nothing, so an untouched panel produces an
        empty list rather than a pile of no-op steps.
        """
        steps: list[Step] = []
        profile = self._profile

        expression = self.query_edit.text().strip()
        if expression:
            steps.append(QueryFilter(expression))

        for name, (low, high) in self._numeric.items():
            prof = profile.columns.get(name) if profile else None
            stats = getattr(prof, "stats", {}) or {}
            full_low, full_high = float(stats.get("min", 0.0)), float(stats.get("max", 0.0))
            # The spin boxes round to their display precision, so an untouched maximum of 1.005
            # reads back as 1.0. Compare within half a display step, or rounding alone excludes
            # the extreme rows.
            tolerance = 0.5 * 10 ** (-low.decimals())
            low_moved = low.value() > full_low + tolerance
            high_moved = high.value() < full_high - tolerance
            if low_moved or high_moved:
                # An untouched bound uses the exact data value, not the rounded display value,
                # or the extreme rows would be cut off by rounding.
                bounds = [
                    low.value() if low_moved else full_low,
                    high.value() if high_moved else full_high,
                ]
                steps.append(ColumnFilter(name, "between", bounds))

        for name, (start, end) in self._datetime.items():
            first, last = self._date_bounds[name]
            if start.date() > first or end.date() < last:
                steps.append(
                    ColumnFilter(
                        name,
                        "between",
                        [start.date().toString("yyyy-MM-dd"), end.date().toString("yyyy-MM-dd")],
                    )
                )

        for name, listing in self._categorical.items():
            selected = [item.data(0x0100) for item in listing.selectedItems()]
            if selected and len(selected) < listing.count():
                steps.append(ColumnFilter(name, "in", selected))

        for name, check in self._boolean.items():
            if check.isChecked():
                steps.append(ColumnFilter(name, "in", [True]))

        for name, edit in self._search.items():
            if edit.text().strip():
                steps.append(ColumnFilter(name, "contains", edit.text().strip()))

        return [*steps, *self._unshown]

    def clear(self) -> None:
        """Reset every widget and emit an empty filter set."""
        self.query_error.hide()
        self._reset_widgets()
        self._emit_filters()

    def show_query_error(self, message: str) -> None:
        """Display a failed query message under the query bar.

        The rejected filters were rolled back, so the next emission must go through even if the
        user re-submits the same text.
        """
        self.forget_last_emitted()
        self.query_error.setText(message)
        self.query_error.show()

    def clear_query_error(self) -> None:
        """Hide the query error."""
        self.query_error.hide()

    # ------------------------------------------------------------------ signalling

    def _schedule(self, *_: object) -> None:
        """Restart the debounce timer. Called by every widget's change signal."""
        self._debounce.start()

    def _emit_filters(self) -> None:
        """Emit the current filter steps, unless they are identical to the last ones emitted.

        Re-running the pipeline for a no-op change — nudging a value and putting it back, or
        "Clear all" on an already-clear panel — is wasted work on large data.
        """
        self._debounce.stop()
        self.clear_query_error()
        steps = self.filters()
        signature = [step.to_dict() for step in steps]
        if signature == self._last_emitted:
            return
        self._last_emitted = signature
        self.filters_changed.emit(steps)

    def forget_last_emitted(self) -> None:
        """Make the next emission go through even if unchanged — e.g. after a failed query."""
        self._last_emitted = None


def _date_range(stats: dict[str, Any]) -> tuple[QDate, QDate] | None:
    """The column's first and last date, from the profiler's ISO ``min``/``max``."""
    try:
        first = pd.Timestamp(stats["min"])
        last = pd.Timestamp(stats["max"])
    except (KeyError, TypeError, ValueError):
        return None
    if pd.isna(first) or pd.isna(last):
        return None
    return QDate(first.year, first.month, first.day), QDate(last.year, last.month, last.day)
