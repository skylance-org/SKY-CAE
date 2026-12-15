"""The flow guide window (plain-language pages of cfd.guide with the notices of the current study on top), the
link rows that open it from the set-up page, and the window shown before a run: how the study will be calculated."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QListWidget, QTextBrowser, QSplitter,
                               QPushButton, QCheckBox, QDialogButtonBox)

from cfd import guide
from .i18n import tr

COLOUR = {"info": "#1f5fa8", "note": "#6b6b6b", "warning": "#b45309"}
MARK = {"info": "●", "note": "○", "warning": "▲"}
RUN_CHECK_KEY = "cfd_run_check"          # QSettings: show the window before a run


def study_length(ctx, study) -> float | None:
    """Reference length of the study's body in metres when a mesh or a preview exists."""
    if study is None:
        return None
    fm = ctx.cfd_meshes.get(study.name)
    if fm is not None:
        return fm.ref_length
    plan = ctx.cfd_plans.get(study.name)
    return plan.ref_length if plan is not None else None


def advice_html(study, length=None, links: bool = True) -> str:
    """The notices of a study as rich text; every line ends with a link to its guide page."""
    rows = []
    for a in guide.advice(study, length):
        more = f" <a href='{a.topic}'>{tr('explain')}</a>" if links else ""
        rows.append(f"<tr><td valign='top'><font color='{COLOUR[a.level]}'>{MARK[a.level]}</font></td>"
                    f"<td>{a.text}{more}</td></tr>")
    return "<table border='0' cellspacing='0' cellpadding='2'>" + "".join(rows) + "</table>"


class FlowGuideDialog(QDialog):
    """Help > Flow guide: the pages on the left, the text on the right, the notices of the current study on top."""

    def __init__(self, ctx):
        super().__init__(ctx)
        self.ctx = ctx
        self.setWindowTitle(tr("Flow guide"))
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1040, 720)
        lay = QVBoxLayout(self)
        split = QSplitter()
        self.pages = QListWidget()
        for key, title, _ in guide.TOPICS:
            self.pages.addItem(title)
        self.pages.currentRowChanged.connect(self._render)
        split.addWidget(self.pages)
        self.text = QTextBrowser()
        self.text.setOpenLinks(False)
        self.text.anchorClicked.connect(lambda url: self.show_topic(url.toString()))
        self.text.setStyleSheet("QTextBrowser { background: #ffffff; color: #202020; font-size: 10.5pt; }")
        split.addWidget(self.text)
        split.setSizes([250, 790])
        lay.addWidget(split, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("The box on top of every page is about the flow study that is selected now.")), 1)
        b = QPushButton(tr("Close"))
        b.clicked.connect(self.close)
        row.addWidget(b)
        lay.addLayout(row)
        self.pages.setCurrentRow(0)

    def show_topic(self, key: str):
        row = guide.TOPIC_KEYS.index(key) if key in guide.TOPIC_KEYS else 0
        if self.pages.currentRow() == row:
            self._render(row)
        else:
            self.pages.setCurrentRow(row)

    def _render(self, row: int):
        if row < 0:
            return
        key, title, html = guide.TOPICS[row]
        s = self.ctx.cfd_current
        box = guide.study_box(s, study_length(self.ctx, s))
        self.text.setHtml(f"{box}<h2>{title}</h2>{html}")


def open_guide(ctx, key: str = "start") -> FlowGuideDialog:
    dlg = getattr(ctx, "_flow_guide", None)
    if dlg is None:
        dlg = ctx._flow_guide = FlowGuideDialog(ctx)
    dlg.show_topic(key)
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg


def link_row(ctx, pairs: list[tuple[str, str]]) -> QLabel:
    """A line of links into the guide: [(topic key, text), ...]."""
    lbl = QLabel("<font color='#6b6b6b'>ⓘ</font> " + " · ".join(f"<a href='{k}'>{tr(t)}</a>" for k, t in pairs))
    lbl.setTextFormat(Qt.TextFormat.RichText)
    lbl.setWordWrap(True)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
    lbl.linkActivated.connect(lambda key: open_guide(ctx, key))
    return lbl


class RunCheckDialog(QDialog):
    """Before a run: how the study will be calculated and what to keep in mind, in plain words."""

    def __init__(self, ctx, study, length=None):
        super().__init__(ctx)
        self.ctx = ctx
        self.guide_wanted = False
        self.setWindowTitle(tr("How this study will be calculated"))
        self.setMinimumWidth(640)
        lay = QVBoxLayout(self)
        head = QLabel(f"<b>{study.name}</b>: {guide.flow_model(study)}")
        head.setWordWrap(True)
        lay.addWidget(head)
        self.body = QLabel(advice_html(study, length, links=False))
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setWordWrap(True)
        lay.addWidget(self.body)
        legend = QLabel(f"<font color='{COLOUR['info']}'>{MARK['info']}</font> {tr('how it is calculated')} &nbsp; "
                        f"<font color='{COLOUR['note']}'>{MARK['note']}</font> {tr('worth knowing')} &nbsp; "
                        f"<font color='{COLOUR['warning']}'>{MARK['warning']}</font> {tr('the result may mislead')}")
        legend.setStyleSheet("color: #6b6b6b;")
        legend.setWordWrap(True)
        lay.addWidget(legend)
        self.again = QCheckBox(tr("Show this window before every run"))
        self.again.setChecked(True)
        lay.addWidget(self.again)
        box = QDialogButtonBox()
        self.b_run = box.addButton(tr("Run"), QDialogButtonBox.ButtonRole.AcceptRole)
        b_guide = box.addButton(tr("Explain (flow guide)"), QDialogButtonBox.ButtonRole.HelpRole)
        box.addButton(tr("Cancel"), QDialogButtonBox.ButtonRole.RejectRole)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        b_guide.clicked.connect(self._guide)
        lay.addWidget(box)
        self.b_run.setDefault(True)
        self.setStyleSheet("QDialog { background-color: #ffffff; } QLabel, QCheckBox { color: #202020; } "
                           "QPushButton { color: #202020; background-color: #f0f0f0; padding: 4px 14px; }")

    def _guide(self):
        self.guide_wanted = True
        self.reject()

    @staticmethod
    def confirm(ctx, study, length=None) -> bool:
        """True = run. The window is skipped when the user unticked it (Help > Flow guide settings turn it on again)."""
        if not ctx.settings.value(RUN_CHECK_KEY, True, type=bool):
            return True
        dlg = RunCheckDialog(ctx, study, length)
        ok = dlg.exec() == QDialog.DialogCode.Accepted
        if ok:
            ctx.settings.setValue(RUN_CHECK_KEY, dlg.again.isChecked())
        if dlg.guide_wanted:
            a = guide.advice(study, length)
            first = next((x.topic for x in a if x.level == "warning"), a[0].topic if a else "start")
            open_guide(ctx, first)
        return ok
