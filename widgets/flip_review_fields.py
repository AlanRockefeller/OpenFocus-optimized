"""Small input widgets of the flip review panel."""
from PyQt6.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtGui import QGuiApplication, QInputMethodEvent
from PyQt6.QtWidgets import QApplication, QLineEdit, QToolButton, QVBoxLayout, QWidget


class Section(QWidget):
    """A header button that shows or hides its body (collapsed by default)."""

    def __init__(self, title: str, body: QWidget, parent=None, *, expanded=False, tip=""):
        super().__init__(parent)
        self.button = QToolButton(self)
        self.button.setText(title)
        self.button.setCheckable(True)
        self.button.setChecked(expanded)
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.button.setToolTip(tip)
        self.body = body
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.button)
        layout.addWidget(body)
        self.button.toggled.connect(self._toggle)
        self._toggle(expanded)

    def _toggle(self, expanded):
        self.button.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.body.setVisible(expanded)


class Composition(QObject):
    """Text that an input method is still composing in one of the watched fields.

    Such text is on screen but not yet in the field, so it would be lost if the window
    closed, or land in another note if the field changed to one, before the input method
    committed it.
    """

    def __init__(self, fields, parent=None):
        super().__init__(parent)
        self._pending = {}
        for field in fields:
            field.installEventFilter(self)

    def eventFilter(self, watched, event):  # noqa: N802
        if event.type() == QEvent.Type.InputMethod:
            self._pending[watched] = event.preeditString()
        return super().eventFilter(watched, event)

    def commit(self) -> None:
        """Put the composed text into its field: by the input method, or else for it."""
        if not any(self._pending.values()):
            return
        method = QGuiApplication.inputMethod()
        method.commit()
        for field, composed in list(self._pending.items()):
            if composed:
                event = QInputMethodEvent()
                event.setCommitString(composed)
                QApplication.sendEvent(field, event)
                method.reset()      # it must not commit the same text again


class PinNoteEdit(QLineEdit):
    """Note of the selected pin.

    A new pin puts the keyboard here so that its note can be dictated or typed at once.
    Until the field is clicked, plain Left and Right still belong to the image: they are
    passed on through ``flipKey``. So do Space and P while the note is empty or its last
    text came in one piece, as from dictation. After a click all of them edit the text.
    """

    flipKey = pyqtSignal(object)
    _ALWAYS = (Qt.Key.Key_Left, Qt.Key.Key_Right)
    _UNLESS_TYPING = (Qt.Key.Key_Space, Qt.Key.Key_P)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._flips = self._typing = False

    def start_note(self) -> None:
        self.setFocus()
        self._flips, self._typing = True, False

    def add_text(self, text) -> None:
        """Put ``text`` at the end of the note."""
        text = " ".join(text.split())
        if text:
            self.end(False)
            self.insert(f" {text}" if self.text().strip() else text)

    def mousePressEvent(self, event):  # noqa: N802
        self._flips = False
        super().mousePressEvent(event)

    def focusOutEvent(self, event):  # noqa: N802
        # Changing to another window and back does not end the note.
        if event.reason() != Qt.FocusReason.ActiveWindowFocusReason:
            self._flips = False
        super().focusOutEvent(event)

    def keyPressEvent(self, event):  # noqa: N802
        plain = not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        free = not self._typing or not self.text()
        if self._flips and plain and (event.key() in self._ALWAYS or free and event.key() in self._UNLESS_TYPING):
            self.flipKey.emit(event)
            return
        self._watch(super().keyPressEvent, event)

    def inputMethodEvent(self, event):  # noqa: N802
        self._watch(super().inputMethodEvent, event)

    def _watch(self, handle, event):
        """Handle an event and notice whether it typed a letter or put in a longer text."""
        before = self.text()
        handle(event)
        if self.text() != before:
            self._typing = len(self.text()) - len(before) < 2
