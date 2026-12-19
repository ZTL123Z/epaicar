import contextlib
import os
import select

try:
    import termios
    import tty
except ImportError:
    termios = None
    tty = None

ENTER_KEYS = ('\r', '\n')
QUIT_KEYS = ('x', 'X')
END_LAP_KEYS = ('q', 'Q')

_ACTION_KEYS = (
    ('enter', ENTER_KEYS),
    ('quit', QUIT_KEYS),
    ('end_lap', END_LAP_KEYS),
)


def classify(chars):
    actions = set()
    for ch in chars:
        for action, keys in _ACTION_KEYS:
            if ch in keys:
                actions.add(action)
    return actions


class TerminalKeys:
    def __init__(self, fd=None):
        self.fd = fd
        self._old = None
        self._cbreak = None
        self.active = fd is not None and termios is not None and os.isatty(fd)
        if self.active:
            self._old = termios.tcgetattr(fd)
            tty.setcbreak(fd, termios.TCSANOW)  # TCSANOW: 不冲刷预热期间已按下的键(默认 TCSAFLUSH 会丢弃)
            self._cbreak = termios.tcgetattr(fd)

    def poll(self):
        if not self.active:
            return []
        ready, _, _ = select.select([self.fd], [], [], 0)
        if not ready:
            return []
        data = os.read(self.fd, 16)
        return list(data.decode(errors='ignore'))

    @contextlib.contextmanager
    def cooked(self):
        if not self.active:
            yield
            return
        self.restore()
        try:
            yield
        finally:
            if self._cbreak is not None:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self._cbreak)

    def restore(self):
        if self.active and self._old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self._old)
