"""Append the Day 3 section once, preserving all existing README bytes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = b'<!-- AIML-003: DAY 3 -->'


def update(root=ROOT):
    root = Path(root)
    path = root/'README.md'
    original = path.read_bytes()
    section = (root/'docs/DAY3_README.md').read_bytes()
    if section.count(MARKER) != 1 or not section.startswith(MARKER):
        raise ValueError('Invalid Day 3 README section')
    if MARKER in original:
        if original.count(MARKER) != 1:
            raise ValueError('Duplicate Day 3 markers; review README manually')
        # Normalize line endings for Git checkouts on Windows.
        if section.replace(b'\r\n', b'\n').rstrip() not in original.replace(b'\r\n', b'\n'):
            raise ValueError('Existing Day 3 section differs; review manually')
        return False
    with path.open('ab') as stream:
        stream.write(b'\n\n' + section.rstrip() + b'\n')
    return True


if __name__ == '__main__':
    print('Day 3 section appended; existing README preserved' if update() else 'Day 3 section already present; no change')
