"""Old import paths of modules that moved keep working.

Two uses, one mechanism (a finder at the front of ``sys.meta_path`` that maps an old dotted name prefix to the
new one, so ``old`` and every ``old.sub.module`` import the module at its new place, the very same object):

* a package that reorganised its own files calls, in its ``__init__.py``::

      redirect_old_modules(__name__, {"roles": "input.roles", ...})

  (``embedding/core``, ``ppa_kernel``);
* whole top-level packages that moved call ``redirect_old_packages({"loading": "mlops.loading", ...})``
  (``mlops/__init__.py``: ``data``, ``training``, ``loading``, ``encoders``). This also keeps pickles made
  before the move loadable: a pickle stores its classes' module paths.

Modules are imported only when an old name is asked for. Rule (CLAUDE.md): old names keep working after a
refactor.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys


class _Redirect(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Finder + loader: ``old`` and ``old.<anything>`` -> ``new`` and ``new.<anything>``."""

    def __init__(self, mapping: dict[str, str]):
        self.mapping, self._real_specs = dict(mapping), {}

    def target(self, name: str) -> str | None:
        """The new dotted name of ``name``, or None if it is not an old name."""
        for old, new in self.mapping.items():
            if name == old or name.startswith(old + "."):
                return new + name[len(old):]
        return None

    def find_spec(self, name, path=None, target=None):
        return importlib.util.spec_from_loader(name, self) if self.target(name) else None

    def create_module(self, spec):
        module = importlib.import_module(self.target(spec.name))
        self._real_specs[spec.name] = module.__spec__     # the import system overwrites __spec__; put it back
        return module

    def exec_module(self, module):
        module.__spec__ = self._real_specs.pop(module.__spec__.name)    # __spec__ is the old name's spec here


def _install(mapping: dict[str, str]) -> None:
    if not any(isinstance(f, _Redirect) and f.mapping == mapping for f in sys.meta_path):
        sys.meta_path.insert(0, _Redirect(mapping))


def redirect_old_modules(package: str, mapping: dict[str, str]) -> None:
    """Make ``<package>.<old>`` import ``<package>.<new>`` for every ``old -> new`` in ``mapping``."""
    _install({f"{package}.{old}": f"{package}.{new}" for old, new in mapping.items()})


def redirect_old_packages(mapping: dict[str, str]) -> None:
    """Make top-level ``old`` (and its submodules) import ``new`` for every ``old -> new`` in ``mapping``."""
    _install(dict(mapping))
