r"""
Building blocks for iterators, preserving their :func:`len`\ s.

This module contains length-preserving wrappers for all :mod:`itertools`
and the builtins :func:`python:map` and :func:`python:zip`.
To use it as drop-in replacement, do:

.. code:: python

   import itertools_len as itertools
   from itertools_len import map, zip
"""

from __future__ import annotations

import builtins
import itertools
import math
import sys
from contextlib import suppress
from enum import Enum
from inspect import getdoc
from math import ceil, factorial
from typing import TYPE_CHECKING, Any, ClassVar, ParamSpec, TypeVar, overload


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from types import FunctionType

    _T1 = TypeVar("_T1")
    _T2 = TypeVar("_T2")
    _T3 = TypeVar("_T3")
    _T4 = TypeVar("_T4")
    _T5 = TypeVar("_T5")


__all__ = []  # Filled below

A = TypeVar("A")
T = TypeVar("T")
C = ParamSpec("C")


class _WrapDocMeta(type):
    _wrapped: FunctionType | type

    @property
    def __doc__(cls) -> str:
        # TODO: Allow overriding __doc__
        # https://github.com/flying-sheep/itertools-len/issues/45

        patched = "\n".join(
            line
            for line in getdoc(cls._wrapped).splitlines()
            if " --> " not in line and " -> " not in line
        ).strip()
        typ = "meth" if "." in cls._wrapped.__qualname__ else "func"
        prefix = "python:" if cls in {map, zip} else "itertools."
        sep = "\n\n" if patched.splitlines()[-1].startswith(" ") else " "
        return f"{patched}{sep}Wraps :{typ}:`{prefix}{cls._wrapped.__qualname__}`."


class _IterTool(metaclass=_WrapDocMeta):
    _wrapped: ClassVar[Callable[C, Iterable[T]]]

    def __init__(self, *args: C.args, **kwargs: C.kwargs) -> None:
        self.itertool = self._wrapped(*args, **kwargs)

    def __iter__(self) -> Iterator[T]:
        return iter(self.itertool)


__all__ += ["count", "cycle", "repeat"]
__doc__ += """
Infinites
---------
:func:`~itertools.count` and :func:`~itertools.cycle` yield infinitely many values
and are therefore simply re-exported. :func:`repeat` is finite if ``times`` is passed.

.. autofunction:: repeat
"""


count = itertools.count
cycle = itertools.cycle


class repeat(_IterTool):
    _wrapped = itertools.repeat

    def __init__(self, obj: T, times: int | None = None) -> None:
        super().__init__(obj, *([] if times is None else [times]))
        self.times = times

    def __len__(self) -> int:
        """Calculate how many repetitions are done unless it’s infinite."""
        if self.times is None:
            msg = "Infinite repeat"
            raise TypeError(msg)
        return self.times


__all__ += ["compress", "dropwhile", "filterfalse", "groupby", "takewhile"]
__doc__ += """
Shortening/filtering
--------------------
:func:`~itertools.compress`, :func:`~itertools.dropwhile`,
:func:`~itertools.filterfalse`, :func:`~itertools.groupby`, and
:func:`~itertools.takewhile` all shorten the passed iterable.
Therefore no length can be determined and they are simply re-exported.
"""


compress = itertools.compress
dropwhile = itertools.dropwhile
filterfalse = itertools.filterfalse
groupby = itertools.groupby
takewhile = itertools.takewhile


__all__ += ["accumulate", "map", "starmap", "zip", "zip_longest"]
__doc__ += """
Mapping
-------
The following functions map an input iterable 1:1 to an output.
For inputs with a length, the output length is the same:

.. autofunction:: accumulate
.. autofunction:: starmap
.. autofunction:: map
.. autofunction:: zip
.. autofunction:: zip_longest
"""


class _IterToolMap(_IterTool):
    def __init__(
        self,
        iterable: Iterable[A],
        *args: C.args,
        **kwargs: C.kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.iterable = iterable

    def __len__(self) -> int:
        """
        Return length of underlying iterable unless it’s no sequence.

        … in which case this will raise an Error.
        """
        return len(self.iterable)


class _Adder:
    """Helper class allowing Sphinx to parse the function signature."""

    def __call__(self, a: A, b: A) -> T:
        a + b

    def __repr__(self) -> str:
        return "add"  # pragma: no cover


class accumulate(_IterToolMap):
    _wrapped = itertools.accumulate

    def __init__(
        self,
        iterable: Iterable[A],
        func: Callable[[A, A], T] = _Adder(),  # noqa: B008
    ) -> None:
        super().__init__(iterable, iterable, func=func)


class starmap(_IterToolMap):
    _wrapped = itertools.starmap

    # Can’t properly type this as Callable[ArgsTuple, T] doesn’t work.
    def __init__(self, function: Callable[..., T], iterable: Iterable[Any]) -> None:
        super().__init__(iterable, function, iterable)


def _format_prior(prior: list[int]) -> str:
    """Format 1-based argument indices for strict mismatch errors."""
    if len(prior) == 1:
        return f"argument {prior[0]}"
    if prior[-1] - prior[0] + 1 == len(prior):  # contiguous, as builtins
        return f"arguments {prior[0]}-{prior[-1]}"
    return f"arguments {', '.join(builtins.map(str, prior))}"


class _IterToolStrict(_IterTool):
    iterables: tuple[Iterable[Any], ...]

    def _len_loose(self) -> int:
        """Return length of the shortest iterable."""
        return min((len(iterable) for iterable in self.iterables), default=0)

    def _len_strict(self) -> int:
        """Return length of an iterable that has a length, or error if any disagree."""
        if not self.iterables:
            return 0
        e: TypeError
        l: int | None = None
        prior: list[int] = []  # numbers of sized args so far, all of length l
        for i, iterable in enumerate(self.iterables, 1):
            try:
                l2 = len(iterable)
            except TypeError as _e:
                e = _e
                continue
            if l is None:
                l = l2
            elif l2 != l:
                which = _format_prior(prior)
                cmp = "longer" if l2 > l else "shorter"
                name = self._wrapped.__qualname__
                msg = f"{name}() argument {i} is {cmp} than {which}"
                raise ValueError(msg)
            prior.append(i)
        if l is None:
            raise e  # none have a length
        return l  # all match


class map(_IterToolStrict):  # noqa: A001
    _wrapped = builtins.map

    if sys.version_info >= (3, 14):
        strict: ClassVar[bool]

        @overload
        def __init__(
            self,
            func: Callable[[_T1], T],
            iterable: Iterable[_T1],
            /,
            *,
            strict: bool = False,
        ) -> None: ...
        @overload
        def __init__(
            self,
            func: Callable[[_T1, _T2], T],
            iterable: Iterable[_T1],
            iter2: Iterable[_T2],
            /,
            *,
            strict: bool = False,
        ) -> None: ...
        @overload
        def __init__(
            self,
            func: Callable[[_T1, _T2, _T3], T],
            iterable: Iterable[_T1],
            iter2: Iterable[_T2],
            iter3: Iterable[_T3],
            /,
            *,
            strict: bool = False,
        ) -> None: ...
        @overload
        def __init__(
            self,
            func: Callable[[_T1, _T2, _T3, _T4], T],
            iterable: Iterable[_T1],
            iter2: Iterable[_T2],
            iter3: Iterable[_T3],
            iter4: Iterable[_T4],
            /,
            *,
            strict: bool = False,
        ) -> None: ...
        @overload
        def __init__(
            self,
            func: Callable[[_T1, _T2, _T3, _T4, _T5], T],
            iterable: Iterable[_T1],
            iter2: Iterable[_T2],
            iter3: Iterable[_T3],
            iter4: Iterable[_T4],
            iter5: Iterable[_T5],
            /,
            *,
            strict: bool = False,
        ) -> None: ...
        @overload
        def __init__(
            self,
            func: Callable[..., T],
            iterable: Iterable[Any],
            iter2: Iterable[Any],
            iter3: Iterable[Any],
            iter4: Iterable[Any],
            iter5: Iterable[Any],
            iter6: Iterable[Any],
            /,
            *iterables: Iterable[Any],
            strict: bool = False,
        ) -> None: ...

        # Similar as with starmap
        def __init__(
            self,
            func: Callable[..., T],
            *iterables: Iterable[Any],
            strict: bool = False,
        ) -> None:
            super().__init__(func, *iterables, strict=strict)
            self.strict = strict
            self.iterables = iterables
            if strict:
                with suppress(TypeError):
                    len(self)  # validate lengths agree

        def __len__(self) -> int:
            """Return length if possible."""
            return self._len_strict() if self.strict else self._len_loose()
    else:

        @overload
        def __init__(
            self, func: Callable[[_T1], T], iterable: Iterable[_T1], /
        ) -> None: ...
        @overload
        def __init__(
            self,
            func: Callable[[_T1, _T2], T],
            iterable: Iterable[_T1],
            iter2: Iterable[_T2],
            /,
        ) -> None: ...
        @overload
        def __init__(
            self,
            func: Callable[[_T1, _T2, _T3], T],
            iterable: Iterable[_T1],
            iter2: Iterable[_T2],
            iter3: Iterable[_T3],
            /,
        ) -> None: ...
        @overload
        def __init__(
            self,
            func: Callable[[_T1, _T2, _T3, _T4], T],
            iterable: Iterable[_T1],
            iter2: Iterable[_T2],
            iter3: Iterable[_T3],
            iter4: Iterable[_T4],
            /,
        ) -> None: ...
        @overload
        def __init__(
            self,
            func: Callable[[_T1, _T2, _T3, _T4, _T5], T],
            iterable: Iterable[_T1],
            iter2: Iterable[_T2],
            iter3: Iterable[_T3],
            iter4: Iterable[_T4],
            iter5: Iterable[_T5],
            /,
        ) -> None: ...
        @overload
        def __init__(
            self,
            func: Callable[..., T],
            iterable: Iterable[Any],
            iter2: Iterable[Any],
            iter3: Iterable[Any],
            iter4: Iterable[Any],
            iter5: Iterable[Any],
            iter6: Iterable[Any],
            /,
            *iterables: Iterable[Any],
        ) -> None: ...

        # Similar as with starmap
        def __init__(self, func: Callable[..., T], *iterables: Iterable[Any]) -> None:
            super().__init__(func, *iterables)
            self.iterables = iterables

        def __len__(self) -> int:
            """Return length of the shortest iterable."""
            return self._len_loose()


class zip(_IterToolStrict):  # noqa: A001
    _wrapped = builtins.zip

    @overload
    def __init__(self, *, strict: bool = False) -> None: ...
    @overload
    def __init__(self, iter1: Iterable[_T1], /, *, strict: bool = False) -> None: ...
    @overload
    def __init__(
        self,
        iter1: Iterable[_T1],
        iter2: Iterable[_T2],
        /,
        *,
        strict: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self,
        iter1: Iterable[_T1],
        iter2: Iterable[_T2],
        iter3: Iterable[_T3],
        /,
        *,
        strict: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self,
        iter1: Iterable[_T1],
        iter2: Iterable[_T2],
        iter3: Iterable[_T3],
        iter4: Iterable[_T4],
        /,
        *,
        strict: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self,
        iter1: Iterable[_T1],
        iter2: Iterable[_T2],
        iter3: Iterable[_T3],
        iter4: Iterable[_T4],
        iter5: Iterable[_T5],
        /,
        *,
        strict: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self,
        iter1: Iterable[Any],
        iter2: Iterable[Any],
        iter3: Iterable[Any],
        iter4: Iterable[Any],
        iter5: Iterable[Any],
        iter6: Iterable[Any],
        /,
        *iterables: Iterable[Any],
        strict: bool = False,
    ) -> None: ...

    def __init__(self, *iterables: Iterable[Any], strict: bool = False) -> None:
        super().__init__(*iterables, strict=strict)
        self.strict = strict
        self.iterables = iterables
        if strict:
            with suppress(TypeError):
                len(self)  # validate lengths agree

    def __len__(self) -> int:
        """Return length if possible."""
        return self._len_strict() if self.strict else self._len_loose()


class zip_longest(_IterTool):
    _wrapped = itertools.zip_longest

    def __init__(
        self,
        *iterables: Iterable[Any],
        fillvalue: Any | None = None,  # noqa: ANN401
    ) -> None:
        super().__init__(*iterables, fillvalue=fillvalue)
        self.iterables = iterables

    def __len__(self) -> int:
        """Return length of the longest iterable."""
        return max(len(iterable) for iterable in self.iterables)


__all__ += ["chain"]
__doc__ += """
Chaining
--------
The following functions concatenate the input iterables.
Its length is therefore the sum of the inputs’ lengths.

.. autofunction:: chain
.. autofunction:: itertools_len::chain.from_iterable
"""


class _IterToolChain(_IterTool):
    def __init__(
        self,
        iterables: Iterable[Iterable[T]],
        *args: C.args,
        **kw: C.kwargs,
    ) -> None:
        super().__init__(*args, **kw)
        self.iterables = iterables

    def __len__(self) -> int:
        """Sum up the length of chained inputs."""
        # Make sure we don’t iterate over a generator or so
        len(self.iterables)
        return sum(map(len, self.iterables))


class chain(_IterToolChain):
    _wrapped = itertools.chain

    def __init__(self, *iterables: Iterable[T]) -> None:
        super().__init__(iterables, *iterables)

    class from_iterable(_IterToolChain):  # noqa: D106
        _wrapped = itertools.chain.from_iterable

        def __init__(self, iterables: Iterable[Iterable[T]]) -> None:
            super().__init__(iterables, iterables)


__all__ += ["pairwise"]
__doc__ += """
Pairwise
--------
The following function can loop over a sequence in pairs.

This method has been introduced in Python 3.10, so its length-aware equivalent
is only available starting from this Python version.

.. autofunction:: pairwise
"""


class pairwise(_IterTool):
    _wrapped = itertools.pairwise

    def __init__(self, iterable: Iterable[T]) -> None:
        self.iterable = iterable
        super().__init__(self.iterable)

    def __len__(self) -> int:
        """Calculate the number of pairs: max(len-1, 0)."""
        l = len(self.iterable)
        return l - 1 if l > 0 else 0


if sys.version_info >= (3, 12):
    __all__ += ["batched"]
    __doc__ += """
    Batched
    --------
    The following function can loop over a sequence in batches.

    This method has been introduced in Python 3.12, so its length-aware equivalent
    is only available starting from this Python version.

    .. autofunction:: batched
    """

    class batched(_IterTool):
        _wrapped = itertools.batched

        def __init__(self, iterable: Iterable[T], n: int) -> None:
            self.iterable = iterable
            self._n = n
            super().__init__(self.iterable, n)

        def __len__(self) -> int:
            """Calculate the number of batches: ceil(len/n)."""
            l = len(self.iterable)
            return ceil(l / self._n)


__all__ += ["islice"]
__doc__ += """
Slicing
-------
The following function slices iterables like :class:`slice`, but lazily.

.. autofunction:: islice
"""


class MISSING(Enum):
    MISSING = "MISSING"

    def __repr__(self) -> str:
        return "MISSING"  # pragma: no cover


missing = MISSING.MISSING


class islice(_IterTool):
    _wrapped = itertools.islice

    @overload
    def __init__(self, iterable: Iterable[T], stop: int | None) -> None: ...

    @overload
    def __init__(
        self,
        iterable: Iterable[T],
        start: int | None,
        stop: int | None,
        step: int | None = None,
    ) -> None: ...

    def __init__(
        self,
        iterable: Iterable[T],
        start: int | None,
        stop: int | MISSING | None = missing,
        step: int | None = None,
    ) -> None:
        if stop is missing:
            start, stop = 0, start
        super().__init__(iterable, start, stop, step)
        assert start is None or start >= 0  # noqa: S101
        assert stop is None or stop >= 0  # noqa: S101
        assert step is None or step > 0  # noqa: S101
        self.iterable = iterable
        self.start = 0 if start is None else start
        self.stop = stop
        self.step = 1 if step is None else step

    def __len__(self) -> int:
        stop = self.stop
        if stop is None or stop > len(self.iterable):
            stop = len(self.iterable)

        if self.start < stop:
            return math.ceil((stop - self.start) / self.step)
        # else start >= stop
        return 0


__all__ += ["tee"]
__doc__ += """
Splitting
---------
The following function splits an iterable into multiple independent iterators.

.. autofunction:: tee
"""


# Can’t subclass _IterTool as we have nothing to be _wrapped.
# Also we initialized with already created itertools.
class _tee:
    def __init__(self, itertool: Iterable[T], it_orig: Iterable[T]) -> None:
        self.itertool = itertool
        self.it_orig = it_orig

    def __iter__(self) -> Iterator[T]:
        return iter(self.itertool)

    def __len__(self) -> int:
        return len(self.it_orig)


# Can’t subclass collections.abc.collection as we already use a metaclass
class tee(metaclass=_WrapDocMeta):
    _wrapped = itertools.tee

    def __init__(self, iterable: Iterable[T], n: int = 2) -> None:
        self.itertools = tuple(_tee(it, iterable) for it in self._wrapped(iterable, n))

    def __getitem__(self, item: int) -> _tee:
        return self.itertools[item]

    def __iter__(self) -> Iterator[_tee]:
        return iter(self.itertools)

    def __reversed__(self) -> Iterator[_tee]:
        return reversed(self.itertools)

    def __len__(self) -> int:
        """Return number of iterators yielded."""
        return len(self.itertools)


__all__ += ["combinations", "combinations_with_replacement", "permutations", "product"]
__doc__ += """
Permutations and combinations
-----------------------------
The following functions return permutations and combinations of input sequences.

.. autofunction:: product
.. autofunction:: permutations
.. automethod:: permutations.__len__
.. autofunction:: combinations
.. automethod:: combinations.__len__
.. autofunction:: combinations_with_replacement
"""


class product(_IterTool):
    _wrapped = itertools.product

    def __init__(self, *iterables: Iterable[A], repeat: int = 1) -> None:
        self.sequences = [tuple(i) for i in iterables]
        self.repeat = repeat
        super().__init__(*self.sequences, repeat=repeat)

    def __len__(self) -> int:
        length = 1
        for seq in self.sequences:
            length *= len(seq)
        return length**self.repeat


class permutations(_IterTool):
    _wrapped = itertools.permutations

    def __init__(self, iterable: Iterable, r: int | None = None) -> None:
        self.elements = tuple(iterable)
        self.r = len(self.elements) if r is None else r
        super().__init__(self.elements, r)

    def __len__(self) -> int:
        """Calculate number of r-permutations of n elements [Uspensky37]_."""
        n = len(self.elements)
        return factorial(n) // factorial(n - self.r)


def _ncomb_python(n: int, r: int) -> int:
    ncomb = 1
    for i in range(1, min(r, n - r) + 1):
        ncomb *= n
        ncomb //= i
        n -= 1
    return ncomb


def _ncomb_scipy(n: int, r: int) -> int:
    from scipy.special import comb  # noqa: PLC0415

    return comb(n, r, exact=True)


def _ncomb(n: int, r: int) -> int:
    try:
        return _ncomb_scipy(n, r)
    except ImportError:  # pragma: no cover
        return _ncomb_python(n, r)


class combinations(_IterTool):
    _wrapped = itertools.combinations

    def __init__(self, iterable: Iterable, r: int) -> None:
        self.elements = tuple(iterable)
        self.r = r
        super().__init__(self.elements, r)

    def __len__(self) -> int:
        """Calculate binomial coefficient (n over r)."""
        return _ncomb(len(self.elements), self.r)


class combinations_with_replacement(_IterTool):
    _wrapped = itertools.combinations_with_replacement

    def __init__(self, iterable: Iterable, r: int) -> None:
        self.elements = tuple(iterable)
        self.r = r
        super().__init__(self.elements, r)

    def __len__(self) -> int:
        return _ncomb(self.r + len(self.elements) - 1, self.r)


__doc__ += """
References
----------

.. [Uspensky37] Uspensky et al. (1937),
   *Introduction To Mathematical Probability* p. 18,
   `Mcgraw-hill Book Company London
   <https://archive.org/details/in.ernet.dli.2015.263184/page/n8>`__.
"""
