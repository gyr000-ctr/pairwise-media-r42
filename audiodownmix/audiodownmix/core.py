"""5.1 -> stereo downmix (ITU-R BS.775 style coefficients).

Channel layout (standard 5.1 order)::

    index 0: L     1: R     2: C     3: LFE     4: Ls     5: Rs

The downmix matrix is::

    L' = 1.0*L + center_gain*C + lfe_gain*LFE + 0.707*Ls
    R' = 1.0*R + center_gain*C + lfe_gain*LFE + 0.707*Rs

``lfe_gain`` defaults to ``0.0`` (LFE discarded), ``center_gain`` defaults
to ``1.0`` (ITU: L = C = 1).  Every output sample is hard-limited to
``[-1.0, 1.0]`` after the matrix operation, i.e. before any clipping stage
downstream.

Only the Python standard library is used.
"""

import itertools
import math
import numbers

__all__ = [
    "SURROUND_GAIN",
    "CHANNEL_LAYOUT",
    "DownmixError",
    "ParameterError",
    "ChannelError",
    "ChannelCountError",
    "ChannelLengthError",
    "SampleError",
    "Downmix",
]

#: ITU-R BS.775 surround coefficient (Ls/Rs -> L/R).
SURROUND_GAIN = 0.707

#: Canonical 5.1 channel order.
CHANNEL_LAYOUT = ("L", "R", "C", "LFE", "Ls", "Rs")

_CHANNEL_COUNT = len(CHANNEL_LAYOUT)


class DownmixError(ValueError):
    """Base class for all invalid-input errors raised by this module."""


class ParameterError(DownmixError):
    """A downmix parameter is invalid."""


class ChannelError(DownmixError):
    """The ``channels`` argument is malformed."""


class ChannelCountError(ChannelError):
    """The input does not carry exactly six channels.

    The offending count is available as ``count`` and is included in the
    message, so different illegal channel counts are distinguishable.
    """

    def __init__(self, count):
        self.count = count
        super().__init__(
            "5.1 downmix requires exactly %d channels (%s), got %r"
            % (_CHANNEL_COUNT, "/".join(CHANNEL_LAYOUT), count)
        )


class ChannelLengthError(ChannelError):
    """All six channels must have the same number of samples."""

    def __init__(self, lengths):
        self.lengths = tuple(lengths)
        super().__init__(
            "all channels must have the same length, got lengths %r"
            % (self.lengths,)
        )


class SampleError(DownmixError):
    """A sample is not a real, finite number."""


def _validate_gain(name, value):
    """Return ``value`` as a finite, non-negative float."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ParameterError("%s must be a real number, got %r" % (name, value))
    gain = float(value)
    if not math.isfinite(gain):
        raise ParameterError("%s must be finite, got %r" % (name, value))
    if gain < 0.0:
        raise ParameterError("%s must be non-negative, got %r" % (name, value))
    return gain


def _as_channel_list(channels):
    """Normalise *channels* to a list of six sized, indexable sequences."""
    if isinstance(channels, (str, bytes)) or channels is None:
        raise ChannelError("channels must be a sequence of six channels")
    if not hasattr(channels, "__len__"):
        try:
            channels = list(channels)
        except TypeError:
            raise ChannelError(
                "channels must be an iterable of six channels"
            ) from None
    try:
        count = len(channels)
    except TypeError:  # pragma: no cover - defensive
        raise ChannelError("channels must be a sized iterable") from None
    if count != _CHANNEL_COUNT:
        raise ChannelCountError(count)

    result = []
    for index, channel in enumerate(channels):
        if isinstance(channel, (str, bytes)) or not hasattr(channel, "__iter__"):
            raise ChannelError(
                "channel %d must be a sequence of samples" % index
            )
        if not hasattr(channel, "__len__"):
            channel = list(channel)
        result.append(channel)

    lengths = [len(channel) for channel in result]
    if any(length != lengths[0] for length in lengths[1:]):
        raise ChannelLengthError(lengths)
    return result


def _locate_bad_sample(channels):
    """Return (channel index, sample index) of the first non-finite sample."""
    for channel_index, channel in enumerate(channels):
        for sample_index, value in enumerate(channel):
            try:
                if not math.isfinite(value):
                    return channel_index, sample_index
            except TypeError:
                return channel_index, sample_index
    return 0, 0  # pragma: no cover - only called when a bad sample exists


def _validate_samples(channels):
    """Reject NaN/Inf (and non-numeric) samples quickly."""
    try:
        finite = all(
            map(math.isfinite, itertools.chain.from_iterable(channels))
        )
    except TypeError:
        channel_index, sample_index = _locate_bad_sample(channels)
        raise SampleError(
            "sample at channel %d, index %d is not a real number"
            % (channel_index, sample_index)
        ) from None
    if not finite:
        channel_index, sample_index = _locate_bad_sample(channels)
        raise SampleError(
            "non-finite sample at channel %d, index %d"
            % (channel_index, sample_index)
        )


def _limit(row):
    """Hard-limit a channel to [-1.0, 1.0] (no-op when already in range)."""
    if not row:
        return row
    if min(row) >= -1.0 and max(row) <= 1.0:
        return row
    return [
        value
        if -1.0 <= value <= 1.0
        else (1.0 if value > 0.0 else -1.0)
        for value in row
    ]


class Downmix:
    """Configurable 5.1 -> stereo downmixer.

    Parameters
    ----------
    lfe_gain:
        Coefficient applied to the LFE channel (non-negative, default 0.0,
        i.e. LFE is discarded).
    center_gain:
        Coefficient applied to the centre channel (non-negative, default
        1.0 per the ITU recommendation).
    """

    def __init__(self, lfe_gain=0.0, center_gain=1.0):
        self._lfe_gain = _validate_gain("lfe_gain", lfe_gain)
        self._center_gain = _validate_gain("center_gain", center_gain)
        left = (1.0, 0.0, self._center_gain, self._lfe_gain, SURROUND_GAIN, 0.0)
        right = (0.0, 1.0, self._center_gain, self._lfe_gain, 0.0, SURROUND_GAIN)
        self._matrix = (left, right)

    @property
    def lfe_gain(self):
        """Gain applied to the LFE channel."""
        return self._lfe_gain

    @property
    def center_gain(self):
        """Gain applied to the centre channel."""
        return self._center_gain

    def matrix(self):
        """Return the 2x6 downmix matrix as a fresh list of lists."""
        return [list(row) for row in self._matrix]

    def mix(self, channels):
        """Downmix six channels to a stereo ``(left, right)`` tuple.

        ``channels`` holds ``[L, R, C, LFE, Ls, Rs]``; all six channels must
        have the same number of samples.  The inputs are not modified and the
        result contains two new lists of floats, each sample limited to
        ``[-1.0, 1.0]``.
        """
        channels = _as_channel_list(channels)
        _validate_samples(channels)

        # The matrix has a fixed structure, so the two rows are specialised
        # here: zero coefficients contribute exactly nothing and are skipped,
        # while the remaining terms are summed left to right in matrix order.
        # Every term uses a float coefficient, so output samples are floats
        # even for integer input.
        left_in, right_in, centre, lfe, left_sur, right_sur = channels
        centre_gain = self._center_gain
        if self._lfe_gain == 0.0:
            left = [
                a + centre_gain * c + SURROUND_GAIN * s
                for a, c, s in zip(left_in, centre, left_sur)
            ]
            right = [
                a + centre_gain * c + SURROUND_GAIN * s
                for a, c, s in zip(right_in, centre, right_sur)
            ]
        else:
            lfe_gain = self._lfe_gain
            left = [
                a + centre_gain * c + lfe_gain * b + SURROUND_GAIN * s
                for a, c, b, s in zip(left_in, centre, lfe, left_sur)
            ]
            right = [
                a + centre_gain * c + lfe_gain * b + SURROUND_GAIN * s
                for a, c, b, s in zip(right_in, centre, lfe, right_sur)
            ]

        return (_limit(left), _limit(right))

    def __repr__(self):
        return "Downmix(lfe_gain=%r, center_gain=%r)" % (
            self._lfe_gain,
            self._center_gain,
        )
