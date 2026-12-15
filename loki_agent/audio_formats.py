"""Recognize complete local audio snapshots without decoding samples.

Read and /audio cannot use filename extensions or a MIME guess: MP4, Ogg
and WebM can carry video. Inspect stream declarations in the bytes that will
be sent. Reject ambiguous layouts rather than trying to demux or repair them.
"""

MEDIA_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "m4a": "audio/mp4",
    "ogg": "audio/ogg",
    "webm": "audio/webm",
}


def format_for_media_type(media_type):
    return next((kind for kind, mime in MEDIA_TYPES.items() if mime == media_type), None)


def _mp3_frame(data, pos):
    if len(data) < pos + 4 or data[pos] != 255 or data[pos + 1] & 0xe6 != 0xe2:
        return False
    version = (data[pos + 1] >> 3) & 3
    bitrate = data[pos + 2] >> 4
    rate = (data[pos + 2] >> 2) & 3
    return version != 1 and 0 < bitrate < 15 and rate != 3


def candidate(data):
    """The Read text wrapper has not consumed its binary prefix yet."""
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "wav"
    if (data.startswith(b"ID3") and data[3:4] in [b'\x02', b'\x03', b'\x04']) or _mp3_frame(data, 0):
        return "mp3"
    if data[4:8] == b"ftyp" and data[0] < 2:
        return "m4a"
    if data.startswith(b"OggS\x00"):
        return "ogg"
    if data.startswith(b"\x1aE\xdf\xa3"):
        return "webm"
    return None


def _mp3(data):
    pos = 0
    if data.startswith(b"ID3"):
        if len(data) < 10 or any(byte >= 128 for byte in data[6:10]):
            return False
        for byte in data[6:10]:
            pos = pos * 128 + byte
        pos += 10
    if not _mp3_frame(data, pos):
        return False
    # Require at least one whole Layer III frame, not just an ID3 tag or
    # two sync bytes in an unrelated binary file.
    version = (data[pos + 1] >> 3) & 3
    kbps = ([0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
            if version == 3 else [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160])
    rate = [44100, 48000, 32000][(data[pos + 2] >> 2) & 3]
    scale = 288000 if version == 0 else 144000
    size = scale * kbps[data[pos + 2] >> 4] // rate + ((data[pos + 2] >> 1) & 1)
    return pos + size <= len(data)


def _metadata_budget():
    # File size alone permits millions of tiny, empty boxes. Bound the work
    # on the input loop, counting nested headers against the same clip.
    yield from range(65536)
    raise ValueError


def _wav(data):
    end = int.from_bytes(data[4:8], 'little') + 8
    if end > len(data):
        return False
    pos = 12
    have_format = False
    budget = _metadata_budget()
    while pos + 8 <= end:
        next(budget)
        name = data[pos:pos + 4]
        size = int.from_bytes(data[pos + 4:pos + 8], 'little')
        pos += 8
        if pos + size > end:
            return False
        if name == b'fmt ' and size >= 16:
            channels = int.from_bytes(data[pos + 2:pos + 4], 'little')
            rate = int.from_bytes(data[pos + 4:pos + 8], 'little')
            have_format = channels > 0 and rate > 0
        if name == b'data':
            return have_format and size > 0
        pos += size + (size & 1)
    return False


def _ogg(data):
    # Each logical stream begins with a BOS page. Check all of them, including
    # multiplexed or chained streams, rather than only the first packet.
    streams = set()
    pos = 0
    budget = _metadata_budget()
    while pos < len(data):
        next(budget)
        if pos + 27 > len(data) or not data.startswith(b'OggS\x00', pos):
            return False
        serial = data[pos + 14:pos + 18]
        start = pos + 27
        payload = start + data[pos + 26]
        end = payload + sum(data[start:payload])
        if end > len(data):
            return False
        if data[pos + 5] & 2:
            if not any(data.startswith(codec, payload, end) for codec in [b'OpusHead', b'\x01vorbis', b'Speex   ']):
                return False
            streams.add(serial)
        elif serial not in streams:
            return False
        pos = end
    return bool(streams)


def _field(parts, key):
    """One required track declaration; duplicate declarations are ambiguous."""
    value = None
    for name, part in parts:
        if name == key:
            if value is not None:
                raise ValueError
            value = part
    if value is None:
        raise ValueError
    return value


def _boxes(data, budget):
    pos = 0
    while pos < len(data):
        next(budget)
        if len(data) - pos < 8:
            raise ValueError
        size = int.from_bytes(data[pos:pos + 4])
        name = bytes(data[pos + 4:pos + 8])
        header = 8
        if size == 1:
            size = int.from_bytes(data[pos + 8:pos + 16])
            header = 16
        elif size == 0:
            size = len(data) - pos
        if size < header or pos + size > len(data):
            raise ValueError
        yield name, data[pos + header:pos + size]
        pos += size


def _m4a(data):
    audio = media = False
    budget = _metadata_budget()
    for name, box in _boxes(memoryview(data), budget):
        if name == b'mdat' and box:
            media = True
        if name != b'moov':
            continue
        for kind, track in _boxes(box, budget):
            if kind == b'trak':
                mdia = _field(_boxes(track, budget), b'mdia')
                handler = _field(_boxes(mdia, budget), b'hdlr')
                if handler[8:12] != b'soun':
                    return False
                audio = True
    return audio and media


def _vint(data, pos, *, size):
    if pos >= len(data) or not data[pos]:
        raise ValueError
    width = 9 - data[pos].bit_length()
    end = pos + width
    if end > len(data) or (not size and width > 4):
        raise ValueError
    value = int.from_bytes(data[pos:end])
    if size:
        marker = 1 << (7 * width)
        value -= marker
        if value == marker - 1:
            value = None
    return value, end


def _elements(data, budget):
    pos = 0
    while pos < len(data):
        next(budget)
        key, pos = _vint(data, pos, size=False)
        size, pos = _vint(data, pos, size=True)
        # A streamed Segment can extend to EOF. Unknown-sized children would
        # hide subsequent track declarations from this non-recursive scanner.
        if size is None:
            if key != 0x18538067:
                raise ValueError
            size = len(data) - pos
        if pos + size > len(data):
            raise ValueError
        yield key, data[pos:pos + size]
        pos += size


def _webm(data):
    budget = _metadata_budget()
    webm = audio = media = False
    for key, part in _elements(memoryview(data), budget):
        if key == 0x1a45dfa3:  # EBML header / DocType
            if webm or _field(_elements(part, budget), 0x4282) != b'webm':
                return False
            webm = True
        elif key == 0x18538067:  # Segment
            for tag, child in _elements(part, budget):
                if tag == 0x1f43b675 and child:  # Cluster
                    media = True
                if tag != 0x1654ae6b:  # Tracks
                    continue
                for identifier, track in _elements(child, budget):
                    if identifier == 0xae:  # TrackEntry / TrackType
                        value = _field(_elements(track, budget), 0x83)
                        if len(value) > 8 or int.from_bytes(value) != 2:
                            return False
                        audio = True
    return webm and audio and media


def identify(data):
    kind = candidate(data)
    if kind is not None:
        try:
            if {"wav": _wav, "mp3": _mp3, "m4a": _m4a, "ogg": _ogg, "webm": _webm}[kind](data):
                return kind
        except ValueError:
            pass  # Truncated or ambiguous container headers.
    raise ValueError("unsupported or invalid audio; expected WAV, MP3, or audio-only M4A, Ogg or WebM")
