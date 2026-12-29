"""Shared fake TTS handles and voices for engine and turn tests."""


class FakeKartoffelHandle:
    def __init__(self):
        self.calls = []

    def synthesize(self, text, language=None, speaker=None):
        self.calls.append((text, language, speaker))
        return [0.1] * 24000, 24000  # 1 s at 24 kHz


class FakeNeuttsHandle:
    def __init__(self):
        self.calls = []

    def synthesize(self, text, language=None, speaker=None):
        self.calls.append((text, language, speaker))
        return [0.1] * 2400, 24000  # 0.1 s at 24 kHz


class FakeChunk:
    sample_rate = 22050
    sample_width = 2
    sample_channels = 1
    audio_int16_bytes = b"\x00\x00" * 11025  # 0.5 s


class FakeVoice:
    def synthesize(self, text):
        yield FakeChunk()


def ref_file(tmp_path, name="ref_de.wav"):
    path = tmp_path / name
    path.write_bytes(b"RIFF" + b"x" * 5000)
    return path
