from local_speech_server.paths import host_header_allowed, is_loopback_host


def test_is_loopback_host_accepts_only_literal_loopback_addresses():
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("127.0.0.2") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("[::1]") is True
    assert is_loopback_host("0.0.0.0") is False
    assert is_loopback_host("127.0.0.1.example.com") is False
    assert is_loopback_host("127.evil.example") is False
    assert is_loopback_host("localhost.evil.example") is False


def test_host_header_allowed_blocks_dns_rebinding_domains():
    assert host_header_allowed("127.0.0.1:7900") is True
    assert host_header_allowed("localhost:7900") is True
    assert host_header_allowed("local-speech-server:7900") is True
    assert host_header_allowed("evil.example:7900") is False
    assert host_header_allowed("evil.example:7900", allowed_hosts=("evil.example",)) is True
    assert host_header_allowed("evil.example@127.0.0.1") is False
