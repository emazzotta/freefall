"""Unsloth and Magnitude: OpenAI-compatible servers on this Mac, each with its own optional key."""

import re
from pathlib import Path

import pytest

from freefall import providers
from freefall.cli import APP_PROVIDERS, _key_vendor
from freefall.config import Config

KEYS = ("UNSLOTH_API_KEY", "MAGNITUDE_API_KEY", "OPENAI_COMPATIBLE_API_KEY")
VENDOR_KEYS = [("unsloth", "UNSLOTH_API_KEY"), ("magnitude", "MAGNITUDE_API_KEY")]


@pytest.fixture
def env(monkeypatch):
    for name in KEYS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    ("vendor", "url"),
    [("unsloth", "http://localhost:8888/v1"), ("magnitude", "http://localhost:10100/inference/v1")],
)
def test_should_default_to_the_servers_address_on_this_mac(vendor, url):
    assert Config().base_url(vendor) == url


@pytest.mark.parametrize(("vendor", "key_env"), VENDOR_KEYS)
def test_should_send_the_servers_own_key_as_bearer(env, vendor, key_env):
    env.setenv(key_env, "server-test-key-not-real")

    headers = providers.get_provider(f"{vendor}:qwen", Config()).headers()

    assert headers["authorization"] == "Bearer server-test-key-not-real"


@pytest.mark.parametrize(("vendor", "key_env"), VENDOR_KEYS)
def test_should_send_no_key_meant_for_another_server(env, vendor, key_env):
    env.setenv("OPENAI_COMPATIBLE_API_KEY", "generic-test-key-not-real")
    other = next(k for v, k in VENDOR_KEYS if v != vendor)
    env.setenv(other, "other-test-key-not-real")

    headers = providers.get_provider(f"{vendor}:qwen", Config()).headers()

    assert "authorization" not in headers


@pytest.mark.parametrize("vendor", ["unsloth", "magnitude"])
def test_should_need_no_key_to_start(vendor):
    assert _key_vendor(f"{vendor}:qwen") is None


def test_should_know_every_provider_name_the_app_offers():
    swift = (Path(__file__).parents[1] / "app/Sources/FreefallCore/BrainLaunch.swift").read_text()
    offered = re.findall(r'Provider\(name: "([^"]+)", vendor: "([^"]+)"', swift)

    assert {name.lower(): vendor for name, vendor in offered}.items() <= APP_PROVIDERS.items()
