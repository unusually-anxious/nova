from __future__ import annotations

import pytest

from nova.core.personality import CoreIdentity, Personality, TraitError
from nova.db import Database


@pytest.fixture()
def personality(tmp_ws):
    return Personality(Database())


class TestIdentity:
    def test_default_identity_created_and_persisted(self, personality, tmp_ws):
        assert personality.identity.name == "NOVA"
        path = tmp_ws / "config" / "identity.json"
        assert path.exists()
        assert "Never claim human feelings" in path.read_text()

    def test_identity_survives_reload(self, personality, tmp_ws):
        from nova.core.personality import Personality as P
        again = P(personality.db)
        assert again.identity.name == "NOVA"
        assert again.identity.full_name == personality.identity.full_name

    def test_identity_edit_and_save(self, personality):
        ident = CoreIdentity(name="Aurora", bio="custom")
        personality.save_identity(ident)
        assert personality.identity.name == "Aurora"


class TestTraits:
    def test_defaults_in_range(self, personality):
        for key, value in personality.traits().items():
            assert 0.0 <= value <= 1.0

    def test_direct_set_validates(self, personality):
        personality.set_trait("warmth", 0.2)
        assert personality.traits()["warmth"] == 0.2
        with pytest.raises(TraitError):
            personality.set_trait("warmth", 1.5)
        with pytest.raises(TraitError):
            personality.set_trait("bravery", 0.5)

    def test_evolution_bounded(self, personality):
        personality.evolve_trait("humor", 0.5)  # request +0.5, clamped to +0.1
        assert personality.traits()["humor"] == pytest.approx(0.5)
        personality.evolve_trait("warmth", -2.0)
        assert personality.traits()["warmth"] == pytest.approx(0.6)

    def test_traits_persist(self, personality):
        from nova.core.personality import Personality as P
        personality.set_trait("formality", 0.9)
        again = P(personality.db)
        assert again.traits()["formality"] == 0.9


class TestPromptSynthesis:
    def test_deterministic(self, personality):
        a = personality.synthesize_system_prompt({"short answers": 0.9})
        b = personality.synthesize_system_prompt({"short answers": 0.9})
        assert a == b

    def test_includes_name_and_boundaries(self, personality):
        prompt = personality.synthesize_system_prompt()
        assert "NOVA" in prompt
        assert "Never claim human feelings" in prompt

    def test_preference_gate(self, personality):
        included = personality.synthesize_system_prompt({"likes concise replies": 0.7})
        excluded = personality.synthesize_system_prompt({"likes concise replies": 0.4})
        assert "likes concise replies" in included
        assert "likes concise replies" not in excluded

    def test_style_follows_traits(self, personality):
        personality.set_trait("verbosity", 0.2)
        prompt = personality.synthesize_system_prompt()
        assert "concise" in prompt
        personality.set_trait("verbosity", 0.9)
        prompt = personality.synthesize_system_prompt()
        assert "thorough" in prompt

    def test_no_consciousness_claims(self, personality):
        prompt = personality.synthesize_system_prompt()
        assert "consciousness" in prompt
