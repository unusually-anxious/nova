from __future__ import annotations

import json

import pytest

from nova.config import AgentConfig, ConfigError, ScoringWeights


class TestScoringWeights:
    def test_defaults_valid(self):
        w = ScoringWeights()
        assert w.wp + w.wu + w.wv + w.ws + w.wc == pytest.approx(1.0)

    def test_negative_weight_rejected(self):
        with pytest.raises(ConfigError):
            ScoringWeights(wp=-0.1, wu=0.3, wv=0.25, ws=0.15, wc=0.1)

    def test_sum_must_be_one(self):
        with pytest.raises(ConfigError):
            ScoringWeights(wp=0.4, wu=0.2, wv=0.25, ws=0.15, wc=0.1)

    def test_wc_must_be_below_one(self):
        with pytest.raises(ConfigError):
            ScoringWeights(wp=0.0, wu=0.0, wv=0.0, ws=0.0, wc=1.0)


class TestAgentConfig:
    def test_defaults(self):
        cfg = AgentConfig()
        assert cfg.autonomy_level == 1
        assert cfg.primary_model == "GLM-5.3-Flash"
        assert cfg.fallback_model == "DeepSeek-V4.1-Flash"

    def test_autonomy_bounds(self):
        for bad in (-1, 5, 2.5, "2"):
            with pytest.raises(ConfigError):
                AgentConfig(autonomy_level=bad)

    def test_from_file_missing_uses_defaults(self, tmp_ws):
        cfg = AgentConfig.from_file(tmp_ws / "config" / "app.json")
        assert cfg.autonomy_level == 1

    def test_from_file_roundtrip(self, tmp_ws):
        path = tmp_ws / "config" / "app.json"
        path.write_text(json.dumps(AgentConfig(autonomy_level=3, quiet_hours=[22, 7]).to_dict()))
        cfg = AgentConfig.from_file(path)
        assert cfg.autonomy_level == 3
        assert cfg.quiet_hours == (22, 7)

    def test_invalid_weights_in_file_rejected(self, tmp_ws):
        path = tmp_ws / "config" / "app.json"
        path.write_text(json.dumps({"scoring_weights": {"wp": 0.9, "wu": 0.2, "wv": 0.25, "ws": 0.15, "wc": 0.1}}))
        with pytest.raises(ConfigError):
            AgentConfig.from_file(path)

    def test_invalid_autonomy_in_file_rejected(self, tmp_ws):
        path = tmp_ws / "config" / "app.json"
        path.write_text(json.dumps({"autonomy_level": 9}))
        with pytest.raises(ConfigError):
            AgentConfig.from_file(path)

    def test_invalid_quiet_hours_rejected(self, tmp_ws):
        path = tmp_ws / "config" / "app.json"
        path.write_text(json.dumps({"quiet_hours": [25, 7]}))
        with pytest.raises(ConfigError):
            AgentConfig.from_file(path)
