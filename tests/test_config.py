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
        assert cfg.autonomy_level == 3  # Kai 2026-12-31 trusted default
        # DeepSeek primary (chat/structured), GLM reasoning/fallback:
        # live-verified reasoning overhead truncates GLM small replies.
        assert cfg.primary_model == "DeepSeek-V4.1-Flash"
        assert cfg.fallback_model == "GLM-5.3-Flash"
        assert cfg.structured_model == "DeepSeek-V4.1-Flash"
        assert cfg.reasoning_model == "GLM-5.3-Flash"

    def test_autonomy_bounds(self):
        for bad in (-1, 5, 2.5, "2"):
            with pytest.raises(ConfigError):
                AgentConfig(autonomy_level=bad)

    def test_from_file_missing_uses_defaults(self, tmp_ws):
        cfg = AgentConfig.from_file(tmp_ws / "config" / "app.json")
        assert cfg.autonomy_level == 3  # Kai 2026-12-31 trusted default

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


class TestScoringWeightsHardening:
    """M11: NaN/inf/bool/string weights must not pass validation."""

    def test_nan_weight_rejected(self):
        with pytest.raises(ConfigError):
            ScoringWeights(wp=float("nan"), wu=0.2, wv=0.25, ws=0.15, wc=0.1)

    def test_inf_weight_rejected(self):
        with pytest.raises(ConfigError):
            ScoringWeights(wp=float("inf"), wu=0.0, wv=0.0, ws=0.0, wc=0.0)

    def test_bool_weight_rejected(self):
        with pytest.raises(ConfigError):
            ScoringWeights(wp=True, wu=0.0, wv=0.0, ws=0.0, wc=0.0)

    def test_string_weight_rejected(self):
        with pytest.raises(ConfigError):
            ScoringWeights(wp="0.3", wu=0.2, wv=0.25, ws=0.15, wc=0.1)

    def test_int_weights_normalized_to_float(self):
        w = ScoringWeights(wp=1, wu=0, wv=0, ws=0, wc=0)
        assert w.wp == 1.0 and isinstance(w.wp, float)


class TestEndpointValidation:
    """M11: the API key + full context go to this endpoint; require https."""

    @pytest.mark.parametrize("endpoint", [
        "http://api.example.com/v1",          # plain http off-loopback
        "https://user:pass@api.example.com",  # embedded credentials
        "https://user@api.example.com",
        "ftp://api.example.com",
        "api.example.com/v1",                 # no scheme/host
        "",
        123,
        None,
    ])
    def test_bad_endpoints_rejected(self, endpoint):
        with pytest.raises(ConfigError):
            AgentConfig(endpoint=endpoint)

    @pytest.mark.parametrize("endpoint", [
        "https://api.tokenlab.amd.com/v1",
        "http://localhost:11434/v1",
        "http://127.0.0.1:8080/v1",
        "http://[::1]:8080/v1",
    ])
    def test_good_endpoints_accepted(self, endpoint):
        assert AgentConfig(endpoint=endpoint).endpoint == endpoint


class TestFieldValidationMatrix:
    @pytest.mark.parametrize("kwargs", [
        {"autonomy_level": True},
        {"autonomy_level": 2.0},
        {"daily_model_calls": 0},
        {"daily_model_calls": True},
        {"daily_model_calls": "200"},
        {"daily_model_requests": 0},
        {"daily_successful_model_calls": 0},
        {"daily_successful_model_calls": False},
        {"daily_token_budget": 0},
        {"daily_token_budget": -5},
        {"daily_autonomous_actions": -1},
        {"max_tokens": 63},
        {"max_tokens": 100_001},
        {"context_messages": 0},
        {"context_messages": -1},
        {"context_messages": 201},
        {"dashboard_port": 0},
        {"dashboard_port": 65_536},
        {"dashboard_port": True},
        {"quiet_hours": [True, 7]},
        {"quiet_hours": [22]},
        {"quiet_hours": [22, 24]},
        {"quiet_hours": "22-7"},
        {"primary_model": ""},
        {"primary_model": "   "},
        {"fallback_model": None},
        {"data_dir": ""},
        {"db_path": 42},
        {"notes_dir": ""},
        {"timezone": "Not/AZone"},
        {"timezone": ""},
        {"timezone": 5},
    ])
    def test_invalid_fields_rejected(self, kwargs):
        with pytest.raises(ConfigError):
            AgentConfig(**kwargs)

    def test_new_budget_defaults(self):
        cfg = AgentConfig()
        assert cfg.daily_model_requests == 400
        assert cfg.daily_successful_model_calls is None
        assert cfg.successful_call_budget == cfg.daily_model_calls
        assert cfg.daily_token_budget == 500_000
        assert cfg.timezone == "UTC"

    def test_successful_budget_override(self):
        cfg = AgentConfig(daily_model_calls=200, daily_successful_model_calls=50)
        assert cfg.successful_call_budget == 50

    def test_valid_timezone_accepted(self):
        assert AgentConfig(timezone="America/Chicago").timezone == "America/Chicago"

    def test_quiet_hours_list_normalized(self):
        assert AgentConfig(quiet_hours=[22, 7]).quiet_hours == (22, 7)

    def test_to_dict_roundtrip_includes_new_fields(self):
        cfg = AgentConfig(daily_model_requests=10, daily_token_budget=1234,
                          daily_successful_model_calls=7, timezone="Europe/London")
        again = AgentConfig.from_dict(cfg.to_dict())
        assert again == cfg

    def test_unknown_keys_rejected_known_keys_validated(self):
        # Unknown keys are rejected, not silently ignored: a typo'd key
        # (e.g. "autonomy_levl") must not leave the operator believing a
        # safety/budget setting took effect when it did not.
        with pytest.raises(ConfigError):
            AgentConfig.from_dict({"future_option": True, "autonomy_level": 2})
        with pytest.raises(ConfigError):
            AgentConfig.from_dict({"autonomy_levl": 2})
        cfg = AgentConfig.from_dict({"autonomy_level": 2})
        assert cfg.autonomy_level == 2
        with pytest.raises(ConfigError):
            AgentConfig.from_dict({"autonomy_level": 99})

    @pytest.mark.parametrize("weights", [
        {"wp": 0.3, "wu": 0.2, "wv": 0.25, "ws": 0.15},                    # missing wc
        {"wp": 0.3, "wu": 0.2, "wv": 0.25, "ws": 0.15, "wc": 0.1, "x": 0},
        "not-a-dict",
        [0.3, 0.2, 0.25, 0.15, 0.1],
    ])
    def test_scoring_weights_shape_validated(self, weights):
        with pytest.raises(ConfigError):
            AgentConfig.from_dict({"scoring_weights": weights})
