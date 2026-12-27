from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pytest

from flow_bed.config import ConfigError, ScriptConfig, load_config, parse_config
from flow_bed.schemas import (
    FlowSettings,
    InversePDEFlowConfig,
    JointConfig,
    LocationFindingFlowConfig,
    PolicyConfig,
    PolicyEvalConfig,
    PolicyJointConfig,
    ToyConfig,
)

ROOT = Path(__file__).resolve().parents[1]


class Settings(ScriptConfig):
    q_min: int
    lr: float
    dims: list[int]
    pair: list[float]
    ckpt: Path | None
    act: Literal["silu", "selu"]
    flag: bool
    name: str
    extra: dict[str, Any] | None


FULL = (
    "q-min: 1\nlr: 1e-4\ndims: [3, 4]\npair: [1, 2.5]\nckpt: a/b.pt\nact: selu\nflag: true\nname: x\n"
    "extra: {a: 1}\n"
)


def write(tmp_path, text):
    path = tmp_path / "c.yaml"
    path.write_text(text)
    return path


def test_config_sets_and_converts_every_field(tmp_path):
    path = write(tmp_path, FULL)
    args = parse_config(Settings, ["--config", str(path)])
    assert isinstance(args, Settings) and args.config == str(path)
    assert (args.q_min, args.lr, args.dims, args.pair, args.ckpt, args.act, args.flag, args.name, args.extra) == (
        1, 1e-4, [3, 4], [1.0, 2.5], Path("a/b.pt"), "selu", True, "x", {"a": 1}
    )
    assert isinstance(args.lr, float)  # YAML reads 1e-4 as a string


def test_null_only_for_optional_fields(tmp_path):
    assert load_config(write(tmp_path, FULL.replace("ckpt: a/b.pt", "ckpt: null")), Settings).ckpt is None
    with pytest.raises(ConfigError, match="lr"):
        load_config(write(tmp_path, FULL.replace("lr: 1e-4", "lr: null")), Settings)


def test_config_is_required():
    with pytest.raises(SystemExit):
        parse_config(Settings, [])
    with pytest.raises(SystemExit):
        parse_config(Settings, ["--lr", "0.1"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("q-min: 1\n", "q_mn: 1\n"), "q_mn"),  # unknown key
        (("q-min: 1\n", ""), "q_min"),  # missing key
        (("q-min: 1", "q-min: 1.5"), "q_min"),
        (("lr: 1e-4", "lr: abc"), "lr"),
        (("act: selu", "act: relu"), "act"),
        (("dims: [3, 4]", "dims: [a]"), "dims"),
        (("extra: {a: 1}", "extra: [1]"), "extra"),
        (("name: x", "name: x\nconfig: y.yaml"), "config"),
    ],
)
def test_config_rejects_unknown_missing_and_invalid_keys(tmp_path, change, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, FULL.replace(*change)), Settings)


def test_flow_settings_model_follows_the_simulator():
    lf = load_config(ROOT / "runs/configs/lf/flow_attn.yaml", FlowSettings)
    pde = load_config(ROOT / "runs/configs/pde/flow_attn.yaml", FlowSettings)
    assert isinstance(lf, LocationFindingFlowConfig) and isinstance(pde, InversePDEFlowConfig)


@pytest.mark.parametrize(
    ("config", "schema"),
    [
        ("lf/flow_attn.yaml", FlowSettings),
        ("lf/prior.yaml", FlowSettings),
        ("pde/flow_attn.yaml", FlowSettings),
        ("lf/policy_div.yaml", PolicyConfig),
        ("lf/joint_div.yaml", JointConfig),
        ("toy/toy.yaml", ToyConfig),
        ("pk/flow_attn.yaml", FlowSettings),
        ("pk/flow_q5.yaml", FlowSettings),
        ("sir/flow_attn.yaml", FlowSettings),
        ("pk/policy_div.yaml", PolicyConfig),
        ("pk/policy_q5_jbound.yaml", PolicyConfig),
        ("pk/policy_q5_jbound_long.yaml", PolicyConfig),
        ("pk/policy_q5_spce.yaml", PolicyConfig),
        ("pk/eval_policy_finetuned.yaml", PolicyEvalConfig),
        ("sir/policy_div.yaml", PolicyConfig),
        ("toy/flow_attn.yaml", FlowSettings),
        ("toy/policy_div.yaml", PolicyConfig),
        ("atmos/flow_attn_free.yaml", FlowSettings),
        ("atmos/flow_attn_incremental.yaml", FlowSettings),
        ("atmos/policy_div_free.yaml", PolicyConfig),
        ("atmos/policy_div_incremental.yaml", PolicyConfig),
        ("minflux/flow_attn.yaml", FlowSettings),
        ("minflux/policy_jbound.yaml", PolicyConfig),
        ("minflux/policy_jadai.yaml", PolicyConfig),
        ("minflux/eval_policy_finetuned.yaml", PolicyEvalConfig),
        ("atmos/policy_joint_incremental.yaml", PolicyJointConfig),
        ("atmos/policy_static_incremental.yaml", PolicyJointConfig),
    ],
)
def test_repository_configs_match_their_settings(config, schema):
    load_config(ROOT / "runs/configs" / config, schema)
