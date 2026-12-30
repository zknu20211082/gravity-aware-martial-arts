"""Unit tests: python -m pytest"""

import re

import numpy as np
import pytest
import torch

from gravattn.decoding import ConstrainedDecoding, LineMachine, Vocabulary
from gravattn.geometry import EZ, angle, elevation, random_rotations, rodrigues, tilt
from gravattn.intervals import hierarchical, pooled
from gravattn.networks import N_BONES, average_pairs, build
from gravattn.rules import evaluate, is_deviation, kick_frame
from gravattn.text_scoring import (
    chinese_value,
    stated_numbers,
    supported_numbers,
    wrong_direction,
)

# Rules


def bow_stance(thigh=30.0, rear_knee=170.0, n_frames=60):
    """Bow stance facing +x with the left leg in front.

    thigh is the elevation of the front thigh and rear_knee the angle of the rear knee, in degrees.
    The trunk moves forward into the stance.
    """
    a, hip = np.radians(thigh), 900.0
    P = {"PELVIS": [0, 0, hip], "NECK": [0, 0, hip + 500], "HEAD": [0, 0, hip + 700]}
    for s, y in (("L", 100.0), ("R", -100.0)):
        P[f"WAIST_{s}"] = [0, y, hip + 80]
        P[f"HIP_{s}"] = [0, y, hip]
        P[f"SHO_{s}"] = [0, 2 * y, hip + 450]
        P[f"ELB_{s}"] = [0, 2 * y, hip + 200]
        P[f"WRI_{s}"] = [0, 2 * y, hip]

    knee = np.array([400 * np.cos(a), 100, hip - 400 * np.sin(a)])
    ground = np.array([knee[0], knee[1], 0])
    P["KNE_L"] = knee
    P["ANK_L"], P["HEEL_L"], P["TOE_L"] = ground + [[0, 0, 80], [-40, 0, 20], [150, 0, 20]]

    d = np.array([-np.sin(np.radians(40)), 0, -np.cos(np.radians(40))])
    b = np.radians(180 - rear_knee)
    shank = np.array([d[0] * np.cos(b) + d[2] * np.sin(b), 0, -d[0] * np.sin(b) + d[2] * np.cos(b)])
    P["KNE_R"] = np.array([0, -100, hip]) + 420 * d
    P["ANK_R"] = P["KNE_R"] + 420 * shank
    P["HEEL_R"], P["TOE_R"] = P["ANK_R"] + [[-40, 0, -60], [150, 0, -60]]

    rec = {k: np.tile(np.array(v, float), (n_frames, 1)) for k, v in P.items()}
    motion = np.linspace(-1, 0, n_frames)[:, None] * [300.0, 0, 0]
    for k in ("PELVIS", "NECK", "HEAD"):
        rec[k] = rec[k] + 0.02 * motion
    rec["COM"], rec["stature"] = rec["PELVIS"] + motion, 1750.0
    return rec


def rotate(rec, R):
    return {k: v if k == "stature" else v @ R.T for k, v in rec.items()}


@pytest.mark.parametrize("thigh,deviation", [(-5, 1), (0.5, 0), (30, 0), (44.5, 0), (46, 1)])
def test_front_thigh(thigh, deviation):
    value, _, leg = evaluate(bow_stance(thigh=thigh), "G08", 60.0)["50a"][:3]
    assert leg == "L"
    assert value == pytest.approx(thigh, abs=1e-6)
    assert is_deviation("50a", value) == deviation


@pytest.mark.parametrize("knee", [150.0, 164.0, 166.0, 178.0])
def test_rear_knee(knee):
    value, _, leg = evaluate(bow_stance(rear_knee=knee), "G13", 60.0)["50b"][:3]
    assert leg == "R"
    assert value == pytest.approx(knee, abs=1e-6)
    assert is_deviation("50b", value) == (knee < 165)


def test_kick_frame_ignores_the_folded_leg():
    hip = np.tile([0, 0, 900.0], (100, 1))
    ankle = np.tile([0, 0, 80.0], (100, 1))
    ankle[30:40] = [250, 0, 850]  # folded leg, higher ankle
    ankle[50:60] = [750, 0, 700]  # extended leg, lower ankle
    assert 50 <= kick_frame(ankle, hip) < 60


def test_rules_are_invariant_to_yaw():
    rec = bow_stance(thigh=40, rear_knee=160)
    reference = evaluate(rec, "G12", 60.0)
    turned = evaluate(rotate(rec, rodrigues(EZ, np.array(1.1))), "G12", 60.0)
    for code in reference:
        assert turned[code][0] == pytest.approx(reference[code][0], abs=1e-6)


def test_tilt_changes_elevation_but_not_joint_angle():
    rec = bow_stance(thigh=40, rear_knee=160)
    R = tilt(10.0, np.array([np.pi / 2]))[0]  # in the sagittal plane
    thigh = rec["KNE_R"][30] - rec["HIP_R"][30]
    shank = rec["ANK_R"][30] - rec["KNE_R"][30]
    assert angle(thigh @ R.T, shank @ R.T) == pytest.approx(angle(thigh, shank), abs=1e-6)
    front = rec["HIP_L"][30] - rec["KNE_L"][30]
    assert abs(elevation(front @ R.T) - elevation(front)) == pytest.approx(10, abs=1e-6)


# Theory


def softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()


def test_softmax_lemma():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        n = rng.integers(2, 60)
        s, d = rng.normal(0, 3, n), rng.normal(0, 2, n)
        change = np.abs(softmax(s) - softmax(s + d)).sum()
        assert change <= 2 * np.tanh((d.max() - d.min()) / 4) + 1e-12


def test_softmax_lemma_is_sharp():
    w = 3.0
    p = 1 / (1 + np.exp(w / 2))
    s = np.log([p, 1 - p])
    change = np.abs(softmax(s) - softmax(s + [w, 0])).sum()
    assert change == pytest.approx(2 * np.tanh(w / 4), abs=1e-12)


def test_constant_of_the_height_term():
    rng = np.random.default_rng(2)
    error = 0.05
    a, b = rng.uniform(0, np.pi, (2, 200000))
    a2 = np.clip(a + rng.uniform(-error, error, a.shape), 0, np.pi)
    b2 = np.clip(b + rng.uniform(-error, error, b.shape), 0, np.pi)
    before, after = (np.cos(a) - np.cos(b)) ** 2, (np.cos(a2) - np.cos(b2)) ** 2
    ratio = np.abs(before - after).max() / error
    assert 3.5 < ratio <= 4


# Network


@pytest.fixture
def poses():
    return torch.randn(3, 64, 17, 3, generator=torch.Generator().manual_seed(0)) * 0.3


def network(method):
    torch.manual_seed(0)
    return build(method, layers=2).float().eval()


@pytest.mark.parametrize("method,fully_invariant", [("ours", False), ("B5", True)])
def test_symmetry_group(method, fully_invariant, poses):
    model = network(method)
    zero = torch.zeros(3, dtype=torch.long)
    yaw = rodrigues(EZ, np.array(0.7))
    general = random_rotations(1, np.random.default_rng(3))[0]

    def change(R):
        R = torch.tensor(R, dtype=torch.float32)
        with torch.no_grad():
            a, b = model(poses, zero, zero), model(poses @ R.T, zero, zero)
        return float((a - b).abs().max())

    assert change(yaw) < 1e-4
    assert (change(general) < 1e-4) == fully_invariant


@pytest.mark.parametrize("method", ["ours", "B5"])
def test_fast_attention_equals_explicit_attention(method, poses):
    model = network(method)
    with torch.no_grad():
        features, d = model.features(average_pairs(poses))
        h = model.embed(model.input_norm(features.flatten(0, 1)).view_as(features))
        t = torch.linspace(0, 1, d.shape[1] // N_BONES).repeat_interleave(N_BONES)
        fast = model.blocks[0](h, (d, d[..., 2], t))
        explicit = model.blocks[0](h, model.distances(d), explicit=True)
    assert (fast - explicit).abs().max() < 1e-4


# Prediction intervals


def test_interval_quantiles():
    r = np.arange(1.0, 11)
    assert pooled(r, 0.2) == hierarchical(r, np.arange(10), 0.2) == 9.0
    assert np.isinf(hierarchical(np.arange(6.0), np.repeat([0, 1, 2], 2), 0.2))
    assert np.isfinite(hierarchical(np.arange(8.0), np.repeat([0, 1, 2, 3], 2), 0.2))


def test_coverage_for_a_new_group():
    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(9), 15)
    coverage = []
    for _ in range(3000):
        effect = rng.normal(0, 1, 10)
        calibration = np.abs(effect[:9, None] + 0.4 * rng.normal(size=(9, 15)))
        q = hierarchical(calibration.ravel(), groups, 0.1)
        coverage.append(np.mean(np.abs(effect[9] + 0.4 * rng.normal(size=15)) <= q))
    assert np.mean(coverage) > 0.9 - 3 * np.std(coverage) / np.sqrt(len(coverage))


# Constrained decoding with a character vocabulary


class Characters:
    all_special_ids = [0]

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(map(chr, ids))


@pytest.fixture
def vocabulary():
    v = Vocabulary(Characters(), 128, "cpu")
    v.free &= torch.tensor([chr(i) in " abc.%" for i in range(128)])
    return v


def generate(headers, vocabulary, generator, max_sentence=40, digit_bonus=3.0):
    """Greedy decoding of random scores, so that all permitted paths are visited."""
    machine = LineMachine(Characters(), headers, "End.", max_sentence)
    processor = ConstrainedDecoding([machine], vocabulary, 0, 1)
    bonus = torch.tensor([digit_bonus * chr(i).isdigit() for i in range(128)])
    ids = torch.ones(1, 1, dtype=torch.long)
    for _ in range(400):
        scores = processor(ids, torch.randn(1, 128, generator=generator) + bonus)
        assert scores.isfinite().any()
        token = int(scores.argmax())
        if token == 0:
            break
        ids = torch.cat([ids, torch.tensor([[token]])], 1)
    return Characters().decode(ids[0, 1:].tolist()).split("\n")


def test_only_detected_codes_are_written(vocabulary):
    generator = torch.Generator().manual_seed(5)
    headers = {"23a": "23a | 12 | ", "23b": "23b | 150 | ", "50a": "50a | 52 | "}
    for _ in range(100):
        *lines, closing = generate(headers, vocabulary, generator, max_sentence=20)
        assert closing == "End."
        codes = [s[:3] for s in lines]
        assert len(codes) == len(set(codes))
        assert all(s.startswith(headers[c]) for s, c in zip(lines, codes))


def test_sentences_contain_only_numbers_of_the_header(vocabulary):
    generator = torch.Generator().manual_seed(0)
    headers = {"26": "26 | knee 4.2% below; limit 0% | ", "50a": "50a | 52; 0 to 45 | "}
    permitted = {"26": {"4.2", "0"}, "50a": {"52", "0", "45"}}
    found = set()
    for _ in range(150):
        for line in generate(headers, vocabulary, generator)[:-1]:
            code = line.split(" ")[0]
            numbers = set(re.findall(r"\d+(?:\.\d+)?", line.rsplit(" | ", 1)[1]))
            assert numbers <= permitted[code], line
            found |= numbers
    assert {"4.2", "0", "52", "45"} <= found


# Scoring of explanations


def finding(code, value):
    return {"code": code, "value": value, "time": 0.6, "half_width": 14.0}


WRONG = [
    ("50b", 155, "en", "50b | rear knee is too straight | it should be flexed more"),
    ("50b", 155, "zh", "50b | 后腿膝关节弯曲不足 | 需蹬直后腿"),
    ("50b", 155, "zh", "50b | 实测155°；膝关节过伸，应避免过度弯曲"),
    ("23a", -8, "en", "23a | the raised leg is above the horizontal level, violating the rule"),
    ("50a", 55, "zh", "50a | 前腿大腿低于水平线，应抬高至水平线以上45度"),
]
RIGHT = [
    ("23a", -8, "en", "23a | the leg is too low. It should be at or above horizontal"),
    (
        "23a",
        -8,
        "en",
        "23a | too low, violates the requirement of being at or above horizontal level",
    ),
    ("26", -4, "zh", "26 | 提膝未过腰，应继续提升直至膝部高于腰部"),
    ("50a", 55, "zh", "50a | 前腿大腿抬高，超出允许范围，应保持在水平至水平以上45度"),
    ("50b", 155, "zh", "50b | 后腿明显弯曲，避免过度弯曲或过伸"),
]


@pytest.mark.parametrize("code,value,lang,line", WRONG)
def test_wrong_direction_is_found(code, value, lang, line):
    assert wrong_direction(line, finding(code, value), lang)


@pytest.mark.parametrize("code,value,lang,line", RIGHT)
def test_right_direction_is_accepted(code, value, lang, line):
    assert not wrong_direction(line, finding(code, value), lang)


def test_number_extraction():
    assert [chinese_value(s) for s in ("十", "四十五", "一百六十五")] == [10, 45, 165]
    assert stated_numbers("50a | 55° | 处于水平以上四十五度范围内", "50a") == [55, 45]
    assert stated_numbers("50b | below forty-five degrees", "50b") == [45]
    assert 45 in supported_numbers(finding("50a", 55))
    assert 45 not in supported_numbers(finding("50b", 155))
