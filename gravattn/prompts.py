"""English and Chinese prompts for explaining detected deviations."""

from gravattn.rules import FOOT_LIMIT, KNEE_LIMIT

TECHNIQUE_NAME = {
    "en": {
        "G08": "Parting the Wild Horse's Mane",
        "G09": "Golden Rooster Stands on One Leg",
        "G10": "Fair Lady Works at Shuttles",
        "G11": "Heel Kick",
        "G12": "Brush Knee and Twist Step",
        "G13": "Grasp the Sparrow's Tail",
    },
    "zh": {
        "G08": "野马分鬃",
        "G09": "金鸡独立",
        "G10": "左右穿梭",
        "G11": "蹬脚",
        "G12": "搂膝拗步",
        "G13": "揽雀尾",
    },
}

SEGMENT_NAME = {
    "en": {
        "23a": "raised leg",
        "23b": "knee of the raised leg",
        "26": "raised knee",
        "50a": "front thigh",
        "50b": "rear knee",
        "50c": "rear foot",
    },
    "zh": {
        "23a": "上举腿",
        "23b": "上举腿膝关节",
        "26": "提膝腿",
        "50a": "前腿大腿",
        "50b": "后腿膝关节",
        "50c": "后脚",
    },
}

SYSTEM = {
    "en": """You are a Taijiquan coach. Deduction codes of the competition rules:
23a: the raised leg is below horizontal level
23b: the raised leg is bent
26: the raised knee is not above waist level
50a: bow stance, the thigh of the front leg is not between horizontal and 45 degrees above horizontal
50b: bow stance, the rear leg is obviously bent
50c: bow stance, part of the sole of the rear foot is off the floor
51: horse stance, the thighs are not between horizontal and 45 degrees above horizontal
52: empty stance, the heel of the front foot touches the floor
53: crouching stance, the extended leg is not completely straight
59: stepping, the centre of gravity moves up and down

Write one line per deviation in this format:
code | measured value and limit | one-sentence explanation of what is wrong and how to correct it, without numbers
Use only codes from the list. Do not add a heading or a summary. If there is no deviation, write exactly: No deviation.""",
    "zh": """你是太极拳教练。竞赛规则中的扣分编码如下：
23a：上举腿低于水平
23b：上举腿未伸直
26：提膝未过腰
50a：弓步前腿大腿不在水平至水平以上45度的范围内
50b：弓步后腿明显弯曲
50c：弓步后脚掌局部离地
51：马步大腿不在水平至水平以上45度的范围内
52：虚步前脚脚跟着地
53：仆步平铺腿未伸直
59：移动时重心起伏

每个偏差写一行，格式为：
编码 | 实测值与界限 | 用一句话说明错在哪里、怎样改正，这句话里不要出现数字
只能使用上面列出的编码。不要写标题和总结。如果没有偏差，只写：无偏差。""",
}

NO_DEVIATION = {"en": "No deviation.", "zh": "无偏差。"}
END_OF_LIST = {"en": "End.", "zh": "完。"}


def measurement(code, value, lang):
    """Measured value and limit of one deviation as two phrases."""
    if lang == "en":
        if code == "26":
            side = "below" if value < 0 else "above"
            text = f"measured: knee {abs(value):.1f}% of body height {side} waist level"
            return text, "limit 0%"
        if code == "50c":
            text = f"measured: foot raised by {value:.0f} mm, above the limit"
            return text, f"limit {FOOT_LIMIT:.0f} mm"
        if code == "50a":
            side = "above" if value > 0 else "below"
            return f"measured {value:.0f}°, {side} the allowed range", "allowed 0° to 45°"
        limit = 0 if code == "23a" else KNEE_LIMIT
        return f"measured {value:.0f}°, below the limit", f"limit {limit:.0f}°"
    if code == "26":
        side = "低于" if value < 0 else "高于"
        return f"实测膝部{side}腰部，相差身高的{abs(value):.1f}%", "界限0%"
    if code == "50c":
        return f"实测脚掌离地{value:.0f}毫米，高于界限", f"界限{FOOT_LIMIT:.0f}毫米"
    if code == "50a":
        side = "高于" if value > 0 else "低于"
        return f"实测{value:.0f}°，{side}允许范围", "允许0°至45°"
    limit = 0 if code == "23a" else KNEE_LIMIT
    return f"实测{value:.0f}°，低于界限", f"界限{limit:.0f}°"


def line_header(d, lang):
    """Header that constrained decoding copies for a detected deviation."""
    separator = "; " if lang == "en" else "；"
    return f"{d['code']} | {separator.join(measurement(d['code'], d['value'], lang))} | "


def evidence_line(d, lang):
    text, limit = measurement(d["code"], d["value"], lang)
    segment, when = SEGMENT_NAME[lang][d["code"]], f"{100 * d['time']:.0f}%"
    half_width = d["half_width"]
    if lang == "en":
        interval = f", 80% interval ±{half_width:.0f}" if half_width else ""
        return (
            f"- code {d['code']}; {segment}; {text}; {limit}{interval}; "
            f"at {when} of the movement; probability {d['prob']:.2f}"
        )
    interval = f"，80%区间±{half_width:.0f}" if half_width else ""
    return (
        f"- 编码{d['code']}；{segment}；{text}；{limit}{interval}；"
        f"动作进行到{when}处；概率{d['prob']:.2f}"
    )


def user_prompt(clip, lang, condition):
    """User message for the conditions name, evidence and constrained."""
    name = TECHNIQUE_NAME[lang][clip["technique"]]
    lines = [evidence_line(d, lang) for d in clip["detected"]]
    if lang == "en":
        text = f"Technique: {name}."
        if condition == "name":
            return text + " Explain the deviations in this performance."
        table = "\n".join(lines) or "none"
        return (
            f"{text} Deviations detected by the measurement model:\n{table}"
            "\nExplain exactly these deviations."
        )
    text = f"动作：{name}。"
    if condition == "name":
        return text + "请说明这次演练中的偏差。"
    table = "\n".join(lines) or "无"
    return f"{text}测量模型检出的偏差：\n{table}\n请只说明这些偏差。"
