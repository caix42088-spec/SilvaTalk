"""Write editable spoken Mandarin projects at a fixed 120 BPM."""

import json
import re
import uuid
from pathlib import Path

import numpy as np
import orjson
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from .delivery import shape
from .features import N
from .mandarin import ease_falling_reading, override

B = 1411200  # blicks per ms at 120 BPM
FRACTIONS = (np.arange(N) + 0.5) / N


def uid():
    return str(uuid.uuid4())


def new_project(voice_project, unassigned):
    doc = json.loads(Path(__file__).with_name("blank.json").read_text(encoding="utf8"))
    doc["uuid"] = uid()
    tr = doc["tracks"][0]
    gr = doc["library"][0]
    gr.update(uuid=uid(), name="SilvaTalk 03")
    tr["mainGroup"]["uuid"] = uid()
    tr["mainRef"].update(uuid=uid(), groupID=tr["mainGroup"]["uuid"])
    ref = tr["groups"][0]
    ref.update(uuid=uid(), groupID=gr["uuid"])
    db = tr["mainRef"]["database"]
    if unassigned and voice_project:
        raise ValueError("只能选择一种歌手配置")
    if unassigned:
        tr["mainRef"]["database"] = ref["database"].copy()
    elif voice_project:
        source = json.loads(Path(voice_project).read_text(encoding="utf-8-sig").strip("\0 \r\n\t"))
        try:
            source_db = source["tracks"][0]["mainRef"]["database"]
            if not source_db["name"]:
                raise KeyError
            for k in db:
                if not isinstance(source_db.get(k, ""), str):
                    raise TypeError
                db[k] = source_db.get(k, "")
        except (IndexError, KeyError, TypeError):
            raise ValueError("请用第一轨已选好中文声库的 SV2 项目作为歌手配置") from None
    return doc, gr, ref


def curve(durations, values, position, index):
    starts = np.cumsum(durations) - durations
    xx = (starts[:, None] + durations[:, None] * FRACTIONS).ravel()
    yy = values.ravel()
    span = int(durations.sum())
    ts = np.arange(0, span + 1, 5, dtype=np.int64)
    interp = PchipInterpolator(np.r_[0, xx, span], np.r_[yy[0], yy, yy[-1]])
    pitches = gaussian_filter1d(interp(ts), 2.5, mode="nearest")
    # Keep tick positions as integers, including long projects.
    points = [None] * (2 * len(ts))
    points[::2] = (ts * B).tolist()
    points[1::2] = np.round(pitches - 60, 6).tolist()
    return dict(pos=position * B, pitch=60.0, id=str(index), type="curve", points=points)


def generate(
    engine,
    text,
    out,
    *,
    rate=0.90,
    gain=1.08,
    pause=330,
    gender=-0.08,
    learned_pause=False,
    style=True,
    voice_project=None,
    unassigned=False,
    details=False,
):
    if not (
        0.65 <= rate <= 1.5 and 0.5 <= gain <= 1.7 and 110 <= pause <= 750 and -0.5 <= gender <= 0.5
    ):
        raise ValueError("需要语速 0.65–1.5，音高幅度 0.5–1.7，逗号 110–750 毫秒，性别参数 −0.5–0.5")
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"为保护现有文件，请换一个输出目录，已存在 {out}")
    doc, gr, ref = new_project(voice_project, unassigned)
    t = 260
    levels = []
    log = []
    for r, f, d, prob, g in engine.predict(text):
        if style:
            f, d, energy = shape(r, f, d)
            f = ease_falling_reading(r, f)
        durations = (
            5 * np.rint(np.clip(d.astype(float) / rate, 65, 360 if rate >= 1 else 450) / 5)
        ).astype(np.int64)
        if style:
            durations[-1] = min(durations[-1], round(255 / min(rate, 1.0) / 5) * 5)
        values = np.clip(61 + (f - 61) * gain, 45, 79)
        pitches = np.rint(np.median(values, axis=1)).astype(int).tolist()
        i = 0
        for phrase, punct in re.findall(r"([^，。？！]+)([，。？！])", r["text"]):
            start = t
            notes = []
            j = i + len(phrase)
            gr["pitchControls"].append(
                curve(durations[i:j], values[i:j], t, len(gr["pitchControls"]) + 1)
            )
            for c in phrase:
                dur = int(durations[i])
                py = r["chars"][i][1]
                if style:
                    vol = float(energy[i])
                    levels.extend([(t + dur // 4) * B, vol, (t + dur * 3 // 4) * B, vol])
                phones = "n e/" if style and c == "呢" and i == len(d) - 1 else override(c, py)
                gr["notes"].append(
                    dict(
                        uuid=uid(),
                        musicalType="singing",
                        onset=t * B,
                        duration=dur * B,
                        lyrics=c,
                        phonemes=phones,
                        accent="",
                        pitch=pitches[i],
                        detune=0,
                        attributes=dict(evenSyllableDuration=True, muted=False, dF0VbrMod=0),
                    )
                )
                if details:
                    notes.append(
                        dict(
                            char=c,
                            pinyin=py,
                            start_ms=t,
                            duration_ms=dur,
                            pitch=pitches[i],
                            model_duration_ms=float(d[i]),
                            anchors=f[i].tolist(),
                            break_probability=float(prob[i]),
                        )
                    )
                t += dur
                i += 1
            gap = 480
            if punct == "，":
                gap = int(round(np.clip(g[i - 1], 110, 650) / 5) * 5) if learned_pause else int(pause)
                if style and not learned_pause and phrase in ("哼", "哎", "哎呀", "欸"):
                    gap = max(120, round(pause * 0.69 / 5) * 5)
            if details:
                log.append(
                    dict(
                        text=phrase + punct,
                        start_ms=start,
                        end_ms=t,
                        notes=notes,
                        next_gap_ms=gap,
                        model_gap_ms=float(g[i - 1]),
                    )
                )
            t += gap
    stop = (t - 180) * B
    ref["blickAbsoluteEnd"] = doc["loopEnd"] = stop
    params = gr["parameters"]
    if gender:
        params["gender"]["points"] = [0, gender, stop, gender]
    if levels:
        params["loudness"]["points"] = levels
    params["vibratoEnv"]["points"] = [0, 0, stop, 0]
    doc["renderConfig"].update(destination=str(out), filename="SilvaTalk")
    project = orjson.dumps(doc)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "SilvaTalk.svp"
    path.write_bytes(project)
    if details:
        (out / "prediction.json").write_bytes(orjson.dumps(log, option=orjson.OPT_INDENT_2))
    return path
