# -*- coding: utf-8 -*-
"""理論・規格名 → モジュールの索引(docs/THEORY_INDEX.md)を生成する。

なぜあるか
----------
本パッケージのモジュールは「実務の問い」単位で切られているため、
理論名・規格名(ISO 7730、ε-NTU、Wells-Riley …)で探す利用者には
どこに何があるか分かりにくい(docs/REBUILD_PROMPTS.md E 章の欠点4)。
その補償として、ソースコード(docstring・コメント)に現れる理論・規格名を
機械的に走査し、索引を自動生成する。

使い方
------
    .\\.venv\\Scripts\\python.exe scripts\\build_theory_index.py

ソースに理論・規格名を書けば(規約: 判定閾値には出典を書く)、
再生成するだけで索引に載る。用語の追加はこのファイルの TERMS を編集する。
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "hvactools"
OUT = ROOT / "docs" / "THEORY_INDEX.md"

# 索引に載せる理論・規格名。(表示名, 検索パターン, ひとこと説明)
# パターンは大文字小文字を区別しない正規表現。表記ゆれはここで吸収する。
TERMS: list[tuple[str, str, str]] = [
    ("ISO 7730(PMV/PPD・局所不快)", r"ISO\s*7730", "温熱快適性の国際規格"),
    ("ASHRAE 55(温熱環境)", r"ASHRAE\s*55", "快適域・80%受容の根拠"),
    ("ASHRAE 62.1(換気・湿度)", r"ASHRAE\s*62", "必要換気量・湿度上限の根拠"),
    ("JIS C 9612(APF)", r"JIS\s*C\s*9612", "ルームエアコンの通年効率"),
    ("建築物衛生法(CO2 1000ppm 等)", r"建築物衛生法", "室内環境基準の法的根拠"),
    ("PMV / PPD", r"\bPMV\b|\bPPD\b", "予測平均温冷感申告・予測不満足者率"),
    ("WBGT(暑さ指数)", r"WBGT", "熱中症リスク指標"),
    ("ε-NTU 法", r"ε-NTU|イプシロンNTU|effectiveness-NTU", "熱交換器の性能計算"),
    ("LMTD", r"LMTD|対数平均温度差", "熱交換器の対数平均温度差"),
    ("Wells-Riley モデル", r"Wells[-‐]Riley", "空気感染リスクの確率モデル"),
    ("カルノーサイクル / カルノーCOP", r"カルノー", "冷凍サイクルの理論上限"),
    ("モリエル線図(p-h 線図)", r"モリエル|p-h\s*線図", "冷凍サイクルの状態表示"),
    ("湿り空気線図", r"湿り空気線図", "空調プロセスの状態表示"),
    ("装置露点 ADP / バイパスファクタ", r"装置露点|バイパスファクタ|\bADP\b", "冷却コイルのモデル"),
    ("SHF(顕熱比)", r"\bSHF\b|顕熱比", "顕熱/全熱の比率"),
    ("Gouy-Stodola の定理", r"Gouy[-‐]Stodola", "エクセルギー破壊とエントロピー生成"),
    ("TEWI / GWP", r"\bTEWI\b|\bGWP\b", "冷媒の温暖化影響評価"),
    ("bin 法(気象データ度数法)", r"bin\s*法|ビン法", "年間エネルギーの簡易推計"),
    ("デグリーデー(度日法)", r"デグリーデー|度日", "暖冷房負荷の気象指標"),
    ("FOPDT / IMC-PID", r"FOPDT|IMC[-‐]PID", "プロセス同定と PID 整定"),
    ("CUSUM 管理図", r"CUSUM", "ドリフト検出"),
    ("MAD(中央絶対偏差)", r"\bMAD\b|中央絶対偏差", "ロバストな外れ値検出"),
    ("Morris 法 / Sobol 指標", r"Morris|Sobol", "グローバル感度分析"),
    ("CVaR(条件付きバリューアットリスク)", r"CVaR", "最悪ケースのロバスト評価"),
    ("モデル予測制御(MPC)", r"\bMPC\b|モデル予測制御", "先読み最適制御"),
    ("データ・リコンシリエーション", r"リコンシリエーション", "計測値の整合化と粗大誤差検定"),
    ("GUM(測定不確かさ)", r"\bGUM\b|不確かさの伝播", "不確かさ評価の国際文書"),
    ("IPMVP / M&V", r"IPMVP|M&V|エネルギーベースライン", "省エネ効果の検証"),
    ("NC 曲線(騒音評価)", r"\bNC\b曲線|NC値|Beranek", "室内騒音の評価曲線"),
    ("IPLV / 部分負荷特性", r"IPLV|部分負荷", "熱源の実運用効率"),
    ("CoolProp", r"CoolProp", "冷媒物性ライブラリ(委譲先)"),
    ("PsychroLib", r"PsychroLib|psychrolib", "湿り空気物性ライブラリ(委譲先)"),
]


def scan() -> dict[str, list[str]]:
    """パッケージ全体を走査し {表示名: [モジュール名, ...]} を返す。"""
    hits: dict[str, set[str]] = {name: set() for name, _, _ in TERMS}
    for path in sorted(PACKAGE.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        # パッケージ内の相対モジュール名(zonesim/core.py → zonesim.core)
        mod = ".".join(path.relative_to(PACKAGE).with_suffix("").parts)
        if mod.endswith("__init__"):
            mod = mod[: -len(".__init__")] or "hvactools"
        if mod == "hvactools":
            continue  # トップレベル __init__ は目次であり実装ではないため索引に載せない
        for name, pattern, _ in TERMS:
            if re.search(pattern, text, flags=re.IGNORECASE):
                hits[name].add(mod)
    return {k: sorted(v) for k, v in hits.items()}


def build_markdown(hits: dict[str, list[str]]) -> str:
    desc = {name: d for name, _, d in TERMS}
    lines = [
        "# 理論・規格名 → モジュール索引",
        "",
        "「理論名では探せない」問題(docs/REBUILD_PROMPTS.md E 章)への補償として、",
        "ソースコードから機械生成した索引です。**手で編集しないでください**",
        "(再生成: `.\\.venv\\Scripts\\python.exe scripts\\build_theory_index.py`)。",
        "",
        "| 理論・規格 | 説明 | モジュール |",
        "|---|---|---|",
    ]
    for name, mods in hits.items():
        if not mods:
            continue
        mod_links = ", ".join(f"`{m}`" for m in mods)
        lines.append(f"| {name} | {desc[name]} | {mod_links} |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    hits = scan()
    OUT.write_text(build_markdown(hits), encoding="utf-8")
    n_terms = sum(1 for v in hits.values() if v)
    print(f"{OUT} を生成しました({n_terms} 用語)")
