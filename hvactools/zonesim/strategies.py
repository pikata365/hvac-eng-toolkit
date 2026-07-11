"""内蔵の制御戦略(strat_*)・戦略ライブラリ :func:`library`・戦略カタログ。

state 辞書と機器リストを受けて各室内機の設定 dict を返す関数群(状態は
state 辞書に閉じる)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..moist_air import MoistAirState
from .core import DesiccantUnit, RadiantUnit

# ---------------------------------------------------------------------------
# 内蔵の制御戦略ライブラリ
# ---------------------------------------------------------------------------
def _proportional(units, t_room, t_set, adp_hi=14.0, adp_lo=8.0, gain=2.0,
                  airflow_ratio=1.0, extra=None):
    """室温偏差に応じて全機を同一 ADP で比例制御する共通ヘルパー。"""
    err = t_room - t_set
    if err <= 0:
        s = {u.name: {"off": True} for u in units}
    else:
        t_adp = float(np.clip(adp_hi - err * gain, adp_lo, adp_hi))
        s = {u.name: {"t_adp": t_adp, "airflow_ratio": airflow_ratio} for u in units}
    if extra:
        s.update(extra)
    return s


def strat_uniform_26(state, units):
    """【基準】全機を同一 ADP で室温26°C狙いの比例制御(標準的な運用)。"""
    return _proportional(units, state["t_room"], 26.0)


def strat_setpoint_28(state, units):
    """【緩和設定】室温28°C狙い(クールビズ)。省エネだが蒸し暑さ・PMV悪化に注意。"""
    return _proportional(units, state["t_room"], 28.0, adp_hi=15.0, adp_lo=9.0)


def strat_28_airflow(state, units):
    """【28℃+気流】28°C設定に気流(0.4 m/s の送風・ファン)を足して快適性を補う。

    校正で分かった要点: 高温での快適性回復は除湿より気流が効く。設定温度を
    上げて省エネしつつ、送風で PMV を下げる狙い。
    """
    s = _proportional(units, state["t_room"], 28.0, adp_hi=15.0, adp_lo=9.0)
    s["_air_velocity"] = 0.4
    return s


def strat_role_split(state, units):
    """【役割分担】A=除湿担当(低ADP), B=顕熱担当(高ADP)。ユーザー仮説の実装。

    1台を低 ADP で除湿に専念させ、もう1台は高 ADP で顕熱を高 COP 処理する。
    室温は B が28°C狙いで保持し、A が湿度を抑える。
    """
    out = {}
    names = [u.name for u in units]
    a, b = names[0], names[-1]
    # A: 湿度が高いほど深い除湿(ADP を下げる)。B が顕熱を持つので A は湿度専任。
    if state["rh_room"] > 50:
        out[a] = {"t_adp": float(np.clip(12 - (state["rh_room"] - 50) * 0.3, 7, 12))}
    else:
        out[a] = {"off": True}
    # B: 室温28°C狙いで顕熱処理(高めの ADP=高 COP を狙うが、保持のため必要なら下げる)
    err = state["t_room"] - 28.0
    if err > 0:
        out[b] = {"t_adp": float(np.clip(15 - err * 3.0, 10, 15))}
    else:
        out[b] = {"off": True}
    return out


def strat_role_split_airflow(state, units):
    """【役割分担+気流】役割分担に気流0.4 m/sを併用(除湿と気流の合わせ技)。"""
    out = strat_role_split(state, units)
    out["_air_velocity"] = 0.4
    return out


def strat_pmv_neutral(state, units):
    """【PMV基準】室温ではなく PMV≈0 を目標に、湿度も含めて能力を決める。

    暑ければ能力投入、湿度が高いほど A を深く除湿。快適性を直接狙う。
    """
    if state["pmv"] <= 0.3:
        return {u.name: {"off": True} for u in units}
    out = {}
    names = [u.name for u in units]
    a, b = names[0], names[-1]
    depth = state["pmv"]
    out[a] = {"t_adp": float(np.clip(13 - depth * 3 - max(0, state["rh_room"] - 55) * 0.2, 7, 14))}
    out[b] = {"t_adp": float(np.clip(15 - depth * 2, 11, 16))}
    return out


def strat_load_shift(state, units):
    """【ロードシフト】安価な時間帯(または午前)に予冷し、高価な時間帯は抑える。

    料金 state["price"] が中央値以下(または午前)なら深めに冷やして躯体に
    蓄冷、料金が高い(昼ピーク)なら能力を絞って蓄冷を使う。時間帯別料金や
    デマンド削減の検討に。
    """
    p, t = state["price"], state["t_room"]
    if p >= 35.0:            # 昼ピーク: なるべく止めて蓄冷を使う(coast)
        return {u.name: ({"t_adp": 10.0} if t > 28.0 else {"off": True}) for u in units}
    if p <= 18.0:            # 安価帯: 深く予冷して躯体に蓄冷
        if t <= 23.0:
            return {u.name: {"off": True} for u in units}
        return {u.name: {"t_adp": 8.0} for u in units}
    # 通常帯: 素直に26℃維持
    if t <= 26.0:
        return {u.name: {"off": True} for u in units}
    return {u.name: {"t_adp": float(np.clip(14 - (t - 26) * 2, 9, 14))} for u in units}


def strat_economizer(state, units):
    """【外気冷房】外気の方が室内より低エンタルピーなら、機械冷房より先に外気導入。

    中間期に冷房負荷があるとき、外気エンタルピーが室内より低ければ換気を増やして
    (`_ventilation_ratio`)フリークーリング。足りない分だけ機械冷房で補う。
    """
    err = state["t_room"] - 26.0
    if err <= 0:
        return {u.name: {"off": True} for u in units}
    out = {}
    # 外気が室内より涼しく乾いていれば外気導入を優先
    if state["h_out"] < state["h_room"] - 1.0 and state["t_out"] < state["t_room"] - 1.0:
        out["_ventilation_ratio"] = float(np.clip(1.0 + err, 1.0, 4.0))
        # 外気だけで足りない大きな偏差のみ機械冷房を薄く併用
        if err > 2.0:
            out.update({u.name: {"t_adp": 13.0} for u in units})
        else:
            out.update({u.name: {"off": True} for u in units})
    else:
        out.update({u.name: {"t_adp": float(np.clip(14 - err * 2, 8, 14))} for u in units})
    return out


def strat_winter_heat(state, units):
    """【冬期暖房+加湿】室温22℃を維持し、乾燥(RH<40%)なら加湿する。

    暖房はヒートポンプ(外気が低いほど COP 低下)。過乾燥対策の加湿を併用。
    """
    out = {}
    deficit = 22.0 - state["t_room"]
    for j, u in enumerate(units):
        s = {}
        if deficit > 0:
            s["heat_kw"] = float(np.clip(deficit * 3.0, 0.5, u.rated_capacity_kw))
        # 加湿は1台目に寄せる(RH40%を下回る分を補う)
        if j == 0 and state["rh_room"] < 40.0:
            s["humidify_kg_h"] = float(np.clip((40.0 - state["rh_room"]) * 0.3, 0.0, 5.0))
        out[u.name] = s if s else {"off": True}
    return out


def strat_auto_changeover(state, units):
    """【自動切替】室温で暖房/冷房を自動で切り替える(22℃未満で暖房・26℃超で冷房)。

    中間期のスイングデー(朝は暖房・午後は冷房)や、暖房/冷房の切替を1本の戦略で
    扱う。不感帯(22〜26℃)では停止。
    """
    t = state["t_room"]
    if t < 22.0:
        deficit = 22.0 - t
        return {u.name: {"heat_kw": float(np.clip(deficit * 3.0, 0.5, u.rated_capacity_kw))}
                for u in units}
    if t > 26.0:
        return {u.name: {"t_adp": float(np.clip(14 - (t - 26) * 2, 9, 14))} for u in units}
    return {u.name: {"off": True} for u in units}


def strat_year_round(state, units):
    """【通年快適】狭い不感帯(23〜25.5℃)で冷暖房し、夏の高温側は気流も併用。

    冷暖自動切替(`strat_auto_changeover`)は不感帯が広く中間期に室温が端で
    漂って快適が落ちる。これはより狭い帯で年間の快適を保つ通年運転向けの戦略。
    """
    t = state["t_room"]
    if t < 23.0:
        deficit = 23.0 - t
        return {u.name: {"heat_kw": float(np.clip(deficit * 3.0, 0.5, u.rated_capacity_kw))}
                for u in units}
    if t > 25.5:
        out = {u.name: {"t_adp": float(np.clip(15 - (t - 25.5) * 2, 9, 15))} for u in units}
        out["_air_velocity"] = 0.3
        return out
    return {u.name: {"off": True} for u in units}


def strat_museum_rh_band(state, units):
    """【湿度厳格】温度22℃・相対湿度50%(±5%)を保つ(美術館・書庫)。

    RHが高ければ冷却除湿、低ければ加湿。温度は暖房/冷房で22℃に寄せる。
    評価は SimResult.rh_band_fraction(45, 55) で見る。
    """
    out = {}
    t = state["t_room"]
    rh = state["rh_room"]
    names = [u.name for u in units]
    a, b = names[0], names[-1]
    # A: 湿度制御(高け除湿・低け加湿)。中心50%へ寄せるため早め・強めに動く
    if rh > 50:
        out[a] = {"t_adp": float(np.clip(11 - (rh - 50) * 0.9, 6, 11))}
    elif rh < 48:
        out[a] = {"humidify_kg_h": float(np.clip((48 - rh) * 0.3, 0.2, 4.0))}
    else:
        out[a] = {"off": True}
    # B: 温度制御(22℃狙い。暑け冷房・寒け暖房)
    if t > 22.5:
        out[b] = {"t_adp": float(np.clip(15 - (t - 22.5) * 2, 10, 15))}
    elif t < 21.5:
        out[b] = {"heat_kw": float(np.clip((21.5 - t) * 3, 0.5, units[-1].rated_capacity_kw))}
    else:
        out[b] = {"off": True}
    return out


def strat_dcv(state, units):
    """【需要制御換気】在室時間帯(9-18時)は基準換気、無人帯は換気を絞る。

    無人時に外気導入を減らして外気負荷を削る。室温は28℃緩和+比例で保持。
    在室帯は時刻(hour_of_day)で判定する(経過時間 hour ではなく実時刻)。
    """
    hour = state.get("hour_of_day", state["hour"] % 24)
    occupied = 9.0 <= hour < 18.0
    out = {"_ventilation_ratio": 1.0 if occupied else 0.4}
    err = state["t_room"] - 28.0
    if err > 0:
        out.update({u.name: {"t_adp": float(np.clip(15 - err * 2, 9, 15))} for u in units})
    else:
        out.update({u.name: {"off": True} for u in units})
    return out


def strat_demand_limit(state, units):
    """【デマンドレスポンス】電力上限(state["power_cap"])を守るため負荷を抑制する。

    料金でなく「総電力を上限以下に抑える」ハード制約の制御。上限が低い(DR発動中)
    ときは能力を絞って蓄冷を使い、室温上昇を許容する(ピークカット)。

    DR発動の判定はマジックナンバーではなく power_cap の実値を使う: 上限が全力冷房の
    概算電力(定格能力÷概算COP)を下回る、または直近の総電力が上限に達している
    (=上限が実際に運転を縛っている)なら発動中とみなす。
    """
    cap = state.get("power_cap")
    if cap is not None:
        recent = state.get("power_total_prev", 0.0)
        full_power = sum(u.rated_capacity_kw for u in units) / 3.0   # 全力冷房の概算電力 [kW]
        if cap < full_power or recent >= cap - 1e-9:      # DR発動中: 大幅にシェッド
            if state["t_room"] > 30.0:                    # 我慢の限界だけ薄く運転
                return {u.name: {"t_adp": 14.0, "airflow_ratio": 0.4} for u in units}
            return {u.name: {"off": True} for u in units}
    # 平常時は26℃比例
    err = state["t_room"] - 26.0
    if err <= 0:
        return {u.name: {"off": True} for u in units}
    return {u.name: {"t_adp": float(np.clip(14 - err * 2, 8, 14))} for u in units}


def strat_predictive(state, units):
    """【予測制御(MPC-lite)】先読み(約1時間先の日射・料金)を見て予め動く。

    反応型と違い、日射スパイクや高料金が「来る」と分かったら安いうちに予冷して
    躯体に蓄冷する。state["solar_next"], state["price_next"] を使う。
    """
    spike_coming = state["solar_next"] > 3.0        # 1時間後に日射スパイク [kW]
    expensive_coming = state["price_next"] >= 35.0
    if spike_coming or expensive_coming:
        # 先回りして深めに予冷(24℃を下限に)
        if state["t_room"] > 24.0:
            return {u.name: {"t_adp": 9.0} for u in units}
        return {u.name: {"off": True} for u in units}
    # 平常時は26℃維持
    err = state["t_room"] - 26.0
    if err <= 0:
        return {u.name: {"off": True} for u in units}
    return {u.name: {"t_adp": float(np.clip(14 - err * 2, 9, 14))} for u in units}


def strat_adaptive_comfort(state, units):
    """【適応快適(EN 15251)】設定温度を外気に追従させる(暑い日は高めを許容)。

    快適温度 ≈ 0.33·外気 + 18.8(23.5〜28℃に制限)。外が暑いほど設定を上げて
    省エネしつつ、体感の適応で快適を保つという考え方。
    """
    t_set = float(np.clip(0.33 * state["t_out"] + 18.8, 23.5, 28.0))
    err = state["t_room"] - t_set
    if err <= 0:
        return {u.name: {"off": True} for u in units}
    out = {u.name: {"t_adp": float(np.clip(15 - err * 2, 9, 15))} for u in units}
    # 高め設定のときは気流を併用(高温側の快適回復)
    if t_set >= 27.0:
        out["_air_velocity"] = 0.4
    return out


def strat_night_purge(state, units):
    """【ナイトパージ】夜間に外気で躯体を予冷し、翌日ピークを削る。

    夜間(22-7時)に外気が室内より涼しければ換気を増やして躯体を冷やす(外気冷房)。
    日中は素直に26℃を機械冷房で維持する。外気冷房×蓄熱の合わせ技。
    夜間帯は時刻(hour_of_day)で判定する(経過時間 hour ではなく実時刻)。
    """
    hour = state.get("hour_of_day", state["hour"] % 24)
    night = hour >= 22 or hour < 7
    if night and state["t_out"] < state["t_room"] - 0.5:
        return {"_ventilation_ratio": 4.0,
                **{u.name: {"off": True} for u in units}}
    err = state["t_room"] - 26.0
    if err <= 0:
        return {u.name: {"off": True} for u in units}
    return {u.name: {"t_adp": float(np.clip(14 - err * 2, 9, 14))} for u in units}


def strat_cold_storage(state, units):
    """【低温維持】冷蔵倉庫を約4℃に保つ(低い装置露点で深冷却)。

    通常の26℃狙いと違い、低温を維持する。ユニットは低い ADP を許容する必要が
    あり(min_adp を下げて構成)、低蒸発温度で COP は低くなる。
    """
    t_set = 4.0
    err = state["t_room"] - t_set
    if err <= 0:
        return {u.name: {"off": True} for u in units}
    return {u.name: {"t_adp": float(np.clip(t_set - 2 - err * 1.5, -8.0, t_set - 0.5))}
            for u in units}


def strat_pool_dehumid(state, units):
    """【プール除湿】室温を約30℃に保ちつつ、湿度が高ければ除湿する。

    温浴・プールは「暖かく・でも蒸れさせない」用途。A が冷却除湿、B が加熱で
    30℃を維持する(除湿で下がった温度を暖房で戻す=除湿+再熱の考え方)。
    """
    out = {}
    t, rh = state["t_room"], state["rh_room"]
    names = [u.name for u in units]
    a, b = names[0], names[-1]
    if rh > 57:
        out[a] = {"t_adp": float(np.clip(13 - (rh - 57) * 0.6, 7, 13))}
    else:
        out[a] = {"off": True}
    if t < 29.5:
        out[b] = {"heat_kw": float(np.clip((29.5 - t) * 3, 0.5, units[-1].rated_capacity_kw))}
    elif t > 31.0:
        out[b] = {"t_adp": float(np.clip(16 - (t - 31) * 2, 12, 16))}
    else:
        out[b] = {"off": True}
    return out


def library() -> dict:
    """内蔵の制御戦略の辞書 {名前: 関数} を返す(比較検討用)。"""
    return {
        "基準:全機一律26℃": strat_uniform_26,
        "緩和:28℃設定": strat_setpoint_28,
        "28℃+気流0.4": strat_28_airflow,
        "役割分担:A除湿/B顕熱": strat_role_split,
        "役割分担+気流0.4": strat_role_split_airflow,
        "PMV基準制御": strat_pmv_neutral,
    }


# ---------------------------------------------------------------------------
# 拡張D: 実機リアリズムのデモ(発停・短サイクル)
# ===========================================================================
# 戦略が t_target を返すと _apply_unit_realistic が働く(上の simulate 内で
# 分岐)。ここは「過大能力ほど短サイクルし、平均COPが落ちる」を見せるための
# 戦略・シナリオ・容量掃引ヘルパー。ADP直接指定の既存挙動は不変(後方互換)。
# ---------------------------------------------------------------------------
def strat_target_26(state, units):
    """全機を目標室温26℃で運転(target モード=実機アクチュエータ層を通す)。"""
    return {u.name: {"t_target": 26.0} for u in units}


# ---------------------------------------------------------------------------
# 拡張E: 放射・MRT のデモ(放射冷房・冷たい窓)
# ===========================================================================
# MRT(平均放射温度)を快適評価に入れる。受動的な外皮表面(mrt_enabled)と
# 能動的な放射面(RadiantUnit)の両方が MRT を動かし、tr として PMV に入る。
# ---------------------------------------------------------------------------
def strat_radiant_cool(state, units):
    """放射冷房+除湿の役割分担。放射面は室内露点+1℃を下回らない範囲で冷やし
    (結露回避)、通常機は弱く除湿・換気を担う(放射は潜熱を扱えないため)。"""
    tdp = MoistAirState.from_rh(state["t_room"], state["rh_room"]).tdp
    out = {}
    for u in units:
        if isinstance(u, RadiantUnit):
            # 室が暑いほど表面を下げるが、露点+1℃が下限(結露回避)
            target = 18.0 if state["t_room"] > 25.0 else 21.0
            out[u.name] = {"surface_temp": max(target, tdp + 1.0)}
        else:
            out[u.name] = {"t_adp": 12.0, "airflow_ratio": 0.5}  # 除湿・換気担当
    return out


# ---------------------------------------------------------------------------
# 拡張F: デシカント除湿(潜顕分離)のデモ
# ===========================================================================
# 冷却除湿と別原理で、潜熱だけ抜いて顕熱は別機器が担う「潜顕分離」を試す。
# ---------------------------------------------------------------------------
def strat_desiccant_split(state, units):
    """潜顕分離: デシカントが潜熱(RH>50%で除湿)、通常機は室温26℃を保つ。

    通常機は温度制御に専念すればよく、除湿のために過冷却しなくて済む。"""
    out = {}
    rh = state["rh_room"]
    for u in units:
        if isinstance(u, DesiccantUnit):
            out[u.name] = {"desiccant_on": rh > 50.0}
        else:
            out[u.name] = _proportional([u], state["t_room"], 26.0)[u.name]
    return out


def strat_cooling_dehum(state, units):
    """比較用: デシカントを止め、通常機だけで室温26℃を保つ(冷却除湿頼み)。

    温度26℃を保つと能力が絞られ、高潜熱では除湿しきれず RH が高止まりする。"""
    out = {}
    for u in units:
        if isinstance(u, DesiccantUnit):
            out[u.name] = {"off": True}
        else:
            out[u.name] = _proportional([u], state["t_room"], 26.0)[u.name]
    return out


# ---------------------------------------------------------------------------
# 拡張G: 気化冷却(圧縮機なし冷房)のデモ
# ---------------------------------------------------------------------------
def strat_evaporative(state, units):
    """室が暑い(>25℃)ときに気化冷却を作動。圧縮機は使わない。"""
    on = state["t_room"] > 25.0
    return {u.name: {"evap_on": on} for u in units}


def strat_two_zone_independent(states, zones):
    """各ゾーンを独立に26℃で比例制御する(基準)。"""
    out = {}
    for z in ("A", "B"):
        err = states[z]["t_room"] - 26.0
        if err <= 0:
            out[z] = {u.name: {"off": True} for u in zones[z]}
        else:
            adp = float(np.clip(14 - err * 2, 8, 14))
            out[z] = {u.name: {"t_adp": adp} for u in zones[z]}
    return out


def strat_two_zone_changeover(states, zones):
    """各ゾーンを暖房/冷房で自動切替(24℃で冷房・22℃で暖房)。片ゾーン冷房・
    片ゾーン暖房が同時に起きると VRF熱回収(拡張I)が効く。"""
    out = {}
    for z in ("A", "B"):
        t = states[z]["t_room"]
        if t > 24.0:
            adp = float(np.clip(14 - (t - 24.0) * 2, 8, 14))
            out[z] = {u.name: {"t_adp": adp} for u in zones[z]}
        elif t < 22.0:
            out[z] = {u.name: {"heat_kw": float(np.clip((22.0 - t) * 2.0, 0, 6))}
                      for u in zones[z]}
        else:
            out[z] = {u.name: {"off": True} for u in zones[z]}
    return out


# ---------------------------------------------------------------------------
# 拡張J: 空質 IAQ(CO2・PM・感染)のデモ
# ---------------------------------------------------------------------------
def strat_co2_dcv(state, units):
    """CO2 需要制御換気(DCV): 室温26℃を保ちつつ、CO2 濃度で換気量を増減する。

    CO2 が上限に近いほど換気を増やし、低ければ絞る(省エネと空質の両立)。"""
    s = _proportional(units, state["t_room"], 26.0)
    limit = state.get("co2_limit", 1000.0)
    co2 = state.get("co2", 420.0)
    # 上限−200ppm で基準、超過に応じて最大2.5倍、余裕があれば0.5倍まで絞る
    ratio = np.clip(0.5 + (co2 - (limit - 300)) / 300.0, 0.5, 2.5)
    s["_ventilation_ratio"] = float(ratio)
    return s


def strat_fixed_ventilation(state, units):
    """比較用: CO2 を見ず換気一定(基準)で室温26℃を保つ。"""
    return _proportional(units, state["t_room"], 26.0)

# strategy 定義: (名前, 関数, 分類, 種別, 制御の考え方)
_STRATEGY_CATALOG = [
    ("基準:全機一律26℃", strat_uniform_26, "基準", "基本", "全機を同一ADPで26℃比例制御"),
    ("緩和:28℃設定", strat_setpoint_28, "温度設定", "派生", "28℃狙い(クールビズ)"),
    ("28℃+気流", strat_28_airflow, "温度設定", "新機能", "設定を上げ気流で快適を補う"),
    ("役割分担:A除湿/B顕熱", strat_role_split, "役割分担", "新機能", "1台を除湿専任・1台を顕熱に"),
    ("役割分担+気流", strat_role_split_airflow, "役割分担", "派生", "役割分担に気流を併用"),
    ("PMV基準制御", strat_pmv_neutral, "快適直接", "新機能", "室温でなくPMV≈0を狙う"),
    ("ロードシフト", strat_load_shift, "制御目的:料金", "新機能", "安価帯に予冷しピーク帯を抑制"),
    ("デマンドリミット", strat_demand_limit, "制御目的:電力", "新機能", "電力上限(ハード制約)を守る"),
    ("予測制御(MPC-lite)", strat_predictive, "予測", "新機能", "先読み(日射・料金)で予め動く"),
    ("適応快適(EN15251)", strat_adaptive_comfort, "快適:適応", "新機能", "設定温度を外気に追従"),
    ("外気冷房", strat_economizer, "通年機能", "新機能", "外気が低エンタルピーなら外気導入"),
    ("ナイトパージ", strat_night_purge, "通年機能", "新機能", "夜間外気で躯体を予冷"),
    ("冬期暖房+加湿", strat_winter_heat, "通年機能", "新機能", "22℃維持+過乾燥時の加湿"),
    ("自動切替(暖房/冷房)", strat_auto_changeover, "通年機能", "新機能", "室温で暖房↔冷房を自動切替"),
    ("通年快適(狭帯)", strat_year_round, "通年機能", "新機能", "狭い不感帯で年間の快適を保つ(冷暖+気流)"),
    ("需要制御換気(DCV)", strat_dcv, "換気", "新機能", "無人帯に換気を絞る"),
    ("RHバンド維持", strat_museum_rh_band, "特殊用途", "新機能", "除湿/加湿でRHを帯に保つ"),
    ("低温維持(冷蔵)", strat_cold_storage, "特殊用途", "派生", "約4℃を低ADPで維持"),
    ("プール除湿", strat_pool_dehumid, "特殊用途", "派生", "30℃維持+除湿(冷却除湿→再熱)"),
    ("目標室温26℃(実機)", strat_target_26, "実機リアリズム", "新機能", "目標室温を返し内部コントローラが能力決定(発停・下限周波数)"),
    ("放射冷房+除湿", strat_radiant_cool, "放射・MRT", "新機能", "放射面を露点+1℃まで冷やし通常機で除湿(結露回避)"),
    ("デシカント潜顕分離", strat_desiccant_split, "潜顕分離", "新機能", "デシカントで除湿・通常機は温度制御に専念"),
    ("冷却除湿のみ(比較)", strat_cooling_dehum, "潜顕分離", "新機能", "デシカント停止・冷却除湿頼み(比較基準)"),
    ("気化冷却", strat_evaporative, "非圧縮式冷房", "新機能", "室が暑いとき気化冷却を作動(圧縮機なし)"),
    ("2ゾーン自動切替(熱回収)", strat_two_zone_changeover, "熱回収", "新機能", "各ゾーンを暖房/冷房で自動切替(同時冷暖房→VRF熱回収)"),
    ("CO2需要制御換気(空質)", strat_co2_dcv, "空質IAQ", "新機能", "CO2濃度に応じて換気量を増減(空質×省エネ)"),
    ("換気一定(空質比較)", strat_fixed_ventilation, "空質IAQ", "新機能", "CO2を見ず換気一定(比較基準)"),
]


def strategy_catalog() -> pd.DataFrame:
    """内蔵の制御戦略を分類・種別つきで一覧する。"""
    return pd.DataFrame(
        [{"戦略": n, "分類": c, "種別": k, "制御の考え方": idea}
         for (n, _f, c, k, idea) in _STRATEGY_CATALOG])


def get_strategy(name: str):
    """カタログ名から戦略関数を取り出す。"""
    for n, f, *_ in _STRATEGY_CATALOG:
        if n == name:
            return f
    raise KeyError(f"未登録の戦略: {name}(strategy_catalog() を参照)")
