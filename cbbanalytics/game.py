import os
import random

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

QUALIFIED_MIN_MINS_PG = 8.0  # filter out garbage-time noise

NUMERIC_COLS = [
    "rapm", "orapm", "drapm", "per", "ws", "wsP40", "ppr",
    "usagePct", "astPct", "astUsage", "astRatio", "astTov",
    "tovPct", "orbPct", "drbPct", "rebPct", "blkPct", "stlPct",
    "blkPerPf", "stlPerPf", "blkdPerFga", "pfdPerFga", "pfP40",
    "fgPct", "fg2Pct", "fg3Pct", "fga3Rate", "ftaRate", "ftmRate",
    "tsPct", "efgPct",
    "fgm2PctPts", "fgm3PctPts", "ftmPctPts", "pitpPctPts", "scpPctPts", "fbptsPctPts",
    "ortgPlayer", "drtgPlayer", "height", "minsPg", "gp",
]

BIG_POSITIONS = {"F", "C", "F-C", "C-F", "PF"}


def load_data(gender):
    """gender: 'men' or 'women'"""
    path = os.path.join(HERE, f"{gender}_agg_stats.csv")
    df = pd.read_csv(path, low_memory=False)
    df["season_label"] = df["season"].apply(lambda y: f"{y-1}-{str(y)[2:]}")
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def league_baselines(df):
    """Per-season league averages, so bonuses compare a player to the actual
    competitive context of their year (usage rates, pace, and ratings have
    drifted over 15 seasons) rather than one flat all-era number."""
    q = df[df["isQualified"] == True].copy()

    season_avg = q.groupby("season").agg(
        drtg_avg=("drtgPlayer", "mean"),
        tov_avg=("tovPct", "mean"),
        pf_avg=("pfP40", "mean"),
    )

    baselines = {
        "usage_sum5": q["usagePct"].mean() * 5,
        "spacing_sum5": (q["fga3Rate"] * q["fg3Pct"]).mean() * 5,
        "ast_usage_sum5": q["astUsage"].mean() * 5,
        "reb_sum5": q["rebPct"].mean() * 5,
        "per_avg": q["per"].mean(),
        "ts_avg": q["tsPct"].mean(),
        "height_avg": q["height"].mean(),
        "season_avg": season_avg,
    }
    return baselines


def get_player_pool(df, min_mins_pg=QUALIFIED_MIN_MINS_PG):
    q = df[(df["isQualified"] == True) & (df["minsPg"] >= min_mins_pg)].copy()
    required = ["rapm", "orapm", "drapm", "usagePct", "astUsage", "tovPct",
                "blkPct", "stlPct", "rebPct", "fga3Rate", "fg3Pct", "per", "tsPct"]
    q = q.dropna(subset=required)
    return q


def _season_ctx(p, baselines):
    row = baselines["season_avg"].loc[int(p["season"])]
    return row["drtg_avg"], row["tov_avg"], row["pf_avg"]


def score_lineup(players, baselines):
    def g(p, col, default=0.0):
        v = p.get(col) if hasattr(p, "get") else p[col]
        try:
            v = float(v)
        except (TypeError, ValueError):
            return default
        return default if pd.isna(v) else v

    # ---- Base two-way impact ----
    # RAPM (regularized adjusted plus-minus, already net of teammates/opponents)
    # is the foundation; PER and win-shares-per-40 layer in each player's raw
    # box-score efficiency and per-minute value production on top of it.
    off_base = sum(g(p, "orapm") for p in players)
    def_base = sum(g(p, "drapm") for p in players)
    efficiency_bonus = (np.mean([g(p, "per") for p in players]) - baselines["per_avg"]) * 0.3 \
        + sum(g(p, "wsP40") for p in players) * 3
    base_score = off_base + def_base + efficiency_bonus

    # ---- OFFENSE FIT ----

    # 1. Usage balance: a parabola around the league's "5 average shot-creators"
    #    total usage, penalizing both redundant shot-hogs (usage too high) and
    #    lineups with no one to create (usage too low).
    total_usg = sum(g(p, "usagePct") for p in players)
    usage_gap = total_usg - baselines["usage_sum5"]
    usage_fit = -0.6 * (usage_gap ** 2) * 100

    # 2. Spacing/gravity: 3pt volume x efficiency, weighted higher when it
    #    comes from a big (F/C shooting is rarer and warps the defense more
    #    than a guard doing what's expected of the position).
    def gravity_weight(p):
        return 1.6 if str(p.get("position", "")) in BIG_POSITIONS else 1.0
    total_spacing = sum(g(p, "fga3Rate") * g(p, "fg3Pct") * gravity_weight(p) for p in players)
    spacing_bonus = (total_spacing - baselines["spacing_sum5"]) * 8

    # 3. Scoring efficiency: true shooting % vs league average -- rewards
    #    lineups full of efficient scorers over high-volume/low-efficiency ones.
    efficiency_shooting_bonus = (np.mean([g(p, "tsPct") for p in players]) - baselines["ts_avg"]) * 10

    # 4. Shot-profile diversity: uses the API's point-source splits (% of
    #    points from paint / 3s / FTs) to reward a lineup that doesn't stack
    #    one redundant scoring zone (5 pure rim-runners, or 5 pure shooters).
    zone_cols = ["pitpPctPts", "fgm3PctPts", "ftmPctPts"]
    zone_matrix = np.array([[g(p, c) for c in zone_cols] for p in players])
    lineup_zone_mix = zone_matrix.mean(axis=0)
    diversity_bonus = (1 - max(lineup_zone_mix)) * 3

    # 5. Scoring versatility: transition points (fbptsPctPts) + second-chance
    #    points (scpPctPts) -- reward lineups that can score outside the
    #    structured half-court set too.
    versatility_bonus = sum(g(p, "fbptsPctPts") + g(p, "scpPctPts") for p in players) * 1.5

    # 6. Ball movement / handling: the API's own Pure Point Rating (ppr,
    #    assists net of turnovers per-100) plus assist-to-turnover ratio,
    #    plus assist rate (astUsage) relative to league baseline.
    total_ast_usage = sum(g(p, "astUsage") for p in players)
    # ppr has occasional extreme low-possession outliers, so clip before use
    ppr_clipped = [max(-15.0, min(15.0, g(p, "ppr"))) for p in players]
    ball_movement_bonus = (total_ast_usage - baselines["ast_usage_sum5"]) * 4 \
        + sum(ppr_clipped) * 0.1 \
        + (np.mean([g(p, "astTov") for p in players]) - 1.2) * 1.0

    # 7. Turnover discipline, usage-weighted: a low-usage player's low tov%
    #    is worth less than a high-usage engine protecting the ball, so weight
    #    each player's (league_avg_tov - tov) by their own usage share.
    tov_terms = []
    for p in players:
        _, tov_avg, _ = _season_ctx(p, baselines)
        tov_terms.append(g(p, "usagePct") * (tov_avg - g(p, "tovPct")))
    tov_adj = sum(tov_terms) * 8

    # 8. Downhill pressure: FT rate x fouls actually drawn per attempt
    #    (pfdPerFga, not just live-ball trips) x FT conversion (ftmRate) --
    #    rewards getting to the line for real AND cashing in once there.
    pressure_bonus = sum(g(p, "ftaRate") * g(p, "pfdPerFga") * g(p, "ftmRate", 0.7) for p in players) * 10

    # 9. Shot-quality penalty: how often a player's own shots get blocked
    #    (blkdPerFga) -- a proxy for live-ball turnover risk / poor shot selection.
    shot_quality_penalty = -np.mean([g(p, "blkdPerFga") for p in players]) * 3

    offense_fit = (usage_fit + spacing_bonus + efficiency_shooting_bonus + diversity_bonus
                   + versatility_bonus + ball_movement_bonus + tov_adj + pressure_bonus
                   + shot_quality_penalty)

    # ---- DEFENSE FIT ----

    # 1. Rim protection: best shot-blocker, scaled by blkPerPf (blocking
    #    without fouling) and height (extra length = more real deterrence).
    best_blk_p = max(players, key=lambda p: g(p, "blkPct"))
    height_factor = min(g(best_blk_p, "height", baselines["height_avg"]) / baselines["height_avg"], 1.15)
    rim_bonus = min(g(best_blk_p, "blkPct") / 0.06, 1.5) \
        * min(1 + g(best_blk_p, "blkPerPf") / 2, 1.3) * height_factor

    # 2. Perimeter defense: steal rate weighted by stlPerPf (gambling for
    #    steals while fouling less is more sustainable defense).
    perimeter_terms = [g(p, "stlPct") * min(1 + g(p, "stlPerPf") / 2, 1.3) for p in players]
    perimeter_bonus = min(np.mean(perimeter_terms) / 0.025, 1.0)

    # 3. Two-way rebounding fit: reward having a real offensive-rebounding
    #    threat AND a real defensive-rebounding anchor (not just total boards),
    #    since one lineup can't crash both glasses at once.
    best_orb = max(g(p, "orbPct") for p in players)
    best_drb = max(g(p, "drbPct") for p in players)
    total_reb = sum(g(p, "rebPct") for p in players)
    reb_fit = min(best_orb / 0.10, 1.0) + min(best_drb / 0.20, 1.0) + \
        min(max(0, total_reb - baselines["reb_sum5"]) * 2, 0.5)

    # 4. Defensive rating vs. that season's league average (drtg drifts with
    #    pace/rules across 15 seasons, so this is normalized per-season).
    drtg_terms = []
    for p in players:
        drtg_avg, _, _ = _season_ctx(p, baselines)
        drtg_terms.append(drtg_avg - g(p, "drtgPlayer"))
    drtg_bonus = np.mean(drtg_terms) * 0.05

    # 5. Foul discipline: lineups full of foul-prone players (pfP40) are a
    #    defensive liability -- foul trouble, bench time, bonus free throws.
    foul_terms = []
    for p in players:
        _, _, pf_avg = _season_ctx(p, baselines)
        foul_terms.append(pf_avg - g(p, "pfP40"))
    foul_discipline_bonus = np.mean(foul_terms) * 0.2

    defense_fit = rim_bonus + perimeter_bonus + reb_fit + drtg_bonus + foul_discipline_bonus

    total_score = base_score + offense_fit + defense_fit

    return {
        "players": [f"{p['fullName']} ({p['teamMarket']} {p['season_label']})" for p in players],
        "off_base": round(off_base, 2),
        "def_base": round(def_base, 2),
        "efficiency_bonus": round(efficiency_bonus, 2),
        "base_score": round(base_score, 2),
        "usage_total_pct": round(total_usg * 100, 1),
        "usage_fit": round(usage_fit, 2),
        "total_spacing": round(total_spacing, 3),
        "spacing_bonus": round(spacing_bonus, 2),
        "efficiency_shooting_bonus": round(efficiency_shooting_bonus, 2),
        "diversity_bonus": round(diversity_bonus, 2),
        "versatility_bonus": round(versatility_bonus, 2),
        "ball_movement_bonus": round(ball_movement_bonus, 2),
        "tov_adj": round(tov_adj, 2),
        "pressure_bonus": round(pressure_bonus, 2),
        "shot_quality_penalty": round(shot_quality_penalty, 2),
        "rim_bonus": round(rim_bonus, 2),
        "perimeter_bonus": round(perimeter_bonus, 2),
        "reb_fit": round(reb_fit, 2),
        "drtg_bonus": round(drtg_bonus, 2),
        "foul_discipline_bonus": round(foul_discipline_bonus, 2),
        "offense_fit": round(offense_fit, 2),
        "defense_fit": round(defense_fit, 2),
        "total_score": round(total_score, 2),
    }


def print_score(result, title="Lineup"):
    print(f"\n{title}: {', '.join(result['players'])}")
    print(f"  Base: ORAPM {result['off_base']:+.2f} + DRAPM {result['def_base']:+.2f} "
          f"+ PER/WS efficiency {result['efficiency_bonus']:+.2f} = {result['base_score']:+.2f}")
    print(f"  Usage total: {result['usage_total_pct']}%     usage fit: {result['usage_fit']:+.2f}")
    print(f"  Spacing raw: {result['total_spacing']}      bonus: {result['spacing_bonus']:+.2f}")
    print(f"  Scoring efficiency (TS%) bonus: {result['efficiency_shooting_bonus']:+.2f}")
    print(f"  Shot-zone diversity bonus:      {result['diversity_bonus']:+.2f}")
    print(f"  Scoring versatility bonus:      {result['versatility_bonus']:+.2f}")
    print(f"  Ball movement bonus:            {result['ball_movement_bonus']:+.2f}")
    print(f"  Turnover discipline adj:        {result['tov_adj']:+.2f}")
    print(f"  Downhill pressure bonus:        {result['pressure_bonus']:+.2f}")
    print(f"  Shot-quality penalty:           {result['shot_quality_penalty']:+.2f}")
    print(f"  Rim protection bonus:           {result['rim_bonus']:+.2f}")
    print(f"  Perimeter defense bonus:        {result['perimeter_bonus']:+.2f}")
    print(f"  Two-way rebounding fit:         {result['reb_fit']:+.2f}")
    print(f"  Def. rating vs season avg:      {result['drtg_bonus']:+.2f}")
    print(f"  Foul discipline bonus:          {result['foul_discipline_bonus']:+.2f}")
    print(f"  -- Offense fit:                 {result['offense_fit']:+.2f}")
    print(f"  -- Defense fit:                 {result['defense_fit']:+.2f}")
    print(f"  TOTAL SCORE:                    {result['total_score']:+.2f}")


def play_game(gender, num_rounds=5, pool_size=15):
    label = "Men's" if gender == "men" else "Women's"
    df = load_data(gender)
    baselines = league_baselines(df)
    qualified = get_player_pool(df)
    all_teams = qualified["teamMarket"].dropna().unique().tolist()

    selected_players = []
    used_teams = set()

    while len(selected_players) < num_rounds:
        round_num = len(selected_players) + 1

        while True:
            team = random.choice(all_teams)
            if team not in used_teams:
                used_teams.add(team)
                break

        team_players = qualified[qualified["teamMarket"] == team]
        n = min(pool_size, len(team_players))
        pool = team_players.sample(n).reset_index(drop=True)

        print(f"\n{'='*64}")
        print(f"  {label} Round {round_num}/{num_rounds}  --  {team} All-Time")
        print(f"{'='*64}")
        for i, row in pool.iterrows():
            print(f"  {i+1:>2}. {row['fullName']:<26} - {row['position']}")

        while True:
            try:
                choice = int(input(f"\n  Pick a player (1-{n}): "))
                if 1 <= choice <= n:
                    picked = pool.iloc[choice - 1]
                    selected_players.append(picked)
                    print(f"  -> {picked['fullName']} ({picked['season_label']}) added to your lineup")
                    break
                print(f"  Enter a number between 1 and {n}")
            except ValueError:
                print("  Enter a valid number")

    result = score_lineup(selected_players, baselines)
    print(f"\n{'='*64}")
    print(f"  FINAL {label.upper()} LINEUP")
    print(f"{'='*64}")
    for p in selected_players:
        print(f"  {p['fullName']:<26} ({p['teamMarket']} - {p['season_label']}) | "
              f"RAPM: {float(p['rapm']):+.1f}  PER: {float(p['per']):.1f}  "
              f"TS%: {float(p['tsPct'])*100:.1f}  ORAPM: {float(p['orapm']):+.1f}  DRAPM: {float(p['drapm']):+.1f}")
    print_score(result, title="FINAL LINEUP")
    return result


if __name__ == "__main__":
    import sys
    gender = sys.argv[1] if len(sys.argv) > 1 else "men"
    play_game(gender)
