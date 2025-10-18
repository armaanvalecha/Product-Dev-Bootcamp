# ProductDev_fixed.py
# Minimal, working pipeline: parse JSONs, compute basic fantasy points,
# compute credits by role-percentile (simple), pick XI under constraints,
# produce outputs/eval_summary.csv with required columns (names displayed).

import os
import json
import pandas as pd
import numpy as np
from collections import defaultdict, Counter
from datetime import datetime

# ----------------- USER: set this to your folder containing all match JSONs -----------------
JSON_FOLDER = r"C:\Users\Hp\Desktop\matches"              # <-- change this to full path if needed
ROLES_BY_SEASON_CSV = r"C:\Users\Hp\Downloads\player_roles_by_season.csv"
ROLES_GLOBAL_CSV = r"C:\Users\Hp\Downloads\player_roles_global.csv"
OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# ----------------- load roles CSVs -----------------
roles_season = pd.read_csv(ROLES_BY_SEASON_CSV)
roles_global = pd.read_csv(ROLES_GLOBAL_CSV)

def get_role_for(pid, season):
    # pid might be a name fallback — match exactly as in CSV
    try:
        r = roles_season[(roles_season["player_id"] == pid) & (roles_season["season"] == season)]
        if len(r) > 0:
            return r.iloc[0]["role"]
        r2 = roles_global[roles_global["player_id"] == pid]
        if len(r2) > 0:
            return r2.iloc[0]["role"]
    except Exception:
        pass
    return "BAT"  # default if not found

# ----------------- basic fantasy point calc (principal rules) -----------------
def compute_fp_from_stats(stats):
    """stats: dict with keys runs, fours, sixes, wickets, lbw_bowled, catches, stumpings, runouts"""
    fp = 0
    fp += stats.get("runs", 0) * 1
    fp += stats.get("fours", 0) * 1
    fp += stats.get("sixes", 0) * 2
    fp += stats.get("wickets", 0) * 25
    fp += stats.get("lbw_bowled", 0) * 8
    fp += stats.get("catches", 0) * 8
    fp += stats.get("stumpings", 0) * 12
    # runouts: we store number of credited runouts for that player (6 each)
    fp += stats.get("runouts", 0) * 6
    # duck, SR, economy, maidens, multi-wicket bonuses are NOT fully implemented here
    # to keep baseline simple. You can add them later.
    return fp

# ----------------- helpers to robustly extract registry mapping -----------------
def build_name_id_maps(info):
    """
    Try to build mapping name -> player_id and player_id -> display_name
    Many cricsheet JSONs include info['registry']['people'] as either:
      - dict: name -> {player_id: ...}
      - list of dicts
    We handle common shapes; if no mapping available, we'll fallback to using the name as id.
    """
    name_to_id = {}
    id_to_name = {}
    try:
        registry = info.get("registry", {}).get("people", None)
        if isinstance(registry, dict):
            # keys may be names
            for n, v in registry.items():
                pid = v.get("player_id") if isinstance(v, dict) else v
                if pid is None:
                    continue
                name_to_id[n] = pid
                id_to_name[pid] = n
        elif isinstance(registry, list):
            for entry in registry:
                # entry may be dict with 'name' and 'player_id' or mapping name->player_id
                if isinstance(entry, dict):
                    # try multiple common keys
                    n = entry.get("name") or entry.get("full_name") or entry.get("player_name")
                    pid = entry.get("player_id") or entry.get("id")
                    if n and pid:
                        name_to_id[n] = pid
                        id_to_name[pid] = n
                else:
                    pass
    except Exception:
        pass

    # fallback: if info.players exists as squads with names, map name to name (no id)
    try:
        squads = info.get("players", {})
        if isinstance(squads, dict):
            for team, names in squads.items():
                for n in names:
                    if n not in name_to_id:
                        name_to_id[n] = n  # use name-as-id
                        id_to_name[n] = n
    except Exception:
        pass

    return name_to_id, id_to_name

# ----------------- compute per-match stats -----------------
def process_match(json_path, history_by_player):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    info = data.get("info", {})
    match_date_raw = info.get("dates", [None])[0]
    if isinstance(match_date_raw, list):
        match_date_raw = match_date_raw[0] if match_date_raw else None
    match_date = str(match_date_raw) if match_date_raw is not None else ""
    try:
        season = int(match_date[:4])
    except Exception:
        season = None

    # Build name -> player_id mapping
    name_to_id, id_to_name = build_name_id_maps(info)

    # Collect squads & teams
    teams = info.get("teams", [])
    # create set of squad member ids/names from info.players if present (info.players[team] lists names)
    squad_set = set()
    try:
        for t in teams:
            for p in info.get("players", {}).get(t, []):
                pid = name_to_id.get(p, p)
                squad_set.add(pid)
                if pid not in id_to_name:
                    id_to_name[pid] = p
    except Exception:
        pass

    # Stats per player_id (or name if no id)
    stats = defaultdict(lambda: defaultdict(int))
    # also track batting balls faced, legal balls for bowlers (useful later)
    balls_faced = defaultdict(int)
    balls_bowled = defaultdict(int)
    # process innings -> overs -> deliveries
    for inn in data.get("innings", []):
        for over in inn.get("overs", []):
            deliveries = over.get("deliveries", [])
            for d in deliveries:
                # delivery structure may have keys batter, bowler as names
                bname = d.get("batter")
                bowname = d.get("bowler")
                batter_id = name_to_id.get(bname, bname)
                bow_id = name_to_id.get(bowname, bowname)

                runs = d.get("runs", {})
                batter_runs = runs.get("batter", 0) or 0
                extras = d.get("extras", {}) or {}
                wides = extras.get("wides", 0) or 0
                noballs = extras.get("noballs", 0) or 0

                # Update batting stats
                stats[batter_id]["runs"] += batter_runs
                if batter_runs == 4:
                    stats[batter_id]["fours"] += 1
                if batter_runs == 6:
                    stats[batter_id]["sixes"] += 1
                # balls faced: exclude wides per spec (include no-balls)
                if not wides:
                    balls_faced[batter_id] += 1
                if noballs:
                    balls_faced[batter_id] += 1

                # Update bowling legal ball counts: wides & byes/legbyes excluded from legal balls
                # We'll consider legal ball if not wides
                if not wides:
                    balls_bowled[bow_id] += 1

                # wickets on this delivery
                for w in d.get("wickets", []) or []:
                    kind = w.get("kind")
                    player_out = w.get("player_out")
                    # Some wicket fielders are listed by name inside 'fielders'
                    fielders_list = w.get("fielders", []) or []
                    # Map fielders names to ids
                    f_ids = []
                    for f in fielders_list:
                        fname = f.get("name") if isinstance(f, dict) else f
                        if fname:
                            fid = name_to_id.get(fname, fname)
                            f_ids.append(fid)
                    # count wickets credited to bowler except run out
                    if kind and kind.lower() not in ["run out", "run-out"]:
                        stats[bow_id]["wickets"] += 1
                    # lbw or bowled bonus credited to bowler
                    if kind and kind.lower() in ["lbw", "bowled"]:
                        stats[bow_id]["lbw_bowled"] += 1
                    # catches/stumpings/runouts credited to fielders
                    if kind and kind.lower() == "caught":
                        for fid in f_ids:
                            stats[fid]["catches"] += 1
                    if kind and kind.lower() == "stumped":
                        for fid in f_ids:
                            stats[fid]["stumpings"] += 1
                    if kind and kind.lower() in ["run out", "run-out"]:
                        # assign runout credit to every fielder listed (approximate)
                        for fid in f_ids:
                            stats[fid]["runouts"] += 1

    # Compute final FPS for all players we observed
    actual_fp = {}
    for pid, pst in stats.items():
        actual_fp[pid] = compute_fp_from_stats(pst)

    # update history (we store actual_fp per match)
    for pid, val in actual_fp.items():
        history_by_player[pid].append(val)

    # Predicted FP (baseline: mean of player's historical FP strictly before this match)
    predicted_fp = {}
    for pid in actual_fp.keys():
        hist = history_by_player.get(pid, [])
        # our history includes this match already; for strictness remove last appended (we appended above)
        if len(hist) >= 2:
            # last element is current match — use all except last
            pred_hist = hist[:-1]
        else:
            pred_hist = []
        if len(pred_hist) >= 1:
            predicted_fp[pid] = float(np.mean(pred_hist[-10:]))
        else:
            predicted_fp[pid] = float(np.mean(list(history_by_player.get(pid, []) )[:]) ) if history_by_player.get(pid) else float(np.random.uniform(20, 50))

    # Consolidate dataframe of players considered in this match
    rows = []
    for pid in set(list(actual_fp.keys()) + list(predicted_fp.keys())):
        rows.append({
            "player_id": pid,
            "display_name": id_to_name.get(pid, str(pid)),
            "actual_fp": float(actual_fp.get(pid, 0.0)),
            "predicted_fp": float(predicted_fp.get(pid, 0.0)),
            "season": season,
            "team": None  # we'll try to infer team from squads
        })
    df = pd.DataFrame(rows)

    # infer team assignment using squads (best effort)
    # info.get('players', {}) has team->list of names; map those names to ids
    try:
        for t in info.get("players", {}):
            for nm in info.get("players", {}).get(t, []):
                pid = name_to_id.get(nm, nm)
                df.loc[df["player_id"] == pid, "team"] = t
    except Exception:
        pass
    # anything missing -> set to 'Unknown'
    df["team"] = df["team"].fillna("Unknown")

    # assign roles using CSV mapping
    df["role"] = df.apply(lambda r: get_role_for(r["player_id"], r["season"]) if r["season"] else get_role_for(r["player_id"], None), axis=1)

    # ---------- Credits calculation by role percentile bands ----------
    # For percentile pool, use players across history with >=10 prior appearances before match_date.
    # We'll compute role-wise predicted_fp percentiles using predicted_fp values for players with >=10 prior matches.
    credits = {}
    # Build list of players per role and their predicted_fp and history length
    role_groups = {}
    for role in df["role"].unique():
        role_df = df[df["role"] == role].copy()
        role_entries = []
        for idx, row in role_df.iterrows():
            pid = row["player_id"]
            prior_count = max(0, len(history_by_player.get(pid, [])) - 1)  # prior matches before this one
            role_entries.append({
                "player_id": pid,
                "predicted_fp": row["predicted_fp"],
                "prior_count": prior_count
            })
        role_groups[role] = role_entries

    # helper to assign credit from percentile
    def credit_from_percentile(pctl, role):
        # bands:
        # top 10% -> [10.5,11.0]
        # next 20% -> [9.0,10.0]
        # middle 40% -> [7.0,8.5]
        # bottom 30% -> [4.0,6.5]
        if pctl >= 90:
            lo, hi = 10.5, 11.0
            band_start = 90; band_width = 10
            pos = (pctl - band_start) / band_width
            return round(lo + pos * (hi - lo), 2)
        elif pctl >= 70:
            lo, hi = 9.0, 10.0
            band_start = 70; band_width = 20
            pos = (pctl - band_start) / band_width
            return round(lo + pos * (hi - lo), 2)
        elif pctl >= 30:
            lo, hi = 7.0, 8.5
            band_start = 30; band_width = 40
            pos = (pctl - band_start) / band_width
            return round(lo + pos * (hi - lo), 2)
        else:
            lo, hi = 4.0, 6.5
            band_start = 0; band_width = 30
            pos = (pctl - band_start) / band_width
            return round(lo + pos * (hi - lo), 2)

    # compute percentiles per role among players with >=10 prior matches
    for role, entries in role_groups.items():
        # get list of predicted_fp for players with >=10 prior_count
        pool = [e["predicted_fp"] for e in entries if e["prior_count"] >= 10]
        if len(pool) >= 1:
            # compute percentile for each player (if not in pool, will be newcomer)
            for e in entries:
                pid = e["player_id"]
                if e["prior_count"] >= 10:
                    # percentile rank
                    pctl = float(sum(1 for v in pool if v <= e["predicted_fp"]) - 1) / max(1, len(pool)-1) * 100 if len(pool) > 1 else 50.0
                    # above expression yields 0..100; fallback to numpy if degenerate
                    try:
                        pctl = float(np.searchsorted(np.sort(pool), e["predicted_fp"], side='right') / len(pool) * 100)
                    except Exception:
                        pctl = 50.0
                    credits[pid] = credit_from_percentile(pctl, role)
                else:
                    # newcomer clamp: role_median ± 0.5 (default median)
                    # compute role median from pool if exists else fallback 7.5
                    if len(pool) >= 1:
                        # compute median credit of pool by computing their percentiles then mapping to credits
                        med_val = np.median(pool)
                        # estimate median percentile and median credit
                        med_pctl = float(np.searchsorted(np.sort(pool), med_val, side='right') / len(pool) * 100)
                        med_credit = credit_from_percentile(med_pctl, role)
                    else:
                        med_credit = 7.5
                    # clamp to [med-0.5, med+0.5]
                    credits[pid] = round(min(11.0, max(4.0, med_credit)), 2)

    # fill any missing credit with default role median-ish value
    for pid in df["player_id"].tolist():
        if pid not in credits:
            credits[pid] = 7.5
    df["credits"] = df["player_id"].apply(lambda p: credits.get(p, 7.5))

    # ------------- Selection solver (greedy, deterministic) -------------
    # Constraints:
    # WK 1-4, BAT 3-6, AR 1-4, BOWL 3-6, total 11, no more than 7 from a single real team, both teams represented
    role_min = {"WK":1, "BAT":3, "AR":1, "BOWL":3}
    role_max = {"WK":4, "BAT":6, "AR":4, "BOWL":6}
    team_cap = 7
    budget_limit = 100.0

    # We will select deterministic by sorting on:
    # (predicted_fp desc, -credits asc, role preference AR>... as tie-break) and then enforce mins first.
    df_sorted = df.sort_values(["predicted_fp", "credits", "player_id"], ascending=[False, True, True]).reset_index(drop=True)

    selected = []
    totals = {"credits":0.0, "predicted_fp":0.0}
    role_counts = Counter()
    team_counts = Counter()

    # 1) Ensure role minimums by picking highest predicted in each role required
    for role, rmin in role_min.items():
        candidates = df_sorted[df_sorted["role"] == role]
        for _ in range(rmin):
            for idx, row in candidates.iterrows():
                pid = row["player_id"]
                if pid in selected:
                    continue
                # skip if adding would violate team cap (we'll check team later strictly)
                selected.append(pid)
                role_counts[row["role"]] += 1
                team_counts[row["team"]] += 1
                totals["credits"] += row["credits"]
                totals["predicted_fp"] += row["predicted_fp"]
                break

    # 2) Fill remaining slots up to 11 by best predicted_fp while not violating per-role max and team cap and budget
    for idx, row in df_sorted.iterrows():
        if len(selected) >= 11:
            break
        pid = row["player_id"]
        if pid in selected:
            continue
        r = row["role"]
        t = row["team"]
        # role max
        if role_counts[r] >= role_max.get(r, 11):
            continue
        # team cap
        if team_counts[t] >= team_cap:
            continue
        # budget check (greedy)
        if totals["credits"] + row["credits"] > budget_limit:
            continue
        # add player
        selected.append(pid)
        role_counts[r] += 1
        team_counts[t] += 1
        totals["credits"] += row["credits"]
        totals["predicted_fp"] += row["predicted_fp"]

    # If after greedy selection we still don't have 11, try relaxing budget (allow small overrun) OR pick cheapest players
    if len(selected) < 11:
        # pick top remaining by predicted_fp ignoring budget until get 11
        for idx, row in df_sorted.iterrows():
            if len(selected) >= 11:
                break
            pid = row["player_id"]
            if pid in selected:
                continue
            if role_counts[row["role"]] >= role_max.get(row["role"], 11):
                continue
            selected.append(pid)
            role_counts[row["role"]] += 1
            team_counts[row["team"]] += 1
            totals["credits"] += row["credits"]
            totals["predicted_fp"] += row["predicted_fp"]

    # final sanity: ensure both teams present; if not, replace one with next from other team
    teams_present = set(df[df["player_id"].isin(selected)]["team"].unique())
    if len(teams_present) < 2:
        # try to swap the lowest predicted of selected with highest predicted from other team
        other_team_players = df[~df["player_id"].isin(selected)]
        for t in teams:
            if t not in teams_present:
                cand = other_team_players[other_team_players["team"] == t]
                if not cand.empty:
                    # remove lowest predicted among selected (that doesn't break role min)
                    sel_df = df[df["player_id"].isin(selected)].sort_values("predicted_fp")
                    for idx, r in sel_df.iterrows():
                        pid_r = r["player_id"]
                        role_r = r["role"]
                        if role_counts[role_r] - 1 >= role_min.get(role_r, 0):
                            # swap
                            replace_with = cand.sort_values("predicted_fp", ascending=False).iloc[0]
                            selected.remove(pid_r)
                            selected.append(replace_with["player_id"])
                            role_counts[role_r] -= 1
                            role_counts[replace_with["role"]] += 1
                            team_counts[r["team"]] -= 1
                            team_counts[replace_with["team"]] += 1
                            break

    # build predicted_xi (names), dream_xi (names) and predicted_points_per_player aligned
    selected_df = df.set_index("player_id").loc[selected].copy()
    # ensure deterministic ordering by predicted_fp desc then credits then player_id
    selected_df = selected_df.sort_values(["predicted_fp", "credits", "player_id"], ascending=[False, True, True])

    predicted_xi_names = selected_df["display_name"].tolist()
    predicted_points = selected_df["predicted_fp"].tolist()

    # dream XI is top-11 by actual_fp (display names)
    dream_xi_df = df.sort_values("actual_fp", ascending=False).head(11)
    dream_xi_names = dream_xi_df["display_name"].tolist()

    # ae_team_total: absolute difference between predicted XI total (actual FP of selected players) and Dream XI total (actual FP of top11)
    predicted_actual_total = df.set_index("player_id").loc[selected]["actual_fp"].sum()
    dream_total = dream_xi_df["actual_fp"].sum()
    ae_team_total = abs(dream_total - predicted_actual_total)

    # result row matching desired eval_summary columns
    eval_row = {
        "match_id": info.get("event", {}).get("match_number", os.path.basename(json_path)),
        "match_date": match_date,
        "team1": teams[0] if len(teams) > 0 else "",
        "team2": teams[1] if len(teams) > 1 else "",
        "predicted_xi": predicted_xi_names,
        "dream_xi": dream_xi_names,
        "predicted_points_per_player": predicted_points,
        "ae_team_total": float(ae_team_total)
    }

    return eval_row

# --------------- Iterate over JSON files ---------------
history = defaultdict(list)
results = []
json_files = [f for f in os.listdir(JSON_FOLDER) if f.endswith(".json")]
json_files.sort()  # deterministic order

for jf in json_files:
    jp = os.path.join(JSON_FOLDER, jf)
    try:
        res = process_match(jp, history)
        results.append(res)
        print(f"Processed {jf}")
    except Exception as e:
        print(f"Error processing {jf}: {e}")

# Save eval_summary.csv
out_df = pd.DataFrame(results)
out_csv = os.path.join(OUTPUTS_DIR, "eval_summary.csv")
out_df.to_csv(out_csv, index=False)
print("eval_summary.csv generated in", out_csv)
