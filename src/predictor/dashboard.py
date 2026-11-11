"""Streamlit dashboard: `uv run predictor dashboard` (or `streamlit run` this file)."""

from __future__ import annotations

from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from predictor.config import LEAGUES, RAW_DIR

st.set_page_config(page_title="Odds predictor", page_icon="⚽", layout="wide")

VALUE_EV = 0.02


# ---------------------------------------------------------------- data loaders
@st.cache_data(show_spinner="Pricing fixtures (fits the models, about a minute)…", ttl=3600)
def priced_fixtures(as_of: date, download: bool) -> pd.DataFrame:
    from predictor.upcoming import load_fixtures, price

    fx = load_fixtures(as_of, download=download)
    return price(fx, as_of) if not fx.empty else fx


@st.cache_data(show_spinner=False, ttl=3600)
def fixture_dates(download: bool) -> list[date]:
    from predictor.upcoming import load_fixtures

    fx = load_fixtures(date(2000, 1, 1), download=download)
    return sorted({pd.Timestamp(d).date() for d in fx["date"]}) if not fx.empty else []


@st.cache_data(show_spinner="Loading the backtest (about a minute the first time)…")
def track_record() -> dict:
    from predictor.backtest.blend import add_book_prices, bets, compare
    from predictor.backtest.blend import run as blend_run
    from predictor.backtest.run import add_market
    from predictor.upcoming import PREDS_CACHE

    if not PREDS_CACHE.exists():
        return {}
    df = blend_run(add_market(pd.read_parquet(PREDS_CACHE)))["frame"]
    t = df[df["season"] >= 2019].copy()
    same = t[t["ah_line"] == t["ah_c_line"]]
    acc = pd.DataFrame(
        {
            "Over/under 2.5": compare(t, "p_blend_ou", "ou_mkt_pre", "mkt_over", "y_over"),
            "Asian handicap": compare(same, "p_blend_ah", "ah_mkt_pre", "mkt_ah", "y_ah_pre"),
        }
    ).T
    t = add_book_prices(t)
    strategies = {
        "Bet slip rule @ real bookmakers": bets(t, "real", VALUE_EV, VALUE_EV),
        "Model @ Pinnacle price": bets(t, "pin", VALUE_EV),
        "Model @ real bookmakers": bets(t, "real", VALUE_EV),
        "Bet slip rule @ market-wide best price": bets(t, "max", VALUE_EV, VALUE_EV),
    }
    dates = t.set_index("match_id")["date"]
    for b in strategies.values():
        b["date"] = pd.to_datetime(b["match_id"].map(dates))
    return {"acc": acc, "bets": strategies}


# ---------------------------------------------------------------- helpers
def _pct(x):
    return "" if pd.isna(x) else f"{x:+.1%}"


def _fixtures() -> pd.DataFrame:
    """Priced upcoming fixtures, or a replay of the latest published list."""
    download = st.sidebar.toggle("Download latest fixtures", value=True)
    df = priced_fixtures(date.today(), download)
    if df.empty:
        days = fixture_dates(download=False if (RAW_DIR / "fixtures.csv").exists() else download)
        if not days:
            st.info("No fixtures published yet. Check back on Friday.")
            return df
        replay = days[0]
        st.info(
            f"No upcoming fixtures are published yet (football-data posts the weekend's "
            f"games around Friday). Showing a **replay of the fixtures from {replay:%d %b}**, "
            "priced with data available before that day."
        )
        df = priced_fixtures(replay, download=False)
    return df


def upcoming_page() -> None:
    from predictor.upcoming import table

    st.title("Upcoming matches")
    st.caption(
        "Fixtures and bookmaker odds from football-data.co.uk (updated around Tuesday and "
        "Friday). Probabilities come from the market-anchored blend; *fair* odds are what the "
        "model thinks each bet is worth, *best* is the highest bookmaker price."
    )
    df = _fixtures()
    if df.empty:
        return
    t = table(df, VALUE_EV)

    leagues = sorted(t["league"].unique(), key=list(LEAGUES).index)
    c1, c2, c3 = st.columns([3, 1, 1])
    chosen = c1.multiselect(
        "Leagues", leagues, default=leagues, format_func=lambda c: f"{c} · {LEAGUES[c]}"
    )
    only_value = c2.toggle("Value bets only", value=False)
    c3.metric("Value bets flagged", int((t["value_bet"] != "").sum()), help="EV > 2% at best price")
    v = t[t["league"].isin(chosen)]
    if only_value:
        v = v[v["value_bet"] != ""]

    show = v.assign(
        best_ev=v["best_ev"].map(_pct),
        p_over=(v["p_over"] * 100).round(1),
        p_ah_home=(v["p_ah_home"] * 100).round(1),
    )[
        [
            "date",
            "kickoff",
            "league",
            "match",
            "xg_home",
            "xg_away",
            "p_over",
            "fair_over",
            "best_over",
            "fair_under",
            "best_under",
            "ah_line",
            "p_ah_home",
            "fair_ah_home",
            "best_ah_home",
            "fair_ah_away",
            "best_ah_away",
            "value_bet",
            "best_ev",
        ]
    ]
    st.dataframe(
        show,
        hide_index=True,
        width="stretch",
        height=min(38 * (len(show) + 1), 560),
        column_config={
            "xg_home": st.column_config.NumberColumn("xG home", format="%.2f"),
            "xg_away": st.column_config.NumberColumn("xG away", format="%.2f"),
            "p_over": st.column_config.NumberColumn("Over 2.5 %", format="%.1f"),
            "p_ah_home": st.column_config.NumberColumn("AH home %", format="%.1f"),
            "ah_line": st.column_config.NumberColumn("AH line (home)", format="%+.2f"),
            "value_bet": "Value",
            "best_ev": "EV @ best",
        },
    )

    st.subheader("Match detail")
    if v.empty:
        return
    pick = st.selectbox(
        "Match", v.index, format_func=lambda i: f"{v.at[i, 'date']} · {v.at[i, 'match']}"
    )
    row = df.loc[df["match_id"] == v.at[pick, "match_id"]].iloc[0]
    from predictor.models.poisson import score_matrix

    mat = score_matrix(row["lam_home"], row["lam_away"], 0.0, max_goals=5)
    grid = pd.DataFrame(
        [(i, j, mat[i, j]) for i in range(6) for j in range(6)], columns=["home", "away", "p"]
    )
    l, r = st.columns([1, 1])
    heat = (
        alt.Chart(grid)
        .mark_rect()
        .encode(
            x=alt.X("away:O", title=f"{row['away']} goals"),
            y=alt.Y("home:O", title=f"{row['home']} goals", sort="descending"),
            color=alt.Color("p:Q", scale=alt.Scale(scheme="blues"), legend=None),
            tooltip=[alt.Tooltip("p:Q", format=".1%", title="probability")],
        )
    )
    text = heat.mark_text(fontSize=11).encode(
        text=alt.Text("p:Q", format=".0%"),
        color=alt.condition(alt.datum.p > 0.08, alt.value("white"), alt.value("#333")),
    )
    l.altair_chart(
        (heat + text).properties(height=300, title="Scoreline probabilities (model)"),
        width="stretch",
    )
    pm = row["ou_mkt_pre"]
    r.markdown(
        f"""
**{row["home"]} v {row["away"]}** ({LEAGUES[row["league"]]})

| | Model blend | Market (margin removed) |
|---|---|---|
| Over 2.5 | {row["p_over_blend"]:.1%} | {pm:.1%} |
| Home at AH {row["ah_line"]:+.2f} | {row["p_ah_home_blend"]:.1%} | {row["ah_mkt_pre"]:.1%} |

Expected goals: **{row["lam_home"]:.2f} – {row["lam_away"]:.2f}**.
The blend starts from the market price and nudges it using the model and recent form,
so big disagreements are rare by design.
"""
    )


def bet_slip_page() -> None:
    from predictor.upcoming import BET_LOG, bet_slip, log_slip, settle_log

    st.title("Bet slip")
    st.caption(
        "What to back this round. A bet qualifies when a price you can actually get "
        "(Pinnacle, Bet365, or Betfair Exchange after 2% commission) is at least 2% above "
        "the model's fair price **and** at least 2% above the market's average fair price. "
        "At most one over/under and one handicap bet per match. Stakes are fractional Kelly, "
        "capped."
    )
    st.warning(
        "**Paper-trade first.** At real bookmakers this rule made +3.4% over 370 backtest "
        "bets, which is too few to tell apart from breaking even. Save each slip to the "
        "tracker below and check the live results for a few weeks before staking money."
    )
    c1, c2, c3 = st.columns(3)
    bankroll = c1.number_input("Bankroll", min_value=10.0, value=1000.0, step=100.0)
    kelly = c2.select_slider(
        "Kelly fraction", [0.1, 0.25, 0.5], value=0.25, help="Share of full Kelly to stake"
    )
    cap = c3.select_slider(
        "Max stake per bet", [0.01, 0.02, 0.03, 0.05], value=0.02, format_func="{:.0%}".format
    )
    df = _fixtures()
    if df.empty:
        return
    slip = bet_slip(df, bankroll, kelly, cap)
    place = slip[slip["status"] == "Bet"]
    watch = slip[slip["status"] == "Watch"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Bets", len(place))
    m2.metric("Total stake", f"{place['stake'].sum():,.2f}")
    m3.metric("Watch list", len(watch), help="Model sees value, price up to 2% too short")

    cfg = {
        "min_odds": st.column_config.NumberColumn("Min odds", format="%.2f"),
        "best_price": st.column_config.NumberColumn("Best price", format="%.2f"),
        "model_prob": st.column_config.NumberColumn("Model %", format="percent"),
        "market_prob": st.column_config.NumberColumn("Market %", format="percent"),
        "model_ev": st.column_config.NumberColumn("Model EV", format="percent"),
        "stake": st.column_config.NumberColumn("Stake", format="%.2f"),
        "where": "Where",
        "score": "Score",
        "profit": st.column_config.NumberColumn("Profit / unit", format="%+.2f"),
        "pnl": st.column_config.NumberColumn("Profit", format="%+.2f"),
    }
    hidden = ["status", "match_id", "side", "ah_line"]
    st.subheader("Bets")
    if place.empty:
        st.success("No bet clears both edges this round. Most rounds have none or a few.")
    else:
        st.dataframe(
            place.drop(columns=hidden), hide_index=True, width="stretch", column_config=cfg
        )
        replay = pd.to_datetime(place["date"]).min().date() < date.today()
        if st.button(
            "Save these bets to the tracker",
            type="primary",
            disabled=replay,
            help="Replays of past rounds can't be saved" if replay else None,
        ):
            n = log_slip(place)
            st.toast(f"Saved {n} new bets" if n else "These bets are already in the tracker")
    with st.expander(f"Watch list ({len(watch)})"):
        st.caption(
            "The model already likes these, but no bookmaker in the data offers enough. "
            "Back one only if your bookmaker offers at least **Min odds**."
        )
        st.dataframe(
            watch.drop(columns=[*hidden, "stake"]),
            hide_index=True,
            width="stretch",
            column_config=cfg,
        )

    st.subheader("Tracker (paper trading)")
    log = settle_log()
    if log.empty:
        st.write(
            f"No saved bets yet. Save a slip above, or run `uv run predictor bets`, which "
            f"saves automatically to `{BET_LOG.name}`. Results fill in after "
            "`uv run predictor update`."
        )
    else:
        done = log[log["profit"].notna()]
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Bets saved", len(log))
        t2.metric("Settled", len(done))
        t3.metric("Profit", f"{done['pnl'].sum():+,.2f}")
        t4.metric("ROI per unit", _pct(done["profit"].mean()) if len(done) else "–")
        show = log.drop(columns=[*hidden, "market_prob", "model_ev"])
        st.dataframe(show.iloc[::-1], hide_index=True, width="stretch", column_config=cfg)

    tr = track_record()
    if tr:
        bt = tr["bets"]["Bet slip rule @ real bookmakers"]
        with st.expander("How this rule did in the backtest"):
            by = bt.groupby("season").agg(
                Bets=("profit", "size"), ROI=("profit", "mean"), CLV=("clv", "mean")
            )
            by.index = [f"{s}/{str(s + 1)[2:]}" for s in by.index]
            st.dataframe(by.style.format({"ROI": "{:+.1%}", "CLV": "{:+.1%}"}), width="stretch")
            st.caption(
                f"All seasons: {len(bt):,} bets, ROI {bt['profit'].mean():+.1%}, closing line "
                f"value {bt['clv'].mean():+.1%}, flat stakes. Using the market-wide best price "
                "instead looks much better (+8%) but relies on outlier prices from "
                "bookmakers most people can't use."
            )
    st.caption(
        "Bookmakers limit accounts that keep beating them. Only stake what you can afford to lose."
    )


def track_record_page() -> None:
    st.title("Track record")
    st.caption(
        "Walk-forward backtest, 2019/20 to now, 22 leagues. Every prediction uses only data "
        "from before the match. Bets are 1 unit at the Friday/Tuesday price when expected "
        "value is above 2%; closing line value (CLV) compares that price with the final price."
    )
    tr = track_record()
    if not tr:
        st.warning("Run `uv run predictor upcoming` once to build the backtest predictions.")
        return
    rows = []
    for name, b in tr["bets"].items():
        rows.append(
            {
                "Strategy": name,
                "Bets": len(b),
                "Profit (units)": round(b["profit"].sum(), 1),
                "ROI": _pct(b["profit"].mean()),
                "Avg CLV": _pct(b["clv"].mean()),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    curves = []
    for name, b in tr["bets"].items():
        c = b.sort_values("date")[["date", "profit"]].copy()
        c["cumulative"] = c["profit"].cumsum()
        c["Strategy"] = name
        curves.append(c.iloc[:: max(1, len(c) // 600)])
    chart = (
        alt.Chart(pd.concat(curves))
        .mark_line()
        .encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y")),
            y=alt.Y("cumulative:Q", title="Cumulative profit (units)"),
            color=alt.Color("Strategy:N", legend=alt.Legend(orient="bottom", title=None)),
        )
        .properties(height=340)
    )
    st.altair_chart(chart, width="stretch")

    st.subheader("Accuracy vs the market (log loss, lower is better)")
    acc = tr["acc"].rename(
        columns={
            "n": "Matches",
            "ll_blend": "Model blend",
            "ll_pre_market": "Friday price",
            "ll_close_market": "Closing price",
        }
    )
    st.dataframe(
        acc.style.format({"Matches": "{:,.0f}"} | {c: "{:.4f}" for c in acc.columns[1:]}),
        width="stretch",
    )
    st.info(
        "Honest summary: the model is level with the Friday price and behind the closing "
        "price. At bookmakers you can actually use (Pinnacle, Bet365, Betfair) no strategy "
        "here has a proven edge yet. The market-wide best price looks profitable, but it "
        "includes outlier prices most people can't get."
    )


PAGES = {
    "Upcoming matches": upcoming_page,
    "Bet slip": bet_slip_page,
    "Track record": track_record_page,
}
page = st.sidebar.radio("Page", list(PAGES))
st.sidebar.caption(f"Data: football-data.co.uk · {len(LEAGUES)} leagues")
PAGES[page]()
