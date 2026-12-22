# EPITA study spec: energy communities providing French FCR

Draft 2026-12-06. No venue fixed yet. Runs at lower intensity than BS2027
until 15 January 2027, then becomes the main project. Source proposal:
`oel/papers/epita-refinement.md`.

## Question

Can a learned rule that chooses the reserve margin δ_b for each 4-hour FCR
product earn more than MPC with a fixed margin, at the same measured
non-delivery rate? MPC still checks feasibility, splits the commitment
among participants and plans recovery. Main result: value vs. measured
non-delivery rate, with ΔV(1 %) between RL and FIX.

## What OEL already has

- Market data: French day-ahead (ENTSO-E A44) and FCR contracted volume and
  price (A81/A52), with immutable artifacts (`market.entsoe`).
- FCR chain for one battery site: bid plans and symmetric envelopes
  (`simulator.fcr_bid_plan`), bid evaluation and settlement
  (`fcr_bid_evaluation`, `fcr_settlement`), rolling evaluation and backtest,
  robust FCR bidding with HiGHS (`control.robust_fcr_bidding`,
  `robust_fcr_rolling`).
- Activation traces from imported data (`market.activation`), currently
  aimed at regulation signals, not frequency.
- Weather and PV (PVGIS), demand modelling, battery simulator.

## What is missing

1. **Frequency to FCR response**: g_FCR(f) (linear from 50 Hz, full response
   at ±200 mHz, no deadband by default; see decision 5), requested power `P_req = P_base + R_b a_t`,
   simulated at 1-10 s steps with SOC tracking.
2. **French FCR rules**: six 4-h products per day, symmetric offers, 1 MW
   minimum per provider offer, gate 08:00 D-1, results 08:30, capacity paid
   at the marginal price, energy at spot per 15 min, limited-energy reservoir
   rules. OEL already enforced the product shape, local-time blocks, gate
   and market-volume cap; OEL PR #70 adds whole-MW offers and RTE's F2/F4
   checks (decision 10).
3. **Community**: N participants (load, PV, battery), each sending a
   capability summary (P↑, P↓, E↑, E↓, availability); a coordinator adds them
   up; a reserve provider pools K communities until the 1 MW minimum holds.
4. **Margin policies**: one interface `δ_b = policy(z_b)` with the MPC unchanged.
   FIX (constant), STAT (quantile or conformal), RL, and NOM (δ = 0).
5. **Delivery metrics**: non-delivery per product, e^P and e^E error
   measures, recovery time, next-product availability (see decision 6).
6. **Uncertainty generators**: frequency (block resampling of measured
   TransnetBW 1 s data, plus labelled synthetic stress blocks), participant unavailability (two-state
   Markov plus common shocks), forecast errors (block-resampled).

## Controllers

All share the same scenarios, MPC model and allowed margins
{0, .05, .10, .15, .20, .30}.

| ID | Role |
|---|---|
| SC | Self-consumption only: the same planner with R = 0 (cost of reserving) |
| NOM | FCR MPC, δ = 0 (diagnostic) |
| FIX | FCR MPC, each fixed δ (main comparison) |
| STAT | δ_b from a calibrated quantile model on z_b |
| RL | δ_b = π_θ(z_b); start with a contextual bandit over the 6 margins, move to RL only if later-product effects (SOC, recovery) matter |
| ROB | Planner with an activation budget Γ > 0 (robustness in the model) |
| SAA | Planner over S > 1 scenarios with CVaR on shortfall (needs the generators) |
| PI | Hindsight benchmark |

Information rule: the D-1 decision uses only data available by 08:00 D-1.
Fast response follows frequency locally; neither MPC nor RL controls it.

## Time steps

Bid: daily at D-1. Community MPC: 15 min. Frequency response: 1-10 s.
Settlement: 15 min.

## Experiment sizes

From the proposal, provisional:

- Communities of 10, 50 (main) and 100 participants (decision 16); pooled community
  capacities of 0.25, 0.5 and 1 MW.
- Validation: 180 days x 3 communities. Test: 365 unseen days x 5
  communities. Training: simulation only, 5-10 seeds.
- Paired cluster bootstrap over days and communities, 10,000 resamples.

First paper cut: the 50-participant case, one year of test data, SC/NOM/FIX/
STAT/PI first, then RL.

## Code split

Decision 17. OEL (`oel/`, branch per feature, one PR each, tested on
synthetic fixtures; component PRs add a walkthrough notebook under
`oel/examples/` on synthetic data only):

- Done: `simulator/fcr_frequency.py` (g_FCR, replay, delivery metrics),
  `simulator/community.py` (capabilities, pooling, `offer_kw`),
  `simulator/fcr_performance.py` (F2/F4), integer offers in the 08:00 bidder.
- Done (PR #71, #73): data adapters `core/credentials.py`
  (`read_credentials`), `market/fcr_prices.py` (FCR Cooperation results,
  RTE procured reserves), `weather/pvgis_series.py` (PVGIS actual years),
  `demand/enedis.py` (Enedis fictitious curves and tables). Credentials and
  output paths are arguments; OEL never reads a `.env` or writes inside
  `oel/`.
- Done (PR #74): planner `control/community_mpc.py` (decisions 11 and 14),
  deterministic and Γ, sparse LP solved by HiGHS primal simplex (about 5 s
  for 50 members over 40 h on one thread of an idle node).
- Done (PR #75, #76): `market/grid_frequency.py`: `read_transnetbw_frequency`
  (one Zenodo yearly zip to a 1 s UTC series in Hz; NaN for missing
  seconds and readings) and `screen_frequency_days` (decision 18, thresholds
  as arguments). 2012 starts on 31 Jan and 2021 ends on 31 Mar, so
  2013-2020 are the full years. Reading one year takes about a minute and
  4.5 GB, so the study's `uv run fcr-frequency-days` screens each year once
  and saves each kept day as float32 `.npy` under `data/frequency/days/`
  with a per-year summary.
- Done (PR #79): fixed offers in the planner may be partly unheld
  (`unheld_kw`, penalised), so rolling plans stay feasible after forecast
  errors.
- Done (PR #81): `reserve_margin` per block in the planner (decision 22).
- Done (PR #82): member reserves clipped at zero (interior point left
  slightly negative shares in 3 of 72 FIX runs).
- Next: scenarios (SAA); margin policy STAT.
- Generators for frequency, unavailability and forecast errors.

This repo:

- `src/fcr_community/download.py` and `uv run fcr-download [--source …]`:
  every data source rebuilt into `data/` with a provenance note; RTE keys
  from the environment or `.env` through `read_credentials`;
  `.env.example` lists the names only. Frequency: the ten cleansed zips of
  the Zenodo record, streamed and checked against its md5 (study PRs #6,
  #7); on a 403, save them from the record page in a browser and rerun.
- Done: `src/fcr_community/community.py` (member draws, household split,
  actual 15-min load and PV per member; decisions 13 and 16). Over 2023 the
  member loads sum to 1.000-1.012 of their published annual kWh (364 curve
  days fill 365) and PV to 1284.7 kWh/kWc.
- Done: `src/fcr_community/forecasts.py` (decision 14): load (mean of the
  last 4 same weekdays, same clock time), PV (other PVGIS years, ±7 days,
  each year sampled within itself so the actual year never leaks across
  New Year), block prices (D-1's), and `load_history_is_real` for the
  first weeks of the load year. 2023, 50 test members, every 7th day (47
  days): MAE / mean 0.695 per household load, 0.169 community load, 0.414
  community PV; 9.1 s per forecast (the curve lookup is rebuilt per call).
- Done: `src/fcr_community/runner.py` and `uv run fcr-run configs/base.toml
  --out results/runs/<name> [--set section.key=value]` (decisions 20, 21):
  08:00 plan, 1 s replay to the next 08:00, SOC carried over; writes
  `blocks.csv` (R, unheld, prices, revenue, delivery metrics, F2/F4;
  from 2026-12-16 F2/F4 events are found on the whole run and counted in
  the block where they start, so windows running into the next block are
  no longer skipped),
  `flows.npz` (15-min net grid kW and stored kWh per member) and
  `meta.json` (config, commits, members, frequency pairing). Daily plan by
  interior point (15 s against 87 s for primal simplex with unheld offers).
  First week (4-10 Dec 2023, 50 test members, NOM, cn-06, one thread):
  4 min 48 s, about 36 s per day; 30 of 42 blocks non-delivered, mean R
  209 kW, e^E 0.7 %, 6 blocks partly unheld, revenue 180 EUR.
  NOM test year (2 Nov 2023 - 31 Oct 2024, 12 monthly chunks in parallel,
  about 10-15 min each; 2,010 blocks with real load history): 61 % of
  blocks non-delivered (44 % June, 75 % December and April; 41 % for the
  08-12 block, 73 % for 04-08), mean R 218 kW, e^E 0.7 %, 13.5 % of blocks
  partly unheld, revenue 7,741 EUR (about 155 EUR per member); F2
  deviations in 1,022 of 1,556 events and F4 in 302 of 618, so RTE would
  notify within days. NOM is not deliverable; it is the reference for the
  margins.
  FIX test year (decision 22, δ ∈ {0, .05, .10, .15, .20, .30}, 72 runs
  on cn-06, same 2,010 blocks; δ = 0 reproduces NOM exactly): non-delivery
  60.6, 60.0, 59.6, 59.7, 59.1 and 55.8 %; mean R 218, 206, 195, 184, 172
  and 150 kW; revenue 7,741, 7,348, 6,955, 6,562, 6,169 and 5,379 EUR.
  Undelivered energy falls with what is sold (about 54 kWh per kW of mean
  R at every δ) and the p90 worst power shortfall stays 17-19 %, so a
  fixed margin sells less without making each kW more reliable; summer
  gains most (June 44 to 33 %, July 63 to 48 % at δ = 0.3). Failures come
  from energy drift between daily plans: intraday re-planning is next.
  The first 3 days of each month fail more (64.6 against 60.2 % at
  δ = 0): the 50 % SOC restart of monthly chunks costs about half a point
  over the year.
  Intraday test year (decision 23, hourly re-plans, 24 runs on cn-03,
  same 2,010 blocks): non-delivery 9.1 % without the forecast update and
  5.5 % with it (NOM 60.6 %); mean R 222 and 220 kW; revenue 7,780 and
  7,745 EUR; undelivered 946 and 445 kWh (NOM 11,803). With the update
  months range 1-9 % except January (17 %, 12 % without). Grid import
  rises from 51 to 62 MWh and export from 333 to 344 MWh (all blocks;
  community net, before member-meter netting).
  Grid bill (decision 12 on member meters, all blocks, `grid_bill` in
  the runner; FCR revenue before RTE penalties), SC year on the same
  members with hourly re-plans and no offers: bill −802 EUR (import 28.2
  MWh, export 310.9, shared 15.0). FCR revenue − bill and gain over SC:
  NOM 4,918 / 4,115 EUR (60.6 % non-delivery), FIX δ = 0.3 3,542 /
  2,740 (55.8 %), hourly 3,535 / 2,732 (9.1 %), hourly + update 3,528 /
  2,726 (5.5 %), about 55 EUR per member and year. NOM starts on 2 Nov, the others
  on 3 Nov; from 3 Nov NOM is 4,944 / 4,142 EUR (+26 EUR, no change in
  the conclusions). Holding reserve
  costs about 6.1 k EUR of the 8.9 k EUR revenue: the batteries stay
  away from full and empty, store less PV (export +48 MWh) and import
  more in the evening (+49 MWh).
- RL training, evaluation runs, bootstrap and figures.
- `configs/`: community sizes, seeds, margin grid, data periods.
- `data/` (gitignored): downloaded inputs, never committed; TransnetBW and
  regelleistung.net data are not redistributed.
- Data provenance tags on every input: `observed`, `observed-derived`,
  `synthetic-calibrated`, `synthetic-stress`, `private/anonymized`.

## Milestones (lower intensity until 15 Jan)

| By | Deliverable |
|---|---|
| 20 Dec | Frequency data decided; g_FCR + fast-response replay + delivery metrics (PR 1) |
| 15 Jan | Community model and pooling (PR 2); French product rules (PR 3) |
| 31 Jan | Pooled MPC + FIX/NOM/SC runs on validation |
| 15 Feb | STAT and PI; test-set protocol frozen |
| 28 Feb | Contextual bandit / RL; full test and bootstrap |

## Decisions (2026-12-06)

1. **Frequency**: measured Continental Europe frequency at 1 s from
   TransnetBW (2012-2021, cleansed yearly files of the v3 record, checked
   2026-12-11; via the
   [KIT power-grid-frequency database](https://kit-iai-dracos.github.io/PGF_IAI/database/)),
   used locally only, tagged `observed`. TransnetBW keeps the copyright and
   allows republication on request
   ([Zenodo pre-processed frequency record](https://zenodo.org/record/5105820)); train, validation and test on
   separate years; synthetic stress blocks tagged `synthetic-stress`.
   Caveat: all but 2021 precede the daily 4-h FCR auctions (mid-2020), so
   test days pair recent prices with frequency from another year; report
   this as `observed-derived`. Newer source (checked 2026-12-06):
   [netztransparenz.de data in second resolution](https://www.netztransparenz.de/en/Balancing-Capacity/Balancing-Capacity-data/Data-in-second-resolution)
   publishes Continental Europe grid frequency archived every 1-4 s (plus
   the German aFRR setpoint), with a date picker starting 2022. Coverage,
   download format and terms of use not yet confirmed (tables load
   dynamically; check in a browser and the
   [API portal](https://api-portal.netztransparenz.de/)). If confirmed,
   use it for validation and test years, which overlap the FCR auction era.
2. **Venue**: decided with the EPITA host; the plan above stands until then.
3. **MPC**: one pooled MPC for the community (decision 11 replaces
   "extending the robust FCR bidder"); local MPCs are future work.
4. **Assets**: load + PV + battery per participant, optionally one shared
   battery; HVAC is future work.
5. **Deadband**: g_FCR has a deadband parameter, default 0, following RTE's
   expected response ΔP = K·(50 − f) with K = R / 200 mHz
   ([Règles SSY ch. 4, art. 4.G.2, annexed to CRE délibération 2024-44](https://www.cre.fr/fileadmin/Documents/Deliberations/import/240229_2024-44_approbation_regles_SSY_Regles.pdf);
   unchanged in [V02, in force 1 January 2026](https://www.services-rte.com/fr/la-bibliotheque.html)).
   The ±10 mHz in
   [SOGL Annex V](https://www.legislation.gov.uk/eur/2017/1485/annex/V/adopted)
   is the maximum insensitivity plus deadband, not a required deadband;
   ±10 mHz is run as a sensitivity case. Limited-energy units must hold full
   activation for 15 min from the start of the alert state
   ([SOGL Art. 156(9)](https://www.legislation.gov.uk/eur/2017/1485/article/156/adopted));
   the final CE minimum activation period is pending at ACER
   ([ACER-ELE-2026-007](https://www.acer.europa.eu/sites/default/files/documents/Media/News/Documents/Public-Notice-ACER-ELE-2026-007.pdf)).
6. **Non-delivery** (study choice, not an RTE rule): a product fails if the
   FCR power shortfall exceeds 1 % of R for at least 2 s in a row (RTE asks
   response to start within 2 s, Règles SSY 4.G.2). e^P is the power error
   over R (max and RMS); e^E is undelivered energy over R x product length (refinement proposal); not-ready
   time is the time in a product when a full activation held for 15 min in
   either direction would be a non-delivery (decision 9; a risk indicator:
   with E/R = 1 h this band is only ~36-66 % SOC, so drift alone counts);
   recovery time runs from the product's last shortfall to the first step
   back in that band, possibly in a later product (NaN without a shortfall;
   flagged if the run ends first); next-product availability
   is the largest R the end-of-product energy and power limits support for
   15 min.
7. **Community delivery** (study choice): fixed shares per product; each
   member's battery follows frequency locally with share_i·R and a saturated
   member is not covered by the others. The replay runs all members together,
   so per-second reallocation (option B) can be added later. RTE checks only
   the aggregate response of a reserve entity
   ([Règles SSY V02, ch. 4, art. 4.L.3.2.1](https://www.services-rte.com/fr/la-bibliotheque.html)), so B is allowed; fixed
   shares stay as the conservative baseline.
8. **Default shares**: proportional to each member's sustainable capacity
   c_i = q_i·min(P↑, P↓, E↑/15 min, E↓/15 min), recomputed at each product
   start; the replay also takes shares from the scheduler. Σ c_i is what
   these shares deliver; the summed P and E terms are an optimistic envelope.
9. **Readiness** (study choice): a battery or community is ready when a full
   activation held for 15 min would not be a non-delivery (decision 6): its
   shortfall, Σ_i max(0, share_i·R − c_i) for a community, stays within
   1 % of R. Requiring every member to hold its share made 50-member
   communities nearly always "not ready" under ordinary drift.
10. **French rules** (OEL PR #70): offers are whole MW, at least 1 MW
    ([Règles SSY V02, ch. 4, art. 4.H.3.2](https://www.services-rte.com/fr/la-bibliotheque.html)):
    rounded down in fixed-share replays, an integer step inside the 08:00
    rolling bidder. RTE's F2 and F4 checks
    ([art. 4.L.3.2.2](https://www.services-rte.com/fr/la-bibliotheque.html))
    run on every replay next to non-delivery: expected change from t0
    R·(a(t) − a(t0)), envelope with its 20 s first-order filter, deviation
    when outside minus q for more than 25 % of the window. F4: variations
    of more than 35 mHz within 10 s, 120 s window. F2: the same events
    (case 1) and excursions of at least 50 mHz for 120 s from the last
    50 Hz instant (case 2), 900 s window. Three deviations of one check in
    12 rolling months are notified. q defaults to 0 (V02 leaves it to the
    entity's metering) with 1 % of R as a sensitivity (reversed by
    decision 26: 1 % of R on 10 s samples, q = 0 as the sensitivity); the gain filter
    0.8 < K_est/K_th < 1.2 is skipped (the replay's gain is exact). F4 is
    kept although the replay responds instantly, so latency (centralised
    frequency every 10 s, art. 4.S.5.1) can be tested.
11. **Planner** (2026-12-09): a per-member linear program, new in OEL
    `control/`, instead of extending the robust FCR bidder. That bidder
    models one battery trading day-ahead energy, takes minutes per day on
    one thread, and on one pooled battery it is the optimistic virtual
    battery of decision 7; it stays as the single-battery reference.
    Variables per member and 15 min: charge, discharge, import, export;
    per member and product: reserve r_i,b with R_b = Σ_i r_i,b (shares
    r_i,b / R_b). Constraints: baseline ± r_i,b within power limits;
    energy holds r_i,b for 15 min both ways (RTE limited-energy rule).
    Uncertainty is an option of the same code: S = 1, Γ = 0 is
    deterministic (NOM, FIX, STAT, RL add the margin δ); Γ > 0 bounds
    cumulative activation (by time t at most min(Γ, t)·max committed
    r_i/η_d drained, mirror for filling; linear, more conservative than
    the robust bidder's exact form) for ROB; S > 1 scenarios with a
    shared first stage (R_b, shares) and CVaR on shortfall for SAA. All
    controllers are evaluated the same way on held-out real frequency,
    load, PV and prices. Build order: S = 1 with the Γ option first; SAA
    once the generators exist.
12. **Value** (2026-12-09, amended the same day): retail prices,
    netted over the community, all excluding tax (HT) so they compare with
    FCR revenue. In each 15 min, on member meters (import m_i, export x_i
    of net load; use behind a member's own meter is not billed), energy
    shared inside the community is s = min(Σ m_i, Σ x_i) and pays only
    the network charge for self-produced flows (the producer's payment is
    an internal transfer); Σ m_i − s is imported at the energy price and
    Σ x_i − s exported. (Corrected 2026-12-16 to the rule the planner has
    used since OEL PR #74; the earlier wording min(Σ load, Σ PV + battery
    discharge) also counted own use.) Objective: FCR revenue (accepted R_b × capacity price) −
    import price × import − network charge × shared PV + export price ×
    export; activation energy passes through the same meters. Residential
    regulated tariff from 1 Aug 2026, collective self-consumption version,
    ≤ 6 kVA, c€/kWh HT: Base 13.61 imported, 4.37 shared; HP/HC
    14.79 / 10.18 imported, 4.96 / 2.72 shared
    ([CRE 2026-147, annex B](https://www.cre.fr/fileadmin/Documents/Deliberations/2026/260715_2026-147_TRVE_Annexe_B.pdf),
    set by the [decision of 29 July 2026](https://www.legifrance.gouv.fr/jorf/id/JORFTEXT000054569470);
    taxes on shared flows not checked). Export at 1.1 c€/kWh HT for
    ≤ 9 kWc (surplus sale only), on injection net of individual and
    collective self-consumption, indexed 2 %/yr at each contract
    anniversary (constant within a study year), from 5 June 2026 (order
    art. 8, read 2026-12-09); paid only when the spot price is ≥ 0
    according to CRE 2026-92, not found in art. 8
    ([order of 1 June 2026](https://legifrance.gouv.fr/jorf/id/JORFTEXT000054190669),
    [CRE 2026-92](https://www.cre.fr/fileadmin/Documents/Deliberations/2026/290426_2026-92_Avis_S21.pdf));
    4 c€/kWh for older contracts as a sensitivity. Base is the main case
    and HP/HC a variant (HC hours are a site parameter); spot prices are a
    later sensitivity.
13. **Load and PV** (2026-12-09): load from Enedis fictitious residential
    curves (GAN output trained on meter data, experimental, Licence
    Ouverte 2.0; 30 min, mean power in W, 1 Nov 2023 – 29 Oct 2024):
    RES1 3–6 kVA (Base, 500 curves) is the main case, RES2 3–6 kVA
    (HP/HC, 500 curves) the variant
    (median 2020 and 3576 kWh/yr; curve sums match the published annual
    kWh, checked 2026-12-09)
    ([RES1 3–6](https://opendata.enedis.fr/data-fair/api/v1/datasets/3ket93wc3f10d6z-rym-eyn6),
    [RES2 3–6](https://opendata.enedis.fr/data-fair/api/v1/datasets/abqtc7nb39rpdemk0pm3ssbx),
    [per-curve annual kWh and ratios](https://opendata.enedis.fr/data-fair/api/v1/datasets/7qfw76boszg70pojeei4tvti)).
    Each member draws one curve, mapped onto the simulated date by week of
    year and weekday and held constant over each pair of 15-min steps.
    With one load year, training, validation and test are split by
    household (each curve in one set only): 50/25/25 (250/125/125 curves,
    fixed seed, 2026-12-12), so a 100-member test community still draws
    100 of 125 households and seeds differ (70/15/15 would leave 75).
    Load follows the local clock; PV is shifted by whole days in UTC (solar
    time). Tag `synthetic-calibrated`.
    PV from PVGIS hourly `seriescalc` (v5.3, SARAH3/ERA5, years
    2005–2023) at one site, Lyon (45.76° N, 4.84° E), 35° tilt, south,
    14 % losses: 1285 kWh/kWc in 2023
    ([PVGIS API](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/getting-started-pvgis/api-non-interactive-service_en)).
    Other years: 1257 (2005), 1270 (2014). Hourly values are stamped
    HH:10 UTC and are shifted to local time before interpolation.
    Same year as the simulated date when available, else a fixed map onto
    2005–2023; interpolated to 15 min; per-member kWc ≤ 9 (decision 12),
    orientation a parameter. Tag `observed-derived`. Limitation: load,
    PV, frequency (2012–2021) and prices come from different years, so
    weather correlation between load and PV is lost; one sensitivity
    keeps load and PV in the same months (Nov–Dec 2023).
14. **Forecasts** (2026-12-09): the planner runs once a day at 08:00 D-1,
    in 15-min steps, from 08:00 D-1 to the end of D. It submits the six
    offers R_b for D and re-plans the rest of D-1 with D-1's offers fixed,
    so the battery state at 00:00 D comes out of the plan (as in OEL's
    rolling 08:00 bidder). Only data available by 08:00 D-1 is used.
    Load per member: that household's average over its last 4 same
    weekdays, per 15 min; the first 4 weeks of the load year are not used
    for testing. PV: average of the other PVGIS years (2005–2023, the
    simulated year excluded), same hour, ±7 days; weaker than a weather
    forecast, so PV error is overstated (conservative). FCR capacity price:
    each block's price from the latest results known at 08:00 D-1 (day
    D-1's auction, published 08:30 D-2); the community is a price-taker
    and bids 0 €/MW, so the forecast only sets how much R to offer; price
    data source still to decide. Retail and export prices are known
    (decision 12). Frequency is not forecast: the plan assumes zero net
    activation; Γ (ROB) or scenarios (SAA) cover deviations (decision 11).
    SAA scenarios use forecast errors from training households and years
    only. Diagnostic: FIX with perfect load and PV (frequency still
    unknown), on the test set, splits the gap to PI into frequency and
    forecast parts; not a controller in the comparison.
15. **FCR price data** (2026-12-09): French settlement capacity price per
    4-h block from the FCR Cooperation results on regelleistung.net
    (daily from 1 Jul 2020, six blocks; column `FR_…` in 2020 and
    `FRANCE_SETTLEMENTCAPACITY_PRICE_[EUR/MW]` later), in EUR per MW per
    product duration ("the same settlement price per MW and per duration
    of product delivery (usually 4 hours)",
    [ENTSO-E FCR](https://www.entsoe.eu/network_codes/eb/fcr/);
    [results download](https://www.regelleistung.net/apps/cpp-publisher/api/v1/download/tenders/resultsoverview?date=2024-06-01&exportFormat=xlsx&market=CAPACITY&productTypes=FCR)).
    Licence unclear (the [imprint](https://www.regelleistung.net/en-us/Imprint)
    requires written permission to reproduce site content): a script
    downloads it into `data/`; raw prices are never committed nor put in
    `paper/`, only derived results (revenue, price statistics) with the
    source cited. Every data source of the study gets a download script so
    the data can be rebuilt. Main years Nov 2023 – Oct 2024, the same dates
    as the load (decision 13); 2020–2026 as a price-level sensitivity.
    Forecast for D: D-1's row (decision 14). Intended main source once
    checked: RTE data portal `balancing_capacity` v5, resource
    `procured_reserves` (reuse allowed with the source cited,
    [CGU art. 9](https://data.rte-france.com/cgu)); on 2026-12-09 the
    resource exists but returns HTTP 503, so fields, units and history
    are unchecked. Credentials in `.env` (gitignored): `RTE_CLIENT_ID`,
    `RTE_CLIENT_SECRET`.
16. **Community composition** (2026-12-09): main case, every member has
    load, PV and a battery (decision 4); sensitivity: a mixed community
    where 20 % have PV and a battery and the rest are load-only (17.6 % of
    new PV ≤ 36 kVA had storage in Q3 2026, 14–19 % over the last four
    quarters, from 3 % in Q1 2025,
    [Enedis connections by attribute](https://opendata.enedis.fr/datasets/evol_parc_trimestre_modalite),
    `stockage_existence`, computed 2026-12-09). PV per member 3, 6 or 9 kWc
    with equal chance (mean 6.0; new PV ≤ 36 kVA with storage averaged
    5.84–6.04 kWc per quarter since Q1 2025, same dataset; ≤ 9 kWc keeps
    the export tariff of decision 12). Battery 5, 10 or 15 kWh with equal
    chance, power C/2 capped at 6 kW (2.5, 5, 6 kW; mean 10 kWh, 4.5 kW).
    No French battery sizes were found; German figures bracket the mean:
    8.5 kWh per new solar home battery in 2024
    ([BSW-Solar](https://www.solarwirtschaft.de/datawall/uploads/2025/10/BSW-Solar_Faktenblatt_Stromspeicher.pdf)),
    about 11.1 kWh and 5.5 kW per new system ≤ 30 kW in 2025 (computed
    from the register totals reported by
    [pv magazine](https://www.pv-magazine.de/2026/01/06/weniger-neue-batteriespeicher-2025-installiert-aber-mit-mehr-kapazitaet/));
    both read through summaries, not the originals. Efficiency and SOC
    limits: decision 19.
    Sizes 10, 50 (main) and 100 members: French collective
    self-consumption operations average 11.4 participants (29,757 in 2,620
    operations, Q3 2026,
    [Enedis ACC](https://opendata.enedis.fr/datasets/autoconsommation-collective-maille-enedis)).
    One 50-member community offers roughly 200 kW, so a provider pools
    about five to reach 1 MW (item 3).
17. **Code layout** (2026-12-09): reusable adapters and the planner in OEL,
    study-specific forecasts, member draws, configs and runs here (see
    Code split). Bridge for credentials: OEL library functions take keys as
    arguments; `open_energy_lab.core.credentials.read_credentials(keys)`
    resolves them in the calling project (exported values first, then its
    `.env`, unrelated keys ignored, values never echoed). OEL's existing
    RTE example keeps its own stricter reader (an allowlist with tests).
    Every source has a download command so `data/` can be rebuilt. Order:
    OEL data adapters, study download command, OEL planner, then
    forecasts, member draws and the first SC/NOM/FIX runs.
18. **Frequency gaps and bad readings** (2026-12-11): the cleansed Zenodo
    files keep most missing and corrupted readings as NaN and leave further
    cleaning to the user
    ([record description](https://zenodo.org/records/5105820)). The unit is
    the day, as the replay resamples whole days (decision 6): gaps of at
    most N s are filled by linear interpolation; a day with a longer gap or
    an implausible reading is dropped; train, validation and test days are
    drawn from the kept days, and the kept share per year is reported.
    Filling every gap (B) is rejected because long gaps would become calm
    frequency and bias SOC and shortfall low; dropping any day with a NaN
    (C) is kept as a sensitivity. Set from a screen of the ten years:
    N = 5 min, and a reading is implausible when frequency moves more than
    0.1 Hz in 1 s. Almost all missing data comes in blocks of hours to
    weeks; N = 0 / 5 / 15 min keeps 2861 / 2936 / 2957 of 3287 full days,
    so 5 min recovers most of what 15 min would with a third of the
    interpolation. The 1 s step never exceeds 0.079 Hz in 2018-2021; steps
    of 0.3-0.96 Hz with 2-8 s excursions beyond ±0.2 Hz in 2012-2017 are
    glitches; the rule drops 86 days, all in 2012-2017. Check of the fill
    (artificial gaps cut into the clean days of 2018 and 2020, FCR
    activation compared): over a 5-min gap the net energy error is about
    half the true net energy (interpolation does not recover the gap), but
    small for the battery: 95th percentile 25 R·s and maximum 78 R·s, i.e.
    2.8 % and 8.7 % of the 15-min reserve (900 R·s). At 15 min these become
    114 and 300 R·s (13 % and 33 %). The fill always removes a little
    throughput, so losses are slightly underestimated. 2935 days kept
    (89 %; one 2014 day more is dropped because its gap touches midnight
    and cannot be filled from inside the day); 2015 keeps the fewest
    (263), mostly through long outages. The
    rule keeps the real system split of 8 Jan 2021 (North-West area down to 49.74 Hz, preliminary
    figure in
    [ENTSO-E's 2nd update](https://www.entsoe.eu/news/2021/01/26/system-separation-in-the-continental-europe-synchronous-area-on-8-january-2021-2nd-update/)).
19. **Battery efficiency and SOC window** (2026-12-12): 0.94 each way
    (about 0.88 AC to AC) and 5–95 % of the stated size. Lab tests of 22
    home systems
    ([HTW Berlin, Stromspeicher-Inspektion 2025](https://solar.htw-berlin.de/wp-content/uploads/HTW-Stromspeicher-Inspektion-2025.pdf)):
    battery efficiency 95.7 % on average (p. 26) and battery-to-AC 95.7 %
    over 21 systems (p. 29); charge, battery and discharge at about 95.7 %
    each give about 0.88 AC to AC, i.e. 0.94 each way (derived, not
    stated). Tesla's Powerwall 3 gives 89 % solar to battery to home or grid
    ([datasheet](https://energylibrary.tesla.com/docs/Public/EnergyStorage/Powerwall/3/Datasheet/en-uk/Powerwall-3-Datasheet-EN.pdf)).
    SOC: manufacturers allow about 5–97 % (RCT Power 7–97 %, BYD minimum
    5 %) and measured usable capacity is 2 points below the datasheet on
    average (HTW, p. 24); 5–95 % stays inside that with a small margin.
    Sensitivities: 0.95 each way, and 10–90 % (about 11 % less usable
    energy). Limitation: efficiency is lower at part load (HTW section
    2.4), which FCR's small setpoints reach often; a constant efficiency
    does not capture it.
20. **Forecast errors on day D** (2026-12-14): each member's battery
    absorbs its own forecast error in real time, as home batteries do:
    battery power = planned baseline + (actual − forecast net load) + FCR
    response. The correction is limited to the power left after the
    member's reserve (P − r_i) and stops at the SOC limits; the rest goes
    to the grid. No sharing of errors between members (decision 7). So
    forecast errors move the SOC and can cause non-delivery, which the
    margins (FIX, STAT, RL, Γ, scenarios) must cover. Rejected: grid takes
    all errors (battery follows the plan exactly), which would remove
    forecast uncertainty from FCR delivery. First forecast check (2023, 50
    test households, every 7th day): MAE/mean 0.70 per household load,
    0.17 community load, 0.41 community PV; PV is the larger error in kW
    and, being shared weather, does not shrink with community size.
21. **Frequency split and the rolling runner** (2026-12-14): frequency
    days (decision 18) for training 2012–2018, validation 2019, test
    1 Apr 2020 – 31 Mar 2021 (twelve months, the closest to the daily FCR
    auctions; Jan–Mar 2020 unused, keeping the sets apart). Kept days:
    2,249 training, 306 validation, 326 test. A simulated day D (Nov 2023
    – Oct 2024, decisions 13 and 15) gets the frequency of the same
    calendar date in the test window, or the nearest kept day if it was
    dropped (39 of 366 dates, at most 8 days away, so 39 test frequency
    days are used twice); 29 Feb maps to 28 Feb. Weekdays do not match.
    Each run starts at 50 % SOC with one warm-up day left out of the
    results, so a long period can run in monthly chunks (from 2026-12-16
    the warm-up also sells reserve for `period.warmup_days = 3` more
    days, so no chunk is scored from a mid-SOC restart). One base TOML per
    experiment (community, battery, controller and margin, dates) with
    command-line overrides; load and PV are held constant within each
    15-min step of the 1 s replay. First version: NOM only.
    Implementation choices (runner, 2026-12-14): FCR delivery is measured
    against the baseline the battery can still follow at that second, so a
    battery held at a SOC limit by its own load fails only in the direction
    FCR asks for; offers are continuous (the community is pooled by an
    aggregator to reach 1 MW, decision 10); an offer sold the day before
    that the batteries can no longer hold stays committed in the replay
    and the plan reports the unheld part (OEL PR #79, merged).
22. **What a margin δ means** (2026-12-15): the margin is the share of
    the capacity the batteries hold that is not sold. The planner keeps
    power and energy headroom for the held capacity H_b = R_b / (1 − δ_b)
    and offers R_b, so every reserve term in its headroom constraints is
    scaled by 1 / (1 − δ_b) (OEL PR #81). One δ covers power and energy;
    separate δ^P and δ^E stay a later option (`oel/papers/epita-refinement.md`).
    A block keeps the δ it was sold with. FIX runs each δ of the grid as
    `controller.name = "FIX"`, `controller.margin = δ`; NOM is δ = 0.
    Forecast-error corrections (decision 20) are clipped to P − H_b, not
    P − R_b, so the unsold headroom stays for FCR: clipped to P − R_b, a
    week check (4–10 Dec 2023, cn-06) had the batteries absorb more error
    as δ grew and sit at ≤ 6 % SOC 18 % of the time at δ = 0, 25 % at 0.1
    and 31 % at 0.3, with 27, 38 and 40 of 42 blocks non-delivered.
    Clipped to P − H_b, the same week gives 27, 28 and 31 non-delivered
    blocks and 18, 18 and 20 % of the time at ≤ 6 % SOC: the margin no
    longer hurts but barely helps, since failures come from energy drift
    between daily plans (worst e_p rises from about 2 % to 21 % over the
    week at every δ), which a power margin does not restore.
23. **Intraday re-planning** (2026-12-15): the FIX year showed failures
    come from energy drift between daily plans (Code split, FIX test
    year). The planner now runs every hour from the actual stored energy;
    the 08:00 solve is the hourly one that also sells D+1's blocks.
    (1) A re-plan may change the battery baselines and the shares of
    blocks not yet started (decision 8); shares of a running block stay
    fixed (decision 7) and offers sold stay fixed (no intraday FCR market).
    From 2026-12-16 the re-plan also keeps each member's reserve of a
    running block at its share (OEL `fixed_shares`); before, it could
    plan a different split than the replay used.
    (2) Cadence `controller.replan_hours = 1`; a December-week check
    compares 4 h, 1 h and 15 min before the year grid. (3) Forecasts: each
    re-plan adds the last hour's measured net-load error e per member to
    the 08:00 D-1 load forecast, faded with lead time k as w_k e; the
    decay is fitted on the training households (decision 13). Net load
    mixes load and PV errors, as the meter does. The week check also runs
    hourly re-plans without the update. (4) Each re-plan runs to the end
    of the current horizon with the end-of-horizon energy target of the
    last 08:00 plan, so drift within a day is recharged; that target
    resets at each 08:00, so a fixed end SOC (e.g. 50 %) is a later
    sensitivity check if drift carries across 08:00.
    Fitted decay τ = 3.6 h (w_k = exp(-k/τ), 250 training households,
    2023-11-02 to 2024-10-31). Week check (4-10 Dec 2023, 42 blocks,
    failed / undelivered kWh): daily 27 / 252, 4 h + update 6 / 27,
    1 h without update 3 / 17, 1 h + update 4 / 35, 15 min + update
    4 / 29. 15 min gains nothing over 1 h at about 4 times the solves, so
    the year runs hourly, with and without the update (Code split).
    From 2026-12-16 the weight is w_k = exp(-(k/a)^β), a = 3.82 h,
    β = 1.44 (same households and days): the exponential (β = 1) was too
    low at 1-3 h (0.76 against a measured 0.85 at 1 h) and too high after
    6 h; the two-parameter form is within 0.02 of the measured weight at
    every lead up to 12 h. In operation a and β would be refitted on the
    community's own rolling meter history; new members start from the
    pooled fit.
24. **Development on validation** (2026-12-16): since the runner
    (2026-12-14) every year run used the test households and test
    frequency days, and decisions 22-23 (margins, re-planning, forecast
    update, cadence) were chosen on those runs; the 31 Jan milestone asks
    for validation runs. The test-year numbers in Code split are
    exploratory. From now on development runs use `households =
    "validation"` and `frequency.set = "validation"` (2019, 306 kept
    days, so days repeat more than in test); the test year is rerun
    once, after the protocol is frozen (15 Feb). The decay τ (training
    households) and forecast errors are not affected.
    Validation runs: SC, NOM (daily), hourly without and with the update,
    and FIX δ ∈ {.05, .10, .15, .20, .30} on top of hourly + update
    (δ = 0 is hourly + update), 3 communities (seeds 0-2) of 50
    validation households, 12 monthly runs each: 324 runs on cn-03, the
    144 non-margin runs first.
    November starts on 3 Nov with a 1-day warm-up (not 3): FCR block
    prices start on 1 Nov 2023, so 3 warm-up days would need October prices.
    Results (2026-12-17, study c0d39d6, OEL 9356c02; mean ± sd over the 3
    communities; non-delivery on sold blocks with real load history;
    revenue before RTE penalties; gain = (FCR − bill) − SC's):

    | controller | non-delivery | undelivered kWh | FCR € | bill € | gain € |
    |---|---|---|---|---|---|
    | SC | – | 0 | 0 | −944 | 0 |
    | NOM (daily) | 63.3 ± 1.8 % | 12,188 | 8,293 | 3,657 | 3,692 ± 258 |
    | hourly, no update | 11.1 ± 0.6 % | 1,287 | 8,305 | 4,581 | 2,779 ± 197 |
    | hourly + update | 5.1 ± 0.4 % | 741 | 8,300 | 4,681 | 2,676 ± 204 |
    | δ = .05 | 4.7 ± 0.4 % | 606 | 7,880 | 4,429 | 2,507 ± 191 |
    | δ = .10 | 4.1 ± 0.3 % | 485 | 7,458 | 4,153 | 2,360 ± 175 |
    | δ = .15 | 3.6 ± 0.5 % | 367 | 7,040 | 3,903 | 2,193 ± 162 |
    | δ = .20 | 3.0 ± 0.3 % | 285 | 6,616 | 3,648 | 2,023 ± 164 |
    | δ = .30 | 2.7 ± 0.3 % | 169 | 5,770 | 3,138 | 1,688 ± 139 |

    The test-year ranking holds (test: 61, 9 and 5.5 %) in every
    community. The update halves non-delivery for about 100 € a year;
    each 0.05 of δ costs about 170 € and removes about 0.5 points.
    Without a penalty for non-delivery NOM gains most: the choice of
    controller and δ waits on the RTE penalty valuation.
25. **Valuing failures with RTE's rules** (2026-12-18): RTE does not
    price a failed block; its frequency rules
    ([CRE deliberation 2024-44, SSY rules](https://www.cre.fr/fileadmin/Documents/Deliberations/import/240229_2024-44_approbation_regles_SSY_Regles.pdf),
    in force in the study year) have two charges.
    (1) Declared shortfall (art. 4.M.3.1.3): per 15 min the provider pays
    |shortfall MW| × (P + max(0.2 P, |spot|)) / 4, P the marginal FCR
    price in €/MW/h, spot the French day-ahead price; the up/down weight
    a cancels for symmetric FCR. (2) Notified performance failures
    (art. 4.L.3.2, 4.M.4): 3 F2 (900 s) or F4 (120 s) deviations in 12
    rolling months are notified; 33 % of the reserve then counts as
    unavailable and 1.2 × P/4 × 33 % × scheduled MW is deducted per
    15 min until compliance is declared (start at most 60 days before
    notification; capped at 12 months of revenue).
    The study applies (1) to the reserve the last re-plan before a block
    leaves unheld, assumed declared and not waived as an unplanned
    outage, with ENTSO-E A44 hourly prices (OEL PR #86; study PR #20,
    `runner.shortfall_charge`; Nov 2023-Oct 2024 mean 54.6 €/MWh, 381
    negative hours). (2) waits: every controller has hundreds of F2/F4
    deviations a year (hourly + update about 540 F2 and 240 F4), so all
    would be notified at once; the deviation count is checked first.
    Validation year (mean ± sd over 3 communities, gain over SC):

    | controller | unheld MW·h | charge € | gain before € | gain after € |
    |---|---|---|---|---|
    | NOM (daily) | 100 | 6,659 | 3,692 | −2,967 ± 124 |
    | hourly, no update | 72 | 4,628 | 2,779 | −1,849 ± 116 |
    | hourly + update | 52 | 3,240 | 2,676 | −565 ± 107 |
    | δ = .05 | 46 | 2,864 | 2,507 | −357 ± 82 |
    | δ = .10 | 40 | 2,499 | 2,360 | −139 ± 40 |
    | δ = .15 | 34 | 2,149 | 2,193 | +44 ± 52 |
    | δ = .20 | 29 | 1,832 | 2,023 | +192 ± 87 |
    | δ = .30 | 21 | 1,299 | 1,688 | +389 ± 54 |

    A sold MW·h earns about 4.7 €; declared unheld it costs about 62 €,
    so 3 % unheld reserve outweighs the gain. The order reverses: the
    daily plan is worst and the largest margin tried is best, still
    rising at δ = 0.3. Next: δ = 0.4 and 0.5, and the planner's unheld
    weight (now a flat 100 €/kW) set from this charge.
26. **F2/F4 on RTE's telemetry** (2026-12-18): the validation runs gave
    hundreds of F2/F4 deviations a year for every controller (hourly +
    update, community 0: 536 of 2,577 F2 events and 235 of 1,432 F4),
    484 of the 536 F2 deviations in blocks without non-delivery, whose
    largest power error is 0 at the median (0.2 % of R at the 90th
    percentile). Two causes in the check, not in the batteries:
    (1) with q = 0 the comparison is exact, so a response summed over 50
    members, off by about 1e-13 kW from float rounding, is outside the
    envelope whenever its lower edge is the expected change; on 10
    validation frequency days an exact response summed this way gave 4 F2
    deviations in 63 events, none with a 1e-6 kW margin. (2) The check ran
    on every 1 s sample, while RTE measures each reserve entity with
    "une télémesure de puissance active au pas 10 secondes"
    ([SSY rules art. 4.F.2](https://www.cre.fr/fileadmin/Documents/Deliberations/import/240229_2024-44_approbation_regles_SSY_Regles.pdf)),
    so dips of a few seconds counted; RTE's thresholds also absorb
    "les incertitudes de mesure" and sampling errors (art. 4.L.3.3).
    OEL PR #88 checks the envelope every `telemetry_step_s` from t0 and
    always adds 1e-9 R to q; study PR #21 sets `[checks]`
    `telemetry_step_s = 10` and q = `quantisation_share` × R = 1 % of R
    (RTE gives no value; 1 % is the non-delivery tolerance), with q = 0
    as the sensitivity. The new counts come with the next cluster batch;
    RTE's deduction for notified failures is valued after it.
27. **Notified failures, valued as bounds** (2026-12-20): cluster batch 1
    (360 runs, study 1ffa9d1, OEL 61deebd) reran the validation year with
    the decision-26 check and added δ = 0.4 and 0.5. Revenue, bill and
    unheld reserve match decision 25 exactly. F2/F4 deviations a year
    (mean of 3 communities) fell from 579/239 to 15/5 for hourly + update,
    from 1,571/624 to 620/191 for NOM, and are 3.3/0 at δ = 0.4 and 2.7/0
    at δ = 0.5. Every remaining deviation at δ ≥ 0.4 is in a block that
    failed to deliver, on a few winter days (10 Jan 2024 alone has
    deviations in 27 of the 30 controller-community runs).
    Charge (1) for the new margins: δ = 0.4 unheld 14 MW·h, charge 908 €,
    gain 1,327 € before and +419 ± 70 € after; δ = 0.5 unheld 10 MW·h,
    charge 602 €, gain 946 € before and +344 ± 74 € after. Charge (1)
    alone peaks at δ ≈ 0.4; 0.3 to 0.5 lie within one sd.
    Charge (2) depends on when compliance is declared, which the rules do
    not fix, so it is given as bounds per community: lower 0 (declared at
    once); upper 1.2 × 33 % of revenue from 60 days before the third F2
    or F4 deviation of the year to its end (no declaration). Upper bound,
    mean over communities, and gain after both charges:

    | controller | notified (of 3) | charge (2) € | gain after (1)+(2) € |
    |---|---|---|---|
    | NOM (daily) | 3 | 3,284 | −6,251 |
    | hourly, no update | 3 | 3,289 | −5,138 |
    | hourly + update | 3 | 3,253 | −3,818 |
    | δ = .05 | 3 | 3,055 | −3,412 |
    | δ = .10 | 3 | 2,892 | −3,031 |
    | δ = .15 | 3 | 2,729 | −2,685 |
    | δ = .20 | 3 | 2,539 | −2,347 |
    | δ = .30 | 3 | 2,191 | −1,802 |
    | δ = .40 | 2 | 1,225 | −806 |
    | δ = .50 | 1 | 416 | −72 |

    Under the upper bound no controller gains over SC and the largest
    margin comes closest; under the lower bound δ = 0.4 is best. Either
    way the failures that matter are energy exhaustion on a few days with
    long one-sided frequency deviations, which a fixed δ covers only by
    cutting the offer every day. Next: an offer rule that sizes the 08:00
    offer to that risk.
28. **Energy buffer instead of a power margin** (2026-12-21): cluster
    batch 2 (108 runs, study d8fb0d9, OEL 61deebd) ran hourly + update
    with δ = 0 and the planner's existing energy buffer Γ
    (`controller.gamma_hours`: each member keeps T_min r + min(Γ, τ) r̄
    of energy above its floor and below its ceiling, τ the time since
    08:00 D-1, r̄ its largest reserve so far) at 0.25, 0.5 and 1.0 h.
    Validation year, mean ± sd over 3 communities, gain over SC (€):

    | controller | non-delivery | revenue | charge (1) | notified (of 3) | after (1) | after (1)+(2) upper |
    |---|---|---|---|---|---|---|
    | hourly + update | 5.1 % | 8,300 | 3,240 | 3 | −565 | −3,818 |
    | δ = .40 | 2.1 % | 4,925 | 908 | 2 | +419 ± 70 | −806 |
    | δ = .50 | 1.8 % | 4,083 | 602 | 1 | +344 ± 74 | −72 |
    | Γ = 0.25 h | 1.0 % | 8,236 | 2,063 | 3 | +597 ± 104 | −2,554 |
    | Γ = 0.5 h | 0.3 % | 7,955 | 980 | 0 | +1,658 ± 163 | +1,658 ± 163 |
    | Γ = 1.0 h | 0.2 % | 5,529 | 62 | 0 | +1,242 ± 266 | +1,242 ± 266 |

    Γ = 0.5 h keeps 96 % of the revenue, cuts non-delivery from 5.1 to
    0.3 % and is the first controller that gains over SC under the upper
    bound of charge (2): keeping energy targets the failures (energy
    exhaustion on long one-sided deviations) where δ cut power in every
    block. Its F2/F4 deviations are 1-2 F2 and 1 F4 per community, all on
    10 Jan 2024. RTE counts each criterion on its own: "au moins trois
    fois sur une durée de 12 Mois glissants" (SSY art. 4.L.3.2.2.2.2 for
    F2; art. 4.L.3.2.2.4.3 for F4, where three deviations raise an alert
    that becomes a notification once confirmed by the provider or by tests
    within 6 months), so no community is notified. Hourly + update with Γ
    replaces FIX δ as the candidate controller; a refinement batch
    (Γ = 0.375, 0.625, 0.75 h) runs before the choice is frozen.
29. **Energy buffer frozen at Γ = 0.75 h** (2026-12-21): the refinement
    batch (108 runs, study d8fb0d9, OEL 61deebd) added Γ = 0.375, 0.625
    and 0.75 h. Validation year, mean ± sd over 3 communities, gain over
    SC after both charges (upper bound of (2)):

    | Γ | non-delivery | revenue € | notified (of 3) | max F2/F4 per community | gain after (1)+(2) € |
    |---|---|---|---|---|---|
    | 0.25 h | 1.0 % | 8,236 | 3 | | −2,554 ± 122 |
    | 0.375 h | 0.4 % | 8,148 | 1 | | +424 ± 1,749 |
    | 0.5 h | 0.3 % | 7,955 | 0 | 2 / 1 | +1,658 ± 163 |
    | 0.625 h | 0.2 % | 7,507 | 0 | 1 / 1 | +1,876 ± 207 |
    | 0.75 h | 0.1 % | 6,819 | 0 | 0 / 0 | +1,800 ± 230 |
    | 1.0 h | 0.2 % | 5,529 | 0 | | +1,242 ± 266 |

    A notification is a cliff (about 3,000 € a year for one community),
    and the deviations come almost all from one day (10 Jan 2024).
    0.625 and 0.75 h differ by 76 €, within one sd; 0.75 h is the only
    value with no F2/F4 deviation in any community, so it keeps the most
    distance from the threshold in a harder test year. Frozen protocol
    for the test year: hourly re-planning with the forecast update,
    δ = 0, Γ = 0.75 h (`configs/base.toml`, study PR #22). Reference
    controllers (SC, daily plan, no buffer, δ) are run with
    `controller.gamma_hours=0`.
30. **Pooled planner scaling** (2026-12-21, measurement for the
    multi-community design): one 40 h solve of the community planner with
    N members, built by tiling a 50-member validation problem (each copy's
    load and PV scaled by U(0.9, 1.1)), Γ = 0.75 h, the runner's solver
    (HiGHS interior point with crossover), 1 thread, on the shared server:

    | members | ≈ communities | solve | peak memory | offer |
    |---|---|---|---|---|
    | 50 | 1 | 9.5 s | 0.2 GB | 1.1 MW |
    | 250 | 5 | 129 s | 0.5 GB | 5.7 MW |
    | 500 | 10 | 938 s | 0.9 GB | 11.4 MW |
    | 1,000 | 20 | > 300 s (OEL default limit; not rerun) | | |

    Time grows about n^1.6 from 50 to 250 members and n^2.9 from 250 to
    500, so 1,000 members would take about 2 h by extrapolation. One
    central plan for a pool near 1 MW fits an hourly re-plan only just,
    and not a larger pool or a shorter cadence. Multi-community
    coordination therefore needs decomposition (per-community MPC with a
    coordination step) or a learned coordinator; central MPC at 250
    members is the reference for both. Not tried: more threads, primal
    simplex, real households from different communities.
31. **Test year** (2026-12-22): the frozen protocol (decision 29) and
    its references were run once on the test households and test
    frequency days: 5 communities (seeds 0-4) of 50, 3 Nov 2023 - 31 Oct
    2024 (364 days), 360 runs, study 649a344. Mean ± sd over
    communities, gain over SC (€ a year):

    | controller | non-delivery | revenue | F2/F4 dev. | notified (of 5) | after (1) | after (1)+(2) upper |
    |---|---|---|---|---|---|---|
    | frozen: hourly + update, Γ = 0.75 h | 0.1 % | 6,662 | 0 / 0 | 0 | +2,026 ± 209 | +2,026 ± 209 |
    | δ = 0.4 | 1.8 % | 4,836 | 6.0 / 1.4 | 5 | +729 ± 101 | −872 ± 175 |
    | hourly + update | 4.3 % | 8,199 | 15.8 / 2.2 | 5 | +184 ± 218 | −3,063 ± 343 |
    | hourly, no update | 9.7 % | 8,207 | 30.0 / 3.6 | 5 | −690 ± 206 | −3,940 ± 350 |
    | daily plan | 60.4 % | 8,198 | 489 / 128 | 5 | −2,796 ± 228 | −6,043 ± 325 |

    Paired two-way cluster bootstrap (spec "Experiment sizes"): daily
    gain after charge (1), resampling the 364 days and the 5 communities
    independently, 10,000 resamples, 95 % percentile intervals of the
    annual difference. Charge (2) is annual, so it is reported as the
    notified count above, not resampled.

    | frozen minus | difference € a year | 95 % interval |
    |---|---|---|
    | SC | +2,026 | [1,640, 2,660] |
    | δ = 0.4 | +1,298 | [1,080, 1,618] |
    | hourly + update | +1,842 | [1,247, 2,411] |
    | hourly, no update | +2,716 | [2,172, 4,015] |
    | daily plan | +4,822 | [3,915, 5,514] |

    The frozen controller beats every reference with all intervals above
    zero, confirms validation (+1,800 ± 230) at about 40 € per household
    a year, and is the only controller with no F2/F4 deviation and no
    notification; every reference is notified in all 5 communities.
