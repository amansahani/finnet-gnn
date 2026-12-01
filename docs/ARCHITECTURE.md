# Architecture

## Request path

```text
TCP client
  |
  v
2-byte big-endian length + ISO-8583 payload
  |
  v
GatewayServer (asyncio; optional uvloop)
  |
  v
ISO8583Codec (MTI, bitmap, fields, PAN tokenisation)
  |
  v
GatewayEngine
  +-- FlowTelemetry
  +-- DynamicTransactionGraph
  +-- RiskScorer -> RelationalSAGEConv layers -> risk head
  |
  v
PolicyEngine
  +-- token bucket / repeat-offender check
  +-- quarantine store
  +-- FirewallAdapter (audit | pf | iptables)
  |
  v
ISO 0210 response and/or socket close; optional upstream relay
```

### L4 server

`src/finnet/server.py` uses `asyncio.start_server`, accepts at most `server.max_connections`, reads exactly two length bytes and then exactly the payload length, rejects empty or oversized frames, applies idle and request timeouts, and isolates a bad socket from other connections. It installs `uvloop` when available unless `server.use_uvloop=false`. Inline inference is the default; a worker-thread mode is available.

### ISO-8583

`src/finnet/iso8583.py` implements a practical subset: four-digit MTI, primary and secondary bitmaps, fixed, LLVAR, LLLVAR, and binary fields, field-length checks, unknown-field rejection, trailing-byte rejection, `0200 -> 0210`, response code field 39, and test source-network field 61. It is not a complete ISO-8583 implementation.

Card identifiers used by the graph are stable keyed HMAC-SHA256 pseudonyms. The default salt is a development value and must be replaced. Raw PANs, CVV, PIN, and tracks are not model features and must not be logged. Protocol fields still need appropriate security controls.

### Telemetry

`src/finnet/telemetry.py` keeps a bounded table keyed by `(subnet, device)`. Per flow it computes inter-arrival time, EWMA jitter, burst velocity, arrival rate, byte entropy, RTT estimate, age, count, and mean payload size. RTT is an application proxy unless a trusted upstream supplies a measurement. Untrusted client timestamps are clamped. `server.trust_client_subnet` is test-only; production uses the socket peer address.

### Dynamic graph

`src/finnet/graph.py` stores `SUBNET`, `DEVICE`, `CARD`, `MERCHANT`, and `TRANSACTION` nodes. Four persistent entities are linked and connected to a transient transaction hub. Seven undirected message-passing relations are used:

1. subnet-device;
2. device-card;
3. card-merchant;
4. transaction-subnet;
5. transaction-device;
6. transaction-card;
7. transaction-merchant.

Entity fan-out sets, repeat counts, TTL pruning, entity caps, and transaction caps bound memory. Community tracking is approximate after deletions. `snapshot()` exports a detached 2-hop neighbourhood, at most 128 nodes by default, re-indexed locally. Original entity IDs are not model features. Unseen entities can therefore be scored inductively.

## ML architecture

The same `TransactionEvent` schema feeds offline training and online serving. The ML path is separate from the TCP path so a checkpoint trained on any adapter can be served through the same ISO gateway.

```mermaid
flowchart LR
    subgraph OFFLINE[Offline training]
        A["Synthetic generator<br/>IEEE-CIS / PaySim / ULB CSV"] --> B["TransactionEvent"]
        B --> C["Temporal or entity split"]
        C --> D["Time-ordered graph replay"]
        D --> E["Snapshot sampler<br/>fraud retained, normal capped"]
        E --> F["Train samples"]
        E --> G["Test samples"]
        F --> H["RiskGNN training<br/>BCEWithLogits + pos_weight"]
        H --> I["Checkpoint + report JSON"]
        F --> J["57-feature structural matrix"]
        G --> J
        J --> K["Classical baselines<br/>logistic, HistGB, LightGBM, XGBoost, CatBoost"]
        K --> L["AP / ROC-AUC / cost / bootstrap"]
    end

    subgraph ONLINE[Online serving]
        M["ISO-8583 0200 over TCP"] --> N["GatewayServer + codec"]
        N --> O["GatewayEngine"]
        O --> P["FlowTelemetry"]
        O --> Q["DynamicTransactionGraph"]
        P --> Q
        Q --> R["GraphSnapshot"]
        R --> S["RiskScorer"]
        S --> T["Optional JSON calibrator"]
        T --> U["PolicyEngine"]
        U --> V["ISO 0210 response<br/>throttle / quarantine / close"]
    end

    I --> S
```

`scripts/champion_study.py`, `scripts/gnn_tune.py`, and `scripts/ensemble_bootstrap.py` reuse this path and keep generated artifacts under `artifacts/`. Mermaid source stays readable if the viewer does not render diagrams.

### Model

`src/finnet/model.py` defines `RiskGNN`. Each `RelationalSAGEConv` layer combines self features with relation-aware mean neighbour aggregation, relation embeddings, edge weights, optional risk gating, layer normalisation, and ReLU. The default has two layers, hidden width 64, five node-type embeddings, seven relations, 24 inputs per node, and a transaction-level classification head. Optional Time2Vec and history-GRU variants exist but are off by default. `scorer.py` uses CPU inference by default and a deterministic heuristic fallback if the checkpoint is unavailable, inference fails, or the time budget is exceeded. `risk_cascade.py` can add a second local model for uncertain cases.

### GNN architecture

```mermaid
flowchart TD
    X["GraphSnapshot x<br/>N nodes x 24 features"] --> IN["Input projection<br/>Linear 24 to H"]
    TY["node_types<br/>5 node types"] --> TE["Type embedding<br/>Embedding 5 to H"]
    IN --> H0["LayerNorm + ReLU + dropout"]
    TE --> H0
    TP["time_phase"] -.-> TV["Optional Time2Vec"]
    TV -.-> H0

    H0 --> L1["RelationalSAGEConv 1"]
    L1 --> R1["Residual add"]
    R1 --> L2["RelationalSAGEConv 2"]
    L2 --> R2["Residual add"]
    R2 --> TG["Target embedding<br/>select target_index"]

    HIS["Optional history GRU<br/>8 steps x 6 features"] -.-> FUSE["Add projected memory"]
    TG --> FUSE
    FUSE --> HEAD["Classifier<br/>Linear, ReLU, dropout, Linear"]
    HEAD --> LOGIT["logit"]
    LOGIT --> SIG["sigmoid"]
    SIG --> RISK["risk score in 0..1"]

    subgraph CONV["Inside each RelationalSAGEConv"]
        direction TB
        HIN["h"] --> SELF["self_lin h"]
        HIN --> SRC["source-node h"]
        ER["edge_type"] --> REL["relation embedding"]
        SRC --> NEI["neigh_lin h + relation embedding"]
        REL --> NEI
        EW["edge_weight<br/>clamped 0.05..1"] --> MUL
        NEI --> MUL
        RG["Optional risk gate<br/>from x[:, 4]"] -.-> MUL
        MUL --> MEAN["Mean aggregation<br/>index_add_ by destination"]
        SELF --> SUM["self + neighbour mean + bias"]
        MEAN --> SUM
        SUM --> LN["LayerNorm -> ReLU -> Dropout"]
    end
```

Default settings use two layers, hidden width 64, seven relation embeddings, and no Time2Vec, risk gate, history GRU, or cascade. Dashed arrows are optional paths. Original graph node IDs, transaction labels, and future outcomes are not inputs to the model.

### 24-feature schema

`src/finnet/features.py` defines `NODE_FEATURE_NAMES`. Features are:

- entity: `degree_log`, `tx_count_log`, `recency_s_log`, `avg_amount_log`, `risk_ewma`, `distinct_counterparts_log`, `blocked`, `tenure_s_log`;
- transaction/network: `amount_log`, `hour_sin`, `hour_cos`, `interarrival_ms_log`, `jitter_ms_log`, `burst_velocity_log`, `arrival_rate_log`, `payload_entropy`, `rtt_ms_log`;
- topology/newness: `new_subnet`, `new_device`, `new_card`, `new_merchant`, `subnet_card_fanout_log`, `device_card_fanout_log`, `card_merchant_fanout_log`.

Risk feedback uses a label-free heuristic, not a future fraud label. Offline replay does not use future events to construct a transaction snapshot.

### Policy

`src/finnet/policy.py` clamps risk to `[0,1]` and applies defaults in this order:

| Condition | Action | ISO response | Effect |
|---|---|---|---|
| score >= 0.96 | `TERMINATE` | none | quarantine and close socket |
| score >= 0.86 | `QUARANTINE` | `05` | quarantine, respond, close socket |
| score >= 0.78 | `SOFT_DECLINE` | `05` | respond without blocking socket |
| score >= 0.60 | `THROTTLE` | `96` | token bucket and delay; repeat offenders can escalate |
| score >= 0.55 | `REVIEW` | `05` | defer to analyst |
| score >= 0.45 | `STEP_UP` | `05` | require customer authentication |
| otherwise | `ALLOW` | `00` | authorise/forward |

Defaults are token capacity 20, refill 6/s, throttle penalty 40 ms, quarantine TTL 300 s, 60 s violation window, and 4 violations before repeat-offender quarantine. Bucket exhaustion can terminate a subnet. `allow_threshold` exists in configuration but effective allow is `score < step_up_threshold`. `policy.shadow_mode` records actions while forcing served `ALLOW`. `policy.fail_open_on_timeout` defaults to lab-permissive behaviour and must be false for production. OS firewall mutation is opt-in; in-process quarantine is authoritative.

### Training and evaluation

`src/finnet/training.py` sorts events by timestamp, performs temporal splitting by default, supports card/device/merchant holdouts, replays history, applies optional rejection weighting, samples snapshots, and trains with binary cross-entropy. `pos_weight = min(20, normal/fraud)`. `evaluation.py` computes AP, ROC-AUC, Brier, log loss, calibration, confusion, cost, review-budget, community, and per-attack metrics where available. `baselines.py` compares GNNs with logistic regression, histogram gradient boosting, LightGBM, XGBoost, and CatBoost on 57 structural snapshot features; the GNN uses 24 node features per graph node.

`calibration.py` writes JSON calibrators with no pickle loading. `attacks.py` runs constrained evasive transformations. `scripts/champion_study.py` is a synthetic multi-seed benchmark. `scripts/gnn_tune.py` tunes on validation while sealing test. `scripts/ensemble_bootstrap.py` evaluates fixed probability, logit, and rank ensembles with 1,000 bootstrap resamples. Ensemble members and thresholds are not selected from test scores. The operating points in `PERFORMANCE.md` are diagnostic; production thresholds must be chosen on validation data.

## Dataset boundary

Online serving and offline training share `TransactionEvent`. The default offline source is generated synthetic data. Optional adapters read local IEEE-CIS, PaySim, or ULB CSVs. The currently verified full original ULB source has 284,807 events and SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`; it is not committed. ULB/PaySim fields not present in the source are not invented, and derived subnets, devices, merchants, and cards are pseudo-entities. Measured results distinguish synthetic, original external, and online test data. See `DATASET.md`, `PERFORMANCE.md`, and `../sources.md`.

## Concurrency and latency

Flow state and quarantine tables use locks. Graph snapshots are detached. By default scoring runs inline on the event loop, avoiding thread-pool queueing; PyTorch uses one intra-op thread. Worker-thread inference is optional. The scorer measures elapsed inference and applies fallback when over `model.inference_budget_ms` (default 20 ms). `metrics.py` records p50/p95/p99 in-memory. No strict end-to-end socket latency guarantee is made.

## Privacy and scope

No real-world performance is claimed from synthetic tests. No PCI-DSS, EMV, HSM, network-token, acquirer, or regulatory certification is claimed. No OS firewall rule is created unless explicitly enabled. TLS/mTLS, replay protection, and FinNet HMAC sidecar checks are optional code paths, not proof of a complete security review.
