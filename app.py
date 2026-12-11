"""FedSynAI live dashboard.   streamlit run app.py
Tabs read the stored experiment results (site/data.json, built by scripts/build_site.py); the 'Run it live' tab trains for real."""
import json, os, sys
import pandas as pd, streamlit as st
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
st.set_page_config(page_title="FedSynAI", page_icon="🔐", layout="wide")


@st.cache_data(show_spinner=False)
def load():
    p = os.path.join(ROOT, "site", "data.json")
    return json.load(open(p)) if os.path.exists(p) else None


@st.cache_resource(show_spinner="Preparing the Adult dataset…")
def prep(seed=42):
    from fedsynai.data import prepare
    return prepare("adult", seed)


D = load()
st.title("🔐 FedSynAI")
st.caption("Privacy-preserving collaborative AI: federated learning + synthetic data + secure aggregation + differential privacy · BMSIT&M AIML · BAI506")
T = st.tabs(["Run it live", "Experiments", "Privacy & attacks", "Synthetic data", "Deployed model"])

with T[0]:
    st.markdown("Train a federated model **for real** (Adult income data, 4 clients). Pick the protections and compare with the centralized reference.")
    c = st.columns(6)
    alpha = c[0].select_slider("Skew (α, low = skewed)", [0.1, 0.3, 0.5, 1.0, 5.0], value=0.5)
    rounds = c[1].slider("Rounds", 3, 20, 8)
    syn = c[2].checkbox("Synthetic calibration", True)
    sec = c[3].checkbox("Secure aggregation")
    dp = c[4].checkbox("DP-SGD")
    eps = c[5].select_slider("ε per client", [1, 3, 8], value=8, disabled=not dp)
    if st.button("Train", type="primary"):
        from fedsynai.data import partition, describe_partition
        from fedsynai.fl import train_federated
        from fedsynai.fedgen import train_federated_generator
        from fedsynai.attacks import shadow_mia
        P = prep(); parts = partition(P.y_train, 4, alpha, 42, min_size=100)
        st.dataframe(describe_partition(parts, P.y_train).style.format({"positive_rate": "{:.1%}"}), width="stretch")
        kw = dict(rounds=rounds, seed=42, weighting="uniform" if (syn or sec) else "size")
        if syn:
            with st.spinner("Training the federated generator…"):
                g, _ = train_federated_generator(P, parts, rounds=10, seed=42)
            kw["server_syn"] = g.sample(8000, P.pos_rate, seed=7)
        if dp:
            kw.update(dp={"mode": "dpsgd", "eps": eps, "clip": 1.0}, lr=3e-3)
        with st.spinner("Federated training…"):
            m, h, info = train_federated(P, parts, secure=sec, **kw)
        d = pd.DataFrame(h).set_index("round")
        a, b = st.columns(2); a.line_chart(d[["f1", "auc", "accuracy"]]); b.line_chart(d[["comm_mb"]])
        k = st.columns(5); l = h[-1]
        k[0].metric("Accuracy", f"{l['accuracy']:.3f}"); k[1].metric("F1", f"{l['f1']:.3f}"); k[2].metric("AUC", f"{l['auc']:.3f}")
        k[3].metric("Comm. MB", f"{info['comm_bytes']/1e6:.1f}"); k[4].metric("ε", f"{info['epsilon']:.1f}" if "epsilon" in info else "∞")

with T[1]:
    if D and D.get("main"):
        A = D["main"]["agg"]
        df = pd.DataFrame([{"run": k, "description": v["desc"], "accuracy": v["accuracy"]["m"], "f1": v["f1"]["m"], "auc": v["auc"]["m"],
                            "epsilon": (v.get("epsilon_total") or v.get("epsilon") or {}).get("m"), "comm_MB": (v.get("comm_mb") or {}).get("m"), "seeds": v["n"]} for k, v in A.items()])
        st.dataframe(df.style.format({"accuracy": "{:.3f}", "f1": "{:.3f}", "auc": "{:.3f}", "epsilon": "{:.1f}", "comm_MB": "{:.1f}"}, na_rep="∞/–"), hide_index=True, width="stretch")
        st.bar_chart(df.set_index("run")[["f1", "auc"]])
        for key, title in (("alpha", "Heterogeneity sweep"), ("scale", "Scaling clients"), ("robust", "Poisoned clients")):
            if D.get(key):
                st.subheader(title); st.dataframe(pd.DataFrame(D[key]), hide_index=True, width="stretch")
    else:
        st.info("Run scripts/run_stage.py and scripts/build_site.py first.")

with T[2]:
    if D and D.get("privacy"):
        P_ = D["privacy"]
        st.subheader("Membership inference (0.5 = no leakage)"); st.dataframe(pd.DataFrame(P_["mia"]), hide_index=True, width="stretch")
        gi = P_["gi"]["defences"]
        st.subheader("Gradient inversion: similarity of rebuilt record to the real one")
        st.dataframe(pd.DataFrame({d: {f"batch {b}": v["cosine"] for b, v in vals.items()} for d, vals in gi.items()}).style.format("{:.2f}"), width="stretch")

with T[3]:
    if D and D.get("privacy"):
        st.dataframe(pd.DataFrame(D["privacy"]["synthetic"]).drop(columns=["per_column"]), hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame(D["privacy"]["sample_records"]), hide_index=True, width="stretch")

with T[4]:
    import numpy as np, torch, joblib
    from fedsynai.model import MLP
    mp = os.path.join(ROOT, "models")
    if os.path.exists(os.path.join(mp, "fedsynai_adult.pt")):
        ck = torch.load(os.path.join(mp, "fedsynai_adult.pt"), weights_only=False)
        model = MLP(ck["n_features"], tuple(ck["hidden"])); model.load_state_dict(ck["state"]); model.eval()
        pre = joblib.load(os.path.join(mp, "preprocess.joblib"))
        st.json(json.load(open(os.path.join(mp, "model_card.json")))["metrics_test"])
        a, b, c2 = st.columns(3)
        row = {"age": a.slider("Age", 17, 90, 39), "educational-num": a.slider("Education years", 1, 16, 13), "hours-per-week": a.slider("Hours/week", 1, 99, 40),
               "capital-gain": b.number_input("Capital gain", 0, 99999, 0), "capital-loss": 0,
               "workclass": b.selectbox("Work class", ["Private", "Self-emp-not-inc", "Local-gov", "State-gov", "Federal-gov"]),
               "education": "Bachelors", "marital-status": b.selectbox("Marital status", ["Married-civ-spouse", "Never-married", "Divorced"]),
               "occupation": c2.selectbox("Occupation", ["Prof-specialty", "Exec-managerial", "Sales", "Craft-repair", "Adm-clerical", "Other-service"]),
               "relationship": c2.selectbox("Relationship", ["Husband", "Not-in-family", "Own-child", "Wife"]), "race": "White", "gender": c2.selectbox("Gender", ["Male", "Female"]), "native-country": "United-States"}
        X = torch.as_tensor(pre["transformer"].transform(pd.DataFrame([row])[pre["spec_columns"]]).astype(np.float32))
        with torch.no_grad():
            p = torch.sigmoid(model(X)).item()
        st.metric("Probability income > $50K", f"{p:.1%}")
    else:
        st.info("Run scripts/train_final.py to export the model.")
