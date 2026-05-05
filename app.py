import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Customer Segmentation", layout="wide")

plt.rcParams.update({
    "figure.dpi":      60,
    "font.size":       8,
    "axes.titlesize":  9,
    "axes.labelsize":  8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
})

# ── Constants ──────────────────────────────────────────────
CSV_PATH = "Mall_Customers.csv"
COLORS   = ["#e6194b","#3cb44b","#4363d8","#f58231",
             "#911eb4","#42d4f4","#f032e6","#bfef45"]

# ── Helpers ────────────────────────────────────────────────
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def run_cluster(algo, X_sc, k, eps, min_s, link):
    if algo == "K-Means":
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
    elif algo == "DBSCAN":
        model = DBSCAN(eps=eps, min_samples=min_s)
    else:
        model = AgglomerativeClustering(n_clusters=k, linkage=link)
    return model.fit_predict(X_sc)


def get_metrics(X_sc, lbls):
    valid = lbls >= 0
    if len(np.unique(lbls[valid])) < 2:
        return None
    return {
        "Silhouette":        round(silhouette_score(X_sc[valid], lbls[valid]), 3),
        "Davies-Bouldin":    round(davies_bouldin_score(X_sc[valid], lbls[valid]), 3),
        "Calinski-Harabasz": round(calinski_harabasz_score(X_sc[valid], lbls[valid]), 1),
    }


# ── Load data ──────────────────────────────────────────────
try:
    df = load_data(CSV_PATH)
except FileNotFoundError:
    st.error(f"Could not find `{CSV_PATH}`. Place it in the same folder as `app.py`.")
    st.stop()

num_cols      = df.select_dtypes(include=np.number).columns.tolist()
feat_defaults = [c for c in num_cols if "id" not in c.lower()]

# ── Title ──────────────────────────────────────────────────
st.title("🛍️ Mall Customer Segmentation")
st.write("Unsupervised ML clustering on mall customer data.")
st.divider()

# ── Controls ───────────────────────────────────────────────
c1, c2, c3 = st.columns([1, 2, 2])

with c1:
    algo = st.selectbox("Algorithm", ["K-Means", "DBSCAN", "Hierarchical"])

with c2:
    feature_cols = st.multiselect(
        "Features to cluster on",
        options=feat_defaults,
        default=feat_defaults[:3] if len(feat_defaults) >= 3 else feat_defaults,
    )

with c3:
    p1, p2 = st.columns(2)
    params = {}
    if algo == "K-Means":
        params["k"] = p1.slider("Clusters (k)", 2, 10, 5)
    elif algo == "DBSCAN":
        params["eps"]         = p1.slider("Epsilon", 0.1, 3.0, 0.5, step=0.05)
        params["min_samples"] = p2.slider("Min Samples", 2, 20, 5)
    else:
        params["k"]       = p1.slider("Clusters (k)", 2, 10, 5)
        params["linkage"] = p2.selectbox("Linkage", ["ward", "complete", "average", "single"])

run_btn = st.button("Run Segmentation", type="primary")
st.divider()

# ── Tabs ───────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Clustering", "Analysis", "Data"])

# ══ TAB 1 — OVERVIEW ══════════════════════════════════════
with tab1:
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Total Customers", len(df))
    col_b.metric("Features", len(num_cols))
    col_c.metric("Male",   int((df["Genre"] == "Male").sum())   if "Genre" in df.columns else "—")
    col_d.metric("Female", int((df["Genre"] == "Female").sum()) if "Genre" in df.columns else "—")

    ov1, ov2 = st.columns(2)
    with ov1:
        st.subheader("Feature Distribution")
        sel = st.selectbox("Select feature", feat_defaults)
        fig, ax = plt.subplots(figsize=(3, 2))
        ax.hist(df[sel].dropna(), bins=20, color="#4363d8", edgecolor="white", alpha=0.85)
        ax.set_xlabel(sel); ax.set_ylabel("Count"); ax.set_title(sel)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with ov2:
        st.subheader("Correlation Matrix")
        fig2, ax2 = plt.subplots(figsize=(3, 2))
        corr = df[feat_defaults].corr()
        sns.heatmap(corr, ax=ax2, annot=True, fmt=".2f",
                    cmap="coolwarm", linewidths=0.5,
                    mask=np.triu(np.ones_like(corr, dtype=bool)))
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


# ══ TAB 2 — CLUSTERING ════════════════════════════════════
with tab2:
    if not feature_cols:
        st.warning("Select at least 2 features above.")
    else:
        X    = df[feature_cols].dropna().values
        X_sc = StandardScaler().fit_transform(X)

        # Elbow for K-Means
        if algo == "K-Means":
            with st.expander("Elbow & Silhouette Analysis"):
                ks = range(2, min(11, len(X)))
                inertias, sils = [], []
                for k in ks:
                    m = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_sc)
                    inertias.append(m.inertia_)
                    sils.append(silhouette_score(X_sc, m.labels_))
                fig_e, (ax_e1, ax_e2) = plt.subplots(1, 2, figsize=(5, 2))
                ax_e1.plot(ks, inertias, marker="o"); ax_e1.set_title("Inertia (Elbow)"); ax_e1.set_xlabel("k")
                ax_e2.plot(ks, sils, marker="o", color="green"); ax_e2.set_title("Silhouette Score"); ax_e2.set_xlabel("k")
                fig_e.tight_layout()
                st.pyplot(fig_e)
                plt.close(fig_e)

        # Run clustering
        if run_btn or "labels_" not in st.session_state:
            lbls = run_cluster(
                algo, X_sc,
                k    =params.get("k", 5),
                eps  =params.get("eps", 0.5),
                min_s=params.get("min_samples", 5),
                link =params.get("linkage", "ward"),
            )
            st.session_state.update({
                "labels_": lbls,
                "X_sc_":   X_sc,
                "fcols_":  feature_cols,
                "idx_":    df[feature_cols].dropna().index,
            })
        else:
            lbls = st.session_state["labels_"]
            X_sc = st.session_state["X_sc_"]

        # Metrics
        n_cl  = len(set(lbls)) - (1 if -1 in lbls else 0)
        noise = int((lbls == -1).sum())
        met   = get_metrics(X_sc, lbls)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Clusters", n_cl)
        m2.metric("Noise pts", noise)
        if met:
            m3.metric("Silhouette ↑",     met["Silhouette"])
            m4.metric("Davies-Bouldin ↓", met["Davies-Bouldin"])
            m5.metric("Calinski-H ↑",     met["Calinski-Harabasz"])

        idx  = st.session_state["idx_"]
        df_l = df.loc[idx].copy()
        df_l["Cluster"] = lbls

        # Scatter plots
        v1, v2 = st.columns(2)
        with v1:
            st.subheader("Cluster Scatter")
            xc, yc = feature_cols[0], feature_cols[min(1, len(feature_cols)-1)]
            fig_s, ax_s = plt.subplots(figsize=(3, 2))
            for i, lbl in enumerate(sorted(set(lbls))):
                mask = lbls == lbl
                ax_s.scatter(df_l[xc][mask], df_l[yc][mask],
                             c="#aaa" if lbl == -1 else COLORS[i % len(COLORS)],
                             label="Noise" if lbl == -1 else f"Cluster {lbl}",
                             alpha=0.8, s=50, edgecolors="none")
            ax_s.set_xlabel(xc); ax_s.set_ylabel(yc)
            ax_s.legend(fontsize=8)
            fig_s.tight_layout()
            st.pyplot(fig_s)
            plt.close(fig_s)

        with v2:
            st.subheader("PCA Projection")
            pca    = PCA(n_components=2)
            coords = pca.fit_transform(X_sc)
            fig_p, ax_p = plt.subplots(figsize=(3, 2))
            for i, lbl in enumerate(sorted(set(lbls))):
                mask = lbls == lbl
                ax_p.scatter(coords[mask, 0], coords[mask, 1],
                             c="#aaa" if lbl == -1 else COLORS[i % len(COLORS)],
                             label="Noise" if lbl == -1 else f"Cluster {lbl}",
                             alpha=0.8, s=50, edgecolors="none")
            ax_p.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
            ax_p.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
            ax_p.legend(fontsize=8)
            fig_p.tight_layout()
            st.pyplot(fig_p)
            plt.close(fig_p)


# ══ TAB 3 — ANALYSIS ══════════════════════════════════════
with tab3:
    if "labels_" not in st.session_state:
        st.info("Run segmentation first.")
    else:
        lbls  = st.session_state["labels_"]
        fcols = st.session_state["fcols_"]
        idx   = st.session_state["idx_"]
        df_l  = df.loc[idx].copy()
        df_l["Cluster"] = lbls

        # Profile table
        st.subheader("Cluster Profiles")
        profile = df_l[df_l["Cluster"] >= 0].groupby("Cluster")[fcols].mean().round(2)
        profile["Size"] = df_l[df_l["Cluster"] >= 0].groupby("Cluster").size()
        st.dataframe(profile, width='stretch')

        # Box plots per feature — 3 per row
        st.subheader("Feature Distribution per Cluster")
        box_cols = st.columns(len(fcols)) if len(fcols) <= 4 else st.columns(3)
        for i, col in enumerate(fcols):
            with box_cols[i % len(box_cols)]:
                fig_b, ax_b = plt.subplots(figsize=(3, 2))
                data = [df_l[df_l["Cluster"] == c][col].values
                        for c in sorted(df_l["Cluster"].unique()) if c >= 0]
                ax_b.boxplot(data, labels=[f"C{c}" for c in sorted(df_l["Cluster"].unique()) if c >= 0],
                             patch_artist=True,
                             boxprops=dict(facecolor="#4363d8", alpha=0.6))
                ax_b.set_title(col)
                fig_b.tight_layout()
                st.pyplot(fig_b)
                plt.close(fig_b)

        # Gender bar chart
        if "Genre" in df.columns:
            st.subheader("Gender Mix per Cluster")
            g1, _ = st.columns([1, 1])
            with g1:
                gm = df_l[df_l["Cluster"] >= 0].groupby(["Cluster", "Genre"]).size().unstack(fill_value=0)
                fig_g, ax_g = plt.subplots(figsize=(3, 2))
                gm.plot(kind="bar", ax=ax_g, color=["#4363d8", "#f58231"], edgecolor="white")
                ax_g.set_xlabel("Cluster"); ax_g.set_ylabel("Count")
                ax_g.set_xticklabels(ax_g.get_xticklabels(), rotation=0)
                ax_g.legend(title="Gender")
                fig_g.tight_layout()
                st.pyplot(fig_g)
                plt.close(fig_g)

        # Segment personas
        income_col = next((c for c in fcols if "income" in c.lower()), None)
        spend_col  = next((c for c in fcols if "spend"  in c.lower() or "score" in c.lower()), None)
        if income_col and spend_col:
            st.subheader("Segment Personas")
            pc     = profile[[income_col, spend_col]]
            im, sm = pc[income_col].median(), pc[spend_col].median()
            rows = []
            for cid, row in pc.iterrows():
                hi, hs = row[income_col] >= im, row[spend_col] >= sm
                if   hi and     hs: label = "💎 High-Value Targets"
                elif hi and not hs: label = "🏦 Careful Savers"
                elif not hi and hs: label = "🛒 Impulsive Shoppers"
                else:               label = "📦 Budget Conscious"
                rows.append({
                    "Cluster": cid,
                    "Persona": label,
                    f"Avg {income_col}": row[income_col],
                    f"Avg {spend_col}":  row[spend_col],
                    "Size": int(profile.loc[cid, "Size"]),
                })
            st.dataframe(pd.DataFrame(rows).set_index("Cluster"), width='stretch')


# ══ TAB 4 — DATA ══════════════════════════════════════════
with tab4:
    st.subheader("Raw Dataset")
    st.dataframe(df, width='stretch', height=300)

    if "labels_" in st.session_state:
        st.subheader("Labeled Dataset")
        idx    = st.session_state["idx_"]
        df_out = df.loc[idx].copy()
        df_out["Cluster"] = st.session_state["labels_"]
        st.dataframe(df_out, width='stretch', height=300)
        st.download_button(
            "Download Labeled CSV",
            df_out.to_csv(index=False).encode("utf-8"),
            file_name="customer_segments.csv",
            mime="text/csv",
        )