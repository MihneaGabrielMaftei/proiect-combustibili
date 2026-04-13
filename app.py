import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import statsmodels.api as sm

st.set_page_config(page_title="Proiect - Prețuri combustibili", layout="wide")


@st.cache_data
def load_data(path):
    encodings = ["utf-8", "latin1", "cp1252"]
    last_error = None

    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            return df
        except Exception as e:
            last_error = e

    raise last_error


def convert_possible_numeric(series):
    converted = pd.to_numeric(series, errors="coerce")
    if converted.notna().mean() >= 0.7:
        return converted
    return series


def cap_outliers_iqr(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return series.clip(lower=lower, upper=upper)


def remove_outliers_iqr(df, col):
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return df[(df[col] >= lower) & (df[col] <= upper)].copy()


st.title("Analiza globală a prețurilor la combustibili (1924–2024)")
st.write("Aplicație Streamlit pentru analiza setului de date `all_countries_combined.csv`.")

try:
    df_raw = load_data("all_countries_combined.csv")
except Exception as e:
    st.error(f"Nu am putut citi fișierul CSV: {e}")
    st.stop()

df_raw.columns = [col.strip() for col in df_raw.columns]
df = df_raw.copy()

# Încearcă să transforme automat coloanele care par numerice
for col in df.columns:
    df[col] = convert_possible_numeric(df[col])

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

year_candidates = [c for c in df.columns if "year" in c.lower()]
country_candidates = [c for c in df.columns if "country" in c.lower()]
region_candidates = [c for c in df.columns if "region" in c.lower()]

year_col = year_candidates[0] if year_candidates else None
country_col = country_candidates[0] if country_candidates else None
region_col = region_candidates[0] if region_candidates else None

st.sidebar.header("Setări prelucrare")

fill_num = st.sidebar.checkbox("Completează valorile lipsă numerice cu mediană", value=True)
fill_cat = st.sidebar.checkbox("Completează valorile lipsă categorice cu modul", value=True)

outlier_col = st.sidebar.selectbox(
    "Coloană pentru tratarea outlierilor",
    ["Fără"] + numeric_cols
)

outlier_method = st.sidebar.selectbox(
    "Metoda de tratare",
    ["Nimic", "Capare IQR", "Eliminare IQR"]
)

# Tratarea valorilor lipsă
if fill_num:
    for col in numeric_cols:
        if df[col].isna().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

if fill_cat:
    for col in categorical_cols:
        if df[col].isna().sum() > 0:
            moda = df[col].mode()
            fill_value = moda.iloc[0] if not moda.empty else "Necunoscut"
            df[col] = df[col].fillna(fill_value)

# Tratarea outlierilor
if outlier_col != "Fără" and outlier_method != "Nimic":
    if outlier_method == "Capare IQR":
        df[outlier_col] = cap_outliers_iqr(df[outlier_col])
    elif outlier_method == "Eliminare IQR":
        df = remove_outliers_iqr(df, outlier_col)

tabs = st.tabs([
    "1. Date",
    "2. Curățare",
    "3. Analiză descriptivă",
    "4. Grafice",
    "5. Encoding & Scaling",
    "6. Clustering",
    "7. Regresie multiplă"
])

# TAB 1
with tabs[0]:
    st.subheader("Setul de date")
    col1, col2, col3 = st.columns(3)
    col1.metric("Număr rânduri", df.shape[0])
    col2.metric("Număr coloane", df.shape[1])
    col3.metric("Coloane numerice", len(numeric_cols))

    st.write("Primele 10 rânduri:")
    st.dataframe(df.head(10), use_container_width=True)

    st.write("Tipurile de date:")
    dtypes_df = pd.DataFrame({
        "Coloană": df.columns,
        "Tip": df.dtypes.astype(str).values
    })
    st.dataframe(dtypes_df, use_container_width=True)

# TAB 2
with tabs[1]:
    st.subheader("Valori lipsă și outlieri")

    missing_df = pd.DataFrame({
        "Coloană": df_raw.columns,
        "Valori lipsă înainte": df_raw.isna().sum().values,
        "Valori lipsă după": df.isna().sum().values
    }).sort_values("Valori lipsă înainte", ascending=False)

    st.write("Situația valorilor lipsă:")
    st.dataframe(missing_df, use_container_width=True)

    if numeric_cols:
        out_stats = []
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) > 0:
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                out_count = ((series < lower) | (series > upper)).sum()
                out_stats.append([col, int(out_count)])

        out_df = pd.DataFrame(out_stats, columns=["Coloană", "Număr outlieri"]).sort_values(
            "Număr outlieri", ascending=False
        )
        st.write("Estimare outlieri după regula IQR:")
        st.dataframe(out_df, use_container_width=True)

# TAB 3
with tabs[2]:
    st.subheader("Statistici descriptive")

    if numeric_cols:
        st.write("Statistici pentru variabile numerice:")
        st.dataframe(df[numeric_cols].describe().T, width="stretch")

    possible_group_cols = categorical_cols.copy()
    if year_col and year_col not in possible_group_cols:
        possible_group_cols.append(year_col)

    if possible_group_cols and numeric_cols:
        st.write("Grupare și agregare")
        group_col = st.selectbox("Grupează după", possible_group_cols, key="group_col_desc")

        available_value_cols = [col for col in numeric_cols if col != group_col]

        if available_value_cols:
            value_col = st.selectbox("Coloană numerică", available_value_cols, key="value_col_desc")
            agg_func = st.selectbox(
                "Funcție de agregare",
                ["mean", "median", "sum", "min", "max", "count"],
                key="agg_func_desc"
            )

            grouped = df.groupby(group_col, as_index=False)[value_col].agg(agg_func)
            grouped = grouped.sort_values(value_col, ascending=False)
            st.dataframe(grouped, width="stretch")
        else:
            st.warning("Nu există altă coloană numerică disponibilă pentru agregare.")

# TAB 4
with tabs[3]:
    st.subheader("Grafice")

    time_numeric_cols = [col for col in numeric_cols if col != year_col] if year_col else numeric_cols

    if year_col and time_numeric_cols:
        st.write("Evoluția în timp")
        metric_col = st.selectbox("Variabilă numerică pentru evoluție", time_numeric_cols, key="metric_line")
        line_group = st.selectbox(
            "Grup pentru comparație",
            ["Fără"] + categorical_cols,
            key="line_group"
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        if line_group == "Fără":
            plot_df = df.groupby(year_col, as_index=False)[metric_col].mean().sort_values(year_col)
            ax.plot(plot_df[year_col], plot_df[metric_col])
        else:
            top_values = df[line_group].astype(str).value_counts().head(5).index.tolist()
            plot_df = (
                df[df[line_group].astype(str).isin(top_values)]
                .groupby([year_col, line_group], as_index=False)[metric_col]
                .mean()
            )

            for val in top_values:
                subset = plot_df[plot_df[line_group].astype(str) == str(val)].sort_values(year_col)
                ax.plot(subset[year_col], subset[metric_col], label=str(val))

            ax.legend()

        ax.set_title(f"Evoluția lui {metric_col}")
        ax.set_xlabel(year_col)
        ax.set_ylabel(metric_col)
        st.pyplot(fig)

# TAB 5
with tabs[4]:
    st.subheader("Codificare și scalare")

    if categorical_cols:
        enc_cols = st.multiselect(
            "Selectează coloane categorice pentru encoding",
            categorical_cols,
            default=categorical_cols[:2] if len(categorical_cols) >= 2 else categorical_cols
        )

        if enc_cols:
            encoded_df = pd.get_dummies(df[enc_cols], drop_first=True)
            st.write("Primele rânduri după codificare:")
            st.dataframe(encoded_df.head(10), use_container_width=True)
            st.write(f"Număr coloane după encoding: {encoded_df.shape[1]}")

    if numeric_cols:
        scale_cols = st.multiselect(
            "Selectează coloane numerice pentru scaling",
            numeric_cols,
            default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols
        )

        if scale_cols:
            scaler = StandardScaler()
            scaled_array = scaler.fit_transform(df[scale_cols].dropna())
            scaled_df = pd.DataFrame(
                scaled_array,
                columns=[f"{col}_scaled" for col in scale_cols]
            )
            st.write("Primele rânduri după scalare:")
            st.dataframe(scaled_df.head(10), use_container_width=True)

# TAB 6
with tabs[5]:
    st.subheader("Clustering cu scikit-learn")

    if len(numeric_cols) >= 2:
        cluster_features = st.multiselect(
            "Selectează cel puțin 2 variabile numerice",
            numeric_cols,
            default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols
        )

        nr_clusters = st.slider("Număr de clustere", 2, 6, 3)

        if len(cluster_features) >= 2:
            cluster_df = df[cluster_features].dropna().copy()

            scaler = StandardScaler()
            X = scaler.fit_transform(cluster_df)

            model = KMeans(n_clusters=nr_clusters, random_state=42, n_init=10)
            labels = model.fit_predict(X)

            result_df = cluster_df.copy()
            result_df["Cluster"] = labels

            if country_col and country_col in df.columns:
                result_df[country_col] = df.loc[cluster_df.index, country_col].values

            st.write("Primele observații cu clusterul atribuit:")
            st.dataframe(result_df.head(20), use_container_width=True)

            counts_df = result_df["Cluster"].value_counts().sort_index().reset_index()
            counts_df.columns = ["Cluster", "Număr observații"]
            st.dataframe(counts_df, use_container_width=True)

            if len(cluster_df) > nr_clusters:
                score = silhouette_score(X, labels)
                st.metric("Silhouette score", round(score, 3))

            x_col = cluster_features[0]
            y_col = cluster_features[1]

            fig, ax = plt.subplots(figsize=(8, 5))
            for cluster_id in sorted(result_df["Cluster"].unique()):
                subset = result_df[result_df["Cluster"] == cluster_id]
                ax.scatter(subset[x_col], subset[y_col], label=f"Cluster {cluster_id}")

            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title("Reprezentare clustere")
            ax.legend()
            st.pyplot(fig)
        else:
            st.info("Selectează cel puțin 2 coloane numerice.")
    else:
        st.warning("Nu există suficiente coloane numerice pentru clustering.")

# TAB 7
with tabs[6]:
    st.subheader("Regresie multiplă cu statsmodels")

    if len(numeric_cols) >= 2:
        target_col = st.selectbox(
            "Variabila dependentă",
            numeric_cols,
            key="target_reg"
        )

        feature_options = [c for c in df.columns if c != target_col]
        default_features = []

        for col in numeric_cols:
            if col != target_col:
                default_features.append(col)
            if len(default_features) == 3:
                break

        predictor_cols = st.multiselect(
            "Variabile explicative",
            feature_options,
            default=default_features
        )

        if predictor_cols:
            model_df = df[[target_col] + predictor_cols].dropna().copy()

            X = pd.get_dummies(model_df[predictor_cols], drop_first=True)
            X = X.loc[:, X.nunique() > 1]

            if X.shape[1] == 0:
                st.warning("După transformare nu au rămas variabile explicative valide.")
            else:
                X = sm.add_constant(X, has_constant="add")
                y = model_df[target_col]

                try:
                    reg_model = sm.OLS(y, X).fit()

                    st.metric("R-squared", round(reg_model.rsquared, 4))
                    st.metric("Adj. R-squared", round(reg_model.rsquared_adj, 4))

                    coef_df = pd.DataFrame({
                        "Variabilă": reg_model.params.index,
                        "Coeficient": reg_model.params.values,
                        "P-value": reg_model.pvalues.values
                    })

                    st.write("Coeficienți:")
                    st.dataframe(coef_df, use_container_width=True)

                    st.write("Rezumat model:")
                    st.text(reg_model.summary().as_text())
                except Exception as e:
                    st.error(f"Eroare la estimarea modelului: {e}")
        else:
            st.info("Selectează cel puțin o variabilă explicativă.")
    else:
        st.warning("Nu există suficiente coloane numerice pentru regresie.")