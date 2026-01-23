import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import requests
import pandas as pd
from shap import plots
import shap
import matplotlib.pyplot as plt
import numpy as np

# Initialisation de session_state
if 'results' not in st.session_state:
    st.session_state.results = None
if 'id_client' not in st.session_state:
    st.session_state.id_client = None
if 'modified_features' not in st.session_state:
    st.session_state.modified_features = {}
if 'show_modification' not in st.session_state:
    st.session_state.show_modification = False

api_location = "https://api-homecredit.onrender.com"


def deserialize_explanation(d: dict) -> shap.Explanation:
    """
    Fonction permettant de transformer un dictionnaire possédant les champs nécessaires, en objet shap.Explanation
    """
    values = np.array(d["values"])
    base_values = np.array(d["base_values"]) if d["base_values"] is not None else None
    data = np.array(d["data"]) if d.get("data") is not None else None
    instance_names = np.array(d["instance_names"]) if d.get("instance_names") is not None else None
    feature_names = np.array(d["feature_names"]) if d.get("feature_names") is not None else None

    return shap.Explanation(
        values=values,
        base_values=base_values,
        data=data,
        instance_names=instance_names,
        feature_names=feature_names
    )

def compute_color(value, thr):
    if 0 <= value > thr:
        return "green"
    else:
        return "red"


st.set_page_config(layout="wide")
st.title("Bienvenue sur l'API de Home Credit")
st.markdown(
    f"<div style='font-size: 20px;'>Veuillez entrer l'identifiant client: </div>",
    unsafe_allow_html=True,
)
id_client = st.selectbox(
    label="", 
    options=[100001, 100005, 100013], 
    index=None, 
    placeholder="Sélectionnez un identifiant client préenregistré ou entrez-en un nouveau", 
    accept_new_options=True
)

run = st.button(label="Calculer", width=100, type="primary")

if run:
    response = requests.post(
        f"{api_location}/predict", json={"SK_ID_CURR": int(id_client)}
    )
    if response.status_code != 200:
        st.error(f"Erreur lors de l'appel à l'API: {response.status_code}")
        st.stop()

    # Stocker les résultats dans session_state
    st.session_state.results = response.json()
    st.session_state.id_client = id_client
    st.session_state.modified_features = {}  # Reset des modifications
    st.session_state.show_modification = False

# Utiliser les résultats stockés
if st.session_state.results is not None:
    results = st.session_state.results

    proba = results["probability"]
    thr = results["threshold"]
    feature_names = results["feature_names"]
    shap_exp = deserialize_explanation(results["shap_exp"])
    feature_values = results["feature_values"]

    st.header("Probabilité de remboursement")

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=proba*100,
        number={"suffix": "%"},
        domain={'x': [0, 1], 'y': [0, 1]},
        delta={'reference': thr*100, 'increasing': {'color': "green"}, 'decreasing': {'color': "red"}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 2, 'dtick': 10, 'tickcolor': "darkblue"},
            'bar': {'color': "black", 'thickness': 0.2},
            'bgcolor': "white",
            'borderwidth': 1,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, thr*100], 'color': 'red'},
                {'range': [thr*100, 100], 'color': 'green'}
            ]
        }
    ))

    fig.update_layout(paper_bgcolor="lavender", font={'color': "darkblue", 'family': "Arial"})
    st.plotly_chart(fig, width='stretch')

    color = compute_color(proba, thr)
    decision_message = (
        f"Le prêt est accordé avec une probabilité de {np.round(proba*100,1)}% d'être remboursé" 
        if proba > thr 
        else f"Le prêt est refusé car il y a seulement {np.round(proba*100,1)}% de probabilité qu'il soit remboursé"
    )
    st.markdown(
        f"<div style='text-align: center; color:{color}; font-size:30px; border:2px solid {color}; padding:10px;'>{decision_message}</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<div style='text-align: center; color:black; font-size:30px; padding:10px;'></br>Variables qui expliquent la probabilité de remboursement calculée:</div>",
        unsafe_allow_html=True,
    )

    ## SHAP figure : waterfall
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    shap_exp.values = -shap_exp.values
    shap_exp.base_values = -shap_exp.base_values
    customer_shap = shap_exp[0]
    customer_prob = sigmoid(customer_shap.base_values + customer_shap.values.sum())
    base_prob = sigmoid(customer_shap.base_values)

    phi = customer_shap.values
    total_phi = np.sum(phi)
    if total_phi != 0:
        customer_shap.values = (customer_prob - base_prob) * (phi / total_phi)
    else:
        customer_shap.values = phi
    customer_shap.base_values = base_prob
    customer_shap.data = feature_values

    fig_w = plt.figure(figsize=(8, 8))
    n_features = 5
    plots.waterfall(customer_shap, show=False, max_display=n_features + 1)
    st.pyplot(fig_w)

    # Récupérer les 5 features les plus importantes
    order = np.argsort(-np.abs(customer_shap.values))
    feature_names_sorted = np.array(feature_names)[order]
    displayed_feature_names = feature_names_sorted[0:n_features]

    # Section de modification des features
    st.markdown("---")
    st.markdown(
        f"<div style='text-align: center; color:black; font-size:30px; padding:10px;'>Simuler une modification des variables</div>",
        unsafe_allow_html=True,
    )
    
    # Bouton pour afficher/masquer la section de modification
    if st.button("Modifier les variables et recalculer le score"):
        st.session_state.show_modification = not st.session_state.show_modification

    if st.session_state.show_modification:
        st.info("Modifiez les valeurs ci-dessous puis cliquez sur 'Recalculer le score'")
        
        # Créer des inputs pour modifier chaque feature
        cols = st.columns(n_features)
        for idx, feature_name in enumerate(displayed_feature_names):
            with cols[idx]:
                current_value = feature_values[feature_names.index(feature_name)]
                
                # Déterminer le type d'input selon le type de variable
                st.markdown(f"**{feature_name}**")
                st.write(f"Valeur actuelle: {current_value}")
                
                new_value = st.number_input(
                    f"Nouvelle valeur",
                    value=float(current_value),
                    key=f"input_{feature_name}"
                )
                
                if new_value != current_value:
                    st.session_state.modified_features[feature_name] = new_value
        
        # Bouton pour recalculer
        if st.button("Recalculer le score", type="primary"):
            # Préparer les données modifiées
            modified_data = {
                "SK_ID_CURR": int(st.session_state.id_client),
                "modified_features": st.session_state.modified_features
            }
            
            # Appel API pour recalcul
            response = requests.post(
                f"{api_location}/predict_modified", 
                json=modified_data
            )
            
            if response.status_code == 200:
                new_results = response.json()
                new_proba = new_results["probability"]
                
                # Afficher la comparaison
                st.markdown("---")
                st.header("Comparaison des scores")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Score original")
                    st.metric(
                        "Probabilité de remboursement", 
                        f"{np.round(proba*100, 1)}%"
                    )
                    decision_orig = "✅ Accordé" if proba > thr else "❌ Refusé"
                    st.write(decision_orig)
                
                with col2:
                    st.subheader("Score modifié")
                    delta = np.round((new_proba - proba)*100, 1)
                    st.metric(
                        "Probabilité de remboursement", 
                        f"{np.round(new_proba*100, 1)}%",
                        delta=f"{delta}%"
                    )
                    decision_new = "✅ Accordé" if new_proba > thr else "❌ Refusé"
                    st.write(decision_new)
                
                # Afficher les modifications apportées
                if st.session_state.modified_features:
                    st.subheader("Modifications apportées:")
                    for feat, val in st.session_state.modified_features.items():
                        orig_val = feature_values[feature_names.index(feat)]
                        st.write(f"- **{feat}**: {orig_val} → {val}")
            else:
                st.error(f"Erreur lors du recalcul: {response.status_code}")

    # Section d'analyse des features (code existant)
    st.markdown("---")
    st.markdown(
        f"<div style='font-size: 20px;'>Variable à analyser: </div>",
        unsafe_allow_html=True,
    )
    selected_feature = st.selectbox(
        label="", 
        options=displayed_feature_names, 
        index=None, 
        placeholder="Sélectionnez la variable explicative qui vous intéresse"
    )
    
    if selected_feature:
        st.write(selected_feature)
        analyze = st.button(label="Analyser", width=100, type="primary")

        if analyze:
            response = requests.post(
                f"{api_location}/get_feature_info", 
                json={"feature_name": selected_feature}
            )
            if response.status_code != 200:
                st.error(f"Erreur lors de l'appel à l'API: {response.status_code}")
                st.stop()

            st.subheader(selected_feature)
            results = response.json()
            st.write(results["definition"])

            all_data = results['success_values'] + results['default_values']
            customer_value = feature_values[feature_names.index(selected_feature)]
            col1, col2 = st.columns(2)
            
            if len(np.unique(all_data)) < 10:  # Variable catégorielle
                df_success = pd.DataFrame({"feature": results['success_values']})
                df_success = df_success.feature.value_counts().reset_index()
                df_success["count"] = df_success["count"]/len(results['success_values'])*100
                df_sucess_bar = df_success.rename(
                    columns={'feature': selected_feature, 'count': 'percentage'}
                )
                
                df_default = pd.DataFrame({"feature": results['default_values']})
                df_default = df_default.feature.value_counts().reset_index()
                df_default["count"] = df_default["count"]/len(results['default_values'])*100
                df_default_bar = df_default.rename(
                    columns={'feature': selected_feature, 'count': 'percentage'}
                )
                
                df_sucess_bar['color'] = df_sucess_bar[selected_feature].apply(
                    lambda x: 'highlight' if x == customer_value else 'other'    
                )
                df_default_bar['color'] = df_default_bar[selected_feature].apply(
                    lambda x: 'highlight' if x == customer_value else 'other'    
                )
                
                with col1:
                    st.header("Prêts remboursés")
                    fig1 = px.bar(
                        df_sucess_bar, 
                        x=selected_feature, 
                        y="percentage", 
                        color='color', 
                        color_discrete_map={'highlight': 'red', 'other': 'lightgrey'}
                    )
                    st.plotly_chart(fig1, width='stretch')
                    
                with col2:
                    st.header("Prêts NON remboursés")
                    fig2 = px.bar(
                        df_default_bar, 
                        x=selected_feature, 
                        y="percentage", 
                        color='color', 
                        color_discrete_map={'highlight': 'red', 'other': 'lightgrey'}
                    )
                    st.plotly_chart(fig2, width='stretch')

            else:  # Variable continue
                with col1:
                    st.header("Prêts remboursés")
                    fig1 = px.histogram(
                        results['success_values'],
                        x=results['success_values'],
                        nbins=20,
                    )
                    fig1.add_vline(x=customer_value, line_color="red", line_width=3)
                    fig1.update_layout(
                        xaxis_title=selected_feature,
                        yaxis_title="Nombre de clients"
                    )
                    st.plotly_chart(fig1, width='stretch')

                with col2:
                    st.header("Prêts NON remboursés")
                    fig2 = px.histogram(
                        results['default_values'],
                        x=results['default_values'],
                        nbins=20,
                    )
                    fig2.add_vline(x=customer_value, line_color="red", line_width=3)
                    fig2.update_layout(
                        xaxis_title=selected_feature,
                        yaxis_title="Nombre de clients"
                    )
                    st.plotly_chart(fig2, width='stretch')