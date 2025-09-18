import streamlit as st
import tensorflow_probability as tfp
import numpy as np
import matplotlib.pyplot as plt

# Usamos tfd para abreviar
tfd = tfp.distributions

# --- Configuración de la Interfaz de Streamlit ---
st.set_page_config(layout="wide")
st.title("🪙 Análisis Bayesiano del Sesgo de una Moneda")
st.markdown("Usa los deslizadores para ver cómo cambia nuestra creencia sobre la justicia de una moneda a medida que obtenemos más datos.")

# --- Controles Interactivos en la Barra Lateral ---
st.sidebar.header("Parámetros del Experimento")

total_lanzamientos = st.sidebar.slider(
    "Número total de lanzamientos:",
    min_value=1,
    max_value=1000,
    value=50,
    step=1
)

num_caras = st.sidebar.slider(
    "Número de 'Caras' observadas:",
    min_value=0,
    max_value=int(total_lanzamientos), # El máximo es el total de lanzamientos
    value=35,
    step=1
)

num_cruces = total_lanzamientos - num_caras

# --- Lógica Bayesiana con TensorFlow Probability ---

# 1. Definir la Creencia Inicial (Prior)
# Usamos una distribución Beta(1, 1), que es una distribución Uniforme.
# Esto representa la creencia de que cualquier sesgo es igualmente probable al inicio.
prior_alpha = 1.0
prior_beta = 1.0
prior_dist = tfd.Beta(prior_alpha, prior_beta)

# 2. Calcular la Creencia Actualizada (Posterior)
# Para un prior Beta y una evidencia Binomial (caras/cruces), el posterior
# también es una distribución Beta. Esta es una propiedad llamada "conjugación".
# La actualización es muy simple:
posterior_alpha = prior_alpha + num_caras
posterior_beta = prior_beta + num_cruces
posterior_dist = tfd.Beta(posterior_alpha, posterior_beta)

# --- Visualización de Resultados ---
col1, col2 = st.columns([0.6, 0.4])

with col1:
    st.header("Distribución de Probabilidad del Sesgo")

    # Generar los datos para el gráfico
    x_vals = np.linspace(0, 1, 500)
    prior_pdf = prior_dist.prob(x_vals)
    posterior_pdf = posterior_dist.prob(x_vals)

    # Crear el gráfico con Matplotlib
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x_vals, prior_pdf, label='Prior (Creencia Inicial)', color='skyblue', linestyle='--')
    ax.plot(x_vals, posterior_pdf, label='Posterior (Creencia Actualizada)', color='orangered', linewidth=2.5)
    ax.fill_between(x_vals, posterior_pdf, color='orangered', alpha=0.2)
    
    # Estilo del gráfico
    ax.set_title('Creencia sobre la Probabilidad de "Cara"', fontsize=16)
    ax.set_xlabel('Probabilidad de "Cara" (Sesgo de la moneda)', fontsize=12)
    ax.set_ylabel('Densidad de Probabilidad', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Mostrar el gráfico en Streamlit
    st.pyplot(fig)

with col2:
    st.header("Análisis de Resultados")
    st.info(f"Observaste **{num_caras} caras** y **{num_cruces} cruces** en **{total_lanzamientos}** lanzamientos.")

    # Calcular la moda (el valor más probable) del posterior
    # Para la Beta, la moda es (alpha-1) / (alpha+beta-2)
    if posterior_alpha > 1 and posterior_beta > 1:
        moda = (posterior_alpha - 1) / (posterior_alpha + posterior_beta - 2)
        st.metric(
            label="📈 Sesgo más probable de la moneda",
            value=f"{moda:.2%}"
        )
        st.write(f"Basado en los datos, el valor más probable para el sesgo de la moneda (probabilidad de cara) es del **{moda:.2%}**.")
    else:
        st.write("Se necesitan más datos para calcular un único valor más probable.")

    # Calcular el intervalo de credibilidad del 95%
    cred_interval = posterior_dist.quantile([0.025, 0.975]).numpy()
    st.metric(
        label="🎯 Intervalo de Credibilidad del 95%",
        value=f"[{cred_interval[0]:.2%} - {cred_interval[1]:.2%}]"
    )
    st.write(f"Podemos estar un 95% seguros de que el verdadero sesgo de la moneda se encuentra entre **{cred_interval[0]:.2%}** y **{cred_interval[1]:.2%}**.")


# --- Explicación Adicional ---
st.markdown("---")
st.header("¿Cómo se lee esto?")
st.write(
    "La curva **Posterior (naranja)** representa nuestro conocimiento actualizado. El pico de esta curva es nuestra mejor estimación sobre la verdadera probabilidad de que la moneda saque 'cara'. Cuanto más estrecha y alta es la curva, más seguros estamos de nuestra estimación."
)
