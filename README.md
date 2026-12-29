# 🩺 agentemed

Plataforma minimalista azul-verde de preparación médica (**ENAM ASPEFAM** y **Residentado Médico CONAREME / EXUN**), con **4,420 preguntas oficiales precargadas** (34 exámenes de 2015 a 2026) e inteligencia artificial **DeepSeek** (`deepseek-chat` V3 y `deepseek-reasoner` R1).

## ✨ Dos vistas profesionales integradas

1. **📝 Vista Examen (Formulario Interactivo):**
   - Sidebar de **Material de Estudio** (carga PDFs / `.zip`) y **Configuración del Examen** (modo Tutor Interactivo Paso a paso o Simulacro Cronometrado, cantidad de preguntas, especialidad, tema, claves oficiales o repaso de errores).
   - Barra superior con título, badge `Pregunta X de N`, progreso y cronómetro en vivo.
   - Tarjeta de pregunta con **opciones clickeables**, botón **💡 Pedir pista al agente**, feedback inline **`AI ¡Correcto!`** con contexto clínico y referencia exacta del examen, **barra de consulta directa al agente** (*"Pregúntale al agente por qué la opción A no aplica aquí..."*), y navegación (`← Anterior`, `Marcar para revisar`, `Siguiente pregunta →`).
2. **💬 Vista Chat en Vivo (Estilo Gemini / ChatGPT):**
   - Sidebar con **+ Nueva Sesión de Estudio**, **Fuentes en Contexto**, **Historial Reciente** multi-sesión y barra dinámica de **Dominio del tema**.
   - Burbujas del estudiante alineadas a la derecha en degradado azul-verde y tarjetas blancas del agente con avatar `AI`, citas exactas del banco, **streaming en tiempo real**, sugerencias rápidas (`Dame una pista`, `Explícalo con un ejemplo real`, `Hazme una pregunta más difícil`) y **Exportar Resumen**.

## 🚀 Despliegue rápido (Streamlit Cloud / Local / Docker)

```bash
# Local
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

En **Streamlit Community Cloud**, sube el contenido de `agentemed/` a GitHub y configura en **Settings → Secrets**:
```toml
DEEPSEEK_API_KEY = "sk-tu-clave-de-deepseek"
```
