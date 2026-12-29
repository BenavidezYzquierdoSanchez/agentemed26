# 🩺 agentemed

Plataforma minimalista azul-verde para preparación de exámenes médicos (**ENAM ASPEFAM** y **Residentado Médico CONAREME / EXUN**), con **4,420 preguntas oficiales precargadas** (34 exámenes 2015–2026) y **DeepSeek API** (`deepseek-chat` V3 / `deepseek-reasoner` R1).

## ✨ Modos de Interfaz integrados

1. **📝 Vista Examen + Panel Lateral "Tutor Socrático en Vivo" (Split View):**
   - **Izquierda (Sidebar):** Selector `Modo de Interfaz`, carga de PDFs/ZIP, configuración del examen y barra de **Dominio del tema**.
   - **Centro:** Evaluación interactiva con barra de progreso, cronómetro, botón `Pedir pista`, opciones clickeables, feedback inline `AI ¡Correcto!` con contexto clínico, casos gemelos y navegación (`← Anterior`, `🔖 Marcar revisión`, `Siguiente →`).
   - **Derecha (Panel en Vivo):** **Tutor Socrático en Vivo** conectado automáticamente a la pregunta en pantalla, con conversación en streaming, chips rápidos (`Dame una pista`, `Ejemplo real`) e input `Pregúntale al tutor...` *(se puede ocultar/mostrar en 1 clic si prefieres pantalla amplia)*.
2. **💬 Chat Tutor Socrático (Pantalla completa estilo Gemini / ChatGPT):**
   - Multi-sesión con historial, burbujas en degradado azul-verde, tarjetas blancas con respuesta + contexto clínico y citas exactas del banco de 4,420 preguntas.

## 🚀 Despliegue (Streamlit Community Cloud / Local / Docker)

```bash
cd agentemed
pip install -r requirements.txt
streamlit run app.py
```

En **Streamlit Community Cloud** → **Settings → Secrets**:
```toml
DEEPSEEK_API_KEY = "sk-tu-clave-de-deepseek"
```
