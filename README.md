# 🩺 agentemed

Agente IA minimalista e interactivo para preparación de exámenes de Medicina (**ENAM ASPEFAM** y **Residentado Médico CONAREME / EXUN**), impulsado por **DeepSeek API** (`deepseek-chat` V3 y `deepseek-reasoner` R1).

Incluye precargadas y validadas **4,420 preguntas oficiales** (34 exámenes únicos de 2015 a 2026) listas para desplegar en **Streamlit Community Cloud**, **Render**, **Railway** o **Docker/VPS**.

---

## ✨ Qué incluye `agentemed`

- **💬 Chat Clínico IA:** Haz preguntas libres, pega casos clínicos o pide preguntas por tema; devuelve **respuesta correcta + contexto clínico completo** (fisiopatología, norma MINSA, descarte de alternativas y perla clave) citando las preguntas exactas recuperadas del banco de 4,420.
- **📝 Formulador de Exámenes:** Construye exámenes a medida por categoría (ENAM / Residentado), rango de años (2015–2026), especialidad, examen o tema específico, con 3 modos:
  1. **⚡ Práctica Dinámica Interactiva:** Racha (🔥), XP, **Pista Socrática** antes de responder, feedback instantáneo con contexto y generador de **Casos Clínicos Gemelos**.
  2. **⏱️ Simulacro Cronometrado:** Nota vigesimal (0–20), gráfico por especialidad y envío automático de fallos al Cuaderno de Errores.
  3. **🖨️ Exportación Imprimible:** Descarga el examen formulado en HTML listo para imprimir/PDF (sin claves o solucionario completo) y en Excel (`.xlsx`).
- **🎯 Entrenador & Cuaderno de Errores:** Explora las 4,420 preguntas y re-entrena tus preguntas falladas hasta marcarlas como dominadas.
- **📊 Banco & Datos:** Analítica interactiva, carga masiva de nuevos PDFs/`.zip` (hasta 200 MB) con motor ultrarrápido `pypdfium2` e importación de claves oficiales.

---

## 🚀 Despliegue en Streamlit Community Cloud (Gratis)

1. Crea un repositorio en GitHub y sube el contenido de la carpeta `agentemed/`.
2. Entra a [share.streamlit.io](https://share.streamlit.io) → **New app** → elige el repo y `app.py`.
3. En **Advanced settings → Secrets**, agrega:
   ```toml
   DEEPSEEK_API_KEY = "sk-tu-clave-de-deepseek"
   ```
4. Haz clic en **Deploy**.

---

## 🌐 Hosting en Render / Docker / Local

```bash
# Local (Windows / VS Code)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py

# Docker
docker build -t agentemed .
docker run -d -p 8501:8501 -e DEEPSEEK_API_KEY="sk-tu-clave" --name agentemed agentemed
```
