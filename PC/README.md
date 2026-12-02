# Práctica Calificada: Large-Language Models as a Cognitive Virus

Análisis teórico y exposición del artículo sobre la propagación poblacional de los Modelos de Lenguaje Extensos (LLMs) como fenómeno de acoplamiento cognitivo y difusión cultural, desarrollado para **Tópicos Avanzados en Machine Learning** (UPCH, 2026-II).

> **Integrantes:** Victor Rivera Torres, Vanesa Rioja Cruz y Jesús Morales Alvarado

---

## Entregable

- **Presentación completa (25 diapositivas):** [PC (Tópicos).pdf](PC%20(T%C3%B3picos).pdf)

---

## Planteamiento del Problema

El trabajo analiza cómo la adopción masiva de LLMs no solo modifica el uso superficial del lenguaje, sino que puede reorganizar el sistema acoplado **lenguaje + cognición + tecnología** a nivel poblacional:

- **Pregunta central:** ¿Los LLMs solo alteran el uso del lenguaje o reconfiguran la cognición colectiva?
- **Hipótesis:** los LLMs pueden estudiarse como un **"virus cognitivo"** — no necesariamente parasitario, sino un ciclo de retroalimentación cultural y tecnológico que se propaga por su utilidad y puede inducir dependencia persistente (*cognitive offloading* competitivo).

---

## Marco Teórico y Modelo Matemático

### 1. Fundamentos Conceptuales
- **Lenguaje como sistema evolutivo viral:** transmisión cultural acumulativa, memes y coevolución gen-cultura.
- **Mente extendida y *offloading* cognitivo** (Clark & Chalmers): distinción entre herramientas **complementarias** (andamiaje que fortalece habilidades) y **competitivas** (sustitución que debilita la habilidad subyacente).
- **Precursores tecnológicos:** internet, smartphones, redes sociales, virus informáticos y lenguajes de programación. A diferencia de medios previos, los LLMs **participan activamente** en la producción, reformulación y evaluación del pensamiento.

### 2. Modelo Poblacional Compartimental (Campo Medio)
La población se divide en tres estados de acoplamiento humano-LLM ($U + C + D = 1$):

| Estado | Símbolo | Descripción |
| --- | --- | --- |
| **No acoplados** | $U$ | Casi no usan LLMs; su cognición se distribuye en apoyos diversos (libros, escritura, búsqueda clásica) |
| **Regulares autónomos** | $C$ | Usan LLMs como un componente más, conservando verificación, lectura y razonamiento propio |
| **Dependientes** | $D$ | Delegan de forma persistente sus operaciones cognitivas; el LLM sustituye los demás apoyos |

El sistema de ecuaciones diferenciales ordinarias que gobierna las transiciones es:

$$\frac{dU}{dt} = -\lambda UC + \rho C + \kappa U^2 C, \qquad \frac{dC}{dt} = \lambda UC - (\mu + \rho)C + \sigma D - \kappa U^2 C, \qquad \frac{dD}{dt} = \mu C - \sigma D$$

- $\lambda$: tasa de propagación social/institucional ($U \to C$).
- $\rho$: tasa de abandono / retorno a la autonomía ($C \to U$).
- $\kappa U^2 C$: término cooperativo (tipo Allee) de **refuerzo colectivo de la autonomía**.
- $\mu$: progresión de uso regular a dependencia ($C \to D$).
- $\sigma$: recuperación mediante práctica sin asistencia, verificación y metacognición ($D \to C$).

### 3. Bifurcaciones, Histéresis y Competencia Cognitiva
- **Umbrales críticos** (cuando $\kappa > \rho$):
  - Bifurcación *saddle-node*: $\lambda_{\text{SN}} = 2\sqrt{\kappa\rho}$ (con $\rho = 0{,}10, \kappa = 0{,}40 \Rightarrow \lambda_{\text{SN}} = 0{,}40$).
  - Bifurcación transcrítica: $\lambda_{\text{TC}} = \rho + \kappa$ ($\lambda_{\text{TC}} = 0{,}50$).
- **Biestabilidad e histéresis (*lock-in* tecnológico):** ancho $\Delta\lambda = (\sqrt{\kappa} - \sqrt{\rho})^2 = 0{,}10$. Evitar el colapso exige mantener $\lambda < 0{,}50$, pero **revertirlo una vez ocurrido exige bajar $\lambda$ por debajo de $0{,}40$**.
- **Competencia cognitiva promedio $\langle\Gamma\rangle^*$:** hereda exactamente la estructura de biestabilidad y paisaje de potencial cuártico $V(\langle\Gamma\rangle)$, mostrando saltos abruptos (*runaway*) ante variaciones suaves de $\lambda$.

---

## Inmunización Cognitiva y Conclusiones

- **Inmunización no significa prohibir los LLMs:** consiste en diseñar el acoplamiento para preservar resistencia frente a la sustitución cognitiva.
- **Dos niveles de intervención:**
  1. **Estructurales ($\lambda, \rho, \kappa$):** controlar la presión de adopción y reforzar rutas recurrentes de práctica autónoma sin asistencia.
  2. **De composición ($\mu, \sigma$):** reducir la fracción de dependientes sin impedir la adopción útil mediante verificación obligatoria, protocolos guiados (*"piensa primero, IA después"*) y entrenamiento metacognitivo.
- **Evidencia empírica revisada:** estudios en creatividad (Wong & Qiu), trabajo del conocimiento (Lee et al., CHI 2025) y educación (Bastani et al.; Huettig & Christiansen) confirman que el resultado depende de si la IA actúa como **andamiaje** o como **sustitución**.
- **Limitaciones del modelo:** supuesto de campo medio (sin topología de red), estados discretos en lugar de autonomía continua y parámetros ilustrativos sin escala temporal explícita.
