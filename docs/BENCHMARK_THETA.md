# IA_m — piloto de auditoría de enunciados theta

6 de diciembre de 2026. Dirección de investigación: Sergi Garcia Mecinas. Experimento de Dot, reproducción y revisión de resultados por ChatGPT. Evaluación controlada, no comparación general de asistentes.

## Diseño

El conjunto tiene 40 inferencias matemáticas en inglés: 18 válidas, 18 inválidas y 4 casos en los que falta un parámetro que cambia la conclusión. Las familias son cancelación modular (8), unicidad de polinomios a partir de derivadas (8), visibilidad de un coeficiente a una precisión dada (14), y cálculo del grado mínimo a partir del soporte de un defecto theta (10).

IA_m recibe el texto mediante un normalizador de plantillas estrictas. Usa reglas de M5 y dos reglas nuevas de observabilidad theta. El control exacto alternativo recibe datos estructurados y enumera residuos, monomios y soportes posibles. Los modelos Qwen2.5 1.5B y Qwen3 4B se ejecutaron localmente cuantizados en GGUF, en CPU, sin herramientas externas ni modo de razonamiento extendido; temperatura 0, semilla 82261, salida A/B/U restringida por gramática. A=validez, B=invalidez, U=indeterminación por un parámetro no especificado. OUT significa fuera del alcance del normalizador. U correcto no equivale a abstención errónea.

El benchmark verifica inferencias concretas bajo premisas suministradas, no la prueba universal de los teoremas de theta. En particular, los enunciados de grado mínimo proporcionan la regla de cálculo. La generación de casos y los algoritmos pertenecen al mismo dominio; no es una muestra ciega de manuscritos reales.

## Resultados

| Sistema | Aciertos | Aceptaciones de pasos falsos | Falsas alarmas | Fuera de alcance |
|---|---:|---:|---:|---:|
| IA_m | 40/40 | 0 | 0 | 0 |
| Control exacto | 40/40 | 0 | 0 | 0 |
| M5 anterior | 16/40 | 0 | 0 | 24 |
| Qwen2.5 1.5B | 4/40 | 0 | 0 | 0 |
| Qwen3 4B | 17/40 | 4 | 14 | 0 |

El modelo de 1.5B respondió U en los 40 casos: acertó los cuatro genuinamente indeterminados y se abstuvo en los otros 36. Qwen3 4B también emitió cuatro decisiones en casos indeterminados y una abstención en un caso decidible.

En una prueba separada de ocho reformulaciones sin modificar las plantillas, IA_m reportó OUT en los ocho casos, mientras que Qwen3 4B acertó seis y produjo dos falsas alarmas. No se contabilizan estas reformulaciones en los 40 casos iniciales.

Ejemplo de regla: para p=23 y soporte activo {24,46,529}, el grado mínimo es 46, no 24: 46=2p es una excepción que debe incluirse. La regla pertenece a la [clasificación matemática consolidada](https://github.com/sgarcia87/elliptic-fourier-duality/blob/93bb23bd51472277aeff8467bef604c91bf7116a/docs/THETA_CONSOLIDATED.md). Que el programa aplique correctamente la regla no equivale a demostrarla.

## Interpretación y reproducción

La ventaja demostrada se limita a un verificador especializado comparado con modelos de lenguaje pequeños sin herramientas. No supera al control exacto; su normalizador no transfiere a las ocho reformulaciones. No se midieron latencia, coste ni el rendimiento de modelos mayores provistos de las mismas herramientas. No hay entrenamiento de pesos en este piloto.

En la consolidación se comprobó el manifiesto de 19 entradas del ZIP privado, se volvieron a ejecutar las reglas simbólicas y el control exacto, y se verificaron las puntuaciones de las predicciones almacenadas, incluidas las ocho reformulaciones. Los JSON se reprodujeron byte a byte; los pesos GGUF no estaban incluidos, por lo que la inferencia neuronal no se repitió. Se conserva el paquete original de investigación (IA_m_benchmark_theta.zip) fuera del repositorio. Esta página publica los resultados y su protocolo, no un benchmark ejecutable completo.

## Siguiente evaluación

El experimento decisivo es comparar un mismo modelo de lenguaje con y sin una interfaz a un verificador exacto, usando enunciados de manuscritos no vistos y reglas congeladas. La interfaz debe traducir el texto, vincular cada hipótesis y operador con su procedencia y abstenerse ante traducciones no certificadas. Medir por separado la fidelidad de formalización, la corrección del cálculo y la tasa de afirmaciones no justificadas. Conservar el control exacto y los casos fuera de alcance. Las pruebas actuales no certifican demostraciones completas.

Esta incorporación es documental. Los módulos privados de M1–M11 no están integrados automáticamente en el código histórico. Las licencias existentes no cambian.

## Continuación

La [formalización controlada M12](FORMALIZACION_M12.md) estudia la fidelidad al enunciado y documenta los resultados posteriores, incluidas las limitaciones de cobertura del híbrido. No modifica retrospectivamente este benchmark.
