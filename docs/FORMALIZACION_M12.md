# IA_m M12 — Formalización controlada

6 de diciembre de 2026. Dirección de investigación: Sergi Garcia Mecinas; prototipo original de Dot y extensión por ChatGPT. Nota de resultados de desarrollo. No constituye un intérprete general de manuscritos ni certifica automáticamente la equivalencia de un texto libre con una fórmula.

## Piloto con traducción de Qwen3

Se utilizaron 36 enunciados, 28 dentro del alcance del analizador original y ocho fuera de él. Las predicciones neuronales se conservaron como datos; no se repitió la inferencia de Qwen3.

| Política | Aciertos | Errores | Abstenciones |
|---|---:|---:|---:|
| Aceptar la traducción sin cotejar | 27 | 5 | 4 |
| Validar cada campo contra su papel en el texto | 27 | 0 | 9 |
| Analizador determinista sin modelo | 28 | 0 | 8 |

El verificador rechazó 58 manipulaciones deliberadas. En un ejemplo, la frase especificaba observar la serie y el modelo formalizó la derivada: los números se conservaban, pero cambiaba la conclusión. No hay ventaja de cobertura del híbrido respecto del analizador directo.

## Extensión M12

El flujo aplica primero una gramática de texto controlado en español e inglés. Si no reconoce la frase, una propuesta externa queda pendiente de confirmación independiente. Un interlocutor de confianza puede atestiguar la formalización; ello no convierte la atestación en una prueba de equivalencia semántica. El hash vincula el texto, interpretación y certificado aritmético, pero no autentica a quien confirma. No se integra un modelo de lenguaje.

Estados de procedencia: CONTROLLED_SOURCE, PENDING_CONFIRMATION, CALLER_ATTESTED_PREMISES y OUT. Los veredictos aritméticos distinguen inferencia válida (A), contraejemplo (B), inconsistencia de premisa (I) e indeterminación por un parámetro no especificado (U).

El motor amplía dos familias:
- Congruencias afines en dos variables con módulos positivos: la solución de la premisa se representa por una retícula afín y se comprueba la conclusión en el origen y en dos generadores. El certificado verifica pertenencia al núcleo e índice mediante el determinante. Se resuelven las cuatro congruencias de multiplicadores distintos antes fuera de alcance.
- Lecturas p-ádicas de un coeficiente normalizado en grado n>=p+1: para una derivada ordinaria de orden r<=n multiplicada por p^s, la precisión mínima para identificar el residuo del coeficiente en Z_p se obtiene de V=n-p-1+(p^2-1)(s+v_p(n!/(n-r)!)), y exige K>V. Si r>n, la contribución es cero. Se conservan las hipótesis de la normalización.

## Evaluación

| Prueba de desarrollo | Resultado |
|---|---:|
| Congruencias contrastadas por enumeración | 1200/1200 |
| Observaciones contrastadas por enumeración modular | 800/800 |
| Campos de propuestas alterados detectados | 2000/2000 |
| Certificados aritméticos manipulados rechazados | 2000/2000 |
| Textos con premisas adicionales sin certificado automático | 400/400 |
| Mutaciones del vínculo texto/registro rechazadas | 24/24 |

En las 36 frases originales, M12 conserva los 28 veredictos reconocidos previamente, resuelve cuatro casos nuevos y mantiene cuatro fuera de alcance. Las ocho reformulaciones congeladas del [benchmark anterior](BENCHMARK_THETA.md) siguen sin decisión automática. Cuatro se pueden calcular tras formalización manual y confirmación simulada, no contabilizada como éxito autónomo.

Los 20 archivos de manifiesto del paquete privado M12 fueron comprobados y los resultados de desarrollo se reprodujeron byte a byte. Los casos nuevos son sintéticos y fueron generados para la gramática implementada. No constituyen una prueba ciega de comprensión lingüística. El verificador de registros reutiliza la misma gramática para el texto controlado; la ruta aritmética independiente no es un segundo lector semántico. Los métodos matemáticos utilizados son clásicos. No se establece superioridad frente a un analizador y verificador convencionales de igual cobertura.

La siguiente etapa es evaluar una gramática congelada en enunciados no vistos, con operadores, hipótesis y alcances ambiguos, distinguiendo comprensión automática, decisiones condicionales y abstenciones. Aprender nuevas reglas solo tras una referencia externa fiable y ensayos negativos; evitar que el modelo confirme su propia propuesta. Comparar sistemas con acceso equivalente a herramientas.

Esta actualización publica el protocolo y los resultados. El paquete privado IA_m_M12_traduccion_certificada_2026-12-06.zip contiene el código y los datos de reproducción; no se redistribuye aquí ni se incorpora automáticamente al prototipo histórico. Las licencias existentes no cambian.
