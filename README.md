# IA_m

**Investigación sobre observabilidad, representación del conocimiento y razonamiento verificable.**

*Research on observability, knowledge representation and verifiable reasoning.*

IA_m es un proyecto de investigación dirigido por **Sergi Garcia Mecinas**. Estudia cómo cambia el conocimiento disponible según la manera de representar y observar un problema, cómo identificar aquello que la evidencia no permite distinguir y cómo diseñar observaciones que reduzcan esa incertidumbre.

Su origen es la investigación sobre dualidad, equilibrio y síntesis recogida en *La Realidad*. Esas ideas constituyen una motivación conceptual; las afirmaciones científicas actuales se apoyan en modelos explícitos, demostraciones, experimentos reproducibles y controles independientes, no en analogías por sí solas.

## El problema central

Dado un conjunto de estados admisibles, unas observaciones y una propiedad de interés, queremos saber:

- Qué conclusiones están determinadas por la evidencia.
- Qué explicaciones distintas siguen siendo compatibles con ella.
- Qué mediciones adicionales permitirían distinguirlas.
- Qué representación permite resolver el problema con menor complejidad, sin perder las garantías necesarias.

IA_m pretende conectar esas preguntas con mecanismos de aprendizaje y revisión del conocimiento. No presupone que una representación geométrica sea mejor que un método convencional: debe demostrarlo mediante comparaciones.

## Estructura de la investigación

| Línea | Repositorio o ubicación | Función |
|---|---|---|
| IA_m | Este repositorio | Proyecto central: arquitectura conceptual, índice de investigación y criterios de evaluación. |
| Razonamiento certificado | `iam-certified-reasoning` (previsto) | Integración y evaluación de los prototipos M1–M12. |
| Theta p-ádica | `padic-theta-observability` (previsto) | Clasificación matemática, coordenadas óptimas, obstrucciones y precisión. |
| ObservaLab | `observa-lab` (previsto) | Aplicaciones experimentales, identificabilidad y auditoría técnica. |
| Observabilidad matemática | [relational-geometry-observability](https://github.com/sgarcia87/relational-geometry-observability) | Modelos de observación, equivalencia e información perdida. |
| Dualidad elíptica | [elliptic-fourier-duality](https://github.com/sgarcia87/elliptic-fourier-duality) | Resultados sobre Fourier y repositorio actual de la investigación theta. |
| Homometría | [modular-homometry](https://github.com/sgarcia87/modular-homometry) | Familias matemáticas de estructuras indistinguibles bajo ciertos observadores. |

Los tres repositorios previstos se incorporarán al índice cuando se hayan creado y migrado sus materiales. No se presentan como disponibles todavía. El [mapa de investigación](docs/RESEARCH_MAP.md) contiene el reparto, la procedencia y la estrategia de migración.

## Estado actual

El programa histórico de expansión semántica con GPT, embeddings, dualidades y grafos queda separado de la línea vigente. Los experimentos posteriores no demostraron superioridad general de las construcciones geométricas sobre los controles convencionales.

Los prototipos M1–M12 desarrollados después estudian certificados algebraicos, observaciones agregadas, planificación adaptativa, fallos compartidos, aprendizaje de fiabilidad y formalización controlada. Son componentes experimentales separados. **Todavía no existe un motor unificado M1–M12 publicado ni un sistema de producción instalable desde esta rama.**

Evidencia disponible:

| Resultado | Alcance |
|---|---|
| [Benchmark matemático theta](docs/BENCHMARK_THETA.md) | 40/40 en casos controlados, igual que el control exacto; fuera de alcance en ocho reformulaciones. |
| [Formalización controlada M12](docs/FORMALIZACION_M12.md) | Se bloquearon cinco errores de traducción en 36 frases; persisten límites de comprensión libre. |
| [Auditoría de grafito medido](docs/OBSERVA_LAB_GRAFITO.md) | Ventajas predictivas localizadas, sin identificación estructural robusta. |
| [Manuscrito theta v0.1.6](https://github.com/sgarcia87/elliptic-fourier-duality/blob/95ceffd9d285579391e541f1b4b3bd7989c54477/docs/THETA_CONSOLIDATED.md) | Demostraciones y verificadores de mínimos de corrección y observabilidad; arbitraje humano/formal y prioridad pendientes. |

## Documentación

- [Arquitectura de investigación y contrato de validación](docs/ARCHITECTURE.md)
- [Mapa de repositorios, resultados y próximos pasos](docs/RESEARCH_MAP.md)
- [Archivo histórico y trazabilidad](docs/LEGACY.md)

La arquitectura describe el objetivo y las interfaces conceptuales, no funcionalidades que ya estén integradas. Cada afirmación debe conservar su alcance y sus hipótesis. Una demostración correcta no certifica por sí sola la traducción del enunciado; una mejora de ajuste no identifica por sí sola la estructura física.

## Cómo contribuir

Son especialmente útiles los contraejemplos, las reproducciones independientes, las comparaciones con métodos convencionales y las evaluaciones sobre datos no utilizados para construir las reglas. Las incidencias deben incluir el caso reproducible, la versión y las hipótesis.

## Autoría y licencias

Dirección y autoría original: **Sergi Garcia Mecinas**. Investigación, programación y revisión asistidas por ChatGPT, Dot y Claude en los trabajos recientes.

Se conservan las licencias originales: [MIT para el código histórico](LICENSE%20MIT) y [CC BY-SA 4.0 para el contenido no-código de IA_m](LICENSE-CC-BY-SA-4.0.txt). Los repositorios relacionados mantienen sus propias condiciones de uso. La reorganización no relicencia materiales ni incorpora automáticamente paquetes privados.

**Archivo histórico:** [legacy/semantic-prototype](https://github.com/sgarcia87/IA_m/tree/legacy/semantic-prototype). El código, los documentos fundacionales, las imágenes y el README anteriores permanecen en esa rama y en el historial Git.
