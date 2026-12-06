# IA_m

**Investigación sobre observabilidad, representación del conocimiento y razonamiento verificable.**

*Research on observability, knowledge representation and verifiable reasoning.*

IA_m es un proyecto de investigación dirigido por **Sergi Garcia Mecinas**. Estudia cómo cambia el conocimiento disponible según la manera de representar y observar un problema, cómo identificar aquello que la evidencia no permite distinguir y cómo diseñar observaciones que reduzcan esa incertidumbre.

Su origen es la investigación sobre dualidad, equilibrio y síntesis recogida en *La Realidad*. Esas ideas constituyen una motivación conceptual; las afirmaciones científicas actuales se apoyan en modelos explícitos, demostraciones, experimentos reproducibles y controles independientes, no en analogías por sí solas.

## El problema central

Dado un conjunto de estados admisibles, unas observaciones y una propiedad de interés, queremos saber qué conclusiones están determinadas, qué alternativas siguen siendo compatibles, qué mediciones adicionales permitirían distinguirlas y qué representación reduce la complejidad sin perder las garantías necesarias.

IA_m pretende conectar esas preguntas con mecanismos de aprendizaje y revisión del conocimiento. No presupone que una representación geométrica sea mejor que un método convencional: debe demostrarlo mediante comparaciones.

## Repositorios activos

| Repositorio | Función y estado |
|---|---|
| **IA_m** (este repositorio) | Proyecto central: arquitectura conceptual, índice y criterios de evaluación. |
| [iam-certified-reasoning](https://github.com/sgarcia87/iam-certified-reasoning) | Motor certificado. Primer componente M12 ejecutable, lector controlado, verificadores y pruebas. M1–M11 aún no integrados. |
| [padic-theta-observability](https://github.com/sgarcia87/padic-theta-observability) | Investigación theta consolidada v0.1.6, demostraciones y verificadores. Revisión humana/formal y prioridad pendientes. |
| [observa-lab](https://github.com/sgarcia87/observa-lab) | Auditoría experimental. Informe de grafito y procedencia; el código y los datos del piloto todavía no se distribuyen en este repositorio. |
| [relational-geometry-observability](https://github.com/sgarcia87/relational-geometry-observability) | Modelos de observación, equivalencia e información perdida. |
| [elliptic-fourier-duality](https://github.com/sgarcia87/elliptic-fourier-duality) | Fourier y levantamientos p-ádicos. Conserva las antiguas versiones de theta como antecedente. |
| [modular-homometry](https://github.com/sgarcia87/modular-homometry) | Familias matemáticas de indistinguibilidad modular. |

El [mapa de investigación](docs/RESEARCH_MAP.md) contiene el reparto, la procedencia y el estado de cada migración.

## Resultados y alcance

- [Benchmark matemático theta](https://github.com/sgarcia87/iam-certified-reasoning/blob/a455f3bac5e0f78b7e30aa550d244b393c8915b1/docs/BENCHMARK_THETA.md): 40/40 en casos controlados, igual que el control exacto; fuera de alcance en ocho reformulaciones.
- [Formalización controlada M12](https://github.com/sgarcia87/iam-certified-reasoning/blob/a455f3bac5e0f78b7e30aa550d244b393c8915b1/docs/FORMALIZACION_M12.md): se bloquearon cinco errores de traducción en 36 frases; persisten límites de comprensión libre. El componente publicado incluye una prueba de migración de 2.000 casos aritméticos.
- [Manuscrito theta v0.1.6](https://github.com/sgarcia87/padic-theta-observability/blob/b01a35a062d8df8b60af1aa52ee6f5c267b7d11f/docs/THETA_CONSOLIDATED.md): mínimos de corrección, coordenadas óptimas, precisión, soportes y reparación del fallo tardío. No equivale a arbitraje humano ni formal.
- [Auditoría de grafito medido](https://github.com/sgarcia87/observa-lab/blob/8df7c9f0b3db8b4d54643cecb236e86b079ea480/docs/OBSERVA_LAB_GRAFITO.md): ventajas predictivas localizadas, sin identificación estructural robusta.

El programa histórico de expansión semántica con GPT, embeddings, dualidades y grafos queda separado de la línea vigente. Los experimentos posteriores no demostraron superioridad general de las construcciones geométricas sobre los controles convencionales.

Los prototipos M1–M12 estudian certificación algebraica, observaciones agregadas, planificación adaptativa, fallos compartidos, aprendizaje de fiabilidad y formalización controlada. Son componentes experimentales separados. **Todavía no existe un motor unificado M1–M12 ni un sistema de producción instalable desde esta rama.** La implementación disponible se desarrolla en iam-certified-reasoning.

## Documentación

- [Arquitectura de investigación y contrato de validación](docs/ARCHITECTURE.md)
- [Mapa de repositorios, resultados y próximos pasos](docs/RESEARCH_MAP.md)
- [Archivo histórico y trazabilidad](docs/LEGACY.md)

La arquitectura describe el objetivo y las interfaces conceptuales, no funcionalidades que ya estén integradas. Una demostración correcta no certifica por sí sola la traducción del enunciado; una mejora de ajuste no identifica por sí sola la estructura física.

## Cómo contribuir

Son especialmente útiles los contraejemplos, las reproducciones independientes, las comparaciones con métodos convencionales y las evaluaciones sobre datos no utilizados para construir las reglas. Las incidencias deben incluir el caso reproducible, la versión y las hipótesis.

## Autoría y licencias

Dirección y autoría original: **Sergi Garcia Mecinas**. Investigación, programación y revisión asistidas por ChatGPT, Dot y Claude en los trabajos recientes.

Se conservan las licencias originales: [MIT para el código histórico](LICENSE%20MIT) y [CC BY-SA 4.0 para el contenido no-código de IA_m](LICENSE-CC-BY-SA-4.0.txt). Los repositorios relacionados mantienen sus propias condiciones de uso. La reorganización no relicencia materiales ni incorpora automáticamente paquetes privados.

**Archivo histórico:** [legacy/semantic-prototype](https://github.com/sgarcia87/IA_m/tree/legacy/semantic-prototype). El código, los documentos fundacionales, las imágenes y el README anteriores permanecen en esa rama y en el historial Git.
